//! Batched requests of which not every step may count. Each step leaves its state in a spare unit,
//! and at the verdict the request slot takes over the unit of the last step that counts.
#[cfg(verus_keep_ghost)]
use super::{Lists, UnitOwner, StateUnit, UnitWords};
use super::RecurrentStatePool;
use vstd::prelude::*;

verus! {

/// What the record of a batched request with proposed tokens reads.
/// [`RecurrentStatePool::unjudged_units_of`] says where it writes the state after each of its
/// steps.
#[derive(Clone, Copy)]
pub struct StateReadUnit {
    /// The unit that it reads.
    pub unit: usize,
    /// There is a state in that unit: the batched request has a step before it.
    pub has_prior_state: bool,
}

impl RecurrentStatePool {
    /// The units of the request slot's steps that are not judged, in order: its record writes the
    /// state after each step there.
    pub fn unjudged_units_of(&self, s: usize) -> (units: &[usize])
        requires
            self.inv() && s < self.request_slots(),
        ensures
            units@.len() == self.unjudged_step_count(s as int) && forall|j: int|
                0 <= j < units@.len() ==> #[trigger] units@[j] == self.unjudged_unit(s as int, j),
    {
        proof {
            self.lemma_request_slot(s as int);
        }
        match self.unjudged_units.list(s) {
            Some(units) => units,
            None => &[],
        }
    }

    /// How many steps of the request slot's batched request are not judged.
    pub fn waiting(&self, s: usize) -> (n: usize)
        requires
            self.inv() && s < self.request_slots(),
        ensures
            n == self.unjudged_step_count(s as int),
    {
        self.unjudged_units_of(s).len()
    }

    /// **Launches the request slot's batched request in record `record`, with the steps `ends`, of
    /// which not every one may count**, and returns what it reads. Each step has a unit of its own
    /// ([`RecurrentStatePool::unjudged_units_of`]), which nobody else reads or writes
    /// (`lemma_spares_apart`). The state before the batched request stays where it was, until
    /// [`RecurrentStatePool::judged`] says how many steps count.
    pub fn launch_proposed_steps(&mut self, s: usize, ends: &[u64], record: u64) -> (w:
        StateReadUnit)
        requires
            old(self).inv() && old(self).is_allocated(s as int) && old(self).unjudged_step_count(
                s as int,
            ) == 0,
            1 <= ends@.len() <= old(self).most() && ends@.len() <= old(self).free_unit_count(),
            old(self).ended() < record && old(self).last(s as int) < record,
            old(self).prior_step(s as int) is Some ==> old(self).at(
                old(self).next_unit_words(s as int).read_unit as int,
            ).written < record,
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), s as int)
                && final(self).same_offers(*old(self)) && final(self).ended() == old(self).ended(),
            final(self).launched() == if record > old(self).launched() {
                record as nat
            } else {
                old(self).launched()
            },
            w.unit == old(self).next_unit_words(s as int).read_unit && 0 < w.unit < old(
                self,
            ).units() && w.has_prior_state == (old(self).prior_step(s as int) is Some),
            w.has_prior_state ==> old(self).at(w.unit as int).state_step == old(self).prior_step(
                s as int,
            ),
            // The record uses that unit even if no state is there, because the batched request
            // names it.
            final(self).at(w.unit as int).used >= record,
            final(self).is_allocated(s as int) && final(self).prior_step(s as int) == old(
                self,
            ).prior_step(s as int) && final(self).next_unit_words(s as int) == old(
                self,
            ).next_unit_words(s as int) && final(self).last(s as int) == record,
            final(self).unjudged_step_count(s as int) == ends@.len()
                && final(self).free_unit_count() == old(self).free_unit_count() - ends@.len(),
            forall|j: int|
                0 <= j < ends@.len() ==> #[trigger] final(self).fresh(
                    *old(self),
                    s as int,
                    j,
                    ends@[j],
                    record,
                ),
            // The free units are taken in their order, so the parameter block can name them before
            // the launch.
            forall|j: int|
                0 <= j < ends@.len() ==> #[trigger] final(self).unjudged_unit(s as int, j) == old(
                    self,
                ).stock(j),
            forall|k: int|
                0 <= k < final(self).free_unit_count() ==> #[trigger] final(self).stock(k) == old(
                    self,
                ).stock(k + ends@.len()),
            final(self).wrote_only_unjudged_units(*old(self), s as int)
                && final(self).free_units_were_free(*old(self)) && final(self).no_state_beside(
                *old(self),
                s as int,
            ),
    {
        let ghost was = *self;
        proof {
            self.lemma_request_slot(s as int);
        }
        let (own, r, has) = (self.own[s], self.shared_unit_to_read[s], self.begun[s]);
        self.tell(record);
        let ghost sent = *self;
        if r > 0 {
            self.note_reader(r, record);
        }
        let ghost mid = *self;
        self.read_own(s, record);
        let ghost first = *self;
        let mut j: usize = 0;
        proof {
            self.lemma_itself(s as int);
        }
        while j < ends.len()
            invariant
                j <= ends@.len() <= first.most && ends@.len() <= first.free_unit_count()
                    && first.inv() && first.is_allocated(s as int) && first.ended < record
                    <= first.launched_invocation@ && first.last@[s as int] == record
                    && first.unjudged_step_count(s as int) == 0,
                self.wrote_so_far(first, s as int, j as int, ends@, record),
            decreases ends@.len() - j,
        {
            let ghost before = *self;
            self.take_unit_for_proposed_step(s, ends[j], record);
            proof {
                self.lemma_one_more_step(first, before, s as int, j as int, ends@, record);
            }
            j += 1;
        }
        proof {
            self.lemma_steps_went(was, sent, mid, first, s as int, ends@);
        }
        StateReadUnit {
            unit: if r > 0 {
                r
            } else {
                own
            },
            has_prior_state: has,
        }
    }

    /// Notes that the request slot is in record `record`, and that the record uses the slot's own
    /// unit if the state that the slot goes on from is there.
    fn read_own(&mut self, s: usize, record: u64)
        requires
            old(self).inv() && old(self).is_allocated(s as int) && old(self).unjudged_step_count(
                s as int,
            ) == 0 && old(self).ended < record <= old(self).launched_invocation@ && old(
                self,
            ).last@[s as int] < record,
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), s as int)
                && final(self).same_offers(*old(self)) && final(self).own_read(
                *old(self),
                s as int,
                record,
            ),
    {
        let ghost was = *self;
        proof {
            self.lemma_request_slot(s as int);
        }
        self.last.set(s, record);
        proof {
            if was.own_ran(s as int) {
                let own = self.own@[s as int] as int;
                self.unit_states@ = self.unit_states@.update(
                    own,
                    StateUnit { used: record as nat, ..self.unit_states@[own] },
                );
            }
            self.lemma_own_read(was, s as int, record);
        }
    }

    /// Adds one more step to the request slot's batched request, in a unit that was free.
    fn take_unit_for_proposed_step(&mut self, s: usize, end: u64, record: u64)
        requires
            old(self).inv() && old(self).is_allocated(s as int) && old(self).unjudged_step_count(
                s as int,
            ) < old(self).most && old(self).free_unit_count() > 0 && old(self).ended < record
                <= old(self).launched_invocation@ && old(self).last@[s as int] == record,
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), s as int)
                && final(self).same_offers(*old(self)),
            final(self).spare_added(
                *old(self),
                s as int,
                final(self).unjudged_unit(s as int, old(self).unjudged_step_count(s as int) as int),
                end,
                record,
            ),
    {
        let ghost was = *self;
        proof {
            self.lemma_request_slot(s as int);
        }
        let Some(u) = self.take_free() else {
            return;
        };
        let ghost mid = *self;
        let _pushed = self.unjudged_units.push(s, u);
        proof {
            let (x, w) = (self.unit_states@[u as int], was.unjudged_step_count(s as int) as int);
            let (own, is_named) = (
                self.own@[s as int] as int,
                self.shared_unit_to_read@[s as int] == 0,
            );
            self.unit_states@ = Self::named(
                self.unit_states@.update(u as int, Self::step_unit(x, s as int, w, end, record)),
                own,
                is_named,
                record,
            );
            assert(self.unit_states@ =~= Self::named(
                was.unit_states@.update(
                    u as int,
                    Self::step_unit(was.unit_states@[u as int], s as int, w, end, record),
                ),
                own,
                is_named,
                record,
            ));
            self.lemma_spare_added(was, mid, s as int, u, end, record);
        }
    }

    /// **The first `m` steps of the request slot's batched request count, and no more.** The
    /// request slot goes on from the state after the last of them, in the unit where it is. The
    /// units of the state before the batched request and of the other steps go, each when its last
    /// use has ended. A state that is kept for others stays.
    pub fn judged(&mut self, s: usize, m: usize)
        requires
            old(self).inv() && old(self).is_allocated(s as int) && 1 <= m <= old(
                self,
            ).unjudged_step_count(s as int),
        ensures
            final(self).passed(*old(self), s as int) && final(self).unjudged_step_count(s as int)
                == 0,
            final(self).prior_step(s as int) == old(self).at(
                old(self).unjudged_unit(s as int, m - 1) as int,
            ).state_step && final(self).prior_step(s as int) is Some,
            ({
                let u = old(self).unjudged_unit(s as int, m - 1);
                final(self).next_unit_words(s as int) == (UnitWords {
                    read_unit: u,
                    has_prior_state: true,
                    write_unit: u,
                })
            }),
            final(self).at_batched_request_end(s as int) == (m == old(self).unjudged_step_count(
                s as int,
            )),
    {
        let ghost was = *self;
        proof {
            self.lemma_request_slot(s as int);
            assert(was.unjudged_unit_ok(s as int, m - 1));
        }
        let cut = m < self.waiting(s);
        self.release_rejected_units(s, m);
        let ghost most = *self;
        self.commit_last_proposed_state(s, cut);
        let ghost at = *self;
        self.release_rejected_units(s, 0);
        proof {
            reveal(RecurrentStatePool::same_inside);
            assert(most.at(old(self).unjudged_unit(s as int, m - 1) as int).state_step == old(
                self,
            ).at(old(self).unjudged_unit(s as int, m - 1) as int).state_step);
            at.lemma_passed_twice(most, *old(self), s as int);
            self.lemma_passed_twice(at, *old(self), s as int);
        }
    }

    /// The request slot's steps after the first `m` do not count: their units go.
    pub(super) fn release_rejected_units(&mut self, s: usize, m: usize)
        requires
            old(self).inv() && old(self).is_allocated(s as int) && m <= old(
                self,
            ).unjudged_step_count(s as int),
            // The last one may go only if there is a state before it: otherwise the request slot
            // would no longer say what its last record was given.
            m > 0 || old(self).prior_step(s as int) is Some,
        ensures
            final(self).passed(*old(self), s as int) && final(self).still_reads(
                *old(self),
                s as int,
            ) && final(self).unjudged_step_count(s as int) == m && final(self).kept@ == old(
                self,
            ).kept@,
    {
        let ghost was = *self;
        proof {
            self.lemma_request_slot(s as int);
            self.lemma_itself(s as int);
        }
        while self.waiting(s) > m
            invariant
                m > 0 || was.prior_step(s as int) is Some,
                self.passed(was, s as int) && self.still_reads(was, s as int) && m
                    <= self.unjudged_step_count(s as int) && self.kept@ == was.kept@ && s
                    < self.request_slots() && self.lens(),
            decreases self.unjudged_step_count(s as int),
        {
            let ghost mid = *self;
            self.release_last_rejected_unit(s);
            proof {
                self.lemma_passed_twice(mid, was, s as int);
                self.lemma_request_slot(s as int);
            }
        }
    }

    /// The last step of the request slot's batched request does not count: its unit goes.
    fn release_last_rejected_unit(&mut self, s: usize)
        requires
            old(self).inv() && old(self).is_allocated(s as int) && old(self).unjudged_step_count(
                s as int,
            ) > 0,
            old(self).unjudged_step_count(s as int) > 1 || old(self).prior_step(s as int) is Some,
        ensures
            final(self).passed(*old(self), s as int) && final(self).still_reads(
                *old(self),
                s as int,
            ) && final(self).unjudged_step_count(s as int) == old(self).unjudged_step_count(
                s as int,
            ) - 1 && final(self).kept@ == old(self).kept@,
    {
        let ghost was = *self;
        proof {
            self.lemma_request_slot(s as int);
        }
        let Some(u) = self.unjudged_units.pop(s) else {
            return;
        };
        proof {
            self.unit_states@ = self.unit_states@.update(
                u as int,
                StateUnit { owner: UnitOwner::ScratchUnit, ..self.unit_states@[u as int] },
            );
            self.lemma_spare_out(was, s as int);
        }
        let ghost out = *self;
        self.release_unit_after_record(u, self.last[s]);
        proof {
            self.lemma_spare_gone(was, out, s as int);
        }
    }

    /// The last step that still waits at the request slot counts: its unit becomes the request
    /// slot's own, and the one that it had goes. If the request slot was to read a kept state, it
    /// has read it. `cut`: steps after this one do not count.
    fn commit_last_proposed_state(&mut self, s: usize, cut: bool)
        requires
            old(self).inv() && old(self).is_allocated(s as int) && old(self).unjudged_step_count(
                s as int,
            ) > 0,
        ensures
            final(self).passed(*old(self), s as int) && final(self).unjudged_step_count(s as int)
                == old(self).unjudged_step_count(s as int) - 1
                && final(self).at_batched_request_end(s as int) == !cut,
            ({
                let u = old(self).unjudged_unit(
                    s as int,
                    old(self).unjudged_step_count(s as int) - 1,
                );
                &&& final(self).next_unit_words(s as int) == (UnitWords {
                    read_unit: u,
                    has_prior_state: true,
                    write_unit: u,
                })
                &&& final(self).prior_step(s as int) == old(self).at(u as int).state_step
                    && final(self).prior_step(s as int) is Some
            }),
    {
        let ghost was = *self;
        proof {
            self.lemma_request_slot(s as int);
        }
        let (own, r) = (self.own[s], self.shared_unit_to_read[s]);
        // The record was given this unit, with a state in it or without one.
        let until = if r == 0 {
            self.last[s]
        } else {
            0
        };
        let Some(u) = self.unjudged_units.pop(s) else {
            return;
        };
        self.own.set(s, u);
        self.shared_unit_to_read.set(s, 0);
        self.begun.set(s, true);
        self.cut.set(s, cut);
        proof {
            self.unit_states@ = Self::taken_over(self.unit_states@, own as int, u as int, s as int);
            self.lemma_took_over(was, s as int);
        }
        let ghost out = *self;
        self.release_unit_after_record(own, until);
        proof {
            self.lemma_unread(was, out, s as int, own, until);
        }
        let ghost away = *self;
        if r > 0 {
            self.let_out(r);
        }
        proof {
            self.lemma_judged_one(was, away, s as int);
        }
    }

    // ---------------------------------------------------------------- That it is so
    /// What the units are when the first `j` steps of `ends` have theirs.
    spec fn wrote_so_far(
        self,
        first: RecurrentStatePool,
        s: int,
        j: int,
        ends: Seq<u64>,
        record: u64,
    ) -> bool {
        &&& self.inv() && self.unchanged_except(first, s) && self.same_offers(first) && self.ended
            == first.ended && self.launched_invocation@ == first.launched_invocation@
        &&& self.is_allocated(s) && self.next_unit_words(s) == first.next_unit_words(s)
            && self.prior_step(s) == first.prior_step(s) && self.last@[s] == record
        &&& self.units() == first.units() && self.most == first.most && self.unjudged_step_count(s)
            == j && self.free_unit_count() + j == first.free_unit_count()
        &&& forall|q: int| 0 <= q < j ==> #[trigger] self.fresh(first, s, q, ends[q], record)
        &&& forall|q: int| 0 <= q < j ==> #[trigger] self.unjudged_unit(s, q) == first.stock(q)
        &&& forall|k: int|
            0 <= k < self.free_unit_count() ==> #[trigger] self.stock(k) == first.stock(k + j)
        &&& forall|u: int|
            0 <= u < first.units() && (forall|q: int|
                0 <= q < j ==> u != #[trigger] self.unjudged_unit(s, q))
                ==> #[trigger] self.unit_states@[u] == first.unit_after_steps(s, j, u, record)
    }

    /// What unit `u`, which belongs to no step of the batched request, is when `j` of the steps
    /// have their units: it is as it was, but if it is the request slot's own and the batched
    /// request was given it, record `record` uses it.
    spec fn unit_after_steps(self, s: int, j: int, u: int, record: u64) -> StateUnit {
        if j > 0 && self.shared_unit_to_read@[s] == 0 && u == self.own@[s] {
            StateUnit { used: record as nat, ..self.unit_states@[u] }
        } else {
            self.unit_states@[u]
        }
    }

    proof fn lemma_own_read(self, was: RecurrentStatePool, s: int, record: u64)
        requires
            was.inv() && was.is_allocated(s) && was.unjudged_step_count(s) == 0 && was.ended
                < record <= was.launched_invocation@ && was.last@[s] < record,
            self.own_read(was, s, record),
        ensures
            self.inv() && self.unchanged_except(was, s) && self.same_offers(was),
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

        self.lemma_still_tidy(was);
        self.lemma_same_steps(was);
        self.lemma_still_theirs(was);
        self.lemma_request_slots_stay(was, s);
        reveal(RecurrentStatePool::known);
        self.lemma_known(was);
    }

    proof fn lemma_spare_added(
        self,
        was: RecurrentStatePool,
        mid: RecurrentStatePool,
        s: int,
        u: usize,
        end: u64,
        record: u64,
    )
        requires
            was.inv() && was.is_allocated(s) && was.unjudged_step_count(s) < was.most && was.ended
                < record <= was.launched_invocation@ && was.last@[s] == record,
            mid.taken(was, u) && self.spare_added(was, s, u, end, record),
        ensures
            self.inv() && self.unchanged_except(was, s) && self.same_offers(was),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        assert(was.request_slot_unit_ok(s) && mid.request_slot_unit_ok(s));
        let w = was.unjudged_step_count(s) as int;
        assert forall|t: int, q: int|
            0 <= t < self.request_slots() && 0 <= q < self.unjudged_step_count(
                t,
            ) implies #[trigger] self.unjudged_unit_ok(t, q) by {
            if t != s || q != w {
                assert(mid.unjudged_unit_ok(t, q));
                assert(self.unjudged_unit(t, q) == mid.unjudged_unit(t, q));
            }
        }
        assert(self.unjudged_unit(s, w) == u);
        assert forall|x: int| 0 <= x < self.units() implies #[trigger] self.stands(x) by {
            if x != u {
                assert(mid.stands(x));
                if let UnitOwner::UnjudgedStep { request_slot, step_index: at } =
                    self.unit_states@[x].owner {
                    assert(self.unjudged_unit(request_slot, at) == mid.unjudged_unit(
                        request_slot,
                        at,
                    ));
                }
            }
        }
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
            assert(mid.request_slot_unit_ok(t));
        }

        self.lemma_still_tidy(was);
        self.lemma_same_steps(was);
        self.lemma_still_theirs(was);
        self.lemma_request_slots_stay(was, s);
        reveal(RecurrentStatePool::known);
        self.lemma_known(was);
    }

    proof fn lemma_one_more_step(
        self,
        first: RecurrentStatePool,
        was: RecurrentStatePool,
        s: int,
        j: int,
        ends: Seq<u64>,
        record: u64,
    )
        requires
            first.inv() && first.is_allocated(s) && 0 <= j < ends.len() && was.wrote_so_far(
                first,
                s,
                j,
                ends,
                record,
            ),
            self.inv() && self.unchanged_except(was, s) && self.same_offers(was)
                && self.spare_added(was, s, self.unjudged_unit(s, j), ends[j], record),
        ensures
            self.wrote_so_far(first, s, j + 1, ends, record),
    {
        self.lemma_but_twice(was, first, s);
        self.lemma_same_twice(was, first);
        was.lemma_request_slot(s);
        self.lemma_request_slot(s);
        let u = self.unjudged_unit(s, j) as int;
        assert(self.unjudged_unit_ok(s, j));
        assert forall|q: int| 0 <= q < j implies self.unjudged_unit(s, q) == was.unjudged_unit(s, q)
            && u != #[trigger] was.unjudged_unit(s, q) && self.unit_states@[was.unjudged_unit(
            s,
            q,
        ) as int] == was.unit_states@[was.unjudged_unit(s, q) as int] by {
            assert(was.fresh(first, s, q, ends[q], record));
        }
        let own = first.own@[s] as int;
        assert(first.request_slot_unit_ok(s)) by {
            first.lemma_request_slot(s);
        }
        assert(was.own@[s] == own && was.shared_unit_to_read@[s] == first.shared_unit_to_read@[s]
            && was.unit_states@[own].owner is Own);
        assert(was.unit_states@[u] == first.unit_states@[u]);
        assert forall|q: int| 0 <= q < j + 1 implies #[trigger] self.fresh(
            first,
            s,
            q,
            ends[q],
            record,
        ) by {
            if q < j {
                assert(was.fresh(first, s, q, ends[q], record));
                assert(u != was.unjudged_unit(s, q));
            }
        }
        assert forall|x: int|
            0 <= x < first.units() && (forall|q: int|
                0 <= q < j + 1 ==> x != #[trigger] self.unjudged_unit(
                    s,
                    q,
                )) implies #[trigger] self.unit_states@[x] == first.unit_after_steps(
            s,
            j + 1,
            x,
            record,
        ) by {
            assert(x != self.unjudged_unit(s, j));
            assert forall|q: int| 0 <= q < j implies x != #[trigger] was.unjudged_unit(s, q) by {
                assert(self.unjudged_unit(s, q) == was.unjudged_unit(s, q));
            }
            assert(was.unit_states@[x] == first.unit_after_steps(s, j, x, record));
        }
        assert forall|q: int| 0 <= q < j + 1 implies #[trigger] self.unjudged_unit(s, q)
            == first.stock(q) by {
            if q < j {
                assert(self.unjudged_unit(s, q) == was.unjudged_unit(s, q));
            } else {
                assert(was.stock(0) == first.stock(0 + j));
            }
        }
        assert forall|k: int| 0 <= k < self.free_unit_count() implies #[trigger] self.stock(k)
            == first.stock(k + (j + 1)) by {
            assert(self.stock(k) == was.stock(k + 1));
            assert(was.stock(k + 1) == first.stock(k + 1 + j));
        }
        assert(self.reads(s) == was.reads(s));
        // For the unit that the batched request names only the last use changed.
        assert(self.unit_states@[self.reads(s) as int].state_step == was.unit_states@[self.reads(
            s,
        ) as int].state_step);
    }

    /// What the whole launch did, from its steps.
    proof fn lemma_steps_went(
        self,
        was: RecurrentStatePool,
        sent: RecurrentStatePool,
        mid: RecurrentStatePool,
        first: RecurrentStatePool,
        s: int,
        ends: Seq<u64>,
    )
        requires
            was.inv() && was.is_allocated(s) && sent.same_offers(was) && sent.lists() == (Lists {
                launched: sent.launched_invocation@,
                ..was.lists()
            }),
            was.shared_unit_to_read@[s] == 0 ==> mid == sent,
            was.shared_unit_to_read@[s] > 0 ==> mid.same_offers(sent) && mid.same_request_slots(
                sent,
            ) && mid.read_too(sent, was.shared_unit_to_read@[s] as int, first.last@[s]),
            mid.inv() && first.inv() && first.unchanged_except(mid, s) && first.same_offers(mid)
                && first.own_read(mid, s, first.last@[s]),
            1 <= ends.len() && self.wrote_so_far(first, s, ends.len() as int, ends, first.last@[s]),
        ensures
            self.unchanged_except(was, s) && self.same_offers(was),
            0 < was.own@[s] < was.units() && (was.shared_unit_to_read@[s] > 0 ==> 0
                < was.shared_unit_to_read@[s] < was.units()),
            self.is_allocated(s) && self.prior_step(s) == was.prior_step(s) && self.next_unit_words(
                s,
            ) == was.next_unit_words(s) && self.at(was.next_unit_words(s).read_unit as int).used
                >= first.last@[s] && self.free_unit_count() == was.free_unit_count() - ends.len(),
            forall|j: int|
                0 <= j < ends.len() ==> #[trigger] self.fresh(was, s, j, ends[j], first.last@[s]),
            first.free@ == was.free@,
            self.wrote_only_unjudged_units(was, s) && self.free_units_were_free(was)
                && self.no_state_beside(was, s),
    {
        reveal(RecurrentStatePool::wrote_only_unjudged_units);
        let record = first.last@[s];
        was.lemma_request_slot(s);
        mid.lemma_itself(s);
        assert(mid.unchanged_except(was, s)) by {
            reveal(RecurrentStatePool::core);
            reveal(RecurrentStatePool::list_entries_ok);
            reveal(RecurrentStatePool::loose);
            mid.lemma_request_slots_stay(was, s);
        }
        first.lemma_but_twice(mid, was, s);
        self.lemma_but_twice(first, was, s);
        mid.lemma_same_twice(sent, was);
        first.lemma_same_twice(mid, was);
        self.lemma_same_twice(first, was);
        assert forall|u: int| 0 <= u < was.units() implies (
        #[trigger] first.unit_states@[u]).state_step == was.unit_states@[u].state_step
            && first.unit_states@[u].written == was.unit_states@[u].written
            && first.unit_states@[u].owner == was.unit_states@[u].owner && (
        was.unit_states@[u].owner is Free ==> first.unit_states@[u] == was.unit_states@[u]) by {
            assert(mid.unit_states@[u].owner == was.unit_states@[u].owner);
        }
        let r = was.next_unit_words(s).read_unit as int;
        assert forall|j: int| 0 <= j < ends.len() implies #[trigger] self.fresh(
            was,
            s,
            j,
            ends[j],
            record,
        ) && r != self.unjudged_unit(s, j) by {
            assert(self.fresh(first, s, j, ends[j], record));
            assert(first.unit_states@[self.unjudged_unit(s, j) as int].owner
                == was.unit_states@[self.unjudged_unit(s, j) as int].owner);
        }
        assert forall|j: int| 0 <= j < ends.len() implies r != #[trigger] self.unjudged_unit(
            s,
            j,
        ) by {
            assert(self.fresh(was, s, j, ends[j], record));
        }
        assert(self.unit_states@[r] == first.unit_after_steps(s, ends.len() as int, r, record));
        assert(self.no_state_beside(was, s)) by {
            reveal(RecurrentStatePool::no_state_beside);
            assert forall|u: int|
                0 <= u < was.units() && (forall|j: int|
                    0 <= j < self.unjudged_step_count(s) ==> u != #[trigger] self.unjudged_unit(
                        s,
                        j,
                    )) && (#[trigger] self.state_in(u)) is Some implies self.state_in(u)
                == was.state_in(u) by {
                assert(self.unit_states@[u] == first.unit_after_steps(
                    s,
                    ends.len() as int,
                    u,
                    record,
                ));
            }
        }
        assert(self.free_units_were_free(was)) by {
            reveal(RecurrentStatePool::free_units_were_free);
            assert forall|u: int|
                0 <= u < was.units() && (#[trigger] self.at(u)).owner is Free implies was.at(
                u,
            ).owner is Free && self.at(u).used == was.at(u).used by {
                assert forall|j: int| 0 <= j < ends.len() implies u
                    != #[trigger] self.unjudged_unit(s, j) by {
                    assert(self.fresh(was, s, j, ends[j], record));
                }
                assert(self.unit_states@[u] == first.unit_after_steps(
                    s,
                    ends.len() as int,
                    u,
                    record,
                ));
                assert(first.unit_states@[first.own@[s] as int].owner is Own);
            }
        }
        assert forall|u: int|
            0 <= u < was.units() && (forall|j: int|
                0 <= j < self.unjudged_step_count(s) ==> u != #[trigger] self.unjudged_unit(
                    s,
                    j,
                )) implies (#[trigger] self.at(u)).state_step == was.at(u).state_step && self.at(
            u,
        ).written == was.at(u).written by {
            assert(self.unit_states@[u] == first.unit_after_steps(s, ends.len() as int, u, record));
        }
    }

    pub(super) proof fn lemma_passed_twice(
        self,
        mid: RecurrentStatePool,
        was: RecurrentStatePool,
        s: int,
    )
        requires
            self.passed(mid, s) && mid.passed(was, s),
        ensures
            self.passed(was, s),
    {
        reveal(RecurrentStatePool::same_inside);
        self.lemma_but_twice(mid, was, s);
        self.lemma_same_twice(mid, was);
        self.lemma_no_state_twice(mid, was);
        assert forall|u: int| 0 <= u < was.units() implies (#[trigger] self.at(u)).state_step
            == was.at(u).state_step && self.at(u).written == was.at(u).written by {
            assert(self.at(u).state_step == mid.at(u).state_step);
            assert(mid.at(u).state_step == was.at(u).state_step);
        }
    }

    proof fn lemma_spare_out(self, was: RecurrentStatePool, s: int)
        requires
            was.inv() && was.is_allocated(s) && was.unjudged_step_count(s) > 0 && (
            was.unjudged_step_count(s) > 1 || was.begun@[s]),
            ({
                let u = was.unjudged_unit(s, was.unjudged_step_count(s) - 1) as int;
                self.unjudged_units@ == was.unjudged_units@.update(
                    s,
                    was.unjudged_units@[s].drop_last(),
                ) && self.lists() == (Lists {
                    spare: self.unjudged_units,
                    unit: was.unit_states@.update(
                        u,
                        StateUnit { owner: UnitOwner::ScratchUnit, ..was.unit_states@[u] },
                    ),
                    ..was.lists()
                })
            }),
        ensures
            self.loose(was.unjudged_unit(s, was.unjudged_step_count(s) - 1) as int)
                && self.used_till(
                was.unjudged_unit(s, was.unjudged_step_count(s) - 1) as int,
                was.last@[s],
            ) && self.same_facts(was) && self.none_for(was),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        let w = was.unjudged_step_count(s) - 1;
        let u = was.unjudged_unit(s, w);
        assert(was.unjudged_unit_ok(s, w) && was.request_slot_unit_ok(s));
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
            assert(self.unjudged_unit(t, q) == was.unjudged_unit(t, q));
        }
        assert forall|x: int| 0 <= x < self.units() && x != u implies #[trigger] self.stands(x) by {
            assert(was.stands(x));
            if let UnitOwner::UnjudgedStep { request_slot, step_index: at } =
                self.unit_states@[x].owner {
                assert(self.unjudged_unit(request_slot, at) == was.unjudged_unit(request_slot, at));
            }
        }
    }

    proof fn lemma_spare_gone(self, was: RecurrentStatePool, out: RecurrentStatePool, s: int)
        requires
            was.inv() && was.is_allocated(s) && was.unjudged_step_count(s) > 0 && out.same_facts(
                was,
            ) && out.none_for(was),
            ({
                let u = was.unjudged_unit(s, was.unjudged_step_count(s) - 1);
                out.unjudged_units@ == was.unjudged_units@.update(
                    s,
                    was.unjudged_units@[s].drop_last(),
                ) && out.lists() == (Lists {
                    spare: out.unjudged_units,
                    unit: was.unit_states@.update(
                        u as int,
                        StateUnit { owner: UnitOwner::ScratchUnit, ..was.unit_states@[u as int] },
                    ),
                    ..was.lists()
                }) && self.away(out, u, was.last@[s])
            }),
        ensures
            self.passed(was, s) && self.still_reads(was, s) && self.unjudged_step_count(s)
                == was.unjudged_step_count(s) - 1 && self.kept@ == was.kept@,
    {
        reveal(RecurrentStatePool::same_inside);
        assert forall|j: int|
            0 <= j < self.kept@.len() && self.kept@[j].unit != 0 implies #[trigger] self.gone_read(
            j,
        ) by {
            assert(was.gone_read(j));
        }
        assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.release_is_pending(
            j,
        ) by {
            if j < was.going@.len() {
                assert(was.release_is_pending(j));
            }
        }
        self.lemma_no_state(was);
        self.lemma_same_steps(was);
        self.lemma_still_theirs(was);
        reveal(RecurrentStatePool::known);
        self.lemma_known(was);
        self.lemma_request_slots_stay(was, s);
        was.lemma_request_slot(s);
        assert forall|j: int|
            0 <= j < self.unjudged_step_count(s) implies #[trigger] self.unjudged_unit(s, j)
            == was.unjudged_unit(s, j) by {}
        assert(self.unit_states@[was.reads(s) as int].state_step == was.unit_states@[was.reads(
            s,
        ) as int].state_step);
    }

    proof fn lemma_took_over(self, was: RecurrentStatePool, s: int)
        requires
            was.inv() && was.is_allocated(s) && was.unjudged_step_count(s) > 0,
            ({
                let (u, own) = (was.unjudged_unit(s, was.unjudged_step_count(s) - 1), was.own@[s]);
                self.unjudged_units@ == was.unjudged_units@.update(
                    s,
                    was.unjudged_units@[s].drop_last(),
                ) && self.lists() == (Lists {
                    spare: self.unjudged_units,
                    own: was.own@.update(s, u),
                    reads: was.shared_unit_to_read@.update(s, 0),
                    begun: was.begun@.update(s, true),
                    cut: was.cut@.update(s, self.cut@[s]),
                    unit: Self::taken_over(was.unit_states@, own as int, u as int, s),
                    ..was.lists()
                })
            }),
        ensures
            self.loose(was.own@[s] as int) && self.used_till(
                was.own@[s] as int,
                if was.shared_unit_to_read@[s] == 0 {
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
        let w = was.unjudged_step_count(s) - 1;
        let u = was.unjudged_unit(s, w);
        let own = was.own@[s];
        assert(was.unjudged_unit_ok(s, w) && was.request_slot_unit_ok(s));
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
            assert(self.unjudged_unit(t, q) == was.unjudged_unit(t, q));
        }
        assert forall|x: int| 0 <= x < self.units() && x != own implies #[trigger] self.stands(
            x,
        ) by {
            assert(was.stands(x));
            if let UnitOwner::UnjudgedStep { request_slot, step_index: at } =
                self.unit_states@[x].owner {
                assert(self.unjudged_unit(request_slot, at) == was.unjudged_unit(request_slot, at));
            }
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

    proof fn lemma_judged_one(self, was: RecurrentStatePool, away: RecurrentStatePool, s: int)
        requires
            was.inv() && was.is_allocated(s) && was.unjudged_step_count(s) > 0 && self.inv()
                && away.same_facts(was) && away.none_for(was) && away.same_offers(was)
                && self.free_unit_count() >= away.free_unit_count() >= was.free_unit_count(),
            ({
                let l = away.lists();
                l.spare@ == was.unjudged_units@.update(s, was.unjudged_units@[s].drop_last())
                    && l.most == was.most && l.own == was.own@.update(
                    s,
                    was.unjudged_unit(s, was.unjudged_step_count(s) - 1),
                ) && l.reads == was.shared_unit_to_read@.update(s, 0) && l.begun
                    == was.begun@.update(s, true) && l.cut == was.cut@.update(s, l.cut[s]) && l.last
                    == was.last@ && l.ended == was.ended && l.launched == was.launched_invocation@
            }),
            was.shared_unit_to_read@[s] == 0 ==> self == away,
            was.shared_unit_to_read@[s] > 0 ==> self.same_offers(away) && self.same_content(away)
                && self.same_request_slots(away),
        ensures
            self.passed(was, s) && self.unjudged_step_count(s) == was.unjudged_step_count(s) - 1
                && self.at_batched_request_end(s) == away.at_batched_request_end(s),
            ({
                let u = was.unjudged_unit(s, was.unjudged_step_count(s) - 1);
                self.next_unit_words(s) == (UnitWords {
                    read_unit: u,
                    has_prior_state: true,
                    write_unit: u,
                }) && self.prior_step(s) == was.at(u as int).state_step && self.prior_step(
                    s,
                ) is Some
            }),
    {
        reveal(RecurrentStatePool::same_inside);
        was.lemma_request_slot(s);
        assert(was.unjudged_unit_ok(s, was.unjudged_step_count(s) - 1));
        away.lemma_itself(-1);
        self.lemma_same_twice(away, was);
        self.lemma_no_state(was);
        self.lemma_request_slots_stay(was, s);
        let u = was.unjudged_unit(s, was.unjudged_step_count(s) - 1) as int;
        assert(self.unit_states@[u].state_step == was.unit_states@[u].state_step);
    }
}

} // verus!
