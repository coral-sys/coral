//! Moves one unit from one list to another, and what these steps are used for: a state that nobody
//! needs any more goes.
#[cfg(verus_keep_ghost)]
use super::{Lists, UnitOwner, StateUnit};
use super::{KeptUnit, RecurrentStatePool};
use vstd::prelude::*;

verus! {

impl RecurrentStatePool {
    // ---------------------------------------------------------------- One unit out of a list, and
    // into another
    /// The last unit of the stock.
    pub(super) fn take_free(&mut self) -> (r: Option<usize>)
        requires
            old(self).core(),
        ensures
            r is None ==> *final(self) == *old(self) && old(self).free@.len() == 0,
            r matches Some(u) ==> final(self).taken(*old(self), u),
    {
        let ghost was = *self;
        let n = self.free.len();
        if n == 0 {
            return None;
        }
        let u = self.free[n - 1];
        let _last = self.free.pop();
        proof {
            was.lemma_free(n - 1);
            self.unit_states@ = self.unit_states@.update(
                u as int,
                StateUnit { owner: UnitOwner::ScratchUnit, ..self.unit_states@[u as int] },
            );
            self.lemma_taken(was, u);
        }
        Some(u)
    }

    proof fn lemma_free(self, i: int)
        requires
            self.core() && 0 <= i < self.free@.len(),
        ensures
            self.free_ok(i),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
    }

    proof fn lemma_taken(self, was: RecurrentStatePool, u: usize)
        requires
            was.core() && was.free@.len() > 0 && u == was.free@.last(),
            self.lists() == (Lists {
                free: was.free@.drop_last(),
                unit: was.unit_states@.update(
                    u as int,
                    StateUnit { owner: UnitOwner::ScratchUnit, ..was.unit_states@[u as int] },
                ),
                ..was.lists()
            }),
        ensures
            self.taken(was, u),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        assert(was.free_ok(was.free@.len() - 1));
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
        assert forall|x: int| 0 <= x < self.units() && x != u implies #[trigger] self.stands(x) by {
            assert(was.stands(x));
        }

    }

    /// Releases unit `u`, which nobody holds: into the stock if every record that uses it has
    /// ended, otherwise it waits for record `until`.
    pub(super) fn release_unit_after_record(&mut self, u: usize, until: u64)
        requires
            old(self).loose(u as int) && old(self).used_till(u as int, until),
        ensures
            final(self).away(*old(self), u, until),
    {
        let ghost was = *self;
        if until <= self.ended {
            self.free.push(u);
            proof {
                self.unit_states@ = self.unit_states@.update(
                    u as int,
                    StateUnit {
                        owner: UnitOwner::Free { free_index: was.free@.len() as int },
                        ..self.unit_states@[u as int]
                    },
                );
            }
        } else {
            self.going.push((u, until));
            proof {
                self.unit_states@ = self.unit_states@.update(
                    u as int,
                    StateUnit {
                        owner: UnitOwner::Going { release_index: was.going@.len() as int },
                        ..self.unit_states@[u as int]
                    },
                );
            }
        }
        proof {
            self.lemma_away(was, u, until);
        }
    }

    proof fn lemma_away(self, was: RecurrentStatePool, u: usize, until: u64)
        requires
            was.loose(u as int) && was.used_till(u as int, until),
            self.lists() == if until <= was.ended {
                Lists {
                    free: was.free@.push(u),
                    unit: was.unit_states@.update(
                        u as int,
                        StateUnit {
                            owner: UnitOwner::Free { free_index: was.free@.len() as int },
                            ..was.unit_states@[u as int]
                        },
                    ),
                    ..was.lists()
                }
            } else {
                Lists {
                    going: was.going@.push((u, until)),
                    unit: was.unit_states@.update(
                        u as int,
                        StateUnit {
                            owner: UnitOwner::Going { release_index: was.going@.len() as int },
                            ..was.unit_states@[u as int]
                        },
                    ),
                    ..was.lists()
                }
            },
        ensures
            self.away(was, u, until),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        assert forall|j: int| 0 <= j < self.free@.len() implies #[trigger] self.free_ok(j) by {
            if j < was.free@.len() {
                assert(was.free_ok(j));
            }
        }
        assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.going_ok(j) by {
            if j < was.going@.len() {
                assert(was.going_ok(j));
            }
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
            if x != u {
                assert(was.stands(x));
            }
        }

    }

    /// Takes entry `i` out of the list of the states that stay. Afterwards nobody holds its unit.
    /// No request slot still has to read it.
    fn take_kept(&mut self, i: usize) -> (k: KeptUnit)
        requires
            old(self).core() && i < old(self).kept@.len(),
            forall|s: int|
                0 <= s < old(self).shared_unit_to_read@.len() ==> #[trigger] old(
                    self,
                ).shared_unit_to_read@[s] != old(self).kept@[i as int].unit,
        ensures
            k == old(self).kept@[i as int] && final(self).took(*old(self), i as int),
    {
        let ghost was = *self;
        let ghost n = was.kept@.len() - 1;
        let k = self.kept.swap_remove(i);
        proof {
            was.lemma_kept(n);
        }
        if i < self.kept.len() {
            let moved = self.kept[i].unit;
            self.place.set(moved, i);
        }
        proof {
            self.unit_states@ = Self::without_kept(was.unit_states@, was.kept@, i as int);
            self.lemma_took(was, i as int);
        }
        k
    }

    pub(super) proof fn lemma_kept(self, i: int)
        requires
            self.core() && 0 <= i < self.kept@.len(),
        ensures
            self.lens() && self.kept_ok(i),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
    }

    proof fn lemma_took(self, was: RecurrentStatePool, i: int)
        requires
            was.core() && 0 <= i < was.kept@.len(),
            forall|s: int|
                0 <= s < was.shared_unit_to_read@.len() ==> #[trigger] was.shared_unit_to_read@[s]
                    != was.kept@[i].unit,
            self.lists() == (Lists {
                kept: was.kept@.update(i, was.kept@.last()).drop_last(),
                place: if i < was.kept@.len() - 1 {
                    was.place@.update(was.kept@.last().unit as int, i as usize)
                } else {
                    was.place@
                },
                unit: Self::without_kept(was.unit_states@, was.kept@, i),
                ..was.lists()
            }),
        ensures
            self.took(was, i),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        assert(was.kept_ok(i) && was.kept_ok(was.kept@.len() - 1));
        assert forall|t: int|
            0 <= t < self.request_slots() implies #[trigger] self.request_slot_unit_ok(t) by {
            assert(was.request_slot_unit_ok(t));
            assert(was.shared_unit_to_read@[t] != was.kept@[i].unit);
        }
        assert forall|j: int| 0 <= j < self.free@.len() implies #[trigger] self.free_ok(j) by {
            assert(was.free_ok(j));
        }
        assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.going_ok(j) by {
            assert(was.going_ok(j));
        }
        assert forall|j: int| 0 <= j < self.kept@.len() implies #[trigger] self.kept_ok(j) by {
            assert(was.kept_ok(j));
        }
        assert forall|t: int, q: int|
            0 <= t < self.request_slots() && 0 <= q < self.unjudged_step_count(
                t,
            ) implies #[trigger] self.unjudged_unit_ok(t, q) by {
            assert(was.unjudged_unit_ok(t, q));
        }
        assert forall|x: int|
            0 <= x < self.units() && x != was.kept@[i].unit implies #[trigger] self.stands(x) by {
            assert(was.stands(x));
        }

    }

    /// Takes entry `i` out of the list of the units that wait. Its last record has ended.
    pub(super) fn take_going(&mut self, i: usize) -> (u: usize)
        requires
            old(self).core() && i < old(self).going@.len() && old(self).going@[i as int].1 <= old(
                self,
            ).ended,
        ensures
            final(self).loose(u as int) && final(self).same_request_slots(*old(self))
                && final(self).same_content(*old(self)) && final(self).kept@ == old(self).kept@,
            final(self).unit_states@[u as int].used <= final(self).ended && final(self).free@
                == old(self).free@,
            final(self).going@.len() == old(self).going@.len() - 1,
            forall|j: int|
                0 <= j < final(self).going@.len() ==> #[trigger] final(self).going@[j] == old(
                    self,
                ).going@[if j == i {
                    old(self).going@.len() - 1
                } else {
                    j
                }],
    {
        let ghost was = *self;
        let (u, _until) = self.going.swap_remove(i);
        proof {
            self.unit_states@ = Self::without_going(was.unit_states@, was.going@, i as int);
            self.lemma_went(was, i as int);
        }
        u
    }

    proof fn lemma_went(self, was: RecurrentStatePool, i: int)
        requires
            was.core() && 0 <= i < was.going@.len() && was.going@[i].1 <= was.ended,
            self.lists() == (Lists {
                going: was.going@.update(i, was.going@.last()).drop_last(),
                unit: Self::without_going(was.unit_states@, was.going@, i),
                ..was.lists()
            }),
        ensures
            self.loose(was.going@[i].0 as int) && self.same_content(was)
                && self.unit_states@[was.going@[i].0 as int].used <= self.ended,
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        assert(was.going_ok(i) && was.going_ok(was.going@.len() - 1));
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
        assert forall|x: int|
            0 <= x < self.units() && x != was.going@[i].0 implies #[trigger] self.stands(x) by {
            assert(was.stands(x));
        }

    }

    // ---------------------------------------------------------------- A state that nobody needs
    // any more
    /// Whether some request slot has still to read unit `u`.
    pub(super) fn is_read(&self, u: usize) -> (yes: bool)
        ensures
            yes == exists|s: int|
                0 <= s < self.shared_unit_to_read@.len() && #[trigger] self.shared_unit_to_read@[s]
                    == u,
    {
        let mut s: usize = 0;
        while s < self.shared_unit_to_read.len()
            invariant
                s <= self.shared_unit_to_read@.len() && forall|t: int|
                    0 <= t < s ==> #[trigger] self.shared_unit_to_read@[t] != u,
            decreases self.shared_unit_to_read@.len() - s,
        {
            if self.shared_unit_to_read[s] == u {
                return true;
            }
            s += 1;
        }
        false
    }

    /// The place of unit `u` in the list of the states that stay.
    pub(super) fn kept_at(&self, u: usize) -> (i: usize)
        requires
            self.core() && u < self.units() && self.unit_states@[u as int].owner is OfferedState,
        ensures
            i < self.kept@.len() && self.kept@[i as int].unit == u
                && self.unit_states@[u as int].owner == (UnitOwner::OfferedState {
                kept_index: i as int,
            }),
    {
        proof {
            self.lemma_stands(u as int);
            self.lemma_kept(self.unit_states@[u as int].owner->OfferedState_kept_index);
        }
        self.place[u]
    }

    pub(super) proof fn lemma_stands(self, u: int)
        requires
            self.core() && 0 <= u < self.units(),
        ensures
            self.stands(u),
    {
        reveal(RecurrentStatePool::core);
    }

    /// Unit `u` holds a state that stays or that was let go. If it was let go and nobody still has
    /// to read it, the unit goes.
    pub(super) fn let_out(&mut self, u: usize)
        requires
            old(self).core() && old(self).tidy_but(u as int) && old(self).known() && 0 < u < old(
                self,
            ).units() && old(self).unit_states@[u as int].owner is OfferedState,
        ensures
            final(self).inv() && final(self).same_request_slots(*old(self))
                && final(self).same_content(*old(self)) && final(self).same_offers(*old(self))
                && final(self).free_unit_count() >= old(self).free_unit_count(),
            final(self).kept@ == old(self).kept@ || final(self).kept_less(
                *old(self),
                old(self).unit_states@[u as int].owner->OfferedState_kept_index,
            ),
            // A record that still runs uses the unit, so it does not come back into the stock now.
            // Each state that is offered is where it was.
            old(self).unit_states@[u as int].used > old(self).ended ==> final(self).free@ == old(
                self,
            ).free@,
            forall|x: int, n: nat| #[trigger]
                old(self).rests_in(x, n) ==> final(self).rests_in(x, n),
    {
        let ghost was = *self;
        let i = self.kept_at(u);
        proof {
            self.lemma_itself(-1);
            self.lemma_one_place(i as int);
        }
        if !self.kept[i].gone || self.is_read(u) {
            proof {
                self.lemma_needed(i as int);
            }
            return;
        }
        let k = self.take_kept(i);
        let ghost mid = *self;
        self.release_unit_after_record(u, k.last);
        proof {
            self.lemma_let_out(was, mid, i as int);
            self.lemma_rest_beside(was, i as int);
        }
    }

    proof fn lemma_needed(self, i: int)
        requires
            0 <= i < self.kept@.len() && self.tidy_but(self.kept@[i].unit as int) && self.gone_read(
                i,
            ),
            forall|j: int|
                0 <= j < self.kept@.len() && j != i ==> (#[trigger] self.kept@[j]).unit
                    != self.kept@[i].unit,
        ensures
            self.tidy_but(0),
    {
        assert forall|j: int|
            0 <= j < self.kept@.len() && self.kept@[j].unit != 0 implies #[trigger] self.gone_read(
            j,
        ) by {
            if j != i {
                assert(self.kept@[j].unit != self.kept@[i].unit);
            }
        }
    }

    proof fn lemma_let_out(self, was: RecurrentStatePool, mid: RecurrentStatePool, i: int)
        requires
            was.core() && was.known() && 0 <= i < was.kept@.len() && was.tidy_but(
                was.kept@[i].unit as int,
            ) && was.kept@[i].gone,
            forall|j: int|
                0 <= j < was.kept@.len() && j != i ==> (#[trigger] was.kept@[j]).unit
                    != was.kept@[i].unit,
            mid.took(was, i) && self.away(mid, was.kept@[i].unit, was.kept@[i].last),
        ensures
            self.inv() && self.same_request_slots(was) && self.same_content(was)
                && self.same_offers(was) && self.kept_less(was, i),
    {
        let n = was.kept@.len() - 1;
        let u = was.kept@[i].unit;
        assert forall|j: int|
            0 <= j < self.kept@.len() && self.kept@[j].unit != 0 implies #[trigger] self.gone_read(
            j,
        ) by {
            let from = if j == i {
                n
            } else {
                j
            };
            assert(mid.kept@[j] == was.kept@[from]);
            assert(was.kept@[from].unit != u);
            assert(was.gone_read(from));
        }
        assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.release_is_pending(
            j,
        ) by {
            if j < was.going@.len() {
                assert(was.release_is_pending(j));
            }
        }
        reveal(RecurrentStatePool::known);
        assert forall|j: int|
            0 <= j < self.kept@.len() implies #[trigger] self.claimed_or_allocated(j) by {
            assert(mid.kept@[j] == was.kept@[if j == i {
                n
            } else {
                j
            }]);
            assert(was.claimed_or_allocated(
                if j == i {
                    n
                } else {
                    j
                },
            ));
        }
        self.lemma_known(was);
        self.lemma_less_offers(was, i);
    }

    /// Entry `i` of the states that stay is no longer offered, and goes unless a request slot still
    /// has to read it.
    pub(super) fn drop_kept(&mut self, i: usize)
        requires
            old(self).inv() && i < old(self).kept@.len(),
        ensures
            final(self).inv() && final(self).same_request_slots(*old(self))
                && final(self).same_content(*old(self)) && final(self).free_unit_count() >= old(
                self,
            ).free_unit_count(),
            final(self).same_beside(*old(self), old(self).kept@[i as int].step as nat),
            final(self).kept@ == old(self).kept@.update(
                i as int,
                KeptUnit { gone: true, left_by_slot: None, ..old(self).kept@[i as int] },
            ) || final(self).kept_less(*old(self), i as int),
    {
        let ghost was = *self;
        let k = self.kept[i];
        self.kept.set(i, KeptUnit { gone: true, left_by_slot: None, ..k });
        let ghost marked = *self;
        proof {
            self.lemma_marked(was, i as int);
        }
        self.let_out(k.unit);
        proof {
            self.lemma_same_and_beside(marked, was, k.step as nat);
        }
    }

    proof fn lemma_marked(self, was: RecurrentStatePool, i: int)
        requires
            was.inv() && 0 <= i < was.kept@.len(),
            self.lists() == (Lists {
                kept: was.kept@.update(
                    i,
                    KeptUnit { gone: true, left_by_slot: None, ..was.kept@[i] },
                ),
                ..was.lists()
            }),
        ensures
            self.core() && self.tidy_but(was.kept@[i].unit as int) && self.known()
                && self.same_beside(was, was.kept@[i].step as nat),
            0 < was.kept@[i].unit < self.units()
                && self.unit_states@[was.kept@[i].unit as int].owner == (UnitOwner::OfferedState {
                kept_index: i,
            }),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        reveal(RecurrentStatePool::known);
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

        was.lemma_one_place(i);
        assert forall|j: int|
            0 <= j < self.kept@.len() && self.kept@[j].unit
                != was.kept@[i].unit implies #[trigger] self.gone_read(j) by {
            assert(was.kept_ok(j));
            assert(was.gone_read(j));
        }
        assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.release_is_pending(
            j,
        ) by {
            assert(was.release_is_pending(j));
        }
        assert forall|j: int|
            0 <= j < self.kept@.len() implies #[trigger] self.claimed_or_allocated(j) by {
            assert(was.claimed_or_allocated(j));
        }
        self.lemma_known(was);
        self.lemma_said(was, Some(was.kept@[i].step as nat), |j: int| j, |j: int| j);
    }

    /// Lets go the states that request slot `s` left and that no page leads to.
    pub(super) fn drop_unclaimed(&mut self, s: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).same_request_slots(*old(self))
                && final(self).same_content(*old(self)) && final(self).others_say(*old(self), s)
                && final(self).free_unit_count() >= old(self).free_unit_count(),
            forall|j: int|
                0 <= j < final(self).kept@.len() ==> (#[trigger] final(self).kept@[j]).left_by_slot
                    != Some(s),
    {
        let ghost was = *self;
        let mut i = self.kept.len();
        while i > 0
            invariant
                i <= self.kept@.len(),
                self.inv() && was.inv() && self.same_request_slots(was) && self.same_content(was)
                    && self.others_say(was, s) && self.free_unit_count() >= was.free_unit_count(),
                forall|j: int|
                    i <= j < self.kept@.len() ==> (#[trigger] self.kept@[j]).left_by_slot != Some(
                        s,
                    ),
            decreases i,
        {
            i -= 1;
            if self.kept[i].left_by_slot == Some(s) {
                let ghost mid = *self;
                self.drop_kept(i);
                proof {
                    self.lemma_dropped(mid, i as int, s);
                    self.lemma_others_twice(mid, was, s);
                }
            }
        }
    }
}

} // verus!
