//! **The moves of a request slot's pages that a caller makes by its number alone**: each looks
//! first whether it may, and says so.
use super::*;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::{lemma_of_others, marks_of_other_slots};

verus! {

impl RequestSlotPages {
    /// Somebody holds request slot `q`.
    pub fn is_assigned(&self, q: usize) -> (b: bool)
        requires
            self.inv(),
        ensures
            b == (q < self.stores().request_slot_holders().len()
                && self.stores().request_slot_holders()[q as int] is Some),
    {
        if q >= self.ran.len() {
            return false;
        }
        assert(self.ran_right(self.ran@[q as int], q as int));
        self.ran[q].here
    }

    /// How many stores there are.
    pub fn stores_here(&self) -> (n: usize)
        requires
            self.inv(),
        ensures
            n == self.stores().count(),
    {
        self.cells.len()
    }

    /// How many pages of store `e` are free.
    pub fn spare(&self, e: usize) -> (n: usize)
        requires
            self.inv() && e < self.stores().count(),
        ensures
            n == self.stores().store(e as int).pool().free_page_count(),
    {
        self.stores.free_pages_in(e)
    }

    /// Whether `enough` pages of store `e` are free, or can be with nothing lost
    /// ([`Stores::has_room_for`]). Advice.
    pub fn has_room_for(&self, e: usize, copied: usize, enough: usize) -> (b: bool)
        requires
            self.inv() && e < self.stores().count(),
    {
        self.stores.has_room_for(e, copied, enough)
    }

    /// **The first `n` steps of the request at request slot `q` are judged**, if so many have run
    /// and no fewer were before. The pages that they fill are open no more. `false`: it is not so,
    /// or a copy brings steps of the request slot still or failed to
    /// ([`RequestSlotPages::transfer_ended`] judges them once all came), and nothing changed.
    pub fn judge_to(&mut self, q: usize, n: usize) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).moved(x) == old(self).moved(x),
            forall|x: int| #[trigger] final(self).copy_in_flight(x) == old(self).copy_in_flight(x),
            forall|x: int| #[trigger] final(self).copies(x) == old(self).copies(x),
            forall|x: int| #[trigger]
                final(self).failed_or_cancelled(x) == old(self).failed_or_cancelled(x),
            final(self).inv() && final(self).same_sizes(*old(self)) && final(self).log() == old(
                self,
            ).log(),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x),
            final(self).stores().last_invocations() == old(self).stores().last_invocations()
                && final(self).stores().marks() == old(self).stores().marks() && final(self).units()
                == old(self).units(),
            forall|e: int|
                0 <= e < old(self).stores().count() ==> #[trigger] final(self).stores().store(e)
                    == old(self).stores().store(e),
            ok == (q < old(self).stores().request_slot_holders().len() && old(
                self,
            ).stores().request_slot_holders()[q as int] is Some && old(self).state_units().unjudged(
                q as int,
            ) == 0 && !old(self).moved(q as int) && old(self).judged_to(q as int) <= n <= old(
                self,
            ).chain(q as int).len()),
            ok ==> forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).judged_to(x) == if x == q {
                    n as nat
                } else {
                    old(self).judged_to(x)
                },
            !ok ==> *final(self) == *old(self),
            ok ==> final(self).stores().request_slot_holders()[q as int] is Some,
            final(self).keeps_cache(*old(self)),
            final(self).adds_no_state(*old(self)),
    {
        proof {
            self.lemma_keeps_itself();
            self.lemma_sizes_itself(*self);
            self.lemma_no_state_itself();
        }
        if q >= self.ran.len() {
            return false;
        }
        assert(self.ran_right(self.ran@[q as int], q as int));
        let r = self.ran[q];
        if !r.here || r.waits > 0 || n < r.good || n > r.steps || r.moved {
            return false;
        }
        let ghost was = *self;
        let ghost open = Seq::new(
            was.stores().count(),
            |e: int|
                if was.sizes()[e] > 0 {
                    n as int / was.sizes()[e] as int - was.first(e, q as int)
                } else {
                    was.stores().request_slot_holders()[q as int]->0.first_open_pages[e]
                },
        );
        proof {
            assert forall|e: int|
                0 <= e
                    < open.len() implies was.stores().request_slot_holders()[q as int]->0.first_open_pages[e]
                <= #[trigger] open[e] && open[e] <= was.stores().store(e).list(q as int).len() by {
                was.lemma_open_at(e, q as int, n as int);
            }
            assert forall|e: int| 0 <= e < open.len() && 0 < was.sizes()[e] implies (was.first(
                e,
                q as int,
            ) + #[trigger] open[e]) * was.sizes()[e] <= n < (was.first(e, q as int) + open[e] + 1)
                * was.sizes()[e] by {
                was.lemma_open_at(e, q as int, n as int);
            }
        }
        self.judged(q, n, Ghost(open));
        proof {
            reveal(Stores::slots_unchanged_except);
        }
        true
    }

    /// The page after the last one that `n` judged steps fill is one of the list, or the next one,
    /// and no earlier one than was open.
    pub(super) proof fn lemma_open_at(self, e: int, q: int, n: int)
        requires
            self.inv() && 0 <= e < self.stores().count() && 0 <= q
                < self.stores().request_slot_holders().len()
                && self.stores().request_slot_holders()[q] is Some,
            self.judged_to(q) <= n <= self.chain(q).len() && !self.bare(q),
            // What a copy moved is judged as a whole.
            self.moved(q) ==> n == self.chain(q).len(),
        ensures
            self.stores().request_slot_holders()[q]->0.first_open_pages[e] <= self.stores().store(
                e,
            ).list(q).len(),
            self.sizes()[e] > 0 ==> {
                let (o, size) = (
                    n / self.sizes()[e] as int - self.first(e, q),
                    self.sizes()[e] as int,
                );
                self.stores().request_slot_holders()[q]->0.first_open_pages[e] <= o && o
                    <= self.stores().store(e).list(q).len() && (self.first(e, q) + o) * size <= n
                    < (self.first(e, q) + o + 1) * size
            },
    {
        self.stores.lemma_request_slot(e, q);
        if self.sizes()[e] > 0 {
            assert(self.cells_right(e, q));
            reveal(has_cells);
            let (size, open, len) = (
                self.sizes()[e] as int,
                self.stores().request_slot_holders()[q]->0.first_open_pages[e],
                self.stores().store(e).list(q).len() as int,
            );
            let first = self.first(e, q) as int;
            lemma_fundamental_div_mod(n, size);
            lemma_mod_bound(n, size);
            let o = n / size;
            lemma_mul_is_commutative(size, o);
            lemma_mul_is_distributive_add_other_way(size, o, 1);
            lemma_mul_is_distributive_add_other_way(size, first, len);
            lemma_mul_strict_inequality_converse(first + open, o + 1, size);
            lemma_mul_is_distributive_add_other_way(size, first + len, 1);
            lemma_mul_strict_inequality_converse(o, first + len + 1, size);
            assert(first + open <= o && o <= first + len && o * size <= n < (o + 1) * size);
        }
    }

    /// **The request at request slot `q` is over**: what waits to be offered of it is dropped, and
    /// it gives back everything. `false`: nobody holds the request slot, or a copy is on its way
    /// for the request slot, which holds its places until its end ([`RequestSlotPages::gives_up`]).
    pub fn leave(&mut self, q: usize) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).same_sizes(*old(self)) && final(self).log() == old(
                self,
            ).log(),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).chain(x) == if ok && x == q {
                    Seq::<StepId>::empty()
                } else {
                    old(self).chain(x)
                },
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).moved(x) == old(self).moved(x),
            forall|x: int| #[trigger] final(self).copy_in_flight(x) == old(self).copy_in_flight(x),
            forall|x: int| #[trigger] final(self).copies(x) == old(self).copies(x),
            forall|x: int| #[trigger]
                final(self).failed_or_cancelled(x) == old(self).failed_or_cancelled(x),
            final(self).stores().last_invocations() == old(self).stores().last_invocations(),
            ok == (q < old(self).stores().request_slot_holders().len() && old(
                self,
            ).stores().request_slot_holders()[q as int] is Some && !old(self).copy_in_flight(
                q as int,
            )),
            ok ==> final(self).stores().request_slot_holders()[q as int] is None,
            ok ==> final(self).sizes() == old(self).sizes() && final(self).stores().marks()
                == marks_of_other_slots(old(self).stores().marks(), q as int),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            !ok ==> *final(self) == *old(self),
            final(self).keeps_cache(*old(self)),
            final(self).adds_no_state(*old(self)),
    {
        proof {
            self.lemma_keeps_itself();
            self.lemma_sizes_itself(*self);
            self.lemma_no_state_itself();
        }
        if !self.is_assigned(q) || !self.transfers[q].copies.is_empty() {
            return false;
        }
        let ghost was = *self;
        self.stores.drop_marks(q);
        proof {
            reveal(Stores::slots_unchanged_except);
            was.lemma_units_ready();
            crate::request_cells::state_units::lemma_pages_still_match(
                was.stores,
                self.stores,
                was.units(),
            );
            reveal(marks_of_other_slots);
            lemma_of_others(was.stores.marks(), q as int);
            self.lemma_same_sizes(was, -1, -1);
            self.numbers.lemma_same_lists(was.stores, self.stores);
            assert forall|x: int|
                0 <= x
                    < self.stores.request_slot_holders().len() implies #[trigger] self.state_units().unjudged(
            x) == was.state_units().unjudged(x) by {
                assert(covers(
                    was.state_units().unjudged(x) as int,
                    was.chains@[x].len() - was.good@[x],
                ));
            }
            assert forall|e: int, x: int|
                0 <= e < self.stores.count() && 0 <= x
                    < self.stores.request_slot_holders().len() implies #[trigger] self.cells_right(
                e,
                x,
            ) by {
                assert(was.cells_right(e, x));
                assert(self.stores.store(e) == was.stores.store(e));
            }
            assert forall|x: int| 0 <= x < self.ran@.len() implies self.ran_right(
                #[trigger] self.ran@[x],
                x,
            ) by {
                assert(was.ran_right(was.ran@[x], x));
            }
        }
        let ghost mid = *self;
        proof {
            lemma_same_cached(was.stores, mid.stores);
            lemma_claims_stay(was.units(), mid.units());
            mid.lemma_keeps_by_log(was);
            mid.lemma_ties_stay(was, -1);
            mid.lemma_stamps_stay(was);
            mid.lemma_only_copies_after_move(was, -1);
        }
        self.vacate(q);
        proof {
            Self::lemma_keeps_twice(was, mid, *self);
            Self::lemma_sizes_twice(was, mid, *self);
            Self::lemma_no_state_twice(was, mid, *self);
            reveal(Stores::slots_unchanged_except);
            assert(self.chain(q as int) =~= Seq::<StepId>::empty());
        }
        true
    }
}

} // verus!
