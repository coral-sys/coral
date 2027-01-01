//! **What left a store's window** ([`RequestSlotPages::pass`]): in a store of which steps read only
//! the last positions, a request slot lets go of its first pages while it goes on, so what it holds
//! there does not grow with its text. The stores count how many left (`Stores::first_page_index`),
//! and the request slot's list there begins with the page after them.
#[cfg(verus_keep_ghost)]
use super::{covers, shared::lemma_claims_stay};
use super::RequestSlotPages;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::{window::open_pages_shifted, Stores};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_quotient_between;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cell_log::{
    gone, lemma_gone_rises, lemma_pages_leave, none_too_early, window_cells, PagedChain,
};
use vstd::prelude::*;

verus! {

impl RequestSlotPages {
    /// **The pages of request slot `q` that no later step reads leave it**, in each store that is
    /// read a window back: all in front of the window behind the request slot's judged steps. A
    /// record on its way may still read them, so none is given on before that is over
    /// (`Stores::pass`). `false`: a page of any request slot waits to be offered to the prefix
    /// cache, or nobody holds the request slot; then nothing leaves, so the caller offers them all
    /// first. Nor does one while a copy is on its way for the request slot, which names them all.
    pub fn pass(&mut self, q: usize) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).same_sizes(*old(self)) && final(self).log() == old(
                self,
            ).log() && final(self).stores().last_invocations() == old(
                self,
            ).stores().last_invocations(),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() ==> (
                #[trigger] final(self).stores().request_slot_holders()[x] is Some) == (old(
                    self,
                ).stores().request_slot_holders()[x] is Some),
            final(self).stores().marks() == old(self).stores().marks() && final(self).units()
                == old(self).units(),
            !ok ==> *final(self) == *old(self),
            final(self).keeps_cache(*old(self)),
            final(self).adds_no_state(*old(self)),
    {
        proof {
            self.lemma_keeps_itself();
            self.lemma_sizes_itself(*self);
            self.lemma_no_state_itself();
        }
        if !self.is_assigned(q) || self.stores.waiting() > 0
            || !self.transfers[q].copies.is_empty() {
            return false;
        }
        let r = self.ran[q];
        assert(self.ran_right(r, q as int));
        let mut e: usize = 0;
        while e < self.cells.len()
            invariant
                self.inv() && q < self.stores().request_slot_holders().len()
                    && self.stores().request_slot_holders()[q as int] is Some
                    && self.stores().marks().len() == 0 && e <= self.cells@.len()
                    && !self.copy_in_flight(q as int),
                r.good == self.judged_to(q as int),
                self.keeps_cache(*old(self)) && self.adds_no_state(*old(self)),
                self.same_sizes(*old(self)) && self.log() == old(self).log()
                    && self.stores().last_invocations() == old(self).stores().last_invocations(),
                forall|x: int|
                    0 <= x < old(self).stores().request_slot_holders().len()
                        ==> #[trigger] self.chain(x) == old(self).chain(x),
                forall|x: int|
                    0 <= x < old(self).stores().request_slot_holders().len()
                        ==> #[trigger] self.judged_to(x) == old(self).judged_to(x),
                forall|x: int|
                    0 <= x < old(self).stores().request_slot_holders().len() ==> (
                    #[trigger] self.stores().request_slot_holders()[x] is Some) == (old(
                        self,
                    ).stores().request_slot_holders()[x] is Some),
                self.stores().marks() == old(self).stores().marks() && self.units() == old(
                    self,
                ).units(),
            decreases self.cells@.len() - e,
        {
            let ghost before = *self;
            self.pass_in(e, q, r.good);
            proof {
                Self::lemma_keeps_twice(*old(self), before, *self);
                Self::lemma_sizes_twice(*old(self), before, *self);
                Self::lemma_no_state_twice(*old(self), before, *self);
            }
            e += 1;
        }
        true
    }

    /// Behind it the cells of every request slot are right: those of the pages that left are no
    /// more the request slot's, and the others lie where they lay. `at`: the store and the request
    /// slot whose pages left; `x`: any store and request slot.
    proof fn lemma_passed(self, now: RequestSlotPages, at: (int, int), back: int, x: (int, int))
        requires
            self.right() && 0 <= at.0 < self.stores.count() && 0 <= at.1
                < self.stores.request_slot_holders().len()
                && self.stores.request_slot_holders()[at.1] is Some && !self.moved(at.1),
            0 <= x.0 < self.stores.count() && 0 <= x.1 < self.stores.request_slot_holders().len(),
            now.stores.count() == self.stores.count() && now.sizes == self.sizes && now.chains
                == self.chains && now.good == self.good && now.backs == self.backs && now.log
                == self.log && now.ran == self.ran && now.ends == self.ends,
            0 < self.sizes@[at.0] && self.back(at.0) == Some(back as nat) && 0 <= back
                < self.good@[at.1],
            ({
                let (was, s, left) = (
                    self.stores,
                    now.stores,
                    gone(self.good@[at.1] as int, back, self.sizes@[at.0] as int),
                );
                let k = left - was.store(at.0).first(at.1);
                &&& s.unchanged_except(was, at.1) && s.request_slot_holders() == open_pages_shifted(
                    was.request_slot_holders(),
                    at.0,
                    at.1,
                    k,
                ) && 0 < k && left <= u32::MAX
                &&& s.store(at.0).list(at.1) == was.store(at.0).list(at.1).skip(k) && s.store(
                    at.0,
                ).first(at.1) == left
                &&& forall|d: int|
                    0 <= d < was.count() && d != at.0 ==> #[trigger] s.store(d) == was.store(d)
            }),
        ensures
            now.cells_right(x.0, x.1),
    {
        reveal(Stores::slots_unchanged_except);
        let (e, q) = at;
        assert(self.cells_right(x.0, x.1) && self.cells_right(e, q));
        assert(self.ran_right(self.ran@[q], q));
        if x == at {
            let (first, size, good, list, chain) = (
                self.first(e, q),
                self.sizes@[e] as int,
                self.good@[q] as int,
                self.stores.store(e).list(q),
                self.chains@[q],
            );
            let (open, left) = (
                self.stores.request_slot_holders()[q]->0.first_open_pages[e],
                gone(good, back, size),
            );
            self.stores.lemma_request_slot(e, q);
            lemma_quotient_between(good - back, 0, first + open + 1, size);
            assert(good <= chain.len());
            lemma_gone_rises(good, chain.len() as int, back, size);
            lemma_pages_leave(
                self.log@.held,
                PagedChain { g: e, size, list, chain, done: chain.len() as int },
                first,
                (left - first) as nat,
            );
        }
    }

    /// The same in store `e`.
    fn pass_in(&mut self, e: usize, q: usize, good: usize)
        requires
            old(self).inv() && e < old(self).stores().count() && q < old(
                self,
            ).stores().request_slot_holders().len() && old(
                self,
            ).stores().request_slot_holders()[q as int] is Some && old(self).stores().marks().len()
                == 0 && !old(self).copy_in_flight(q as int),
            good == old(self).judged_to(q as int),
        ensures
            final(self).inv() && final(self).same_sizes(*old(self)) && final(self).log() == old(
                self,
            ).log() && final(self).stores().last_invocations() == old(
                self,
            ).stores().last_invocations(),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() ==> (
                #[trigger] final(self).stores().request_slot_holders()[x] is Some) == (old(
                    self,
                ).stores().request_slot_holders()[x] is Some),
            final(self).stores().marks() == old(self).stores().marks() && final(self).units()
                == old(self).units(),
            final(self).cells@.len() == old(self).cells@.len() && final(self).copy_in_flight(
                q as int,
            ) == old(self).copy_in_flight(q as int),
            final(self).keeps_cache(*old(self)),
            final(self).adds_no_state(*old(self)),
    {
        proof {
            self.lemma_keeps_itself();
            self.lemma_sizes_itself(*self);
            self.lemma_no_state_itself();
        }
        let (size, left) = (self.cells[e], self.stores.first_page_index(e, q));
        assert(size == self.sizes@[e as int]);
        let Some(back) = self.backs[e] else {
            return;
        };
        // What a copy moved keeps its places until it runs.
        if self.ran[q].moved || size == 0 || good <= back as usize {
            return;
        }
        let n = (good - back as usize) / size;
        if n > u32::MAX as usize || n <= left {
            return;
        }
        let ghost was = *self;
        let ghost open = was.stores.request_slot_holders()[q as int]->0.first_open_pages[e as int];
        let ghost first = left as nat;
        proof {
            assert(was.cells_right(e as int, q as int));
            was.stores.lemma_request_slot(e as int, q as int);
            lemma_quotient_between(good - back, 0, first + open + 1, size as int);
            assert(n == gone(good as int, back as int, size as int));
        }
        let k = n - left;
        self.stores.pass(e, q, k);
        proof {
            reveal(Stores::slots_unchanged_except);
        }
        self.numbers.moved(e, q, Ghost(was.stores), Ghost(self.stores));
        proof {
            reveal(Stores::slots_unchanged_except);
            assert(was.transfers@[q as int].copies@.len() == 0);
            self.lemma_same_sizes(was, q as int, -1);
            lemma_claims_stay(was.units(), self.units());
            self.lemma_keeps_by_log(was);
            self.lemma_ties_stay(was, -1);
            self.lemma_stamps_stay(was);
            self.lemma_only_copies_after_move(was, q as int);
            assert forall|x: int|
                0 <= x
                    < self.stores.request_slot_holders().len() implies #[trigger] self.state_units().unjudged(
            x) == was.state_units().unjudged(x) by {}
            assert forall|x: int|
                0 <= x < self.stores.request_slot_holders().len() implies #[trigger] self.good@[x]
                <= self.chains@[x].len() && (covers(
                self.state_units().unjudged(x) as int,
                self.chains@[x].len() - self.good@[x],
            )) by {
                assert(was.good@[x] <= was.chains@[x].len());
                assert(covers(
                    was.state_units().unjudged(x) as int,
                    was.chains@[x].len() - was.good@[x],
                ));
            }
            assert forall|x: int| 0 <= x < self.ran@.len() implies self.ran_right(
                #[trigger] self.ran@[x],
                x,
            ) by {
                assert(was.ran_right(was.ran@[x], x));
            }
            assert forall|d: int, x: int|
                0 <= d < self.stores.count() && 0 <= x
                    < self.stores.request_slot_holders().len() implies #[trigger] self.cells_right(
                d,
                x,
            ) by {
                was.lemma_passed(*self, (e as int, q as int), back as int, (d, x));
            }
        }
    }
}

} // verus!
