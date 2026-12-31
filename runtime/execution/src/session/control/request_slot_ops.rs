//! **Operations on the request slots of a session whose request slots hold the pages**: a request
//! takes a slot, gets more pages, has steps judged, or ends. Each call changes only the pages
//! (`request_cells::moves`), and returns `false` or 0 if it is not allowed.
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::request_cells::RequestSlotPages;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::Stores;
#[cfg(verus_keep_ghost)]
use super::full::others_same;

verus! {

/// Each of `stores` has `n` free pages, and those before index `i` one less, since they already
/// gave one.
pub closed spec fn has_free(s: Stores, stores: Seq<u32>, i: int, n: int) -> bool {
    forall|j: int|
        0 <= j < stores.len() ==> (#[trigger] stores[j]) < s.count() && n - (if j < i {
            1int
        } else {
            0
        }) <= s.store(stores[j] as int).pool().free_page_count()
}

/// Request slot `q` has `got` more pages of each of `stores` than in `was`, and one more of those
/// before index `i`.
closed spec fn got_more(
    s: Stores,
    was: Stores,
    stores: Seq<u32>,
    q: int,
    i: int,
    got: int,
) -> bool {
    forall|j: int|
        0 <= j < stores.len() ==> s.store((#[trigger] stores[j]) as int).list(q).len() == was.store(
            stores[j] as int,
        ).list(q).len() + got + (if j < i {
            1int
        } else {
            0
        })
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// Nothing but the pages of the request slots may differ from `old`.
    // verus-lint: allow(no-new-open-spec): the session is the same but for the pages
    pub open spec fn only_pages(&self, old: Self) -> bool {
        &&& self.inv() && self.same_session(old) && self.steps() == old.steps()
    }

    /// As `only_pages`, except that the end of copy `copy` was reported: only what this copy held
    /// may have been released, and what other copies hold is still held.
    // verus-lint: allow(no-new-open-spec): the session is the same but for the pages of one copy
    pub open spec fn only_copy_completed(&self, old: Self, copy: u64) -> bool {
        &&& self.inv() && self.same_except_copies(old) && self.steps() == old.steps()
        &&& self.pages().copy_holds_but(old.pages(), copy)
    }

    /// `only_pages` implies `only_copy_completed`.
    pub(super) proof fn lemma_only_copy_completed(&self, old: Self, copy: u64)
        requires
            self.only_pages(old),
        ensures
            self.only_copy_completed(old, copy),
    {
        self.pages().lemma_copy_holds_but_all(old.pages(), copy);
    }

    /// A change of the pages after it keeps `only_copy_completed`.
    pub(super) proof fn lemma_only_copy_completed_on(&self, mid: Self, old: Self, copy: u64)
        requires
            mid.only_copy_completed(old, copy) && self.only_pages(mid),
        ensures
            self.only_copy_completed(old, copy),
    {
        broadcast use crate::session::control::pass_positions::group_names;

        self.pages().lemma_copy_holds_but_on(mid.pages(), old.pages(), copy);
    }

    /// **A request takes the empty request slot `q`**, with no page and no step yet. `false`: there
    /// is no such slot, it is in use, or no unit for a recurrent state is free.
    pub fn claim_request_slot(&mut self, q: usize) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).only_pages(*old(self)),
            final(self).pages().stores().count() == old(self).pages().stores().count(),
            forall|e: int|
                0 <= e < old(self).pages().stores().count()
                    ==> #[trigger] final(self).pages().stores().store(e) == old(
                    self,
                ).pages().stores().store(e),
            ok ==> (q < final(self).pages().stores().request_slot_holders().len()
                && final(self).pages().stores().request_slot_holders()[q as int] is Some
                && final(self).pages().chain(q as int).len() == 0
                && final(self).pages().stores().unjudged(q as int) == 0),
            ok ==> forall|e: int|
                0 <= e < final(self).pages().stores().count()
                    ==> #[trigger] final(self).pages().stores().holds_exactly_closed_pages(
                    e,
                    q as int,
                    Seq::empty(),
                ),
            ok ==> (final(self).pages().stores().units() matches Some(u) ==> u.prior_step(
                q as int,
            ) is None) && !final(self).pages().copy_in_flight(q as int),
    {
        self.claim_or_reclaim_request_slot(q, false)
    }

    /// The same. With `again`, the request is the one that just left the slot, and it may take any
    /// free unit (`RequestSlotPages::try_assign_request_slot_with`).
    pub fn claim_or_reclaim_request_slot(&mut self, q: usize, again: bool) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).only_pages(*old(self)),
            final(self).pages().stores().count() == old(self).pages().stores().count(),
            forall|e: int|
                0 <= e < old(self).pages().stores().count()
                    ==> #[trigger] final(self).pages().stores().store(e) == old(
                    self,
                ).pages().stores().store(e),
            ok ==> (q < final(self).pages().stores().request_slot_holders().len()
                && final(self).pages().stores().request_slot_holders()[q as int] is Some
                && final(self).pages().chain(q as int).len() == 0
                && final(self).pages().stores().unjudged(q as int) == 0),
            ok ==> forall|e: int|
                0 <= e < final(self).pages().stores().count()
                    ==> #[trigger] final(self).pages().stores().holds_exactly_closed_pages(
                    e,
                    q as int,
                    Seq::empty(),
                ),
            ok ==> (final(self).pages().stores().units() matches Some(u) ==> u.prior_step(
                q as int,
            ) is None) && !final(self).pages().copy_in_flight(q as int),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            self.lemma_pages();
        }
        let x = &mut self.pages;
        let ok = q < x.request_slot_count() && !x.is_assigned(q) && x.try_assign_request_slot_with(
            q,
            again,
        );
        proof {
            reveal(Stores::slots_unchanged_except);
            old(self).lemma_pages_waited(*self);
            self.seen.lemma_pages_kept(self.steps, old(self).pages, self.pages);
            super::full::lemma_same_steps(old(self).pages, self.pages);
            self.full.lemma_stays(old(self).pages, self.pages);
            if ok {
                let s = self.pages.stores();
                assert forall|e: int|
                    0 <= e < s.count() implies #[trigger] s.holds_exactly_closed_pages(
                    e,
                    q as int,
                    Seq::empty(),
                ) by {
                    assert(s.store(e).list(q as int) =~= Seq::empty());
                }
            }
            self.recurrent_states.lemma_stay(old(self).pages, self.pages);
        }
        ok
    }

    /// **One more page of store `e` for request slot `q`.** `false`: no page is free, there is no
    /// such store, or the request slot is not in use.
    pub fn try_allocate_page(&mut self, e: usize, q: usize) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).only_pages(*old(self)),
            final(self).pages().stores().count() == old(self).pages().stores().count()
                && final(self).pages().stores().request_slot_holders() == old(
                self,
            ).pages().stores().request_slot_holders(),
            ({
                let (s, t) = (old(self).pages().stores(), final(self).pages().stores());
                e < s.count() && q < s.request_slot_holders().len()
                    && s.request_slot_holders()[q as int] is Some ==> {
                    &&& ok == (s.store(e as int).pool().free_page_count() > 0)
                    &&& t.store(e as int).pool().free_page_count() == s.store(
                        e as int,
                    ).pool().free_page_count() - if ok {
                        1int
                    } else {
                        0
                    }
                    &&& t.store(e as int).list(q as int).len() == s.store(e as int).list(
                        q as int,
                    ).len() + if ok {
                        1int
                    } else {
                        0
                    }
                    &&& forall|x: int|
                        0 <= x < s.count() && x != e ==> #[trigger] t.store(x) == s.store(x)
                }
            }),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            self.lemma_pages();
        }
        let x = &mut self.pages;
        // A model that keeps no pages has no store, so a request in a slot needs none.
        let ok = if x.stores_here() == 0 {
            x.is_assigned(q)
        } else {
            e < x.stores_here() && x.is_assigned(q) && x.grow(e, q)
        };
        proof {
            reveal(Stores::slots_unchanged_except);
            old(self).lemma_pages_waited(*self);
            self.seen.lemma_pages_kept(self.steps, old(self).pages, self.pages);
            super::full::lemma_same_steps(old(self).pages, self.pages);
            self.full.lemma_stays(old(self).pages, self.pages);
            self.recurrent_states.lemma_stay(old(self).pages, self.pages);
        }
        ok
    }

    /// **Pages for the request at slot `q`: the same number of each of `stores`, at least `least`
    /// and at most `most`, or none.** If the slot is not in use, the request takes it too, with no
    /// step. `Some(n)`: it has its slot and `n` pages more of each; 0 if `stores` is empty. `None`:
    /// some store has too few free pages, there is no such store, or the request could not take the
    /// slot; then the slot was not taken.
    /// Everything is checked before anything is taken, so no request is left with part of its
    /// pages, if `stores` has no duplicates.
    pub fn try_allocate_pages(&mut self, q: usize, stores: &[u32], least: usize, most: usize) -> (r:
        Option<usize>)
        requires
            old(self).inv(),
        ensures
            final(self).only_pages(*old(self)),
            r matches Some(n) ==> n <= most && (stores@.len() == 0 ==> n == 0),
            // `None`: no store gave a page.
            r is None ==> forall|e: int|
                0 <= e < old(self).pages().stores().count()
                    ==> #[trigger] final(self).pages().stores().store(e) == old(
                    self,
                ).pages().stores().store(e),
            // No page is refused after the check, so no request gets only some of its pages.
            r matches Some(n) ==> (stores@.no_duplicates() && stores@.len() > 0 ==> 0 < n && least
                <= n),
            // The request slot has `n` more pages of each of them.
            r matches Some(n) ==> (stores@.no_duplicates() ==> forall|j: int|
                0 <= j < stores@.len() ==> final(self).pages().stores().store(
                    (#[trigger] stores@[j]) as int,
                ).list(q as int).len() == old(self).pages().stores().store(stores@[j] as int).list(
                    q as int,
                ).len() + n),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            self.lemma_pages();
            self.lemma_only_itself();
        }
        let ghost was = self.pages().stores();
        let here = self.pages.stores_here();
        let mut n = most;
        let mut i: usize = 0;
        while i < stores.len()
            invariant
                self.inv() && *self == *old(self) && was == self.pages().stores() && here
                    == was.count() && n <= most && i <= stores@.len(),
                forall|j: int|
                    0 <= j < i ==> (#[trigger] stores@[j]) < here && n <= was.store(
                        stores@[j] as int,
                    ).pool().free_page_count(),
            decreases stores@.len() - i,
        {
            proof {
                self.lemma_pages();
                self.lemma_only_itself();
            }
            let e = stores[i] as usize;
            if e >= here {
                return None;
            }
            let free = self.pages.spare(e);
            if free < n {
                n = free;
            }
            i += 1;
        }
        if !stores.is_empty() && (n == 0 || n < least) {
            return None;
        }
        if !self.request_slot_in_use(q) && !self.claim_request_slot(q) {
            return None;
        }
        if stores.is_empty() {
            return Some(0);
        }
        let mut got: usize = 0;
        proof {
            assert(got_more(self.pages().stores(), was, stores@, q as int, 0, 0));
        }
        while got < n
            invariant
                self.only_pages(*old(self)) && got <= n <= most && least <= n,
                q < self.pages().stores().request_slot_holders().len()
                    && self.pages().stores().request_slot_holders()[q as int] is Some
                    && self.pages().stores().count() == here,
                stores@.no_duplicates() ==> has_free(self.pages().stores(), stores@, 0, n - got)
                    && got_more(self.pages().stores(), was, stores@, q as int, 0, got as int),
            decreases n - got,
        {
            proof {
                broadcast use crate::session::control::pass_positions::group_names;

            }
            let mut i: usize = 0;
            while i < stores.len()
                invariant
                    self.only_pages(*old(self)) && got < n <= most && least <= n && i
                        <= stores@.len(),
                    q < self.pages().stores().request_slot_holders().len()
                        && self.pages().stores().request_slot_holders()[q as int] is Some
                        && self.pages().stores().count() == here,
                    stores@.no_duplicates() ==> has_free(
                        self.pages().stores(),
                        stores@,
                        i as int,
                        n - got,
                    ) && got_more(
                        self.pages().stores(),
                        was,
                        stores@,
                        q as int,
                        i as int,
                        got as int,
                    ),
                decreases stores@.len() - i,
            {
                proof {
                    broadcast use crate::session::control::pass_positions::group_names;

                }
                let ghost before = self.pages().stores();
                // At least as many pages were free as are taken, and nothing else allocates during
                // this call.
                if !self.try_allocate_page(stores[i] as usize, q) {
                    proof {
                        if stores@.no_duplicates() {
                            assert(stores@[i as int] < here && n - got <= before.store(
                                stores@[i as int] as int,
                            ).pool().free_page_count());
                        }
                    }
                    return Some(got);
                }
                proof {
                    if stores@.no_duplicates() {
                        let t = self.pages().stores();
                        assert forall|j: int| 0 <= j < stores@.len() implies (#[trigger] stores@[j])
                            < t.count() && n - got - (if j < i + 1 {
                            1int
                        } else {
                            0
                        }) <= t.store(stores@[j] as int).pool().free_page_count() by {
                            assert(stores@[j] < before.count());
                            if j != i {
                                assert(stores@[j] != stores@[i as int]);
                                assert(t.store(stores@[j] as int) == before.store(
                                    stores@[j] as int,
                                ));
                            }
                        }
                        assert(got_more(t, was, stores@, q as int, i + 1, got as int)) by {
                            assert forall|j: int| 0 <= j < stores@.len() implies t.store(
                                (#[trigger] stores@[j]) as int,
                            ).list(q as int).len() == was.store(stores@[j] as int).list(
                                q as int,
                            ).len() + got + (if j < i + 1 {
                                1int
                            } else {
                                0
                            }) by {
                                assert(stores@[j] < before.count());
                                if j != i {
                                    assert(stores@[j] != stores@[i as int]);
                                    assert(t.store(stores@[j] as int) == before.store(
                                        stores@[j] as int,
                                    ));
                                }
                            }
                        }
                    }
                }
                i += 1;
            }
            got += 1;
        }
        Some(n)
    }

    /// **The first `n` steps of the request at slot `q` are judged.** `false`: it has fewer steps,
    /// more were judged before, or a copy still restores steps of this slot or failed to.
    pub fn mark_steps_judged(&mut self, q: usize, n: usize) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).only_pages(*old(self)),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            reveal(others_same);
            self.lemma_pages();
        }
        let waits = self.seen.is_cache_half_given();
        let x = &mut self.pages;
        let ghost was = *x;
        let had = x.judged_step_count(q);
        proof {
            self.full.lemma_waits_below(was, q as int);
        }
        let ok = x.judge_to(q, n);
        proof {
            super::full::lemma_same_steps(was, *x);
            self.full.lemma_stays(was, *x);
        }
        if ok && waits {
            // The pages that became full wait for the prefix cache.
            super::full::queue_full_pages(x, &mut self.full, q, had, Ghost(was));
        }
        proof {
            old(self).lemma_pages_waited(*self);
            self.seen.lemma_pages_kept(self.steps, old(self).pages, self.pages);
            self.recurrent_states.lemma_stay(old(self).pages, self.pages);
        }
        ok
    }

    /// **The verdict on a request's steps in flight**: the first `m` that request slot `q` has in
    /// flight are accepted, and the others are taken back. `false`: not that many are waiting, or
    /// the steps left only one recurrent state and not all of them are accepted. With `m` = 0 the
    /// request slot returns to where it was before these steps. That is refused for the request's
    /// first ones, and if the model keeps recurrent states.
    #[allow(clippy::manual_map, reason = "Verus reads a plain match; Option::map takes a closure it does not specify")]
    pub fn accept_step_prefix(&mut self, q: usize, m: usize) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).only_pages(*old(self)),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            reveal(others_same);
        }
        let ghost x0 = self.pages;
        proof {
            self.lemma_pages();
        }
        let waits = self.seen.is_cache_half_given();
        let x = &mut self.pages;
        let had = x.judged_step_count(q);
        proof {
            self.full.lemma_waits_below(x0, q as int);
        }
        // A round gives its place in the pages back, and its state stays. Where no state is kept,
        // no step in flight leaves one behind, and the general verdict takes the round back.
        let ok = if m == 0 && x.follows_rounds_now() && x.keeps_states() {
            x.judge_round(q)
        } else {
            x.judge_step_prefix(q, m)
        };
        if ok {
            // A page that would have ended after the accepted steps is filled by other steps.
            let size = match x.reusable_prefix_shape() {
                Some((size, _near, _back)) => Some(size),
                None => None,
            };
            let n = x.steps_of(q);
            self.full.cut(q, n, size, Ghost(x0), Ghost(*x));
            if waits {
                // The pages that became full wait for the prefix cache, as after a verdict on one
                // step.
                super::full::queue_full_pages(x, &mut self.full, q, had, Ghost(x0));
            }
        } else {
            proof {
                super::full::lemma_same_steps(x0, *x);
                self.full.lemma_stays(x0, *x);
            }
        }
        proof {
            if ok {
                old(self).lemma_pages_cut(*self, q as int, x0.judged_to(q as int) + m);
                self.recurrent_states.lemma_stay(old(self).pages, self.pages);
            } else {
                old(self).lemma_pages_waited(*self);
                self.recurrent_states.lemma_stay(old(self).pages, self.pages);
            }
            self.seen.lemma_pages_kept(self.steps, old(self).pages, self.pages);
        }
        ok
    }

    /// **Releases the pages of request slot `q` that no later step reads**, those before a store's
    /// window (`RequestSlotPages::pass`). `false`, and nothing is released: the slot is not in use,
    /// a copy for it is in flight, or a page of any request slot still waits to be offered to the
    /// prefix cache. So the caller first offers the pages of all requests of a record, and then
    /// releases the old pages of each.
    pub fn release_out_of_window_pages(&mut self, q: usize) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).only_pages(*old(self)),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            self.lemma_pages();
        }
        let ok = self.pages.pass(q);
        proof {
            old(self).lemma_pages_waited(*self);
            self.seen.lemma_pages_kept(self.steps, old(self).pages, self.pages);
            super::full::lemma_same_steps(old(self).pages, self.pages);
            self.full.lemma_stays(old(self).pages, self.pages);
            self.recurrent_states.lemma_stay(old(self).pages, self.pages);
        }
        ok
    }

    /// **The request at slot `q` is over** and releases everything. A page that a record in flight
    /// reads becomes free once that record is over. `false`: the slot is not in use, or a copy for
    /// it is in flight.
    pub fn release_request_slot(&mut self, q: usize) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).only_pages(*old(self)),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            reveal(others_same);
            self.lemma_pages();
        }
        let x = &mut self.pages;
        let ghost was = *x;
        let ok = x.leave(q);
        if ok {
            self.full.left(q, Ghost(was), Ghost(*x));
        }
        proof {
            old(self).lemma_pages_waited(*self);
            self.seen.lemma_pages_kept(self.steps, old(self).pages, self.pages);
            self.recurrent_states.lemma_stay(old(self).pages, self.pages);
        }
        ok
    }

    /// **Keeps the state after the last step of request slot `q`**, for a request that may continue
    /// after it (`RequestSlotPages::keep_state`). `false`: the model has no recurrent state, the
    /// request slot ran nothing, one of its steps waits for its verdict, the state is already kept,
    /// or there is no room for one more.
    pub fn keep_recurrent_state(&mut self, q: usize) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).only_pages(*old(self)),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            self.lemma_pages();
        }
        let x = &mut self.pages;
        let ok = q < x.request_slot_count() && x.keep_state(q).is_some();
        proof {
            old(self).lemma_pages_waited(*self);
            self.seen.lemma_pages_kept(self.steps, old(self).pages, self.pages);
            super::full::lemma_same_steps(old(self).pages, self.pages);
            self.full.lemma_stays(old(self).pages, self.pages);
            self.recurrent_states.lemma_stay(old(self).pages, self.pages);
        }
        ok
    }

    /// Whether request slot `q` is in use.
    pub fn request_slot_in_use(&self, q: usize) -> (b: bool)
        requires
            self.inv(),
        ensures
            b ==> (q < self.pages().stores().request_slot_holders().len()
                && self.pages().stores().request_slot_holders()[q as int] is Some),
    {
        proof {
            self.lemma_pages();
        }
        self.pages.is_assigned(q)
    }

    /// How many pages of store `e` are free. `None`: the model has no such store.
    pub fn free_page_count(&self, e: usize) -> (n: Option<usize>)
        requires
            self.inv(),
    {
        proof {
            self.lemma_pages();
        }
        let x = &self.pages;
        if e < x.stores_here() {
            Some(x.spare(e))
        } else {
            None
        }
    }

    /// The indices of the pages of request slot `q` in store `e`. Empty if there is no such request
    /// slot or store.
    pub fn request_pages(&self, e: usize, q: usize) -> (l: &[u32])
        requires
            self.inv(),
    {
        proof {
            self.lemma_pages();
        }
        let x = &self.pages;
        if e < x.stores_here() && q < x.request_slot_count() {
            x.pages_of(e, q)
        } else {
            &[]
        }
    }
}

} // verus!
