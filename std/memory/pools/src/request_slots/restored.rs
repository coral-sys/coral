//! **What a copy brings into a request slot's places belongs to the request slot like anything
//! else** ([`Stores::restore_state`]). Its pages may become the prefix cache's again too: in one
//! store ([`Stores::share_restored_page_in`]), or in all of them or none
//! ([`Stores::share_restored_page`]).
use super::*;

verus! {

impl Stores {
    /// **The prefix cache holds page `k` of the text of request slot `q` too in store `e`**, and no
    /// other store moved. This is for a page that came back from the host's memory and is at its
    /// old place in the tree again. Called where the request slot holds the page alone and all its
    /// steps are judged. `false`, and nothing changed: somebody else holds it too, for example
    /// because the cache has it, or the request slot has no such page there. The page before it is
    /// not checked: the caller goes from the front, and stops at the first no.
    pub fn share_restored_page_in(&mut self, e: usize, q: usize, k: usize) -> (ok: bool)
        requires
            old(self).inv() && e < old(self).count() && q < old(self).request_slot_holders().len()
                && old(self).request_slot_holders()[q as int] is Some,
            // Its steps are judged there.
            k - old(self).store(e as int).first(q as int) < old(
                self,
            ).request_slot_holders()[q as int]->0.first_open_pages[e as int],
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), -1)
                && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).marks() == old(self).marks() && final(self).units() == old(
                self,
            ).units() && final(self).next() == old(self).next(),
            !ok ==> *final(self) == *old(self),
            ok ==> old(self).slot_alone_holds_marked(
                PageToOffer { request_slot: q, page_index: k },
                e as int,
            ) && !old(self).marks().contains(PageToOffer { request_slot: q, page_index: k }),
            ok ==> marked_page_shared(
                old(self).store(e as int),
                final(self).store(e as int),
                PageToOffer { request_slot: q, page_index: k },
            ) && forall|x: int|
                0 <= x < old(self).count() && x != e ==> #[trigger] final(self).store(x) == old(
                    self,
                ).store(x),
    {
        proof {
            self.lemma_itself_but();
        }
        if self.waits_in_line(q, k) || !self.has_alone(e, q, k) {
            return false;
        }
        self.stays_too(e, q, k);
        true
    }

    /// **The same in all stores or in none.** `false`: the page may not stay in one of them, and
    /// nothing changed.
    pub fn share_restored_page(&mut self, q: usize, k: usize) -> (ok: bool)
        requires
            old(self).inv() && q < old(self).request_slot_holders().len() && old(
                self,
            ).request_slot_holders()[q as int] is Some,
            // Its steps are judged, in every store.
            forall|e: int|
                0 <= e < old(self).count() ==> k - (#[trigger] old(self).store(e)).first(q as int)
                    < old(self).request_slot_holders()[q as int]->0.first_open_pages[e],
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), -1)
                && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).marks() == old(self).marks() && final(self).units() == old(
                self,
            ).units() && final(self).next() == old(self).next(),
            !ok ==> *final(self) == *old(self),
            ok ==> forall|e: int|
                0 <= e < old(self).count() ==> marked_page_shared(
                    old(self).store(e),
                    #[trigger] final(self).store(e),
                    PageToOffer { request_slot: q, page_index: k },
                ),
    {
        let ghost was = *self;
        let ghost m = PageToOffer { request_slot: q, page_index: k };
        proof {
            was.lemma_itself_but();
        }
        if self.waits_in_line(q, k) {
            return false;
        }
        let n = self.stores.len();
        let mut e: usize = 0;
        while e < n
            invariant
                *self == was && was == *old(self) && was.inv() && was.unchanged_except(was, -1) && e
                    <= n == was.count() && m == (PageToOffer { request_slot: q, page_index: k })
                    && q < was.request_slot_holders().len()
                    && was.request_slot_holders()[q as int] is Some,
                forall|x: int| 0 <= x < e ==> #[trigger] was.slot_alone_holds_marked(m, x),
            decreases n - e,
        {
            if !self.has_alone(e, q, k) {
                return false;
            }
            e += 1;
        }
        e = 0;
        while e < n
            invariant
                was == *old(self) && was.inv() && self.inv() && e <= n == was.count() && m == (
                PageToOffer { request_slot: q, page_index: k }) && q
                    < was.request_slot_holders().len()
                    && was.request_slot_holders()[q as int] is Some,
                forall|x: int|
                    0 <= x < n ==> k - (#[trigger] was.store(x)).first(q as int)
                        < was.request_slot_holders()[q as int]->0.first_open_pages[x],
                self.unchanged_except(was, -1) && self.request_slot_holders()
                    == was.request_slot_holders() && self.marks() == was.marks() && self.units()
                    == was.units() && self.next() == was.next() && self.count() == was.count(),
                !was.marks().contains(m),
                forall|x: int| 0 <= x < n ==> #[trigger] was.slot_alone_holds_marked(m, x),
                forall|x: int|
                    0 <= x < e ==> marked_page_shared(was.store(x), #[trigger] self.store(x), m),
                forall|x: int| e <= x < n ==> #[trigger] self.store(x) == was.store(x),
            decreases n - e,
        {
            let ghost before = *self;
            proof {
                assert(was.slot_alone_holds_marked(m, e as int));
                assert(self.store(e as int) == was.store(e as int));
            }
            self.stays_too(e, q, k);
            proof {
                super::ways::lemma_but_twice(was, before, *self, -1, -1);
                assert(self.count() == was.count()) by {
                    reveal(Stores::slots_unchanged_except);
                    reveal(Stores::pass_positions_stay);
                }
                assert forall|x: int| 0 <= x < e + 1 implies marked_page_shared(
                    was.store(x),
                    #[trigger] self.store(x),
                    m,
                ) by {
                    if x < e {
                        assert(self.store(x) == before.store(x));
                    }
                }
                assert forall|x: int| e + 1 <= x < n implies #[trigger] self.store(x) == was.store(
                    x,
                ) by {
                    assert(self.store(x) == before.store(x));
                }
            }
            e += 1;
        }
        true
    }

    /// Whether page `k` of request slot `q` waits to be offered. Such a page comes into the cache
    /// through the queue.
    fn waits_in_line(&self, q: usize, k: usize) -> (b: bool)
        ensures
            b == self.marks().contains(PageToOffer { request_slot: q, page_index: k }),
    {
        let ghost m = PageToOffer { request_slot: q, page_index: k };
        let mut i: usize = 0;
        while i < self.marks.len()
            invariant
                i <= self.marks@.len() && m == (PageToOffer { request_slot: q, page_index: k })
                    && forall|j: int| 0 <= j < i ==> #[trigger] self.marks@[j] != m,
            decreases self.marks@.len() - i,
        {
            if self.marks[i].request_slot == q && self.marks[i].page_index == k {
                assert(self.marks@[i as int] == m);
                return true;
            }
            i += 1;
        }
        false
    }

    /// Whether request slot `q` has page `k` of its text in store `e`, and holds it alone.
    fn has_alone(&self, e: usize, q: usize, k: usize) -> (b: bool)
        requires
            self.inv() && e < self.count() && q < self.request_slot_holders().len()
                && self.request_slot_holders()[q as int] is Some,
        ensures
            b ==> self.slot_alone_holds_marked(
                PageToOffer { request_slot: q, page_index: k },
                e as int,
            ),
    {
        proof {
            reveal(RequestSlotStore::right);
            assert(self.store_right(self.request_slot_holders@, e as int));
            assert(self.stores@[e as int].request_slot_pages_ok(
                self.request_slot_holders@,
                e as int,
                q as int,
            ));
        }
        let first = self.stores[e].released_front_pages[q];
        if k < first || k - first >= self.stores[e].lists[q].list.len() {
            return false;
        }
        let p = self.stores[e].lists[q].list[k - first];
        proof {
            self.lemma_page_there(e as int, q as int, k - first);
            let s = self.request_slot_holders@[q as int]->0;
            lemma_holds(
                self.store(e as int).pool(),
                s.holder_id,
                self.store(e as int).list(q as int),
                s.first_open_pages[e as int],
                k - first,
            );
            assert(self.store(e as int).pool().owner(p as int).holders().contains(s.holder_id));
        }
        if !self.stores[e].pages.is_ones(p) {
            return false;
        }
        proof {
            crate::pool::lemma_only(
                self.store(e as int).pool().owner(p as int).holders(),
                self.request_slot_holders@[q as int]->0.holder_id,
            );
        }
        true
    }

    /// That page is the cache's too, in this store only.
    fn stays_too(&mut self, e: usize, q: usize, k: usize)
        requires
            old(self).inv() && e < old(self).count() && q < old(self).request_slot_holders().len()
                && old(self).request_slot_holders()[q as int] is Some && !old(
                self,
            ).marks().contains(PageToOffer { request_slot: q, page_index: k }),
            old(self).slot_alone_holds_marked(
                PageToOffer { request_slot: q, page_index: k },
                e as int,
            ) && k - old(self).store(e as int).first(q as int) < old(
                self,
            ).request_slot_holders()[q as int]->0.first_open_pages[e as int],
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), -1)
                && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).marks() == old(self).marks() && final(self).units() == old(
                self,
            ).units() && final(self).next() == old(self).next(),
            marked_page_shared(
                old(self).store(e as int),
                final(self).store(e as int),
                PageToOffer { request_slot: q, page_index: k },
            ) && forall|x: int|
                0 <= x < old(self).count() && x != e ==> #[trigger] final(self).store(x) == old(
                    self,
                ).store(x),
    {
        let ghost was = *self;
        let ghost m = PageToOffer { request_slot: q, page_index: k };
        proof {
            assert(was.store_right(was.request_slot_holders@, e as int));
            assert(self.stores@[e as int].released_front_pages@.len()
                == was.request_slot_holders@.len()) by {
                reveal(RequestSlotStore::right);
            }
        }
        let i = k - self.stores[e].released_front_pages[q];
        let _kept = self.stores[e].keep(
            q,
            i,
            false,
            Ghost(self.request_slot_holders@),
            Ghost(e as int),
        );
        proof {
            assert(_kept);
            was.lemma_one_page_kept(*self, m, e as int);
        }
    }

    /// **In store `e` the page of `m` is there, and its request slot alone holds it**: as its own,
    /// or as one that the prefix cache had too and let go.
    // verus-lint: allow(no-new-open-spec): what `share_restored_page_in` found of one page
    pub open spec fn slot_alone_holds_marked(self, m: PageToOffer, e: int) -> bool {
        let owner = self.store(e).pool().owner(
            self.store(e).list(m.request_slot as int)[self.page_index_in_list(m, e)] as int,
        );
        0 <= self.page_index_in_list(m, e) < self.store(e).list(m.request_slot as int).len()
            && owner.has_holder() && owner.holders()
            == set![self.request_slot_holders()[m.request_slot as int]->0.holder_id]
    }

    /// Nothing moved.
    proof fn lemma_itself_but(self)
        ensures
            self.unchanged_except(self, -1),
    {
        reveal(Stores::slots_unchanged_except);
        reveal(Stores::pass_positions_stay);
        reveal(moves_on);
        reveal(pass_positions_stay);
    }

    /// **The page of `m`, which waited in no queue, is the cache's too in store `e`, and no other
    /// moved**: all is right, and what waits still waits.
    proof fn lemma_one_page_kept(self, now: Stores, m: PageToOffer, e: int)
        requires
            self.inv() && now == (Stores { stores: now.stores, ..self }) && now.stores@.len()
                == self.stores@.len() && 0 <= e < self.stores@.len(),
            m.request_slot < self.request_slot_holders().len()
                && self.request_slot_holders()[m.request_slot as int] is Some
                && !self.marks().contains(m) && self.slot_alone_holds_marked(m, e),
            forall|x: int|
                0 <= x < self.stores@.len() && x != e ==> #[trigger] now.store(x) == self.store(x),
            marked_page_shared(self.store(e), now.store(e), m) && now.store(e).right(
                self.request_slot_holders@,
                e,
            ) && rises(self.store(e).pool(), now.store(e).pool()),
            now.store(e).pool().last_launched_invocation() == self.store(
                e,
            ).pool().last_launched_invocation() && now.store(e).pool().last_finished_invocation()
                == self.store(e).pool().last_finished_invocation(),
            forall|y: int|
                0 <= y < self.request_slot_holders@.len() ==> #[trigger] now.store(e).list(y)
                    == self.store(e).list(y),
            now.store(e).firsts() == self.store(e).firsts(),
        ensures
            now.inv() && now.unchanged_except(self, -1),
    {
        reveal(PagePool::unchanged_except);
        reveal(Stores::slots_unchanged_except);
        reveal(Stores::pass_positions_stay);
        reveal(holder_ids_distinct);
        reveal(moves_on);
        reveal(pass_positions_stay);
        assert forall|x: int| 0 <= x < now.stores@.len() implies #[trigger] now.store_right(
            now.request_slot_holders@,
            x,
        ) by {
            assert(self.store_right(self.request_slot_holders@, x));
            if x != e {
                assert(now.store(x) == self.store(x));
            }
        }
        assert forall|i: int| 0 <= i < now.marks@.len() implies now.mark_right(
            #[trigger] now.marks@[i],
        ) by {
            let o = self.marks@[i];
            assert(self.marks()[i] == o);
            assert(self.mark_right(o) && o != m);
            assert forall|x: int| 0 <= x < now.stores@.len() implies #[trigger] now.may_wait(
                o,
                x,
            ) by {
                assert(self.may_wait(o, x));
                if x == e {
                    self.lemma_page_there(x, o.request_slot as int, self.page_index_in_list(o, x));
                    self.lemma_two_pages(m, o, x);
                } else {
                    assert(now.store(x) == self.store(x));
                }
            }
        }
    }

    /// The page of a request slot and a page that waits are different pages.
    proof fn lemma_two_pages(self, m: PageToOffer, o: PageToOffer, e: int)
        requires
            self.inv() && self.mark_right(o) && m != o && 0 <= e < self.count()
                && self.slot_alone_holds_marked(m, e) && m.request_slot
                < self.request_slot_holders().len()
                && self.request_slot_holders()[m.request_slot as int] is Some,
        ensures
            self.store(e).list(m.request_slot as int)[self.page_index_in_list(m, e)] != self.store(
                e,
            ).list(o.request_slot as int)[self.page_index_in_list(o, e)],
    {
        reveal(holder_ids_distinct);
        assert(self.may_wait(o, e));
        if m.request_slot == o.request_slot {
            reveal(RequestSlotStore::right);
            reveal(holds_pages);
            assert(self.store_right(self.request_slot_holders@, e));
            assert(self.stores@[e].request_slot_pages_ok(
                self.request_slot_holders@,
                e,
                m.request_slot as int,
            ));
        } else {
            let (a, b) = (
                self.request_slot_holders()[m.request_slot as int]->0.holder_id,
                self.request_slot_holders()[o.request_slot as int]->0.holder_id,
            );
            assert(a != b);
            assert(set![a].contains(a) && !set![b].contains(a));
        }
    }

    /// The recurrent state after the older step `end` comes into request slot `q`'s own unit, by a
    /// copy ([`RecurrentStatePool::restore_state`]). Returns the unit. `None`: the model keeps no
    /// recurrent states.
    #[allow(clippy::manual_map, reason = "Verus reads a plain match; Option::map takes a closure it does not specify")]
    pub fn restore_state(&mut self, q: usize, end: u64) -> (u: Option<usize>)
        requires
            old(self).inv() && q < old(self).request_slot_holders().len() && old(
                self,
            ).request_slot_holders()[q as int] is Some && old(self).unjudged(q as int) == 0,
            old(self).units() matches Some(u) ==> u.prior_step(q as int) is None
                || u.next_unit_words(q as int).read_unit != u.next_unit_words(q as int).write_unit,
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), -1)
                && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).marks() == old(self).marks() && final(self).next() == old(
                self,
            ).next(),
            forall|e: int|
                0 <= e < old(self).count() ==> #[trigger] final(self).store(e) == old(self).store(
                    e,
                ),
            u is Some == old(self).units() is Some && final(self).units() is Some == old(
                self,
            ).units() is Some && final(self).unjudged(q as int) == 0,
            u is None ==> *final(self) == *old(self),
            (old(self).units(), final(self).units(), u) matches (Some(a), Some(b), Some(u))
                ==> state_restored_into_unit(a, b, q as int, end as nat, u as int),
    {
        let ghost was = *self;
        proof {
            if self.units is Some {
                assert(self.units->0.is_allocated(q as int) == (
                self.request_slot_holders@[q as int] is Some));
            }
        }
        let u = match &mut self.units {
            Some(u) => Some(u.restore_state(q, end)),
            None => None,
        };
        proof {
            if was.units is Some {
                self.lemma_state_stands(was, q as int, u->0 as int);
            } else {
                was.lemma_itself_but();
            }
        }
        u
    }

    /// Afterwards only the request slot's unit is another.
    proof fn lemma_state_stands(self, was: Stores, q: int, u: int)
        requires
            was.inv() && was.units is Some && self.units is Some && self == (Stores {
                units: self.units,
                ..was
            }) && 0 <= q < was.request_slot_holders@.len() && was.request_slot_holders@[q] is Some,
            ({
                let (a, b) = (was.units->0, self.units->0);
                b.inv() && b.unchanged_except(a, q) && b.launched() == a.launched() && b.ended()
                    == a.ended() && b.is_allocated(q)
            }),
        ensures
            self.inv() && self.unchanged_except(was, -1),
    {
        reveal(Stores::slots_unchanged_except);
        reveal(Stores::pass_positions_stay);
        reveal(moves_on);
        reveal(pass_positions_stay);
        reveal(RecurrentStatePool::unchanged_except);
        let (a, b) = (was.units->0, self.units->0);
        assert forall|x: int| 0 <= x < self.stores@.len() implies #[trigger] self.store_right(
            self.request_slot_holders@,
            x,
        ) by {
            assert(was.store_right(was.request_slot_holders@, x));
        }
        assert forall|x: int|
            0 <= x < was.request_slot_holders@.len() implies #[trigger] b.is_allocated(x) == (
        was.request_slot_holders@[x] is Some) by {
            if x != q {
                assert(b.slot_unchanged(a, x));
                assert(a.is_allocated(x) == (was.request_slot_holders@[x] is Some));
            }
        }
        self.lemma_marks_stay(was);
    }
}

/// The state after the older step `end` came into unit `u`, which is request slot `q`'s own: the
/// request slot goes on from there. The same states are offered, and no other came.
// verus-lint: allow(no-new-open-spec): what the call says of one request slot
pub open spec fn state_restored_into_unit(
    was: RecurrentStatePool,
    now: RecurrentStatePool,
    q: int,
    end: nat,
    u: int,
) -> bool {
    &&& now.unchanged_except(was, q) && now.same_offers(was) && now.no_state_new(was, u)
        && now.unjudged_step_count(q) == 0
    &&& now.prior_step(q) == Some(end) && now.next_unit_words(q).read_unit == u
        && now.next_unit_words(q).write_unit == u && now.at_batched_request_end(q) && 0 < u
        < was.units() && u == was.next_unit_words(q).write_unit
}

} // verus!
