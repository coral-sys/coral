//! **A list that grew by a page is right**, and the new page is the request's alone.
use super::*;

verus! {

impl RequestSlotPages {
    /// **A page from there on is in no other request slot's list, and only once in its own.**
    pub proof fn lemma_own_alone(self, e: int, a: (int, int), b: (int, int))
        requires
            self.inv() && 0 <= e < self.stores().count() && 0 <= a.0
                < self.stores().request_slot_holders().len() && 0 <= b.0
                < self.stores().request_slot_holders().len() && a != b,
            self.own(e, a.0) <= a.1 < self.stores().store(e).list(a.0).len() && 0 <= b.1
                < self.stores().store(e).list(b.0).len(),
        ensures
            0 <= self.own(e, a.0) && self.stores().store(e).list(a.0)[a.1] != self.stores().store(
                e,
            ).list(b.0)[b.1],
    {
        self.lemma_open_alone(e, a, b);
    }

    /// The same from the open page on (`open_from`), so also for a request slot that a copy moved:
    /// the pages that the copies fill are its own.
    pub proof fn lemma_open_alone(self, e: int, a: (int, int), b: (int, int))
        requires
            self.inv() && 0 <= e < self.stores().count() && 0 <= a.0
                < self.stores().request_slot_holders().len() && 0 <= b.0
                < self.stores().request_slot_holders().len() && a != b,
            self.open_from(e, a.0) <= a.1 < self.stores().store(e).list(a.0).len() && 0 <= b.1
                < self.stores().store(e).list(b.0).len(),
        ensures
            0 <= self.open_from(e, a.0) && self.stores().store(e).list(a.0)[a.1]
                != self.stores().store(e).list(b.0)[b.1],
    {
        let (st, request_slot_holders) = (self.stores.store(e), self.stores.request_slot_holders());
        self.stores.lemma_request_slot(e, a.0);
        self.stores.lemma_request_slot(e, b.0);
        self.stores.lemma_numbers();
        assert(self.cells_right(e, a.0));
        let (s, t) = (request_slot_holders[a.0]->0, request_slot_holders[b.0]->0);
        assert(request_slot_holders[a.0] is Some && request_slot_holders[b.0] is Some);
        lemma_own(st.pool(), s.holder_id, st.list(a.0), s.first_open_pages[e], a.1);
        if a.0 == b.0 {
            reveal(holds_pages);
        } else {
            reveal(holder_ids_distinct);
            lemma_holds(st.pool(), t.holder_id, st.list(b.0), t.first_open_pages[e], b.1);
            // A page that is one request slot's own is held by nobody else.
            assert(!(PageOwner::SoleWriter { holder: s.holder_id }).holders().contains(
                t.holder_id,
            ));
        }
    }

    /// A copy in flight for the request slot still holds what it held: the new page comes after
    /// those.
    pub(super) proof fn lemma_grown_way(self, now: RequestSlotPages, e: int, q: int)
        requires
            self.inv() && now == (RequestSlotPages {
                stores: now.stores,
                numbers: now.numbers,
                ..self
            }) && now.stores.request_slot_holders() == self.stores.request_slot_holders()
                && now.stores.count() == self.stores.count() && now.stores.units()
                == self.stores.units(),
            0 <= e < self.stores.count() && 0 <= q < self.stores.request_slot_holders().len(),
            forall|d: int|
                0 <= d < self.stores.count() && d != e ==> #[trigger] now.stores.store(d)
                    == self.stores.store(d),
            self.stores.store(e).list(q).is_prefix_of(now.stores.store(e).list(q)),
        ensures
            now.copy_holds_kept(self, q, None),
    {
        assert(self.transfers_right(self.transfers@[q], q));
        assert forall|d: int, p: u32, alone: bool|
            0 <= d < self.stores().count() && #[trigger] self.has_page(
                d,
                q,
                p,
                alone,
            ) implies now.has_page(d, q, p, alone) by {
            let i = choose|i: int|
                0 <= i < self.stores().store(d).list(q).len() && #[trigger] self.stores().store(
                    d,
                ).list(q)[i] == p && (alone ==> self.open_from(d, q) <= i);
            assert(now.stores().store(d).list(q)[i] == p);
            assert(alone ==> now.open_from(d, q) == self.open_from(d, q));
        }
    }

    /// After such a page was added every request slot's cells are right: the page was in nobody's
    /// list.
    pub(super) proof fn lemma_grown(
        self,
        now: RequestSlotPages,
        e: int,
        q: int,
        u: u32,
        d: int,
        x: int,
    )
        requires
            self.inv() && now.stores.inv() && now.stores.unchanged_except(self.stores, q)
                && now.stores.request_slot_holders() == self.stores.request_slot_holders(),
            now.sizes == self.sizes && now.chains == self.chains && now.good == self.good
                && now.backs == self.backs && now.ran == self.ran && now.ends == self.ends
                && now.log@ == self.log@.emptied(of_page(e, u)),
            0 <= e < self.stores.count() && 0 <= q < self.stores.request_slot_holders().len()
                && self.stores.request_slot_holders()[q] is Some,
            forall|g: int|
                0 <= g < self.stores.count() && g != e ==> #[trigger] now.stores.store(g)
                    == self.stores.store(g),
            now.stores.store(e).list(q) == self.stores.store(e).list(q).push(u),
            forall|g: int|
                0 <= g < self.stores.count() ==> (#[trigger] now.stores.store(g)).first(q)
                    == self.stores.store(g).first(q),
            0 <= d < self.stores.count() && 0 <= x < self.stores.request_slot_holders().len(),
        ensures
            now.cells_right(d, x),
    {
        assert(self.cells_right(d, x));
        reveal(Stores::slots_unchanged_except);
        if self.stores.request_slot_holders()[x] is Some && 0 < self.sizes@[d] && !self.out(x) {
            let (size, list, held) = (
                self.sizes@[d] as int,
                self.stores.store(d).list(x),
                self.log@.held,
            );
            // The steps from the first page of the list on.
            let chain = self.chains@[x].skip(self.first(d, x) * size);
            let done = self.filled(d, x) - self.first(d, x) * size;
            if d != e {
                lemma_page_emptied(held, u, e, PagedChain { g: d, size, list, chain, done });
            } else {
                let more = now.stores.store(e).list(q);
                now.stores.lemma_request_slot(e, q);
                now.stores.lemma_request_slot(e, x);
                now.stores.lemma_numbers();
                reveal(holder_ids_distinct);
                reveal(holds_pages);
                if x == q {
                    assert(!list.contains(u)) by {
                        if list.contains(u) {
                            let i = choose|i: int| 0 <= i < list.len() && list[i] == u;
                            assert(more[i] == more[list.len() as int]);
                        }
                    }
                    lemma_page_added(held, u, e, size, list, chain, done);
                } else {
                    assert(!list.contains(u)) by {
                        if list.contains(u) {
                            let i = choose|i: int| 0 <= i < list.len() && list[i] == u;
                            self.lemma_open_inside(e, q);
                            let pool = now.stores.store(e).pool();
                            assert(more[self.stores.store(e).list(q).len() as int] == u);
                            assert(pool.owner(u as int) == (PageOwner::SoleWriter {
                                holder: now.stores.request_slot_holders()[q]->0.holder_id,
                            }));
                            assert(now.stores.store(e).list(x) == list);
                            assert(pool.owner(list[i] as int).holders().contains(
                                now.stores.request_slot_holders()[x]->0.holder_id,
                            ));
                        }
                    }
                    lemma_page_emptied(held, u, e, PagedChain { g: e, size, list, chain, done });
                }
            }
        }
    }

    /// The page that is added to a request slot was not in the prefix cache.
    pub(super) proof fn lemma_new_page(self, now: RequestSlotPages, e: int, q: int, u: u32)
        requires
            self.inv() && now.stores.inv() && now.stores.request_slot_holders()
                == self.stores.request_slot_holders() && stays_cached(self.stores, now.stores),
            0 <= e < self.stores.count() && 0 <= q < self.stores.request_slot_holders().len()
                && self.stores.request_slot_holders()[q] is Some && now.stores.store(e).list(q)
                == self.stores.store(e).list(q).push(u),
        ensures
            u < self.stores.store(e).pool().pages() && !self.stores.store(e).pool().owner(
                u as int,
            ).holders().contains(cache_holder()),
    {
        let (n, who) = (
            self.stores.store(e).list(q).len() as int,
            self.stores.request_slot_holders()[q]->0.holder_id,
        );
        let (a, b) = (self.stores.store(e).pool(), now.stores.store(e).pool());
        assert(now.stores.count() == self.stores.count()) by {
            reveal(stays_cached);
        }
        self.stores.lemma_request_slot(e, q);
        now.stores.lemma_request_slot(e, q);
        now.stores.lemma_numbers();
        reveal(holds_pages);
        reveal(holder_ids_distinct);
        assert(now.stores.store(e).list(q)[n] == u);
        assert(b.owner(u as int) == (PageOwner::SoleWriter { holder: who }) && who >= 0);
        assert(!b.owner(u as int).holders().contains(cache_holder()));
        reveal(stays_cached);
        reveal(holder_unaffected);
        assert(holder_unaffected(a, b, cache_holder()));
    }

    /// The open page is one of the list, or the one after its last.
    pub(super) proof fn lemma_open_inside(self, e: int, q: int)
        requires
            self.inv() && 0 <= e < self.stores.count() && 0 <= q
                < self.stores.request_slot_holders().len()
                && self.stores.request_slot_holders()[q] is Some && 0 < self.sizes@[e],
        ensures
            self.stores.request_slot_holders()[q]->0.first_open_pages[e] <= self.stores.store(
                e,
            ).list(q).len(),
    {
        self.stores.lemma_request_slot(e, q);
    }
}

} // verus!
