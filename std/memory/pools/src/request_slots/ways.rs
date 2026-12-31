//! **What the prefix cache holds, over all stores** (`pools_right`): in each store the pages of its
//! tree and no others.
//!
//! A request that finds tokens in the tree begins after the pages found, its way
//! ([`Stores::begin_all`]), and pages that left the tree leave the pools
//! ([`Stores::release_evicted_from_store`]). A page comes in by [`Stores::offer`], and
//! `lemma_offered` says what the tree has to take in then.
use super::*;
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use crate::cached::{pool_right, rooted, states_right, cache_after_eviction as left, CachedPage};
use crate::cached::{release_evicted_pages, release_evicted_states, CachedPages, EvictedPage};

verus! {

/// **The prefix cache holds the pages of its tree in each store that `c` names, and no others.**
/// `c`: one tree for each store, the first store first. Stores of which steps read only the last
/// positions may follow, and the tree does not have their pages.
#[verifier::opaque]
pub open spec fn pools_right(s: Stores, c: Seq<CachedPages>) -> bool {
    &&& c.len() <= s.count()
    &&& forall|e: int| 0 <= e < c.len() ==> pool_right(#[trigger] s.store(e).pool(), c[e])
}

/// **In the first `n` stores no page ever left the front of a list**: place `i` of a list is page
/// `i` of its token sequence.
#[verifier::opaque]
pub open spec fn no_front_released(s: Stores, n: int) -> bool {
    forall|e: int, q: int|
        0 <= e < n && 0 <= q < s.request_slot_holders().len() ==> #[trigger] s.store(e).first(q)
            == 0
}

/// A move of request slot `q` that keeps its own fronts keeps all.
pub proof fn lemma_fronts_stay(was: Stores, now: Stores, n: int, q: int)
    requires
        no_front_released(was, n) && now.unchanged_except(was, q) && n <= was.count(),
        0 <= q < was.request_slot_holders().len() ==> forall|e: int|
            0 <= e < n ==> (#[trigger] now.store(e)).first(q) == was.store(e).first(q),
    ensures
        no_front_released(now, n),
{
    reveal(Stores::slots_unchanged_except);
    reveal(Stores::pass_positions_stay);
    reveal(no_front_released);
    assert forall|e: int, x: int|
        0 <= e < n && 0 <= x < now.request_slot_holders().len() implies #[trigger] now.store(
        e,
    ).first(x) == 0 by {
        assert(was.store(e).first(x) == 0);
    }
}

/// If the cache's pages stay in each of two moves, they stay in both together.
pub proof fn lemma_cached_twice(a: Stores, b: Stores, c: Stores)
    requires
        stays_cached(a, b) && stays_cached(b, c),
    ensures
        stays_cached(a, c),
{
    reveal(stays_cached);
    reveal(holder_unaffected);
    assert forall|e: int| 0 <= e < a.count() implies holder_unaffected(
        a.store(e).pool(),
        (#[trigger] c.store(e)).pool(),
        cache_holder(),
    ) by {
        assert(holder_unaffected(a.store(e).pool(), b.store(e).pool(), cache_holder()));
        assert(holder_unaffected(b.store(e).pool(), c.store(e).pool(), cache_holder()));
    }
}

/// **New stores and an empty tree**: the cache holds nothing. `n`: how many stores the tree has
/// pages in.
pub proof fn lemma_pools_start(s: Stores, n: nat)
    requires
        n <= s.count(),
        forall|e: int, p: int|
            0 <= e < s.count() && 0 <= p < s.store(e).pool().pages() ==> #[trigger] s.store(
                e,
            ).pool().owner(p) is Free,
    ensures
        pools_right(s, Seq::new(n, |e: int| Map::<int, CachedPage>::empty())),
{
    reveal(pools_right);
    reveal(pool_right);
    reveal(rooted);
}

/// The same pages are the cache's in both.
proof fn lemma_same_cached(a: PagePool, b: PagePool, c: CachedPages)
    requires
        pool_right(a, c) && holder_unaffected(a, b, cache_holder()),
    ensures
        pool_right(b, c),
{
    reveal(holder_unaffected);
    reveal(pool_right);
}

/// **A move that leaves the cache's pages alone keeps the tie**, which is every move of a request
/// slot, and a record that is over. A launch changes no owner at all.
pub proof fn lemma_pools_stay(was: Stores, now: Stores, c: Seq<CachedPages>)
    requires
        pools_right(was, c),
        stays_cached(was, now) || (now.count() == was.count() && forall|e: int, p: int|
            0 <= e < was.count() && 0 <= p < was.store(e).pool().pages() ==> #[trigger] now.store(
                e,
            ).pool().owner(p) == was.store(e).pool().owner(p)),
        forall|e: int|
            0 <= e < was.count() ==> (#[trigger] now.store(e)).pool().pages() == was.store(
                e,
            ).pool().pages(),
    ensures
        pools_right(now, c),
{
    reveal(pools_right);
    reveal(stays_cached);
    reveal(holder_unaffected);
    assert forall|e: int| 0 <= e < c.len() implies pool_right(
        #[trigger] now.store(e).pool(),
        c[e],
    ) by {
        assert(pool_right(was.store(e).pool(), c[e]));
        assert(holder_unaffected(was.store(e).pool(), now.store(e).pool(), cache_holder()));
        lemma_same_cached(was.store(e).pool(), now.store(e).pool(), c[e]);
    }
}

/// **An offered page is the tree's from now on**, if the tree takes it in after the page before it.
pub proof fn lemma_offered(a: PagePool, b: PagePool, c: CachedPages, p: int, page: CachedPage)
    requires
        pool_right(a, c) && b.unchanged_except(a, p) && 0 <= p < a.pages(),
        b.owner(p).holders().contains(cache_holder()),
        page.parent_page matches Some(q) ==> c.contains_key(q),
    ensures
        pool_right(b, c.insert(p, page)),
{
    reveal(PagePool::unchanged_except);
    reveal(Stores::slots_unchanged_except);
    reveal(Stores::pass_positions_stay);
    reveal(holder_ids_distinct);
    reveal(holds_no_pages);
    reveal(names);
    reveal(holder_id_unused);
    reveal(moves_on);
    reveal(pass_positions_stay);
    reveal(pool_right);
    reveal(rooted);
    let d = c.insert(p, page);
    assert forall|x: int| 0 <= x < b.pages() implies #[trigger] b.owner(x).holders().contains(
        cache_holder(),
    ) == d.contains_key(x) by {
        if x != p {
            assert(b.owner(x) == a.owner(x));
        }
    }
}

impl RequestSlotStore {
    /// The pages `gone` left the tree of this store.
    fn tell(
        &mut self,
        gone: &[EvictedPage],
        Ghost(a): Ghost<CachedPages>,
        Ghost(b): Ghost<CachedPages>,
        Ghost(request_slot_holders): Ghost<Seq<Option<RequestSlotHolder>>>,
        Ghost(e): Ghost<int>,
    )
        requires
            old(self).right(request_slot_holders, e) && holder_ids_distinct(request_slot_holders)
                && pool_right(old(self).pool(), a) && left(a, b, gone@),
        ensures
            final(self).right(request_slot_holders, e) && pool_right(final(self).pool(), b),
            final(self).pool().last_launched_invocation() == old(
                self,
            ).pool().last_launched_invocation() && final(self).pool().last_finished_invocation()
                == old(self).pool().last_finished_invocation(),
            forall|q: int|
                0 <= q < request_slot_holders.len() ==> #[trigger] final(self).list(q) == old(
                    self,
                ).list(q),
            final(self).firsts() == old(self).firsts(),
            rises(old(self).pool(), final(self).pool()),
            forall|p: int|
                0 <= p < old(self).pool().pages() && old(self).pool().owner(p) is SoleWriter
                    ==> #[trigger] final(self).pool().owner(p) == old(self).pool().owner(p),
    {
        proof {
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(left);
            reveal(names);
            reveal(holder_id_unused);
            reveal(moves_on);
            reveal(pass_positions_stay);
            reveal(holder_unaffected);
        }
        let ghost was = *self;
        proof {
            reveal(RequestSlotStore::right);
        }
        release_evicted_pages(&mut self.pages, gone, Ghost(a), Ghost(b));
        proof {
            assert forall|x: int|
                0 <= x < request_slot_holders.len()
                    && request_slot_holders[x] is Some implies holder_unaffected(
                was.pages,
                self.pages,
                (#[trigger] request_slot_holders[x])->0.holder_id,
            ) by {
                assert(request_slot_holders[x]->0.holder_id >= 0);
            }
            self.lemma_reaches(was, request_slot_holders, e, -1);
            assert forall|q: int|
                0 <= q < request_slot_holders.len() implies #[trigger] self.request_slot_pages_ok(
                request_slot_holders,
                e,
                q,
            ) by {
                assert(was.request_slot_pages_ok(request_slot_holders, e, q));
                if let Some(s) = request_slot_holders[q] {
                    assert(holder_unaffected(was.pages, self.pages, s.holder_id));
                    lemma_others(
                        was.pages,
                        self.pages,
                        s.holder_id,
                        was.list(q),
                        s.first_open_pages[e],
                    );
                }
            }
            assert forall|h: int|
                h >= 0 && holder_id_unused(
                    request_slot_holders,
                    h,
                ) implies #[trigger] holds_no_pages(self.pages, h) by {
                assert(holds_no_pages(was.pages, h));
                assert(holder_unaffected(was.pages, self.pages, h));
            }
            assert forall|p: int|
                0 <= p < was.pool().pages() && was.pool().owner(
                    p,
                ) is SoleWriter implies #[trigger] self.pool().owner(p) == was.pool().owner(p) by {
                was.pages.lemma_row_holder(p);
                assert(holder_unaffected(was.pages, self.pages, was.pool().owner(p)->holder));
            }
        }
    }
}

impl Stores {
    /// **The pages `gone` left the tree of store `e`**: the pool no longer holds them for the
    /// cache. Requests that read one go on, and nobody's list moved.
    pub fn release_evicted_from_store(
        &mut self,
        e: usize,
        gone: &[EvictedPage],
        Ghost(a): Ghost<CachedPages>,
        Ghost(b): Ghost<CachedPages>,
    )
        requires
            old(self).inv() && e < old(self).count(),
            pool_right(old(self).store(e as int).pool(), a) && left(a, b, gone@),
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), -1)
                && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).marks() == old(self).marks() && final(self).units() == old(
                self,
            ).units(),
            pool_right(final(self).store(e as int).pool(), b),
            forall|x: int|
                0 <= x < old(self).count() && x != e ==> #[trigger] final(self).store(x) == old(
                    self,
                ).store(x),
    {
        proof {
            reveal(PagePool::unchanged_except);
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(left);
            reveal(names);
            reveal(holder_id_unused);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost was = *self;
        assert(was.store_right(was.request_slot_holders@, e as int));
        self.stores[e].tell(
            gone,
            Ghost(a),
            Ghost(b),
            Ghost(was.request_slot_holders@),
            Ghost(e as int),
        );
        proof {
            assert forall|x: int| 0 <= x < self.stores@.len() implies #[trigger] self.store_right(
                self.request_slot_holders@,
                x,
            ) by {
                assert(was.store_right(was.request_slot_holders@, x));
            }
            self.lemma_marks_stay(was);
        }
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
            final(self).inv() && final(self).unchanged_except(*old(self), -1)
                && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).marks() == old(self).marks() && final(self).next() == old(
                self,
            ).next(),
            forall|x: int|
                0 <= x < old(self).count() ==> #[trigger] final(self).store(x) == old(self).store(
                    x,
                ),
            units_stand(old(self).units(), final(self).units(), -1),
            final(self).units() matches Some(u) ==> states_right(u, b) && forall|p: int| #[trigger]
                a.contains_key(p) && !b.contains_key(p) ==> (a[p].state_step matches Some(s)
                    ==> !u.offers(s)),
    {
        proof {
            reveal(PagePool::unchanged_except);
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(left);
            reveal(names);
            reveal(holder_id_unused);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost was = *self;
        if let Some(u) = &mut self.units {
            release_evicted_states(u, gone, Ghost(a), Ghost(b));
        }
        proof {
            self.lemma_units_moved(was, -1);
        }
    }

    /// Request slot `q` has just the pages `way` in store `e`, and none of them is open.
    // verus-lint: allow(no-new-open-spec): one request slot in one store
    pub open spec fn holds_exactly_closed_pages(self, e: int, q: int, way: Seq<u32>) -> bool {
        self.store(e).list(q) == way && self.request_slot_holders()[q] is Some
            && self.request_slot_holders()[q]->0.first_open_pages[e] == way.len()
    }

    /// In store `e` request slot `q` has the pages that it had, and as many of them are open.
    // verus-lint: allow(no-new-open-spec): two equalities of one request slot
    pub open spec fn untouched(self, was: Stores, e: int, q: int) -> bool {
        self.store(e).list(q) == was.store(e).list(q)
            && self.request_slot_holders()[q]->0.first_open_pages[e]
            == was.request_slot_holders()[q]->0.first_open_pages[e]
    }

    /// Only request slot `q` moved, it is the same request's, and the cache holds what it held.
    #[verifier::opaque]
    pub open spec fn only_slot_started(self, was: Stores, q: int, c: Seq<CachedPages>) -> bool {
        &&& self.inv() && pools_right(self, c) && self.unchanged_except(was, q) && stays_cached(
            was,
            self,
        )
        &&& self.marks() == was.marks() && self.units() == was.units()
        &&& self.request_slot_holders()[q] is Some && self.request_slot_holders()[q]->0.holder_id
            == was.request_slot_holders()[q]->0.holder_id
            && self.request_slot_holders()[q]->0.first_open_pages.len()
            == was.request_slot_holders()[q]->0.first_open_pages.len()
        &&& forall|e: int|
            0 <= e < was.count() ==> (#[trigger] self.store(e)).first(q) == was.store(e).first(q)
    }

    /// **The request of request slot `q`, which has no page yet, begins after what the tree
    /// found.** `ways` has the pages of each store, the first store first, and they become the
    /// request slot's lists. `false`: one of them has more holders than can be counted. Then the
    /// request slot has some of the pages and has to be left.
    pub fn begin_all(
        &mut self,
        q: usize,
        ways: &Ragged<u32>,
        Ghost(c): Ghost<Seq<CachedPages>>,
    ) -> (ok: bool)
        requires
            old(self).inv() && pools_right(*old(self), c),
            q < old(self).request_slot_holders().len() && old(
                self,
            ).request_slot_holders()[q as int] is Some,
            ways@.len() == c.len() && old(
                self,
            ).request_slot_holders()[q as int]->0.first_open_pages.len() == old(self).count(),
            forall|e: int|
                0 <= e < ways@.len() ==> #[trigger] old(self).holds_exactly_closed_pages(
                    e,
                    q as int,
                    Seq::empty(),
                ),
            forall|e: int| 0 <= e < ways@.len() ==> cached_path_ok(#[trigger] ways@[e], c[e]),
        ensures
            final(self).inv() && pools_right(*final(self), c) && final(self).unchanged_except(
                *old(self),
                q as int,
            ),
            final(self).marks() == old(self).marks() && final(self).units() == old(self).units()
                && stays_cached(*old(self), *final(self)),
            forall|e: int|
                ways@.len() <= e < old(self).count() ==> #[trigger] final(self).untouched(
                    *old(self),
                    e,
                    q as int,
                ),
            final(self).request_slot_holders()[q as int] is Some
                && final(self).request_slot_holders()[q as int]->0.holder_id == old(
                self,
            ).request_slot_holders()[q as int]->0.holder_id
                && final(self).request_slot_holders()[q as int]->0.first_open_pages.len() == old(
                self,
            ).count(),
            ok ==> forall|e: int|
                0 <= e < ways@.len() ==> #[trigger] final(self).holds_exactly_closed_pages(
                    e,
                    q as int,
                    ways@[e],
                ),
            forall|e: int|
                0 <= e < old(self).count() ==> (#[trigger] final(self).store(e)).first(q as int)
                    == old(self).store(e).first(q as int),
    {
        proof {
            reveal(Stores::only_slot_started);
        }
        proof {
            reveal(PagePool::unchanged_except);
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
            reveal(holder_id_unused);
            reveal(pools_right);
            reveal(moves_on);
            reveal(pass_positions_stay);
            reveal(cached_path_ok);
        }
        let ghost was = *self;
        let mut e: usize = 0;
        proof {
            reveal(stays_cached);
            reveal(holder_unaffected);
        }
        while e < ways.rows()
            invariant
                was == *old(self) && was.inv(),
                e <= ways@.len() == c.len() <= was.count() && q < was.request_slot_holders().len(),
                was.request_slot_holders()[q as int]->0.first_open_pages.len() == was.count(),
                self.only_slot_started(was, q as int, c),
                forall|x: int| 0 <= x < ways@.len() ==> cached_path_ok(#[trigger] ways@[x], c[x]),
                forall|x: int|
                    0 <= x < e ==> #[trigger] self.holds_exactly_closed_pages(
                        x,
                        q as int,
                        ways@[x],
                    ),
                forall|x: int|
                    e <= x < ways@.len() ==> #[trigger] self.holds_exactly_closed_pages(
                        x,
                        q as int,
                        Seq::empty(),
                    ),
                forall|x: int| e <= x < was.count() ==> #[trigger] self.untouched(was, x, q as int),
            decreases ways@.len() - e,
        {
            proof {
                reveal(Stores::only_slot_started);
            }
            proof {
                reveal(PagePool::unchanged_except);
                reveal(Stores::slots_unchanged_except);
                reveal(Stores::pass_positions_stay);
                reveal(holder_ids_distinct);
                reveal(holds_no_pages);
                reveal(names);
                reveal(holder_id_unused);
                reveal(pools_right);
                reveal(moves_on);
                reveal(pass_positions_stay);
                reveal(cached_path_ok);
            }
            let ghost before = *self;
            let ok = self.begin_in(e, q, ways.row(e), Ghost(c));
            proof {
                lemma_but_twice(was, before, *self, q as int, q as int);
                lemma_cached_twice(was, before, *self);
                assert forall|x: int| e < x < was.count() implies #[trigger] self.untouched(
                    was,
                    x,
                    q as int,
                ) by {
                    assert(before.untouched(was, x, q as int) && self.untouched(
                        before,
                        x,
                        q as int,
                    ));
                }
                assert forall|x: int| 0 <= x < e implies #[trigger] self.holds_exactly_closed_pages(
                    x,
                    q as int,
                    ways@[x],
                ) by {
                    assert(before.holds_exactly_closed_pages(x, q as int, ways@[x])
                        && self.untouched(before, x, q as int));
                }
                assert forall|x: int|
                    e < x < ways@.len() implies #[trigger] self.holds_exactly_closed_pages(
                    x,
                    q as int,
                    Seq::empty(),
                ) by {
                    assert(before.holds_exactly_closed_pages(x, q as int, Seq::empty())
                        && self.untouched(before, x, q as int));
                }
            }
            if !ok {
                return false;
            }
            e += 1;
        }
        true
    }

    /// **The pages `way` of store `e` become request slot `q`'s**, which had none there.
    pub fn begin_in(
        &mut self,
        e: usize,
        q: usize,
        way: &[u32],
        Ghost(c): Ghost<Seq<CachedPages>>,
    ) -> (ok: bool)
        requires
            old(self).inv() && pools_right(*old(self), c) && e < c.len(),
            q < old(self).request_slot_holders().len() && old(
                self,
            ).request_slot_holders()[q as int] is Some && old(
                self,
            ).request_slot_holders()[q as int]->0.first_open_pages.len() == old(self).count(),
            old(self).holds_exactly_closed_pages(e as int, q as int, Seq::empty())
                && cached_path_ok(way@, c[e as int]),
        ensures
            final(self).inv() && pools_right(*final(self), c) && final(self).unchanged_except(
                *old(self),
                q as int,
            ) && stays_cached(*old(self), *final(self)),
            final(self).marks() == old(self).marks() && final(self).units() == old(self).units(),
            final(self).only_slot_started(*old(self), q as int, c),
            ok ==> final(self).holds_exactly_closed_pages(e as int, q as int, way@),
            forall|x: int|
                0 <= x < old(self).count() && x != e ==> #[trigger] final(self).untouched(
                    *old(self),
                    x,
                    q as int,
                ),
    {
        proof {
            reveal(Stores::only_slot_started);
        }
        proof {
            reveal(PagePool::unchanged_except);
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
            reveal(holder_id_unused);
            reveal(pools_right);
            reveal(moves_on);
            reveal(pass_positions_stay);
            reveal(holder_unaffected);
            reveal(cached_path_ok);
        }
        let ghost was = *self;
        let mut i: usize = 0;
        proof {
            reveal(stays_cached);
        }
        assert(way@.take(0) =~= Seq::empty());
        while i < way.len()
            invariant
                was == *old(self) && e < c.len() <= was.count() && q
                    < was.request_slot_holders().len()
                    && was.request_slot_holders()[q as int]->0.first_open_pages.len()
                    == was.count(),
                i <= way@.len() && cached_path_ok(way@, c[e as int]),
                self.only_slot_started(was, q as int, c),
                self.holds_exactly_closed_pages(e as int, q as int, way@.take(i as int)),
                forall|x: int|
                    0 <= x < was.count() && x != e ==> #[trigger] self.untouched(was, x, q as int),
            decreases way@.len() - i,
        {
            proof {
                reveal(Stores::only_slot_started);
            }
            proof {
                reveal(PagePool::unchanged_except);
                reveal(Stores::slots_unchanged_except);
                reveal(Stores::pass_positions_stay);
                reveal(holder_ids_distinct);
                reveal(holds_no_pages);
                reveal(names);
                reveal(holder_id_unused);
                reveal(pools_right);
                reveal(moves_on);
                reveal(pass_positions_stay);
                reveal(holder_unaffected);
                reveal(cached_path_ok);
            }
            let ghost before = *self;
            let p = way[i];
            proof {
                self.lemma_may_begin(e as int, q as int, way@, i as int, c[e as int]);
            }
            let ok = self.begin(e, q, p);
            proof {
                lemma_but_twice(
                    was,
                    before,
                    *self,
                    q as int,
                    if ok {
                        q as int
                    } else {
                        -1
                    },
                );
                reveal(stays_cached);
                assert(stays_cached(before, *self));
                lemma_cached_twice(was, before, *self);
                assert forall|x: int| 0 <= x < c.len() implies pool_right(
                    #[trigger] self.store(x).pool(),
                    c[x],
                ) by {
                    lemma_same_cached(before.store(x).pool(), self.store(x).pool(), c[x]);
                }
                assert forall|x: int|
                    0 <= x < was.count() && x != e implies #[trigger] self.untouched(
                    was,
                    x,
                    q as int,
                ) by {
                    assert(before.untouched(was, x, q as int));
                    assert(ok ==> self.store(x) == before.store(x));
                    assert(!ok ==> self.store(x).list(q as int) == before.store(x).list(q as int));
                }
            }
            if !ok {
                return false;
            }
            assert(way@.take(i as int).push(p) =~= way@.take(i + 1));
            i += 1;
        }
        assert(way@.take(i as int) =~= way@);
        true
    }

    /// Page `i` of a way may join the pages of the request slot that has the ones before it.
    proof fn lemma_may_begin(self, e: int, q: int, way: Seq<u32>, i: int, c: CachedPages)
        requires
            self.inv() && 0 <= e < self.count() && 0 <= q < self.request_slot_holders().len()
                && self.request_slot_holders()[q] is Some,
            pool_right(self.store(e).pool(), c) && cached_path_ok(way, c),
            0 <= i < way.len() && self.store(e).list(q) == way.take(i),
        ensures
            way[i] < self.store(e).pool().pages(),
            self.store(e).pool().owner(way[i] as int) is SharedPage && self.store(e).pool().owner(
                way[i] as int,
            ).holders().contains(cache_holder()),
            !self.store(e).pool().owner(way[i] as int).holders().contains(
                self.request_slot_holders()[q]->0.holder_id,
            ),
    {
        reveal(PagePool::unchanged_except);
        reveal(Stores::slots_unchanged_except);
        reveal(Stores::pass_positions_stay);
        reveal(holder_ids_distinct);
        reveal(holds_no_pages);
        reveal(names);
        reveal(holder_id_unused);
        reveal(moves_on);
        reveal(pass_positions_stay);
        reveal(cached_path_ok);
        let (pool, p) = (self.store(e).pool(), way[i] as int);
        self.lemma_records();
        self.lemma_request_slot(e, q);
        assert(c.contains_key(way[i] as int));
        assert(0 <= p < pool.pages() && pool.owner(p).holders().contains(cache_holder())) by {
            reveal(pool_right);
        }
        pool.lemma_cached_kept(p);
        if pool.owner(p).holders().contains(self.request_slot_holders()[q]->0.holder_id) {
            reveal(holds_pages);
            assert(names(way.take(i), p));
            let j = choose|j: int| 0 <= j < i && #[trigger] way.take(i)[j] == p;
            assert(way[j] == way[i]);
        }
    }
}

/// The pages of a way in one store are pages of the tree, none of them twice.
#[verifier::opaque]
pub open spec fn cached_path_ok(way: Seq<u32>, c: CachedPages) -> bool {
    way.no_duplicates() && forall|i: int|
        0 <= i < way.len() ==> c.contains_key(#[trigger] way[i] as int)
}

/// If nothing moved, no request slot did.
pub proof fn lemma_but_itself(a: Stores)
    ensures
        a.unchanged_except(a, -1),
{
    reveal(Stores::slots_unchanged_except);
    reveal(Stores::pass_positions_stay);
    reveal(moves_on);
    reveal(pass_positions_stay);
}

/// Only request slot `q` moved in a first move, and only it or none in a second one.
pub proof fn lemma_but_twice(a: Stores, b: Stores, c: Stores, q: int, r: int)
    requires
        b.unchanged_except(a, q) && c.unchanged_except(b, r) && (r == q || r == -1),
    ensures
        c.unchanged_except(a, q),
{
    reveal(PagePool::unchanged_except);
    reveal(Stores::slots_unchanged_except);
    reveal(Stores::pass_positions_stay);
    reveal(holder_ids_distinct);
    reveal(holds_no_pages);
    reveal(names);
    reveal(holder_id_unused);
    reveal(moves_on);
    reveal(pass_positions_stay);
    assert forall|x: int|
        0 <= x < a.request_slot_holders().len() && x
            != q implies #[trigger] c.request_slot_holders()[x] == a.request_slot_holders()[x] by {
        assert(b.request_slot_holders()[x] == a.request_slot_holders()[x]);
    }
    assert forall|e: int, x: int|
        0 <= e < a.count() && 0 <= x < a.request_slot_holders().len() && x
            != q implies #[trigger] c.store(e).list(x) == a.store(e).list(x) by {
        assert(b.store(e).list(x) == a.store(e).list(x));
    }
    assert forall|e: int, x: int|
        0 <= e < a.count() && 0 <= x < a.request_slot_holders().len() && x
            != q implies #[trigger] c.store(e).first(x) == a.store(e).first(x) by {
        assert(b.store(e).first(x) == a.store(e).first(x));
    }
    assert forall|e: int| 0 <= e < a.count() implies rises(
        a.store(e).pool(),
        (#[trigger] c.store(e)).pool(),
    ) by {
        assert(rises(a.store(e).pool(), b.store(e).pool()) && rises(
            b.store(e).pool(),
            c.store(e).pool(),
        ));
        let (f, g, h) = (a.store(e).pool(), b.store(e).pool(), c.store(e).pool());
        assert forall|p: int| 0 <= p < f.pages() implies f.used(p) <= #[trigger] h.used(p) by {
            assert(f.used(p) <= g.used(p));
        }
        assert forall|p: int| 0 <= p < f.pages() implies f.last_write_of(p)
            <= #[trigger] h.last_write_of(p) by {
            assert(f.last_write_of(p) <= g.last_write_of(p));
        }
        assert forall|p: int|
            0 <= p < f.pages() && #[trigger] h.owner(p) is SoleWriter implies f.owner(p) == h.owner(
            p,
        ) || f.used(p) <= h.last_finished_invocation() by {
            assert(f.used(p) <= g.used(p));
            assert(g.owner(p) == h.owner(p) || g.used(p) <= h.last_finished_invocation());
        }
    }
}

} // verus!
