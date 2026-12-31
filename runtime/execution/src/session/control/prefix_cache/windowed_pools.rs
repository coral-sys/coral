//! **The table of the windowed pages and the page pools agree** (`windowed_pools`): the cache holds
//! a page of a windowed store exactly if the table lists it for a mark ([`WindowedPages`]). Each of
//! these calls changes both together: [`adopt_windowed_pages`] gives a mark its pages, [`let_go`]
//! takes them away, and [`thin`] takes pages from marks until enough are free.
use super::windowed_pages::WindowedPages;
#[cfg(verus_keep_ghost)]
use super::windowed_pages::alone;
use coral_memory_pools::cached::EvictedPage;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::cached::{
    is_evicted, is_subset_unchanged, pool_right, rooted, cache_after_eviction, CachedPages,
};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::held::{lemma_holds, rises};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::pool::cache_holder;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::marked_page_shared;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::ways::{lemma_but_itself, lemma_but_twice, lemma_offered};
use coral_memory_pools::request_slots::{PageToOffer, Stores};
use vstd::prelude::*;

verus! {

/// **The cache holds the pages of the table and no others**, in the stores after the first `full`.
#[verifier::opaque]
pub open spec fn windowed_pools(t: WindowedPages, s: Stores, full: int) -> bool {
    s.count() == full + t.stores() && forall|i: int|
        0 <= i < t.stores() ==> pool_right(s.store(full + i).pool(), #[trigger] t.cached(i))
}

/// No request slot, no mark and no recurrent state changed, and neither did the first `full`
/// stores.
#[verifier::opaque]
pub open spec fn only_windowed_stores(was: Stores, now: Stores, full: int) -> bool {
    &&& now.inv() && now.unchanged_except(was, -1) && now.request_slot_holders()
        == was.request_slot_holders() && now.marks() == was.marks() && now.units() == was.units()
    &&& forall|e: int| 0 <= e < full ==> #[trigger] now.store(e) == was.store(e)
}

/// Reusable buffers, so that no call allocates.
pub struct WindowedScratch {
    pages: Vec<u32>,
    gone: Vec<EvictedPage>,
}

impl WindowedScratch {
    /// Buffers for `stores` windowed stores.
    pub fn new(stores: usize) -> WindowedScratch {
        WindowedScratch { pages: Vec::with_capacity(stores), gone: Vec::with_capacity(1) }
    }
}

/// One page of a windowed store leaves the cache, and no other page depended on it.
proof fn lemma_one_gone(a: CachedPages, g: EvictedPage)
    requires
        a.contains_key(g.page as int) && g.state_step is None,
        forall|p: int| #[trigger] a.contains_key(p) ==> a[p] == alone(),
    ensures
        cache_after_eviction(a, a.remove(g.page as int), seq![g]),
{
    reveal(cache_after_eviction);
    reveal(rooted);
    reveal(is_subset_unchanged);
    reveal(is_evicted);
    let (b, gone) = (a.remove(g.page as int), seq![g]);
    assert(a[g.page as int] == alone());
    assert forall|p: int| #[trigger] a.contains_key(p) && !b.contains_key(p) implies is_evicted(
        gone,
        p,
    ) by {
        assert(gone[0].page == p);
    }
}

/// **Mark `n` loses its pages**, if it has any: the cache releases them in every windowed store.
/// Requests that still read one of them keep it.
pub fn let_go(
    t: &mut WindowedPages,
    s: &mut Stores,
    full: usize,
    n: u32,
    room: &mut WindowedScratch,
)
    requires
        old(t).inv() && old(s).inv() && windowed_pools(*old(t), *old(s), full as int),
    ensures
        final(t).but(old(t), n as int) && final(t).mark_pages(n as int) is None,
        windowed_pools(*final(t), *final(s), full as int) && only_windowed_stores(
            *old(s),
            *final(s),
            full as int,
        ),
{
    proof {
        reveal(only_windowed_stores);
        reveal(WindowedPages::but);
    }
    let ghost (was, first) = (*t, *s);
    proof {
        lemma_but_itself(first);
        reveal(windowed_pools);
        was.lemma_inv();
    }
    if !t.take(n, &mut room.pages) {
        return;
    }
    proof {
        t.lemma_inv();
    }
    let ghost ps = room.pages@;
    let stores = s.stores();
    let mut i: usize = 0;
    while i < room.pages.len()
        invariant
            i <= ps.len() == was.stores() && room.pages@ == ps && was.inv() && first.inv()
                && t.stores() == was.stores() && stores == first.count() == full + was.stores()
                && s.count() == first.count(),
            windowed_pools(was, first, full as int) && only_windowed_stores(first, *s, full as int),
            forall|x: int|
                0 <= x < was.stores() ==> was.cached(x).contains_key(#[trigger] ps[x] as int),
            forall|x: int|
                0 <= x < was.stores() ==> #[trigger] t.cached(x) == was.cached(x).remove(
                    ps[x] as int,
                ),
            forall|x: int|
                0 <= x < i ==> pool_right(s.store(full + x).pool(), #[trigger] t.cached(x)),
            forall|e: int|
                full + i <= e < first.count() ==> #[trigger] s.store(e) == first.store(e),
        decreases ps.len() - i,
    {
        proof {
            reveal(only_windowed_stores);
            reveal(WindowedPages::but);
        }
        let ghost (before, e) = (*s, full + i);
        let g = EvictedPage { page: room.pages[i], state_step: None };
        room.gone.clear();
        room.gone.push(g);
        proof {
            reveal(windowed_pools);
            was.lemma_inv();
            assert(t.cached(i as int) == was.cached(i as int).remove(ps[i as int] as int));
            assert(room.gone@ =~= seq![g]);
            lemma_one_gone(was.cached(i as int), g);
            assert(pool_right(first.store(full + i as int).pool(), was.cached(i as int)));
        }
        s.release_evicted_from_store(
            full + i,
            room.gone.as_slice(),
            Ghost(was.cached(i as int)),
            Ghost(t.cached(i as int)),
        );
        proof {
            lemma_but_twice(first, before, *s, -1, -1);
            assert(s.count() == first.count()) by {
                reveal(Stores::slots_unchanged_except);
            }
            assert forall|x: int| 0 <= x < i + 1 implies pool_right(
                s.store(full + x).pool(),
                #[trigger] t.cached(x),
            ) by {
                if x < i {
                    assert(s.store(full + x) == before.store(full + x));
                }
            }
        }
        i += 1;
    }
    proof {
        reveal(windowed_pools);
    }
}

/// **Mark `n` gets the pages of `m`**, which the pools have just taken for the cache
/// ([`Stores::offer`], or [`Stores::share_restored_page_in`] for a restored page). `was`: the
/// stores before that, when only the request slot held them.
pub fn adopt_windowed_pages(
    t: &mut WindowedPages,
    s: &Stores,
    full: usize,
    n: u32,
    m: PageToOffer,
    room: &mut WindowedScratch,
    Ghost(was): Ghost<Stores>,
)
    requires
        old(t).inv() && was.inv() && s.inv() && windowed_pools(*old(t), was, full as int)
            && s.unchanged_except(was, -1),
        n < old(t).marks() && old(t).mark_pages(n as int) is None,
        m.request_slot < was.request_slot_holders().len()
            && was.request_slot_holders()[m.request_slot as int] is Some,
        forall|e: int| full <= e < was.count() ==> #[trigger] was.slot_alone_holds_marked(m, e),
        forall|e: int|
            full <= e < was.count() ==> marked_page_shared(was.store(e), #[trigger] s.store(e), m),
    ensures
        final(t).but(old(t), n as int) && windowed_pools(*final(t), *s, full as int),
        final(t).mark_pages(n as int) matches Some(ps) && forall|i: int|
            0 <= i < ps.len() ==> #[trigger] ps[i] == s.store(full + i).list(
                m.request_slot as int,
            )[s.page_index_in_list(m, full + i)],
{
    proof {
        reveal(WindowedPages::but);
    }
    let ghost (old_t, q) = (*t, m.request_slot as int);
    let (w, stores) = (t.count(), s.stores());
    proof {
        reveal(windowed_pools);
        reveal(Stores::slots_unchanged_except);
        old_t.lemma_inv();
    }
    room.pages.clear();
    while room.pages.len() < w
        invariant
            *t == old_t && old_t.inv() && was.inv() && s.inv() && windowed_pools(
                old_t,
                was,
                full as int,
            ) && s.unchanged_except(was, -1) && w == old_t.stores(),
            m.request_slot < was.request_slot_holders().len()
                && was.request_slot_holders()[m.request_slot as int] is Some && q == m.request_slot
                && stores == was.count() == full + w,
            forall|e: int| full <= e < was.count() ==> #[trigger] was.slot_alone_holds_marked(m, e),
            forall|e: int|
                full <= e < was.count() ==> marked_page_shared(
                    was.store(e),
                    #[trigger] s.store(e),
                    m,
                ),
            room.pages@.len() <= w,
            forall|i: int|
                0 <= i < room.pages@.len() ==> #[trigger] room.pages@[i] == s.store(full + i).list(
                    q,
                )[s.page_index_in_list(m, full + i)],
            forall|i: int| 0 <= i < room.pages@.len() ==> #[trigger] room.pages@[i] < u32::MAX,
            forall|i: int|
                0 <= i < room.pages@.len() ==> !old_t.cached(i).contains_key(
                    #[trigger] room.pages@[i] as int,
                ),
        decreases w - room.pages@.len(),
    {
        proof {
            reveal(WindowedPages::but);
        }
        let i = room.pages.len();
        let e = full + i;
        proof {
            reveal(windowed_pools);
            reveal(Stores::slots_unchanged_except);
            reveal(pool_right);
            assert(was.slot_alone_holds_marked(m, e as int));
            was.lemma_request_slot(e as int, q);
            was.lemma_records();
            let holder = was.request_slot_holders()[q]->0;
            lemma_holds(
                was.store(e as int).pool(),
                holder.holder_id,
                was.store(e as int).list(q),
                holder.first_open_pages[e as int],
                was.page_index_in_list(m, e as int),
            );
            assert(pool_right(was.store(e as int).pool(), old_t.cached(i as int)));
            assert(s.store(e as int).first(q) == was.store(e as int).first(q) && s.store(
                e as int,
            ).list(q) == was.store(e as int).list(q));
        }
        let p = s.pages_of(e, m.request_slot)[m.page_index - s.first_page_index(e, m.request_slot)];
        room.pages.push(p);
        proof {
            let (pool, holder) = (was.store(e as int).pool(), was.request_slot_holders()[q]->0);
            assert(p == was.store(e as int).list(q)[was.page_index_in_list(m, e as int)]);
            pool.lemma_pages();
            assert(pool.owner(p as int).holders() == set![holder.holder_id] && holder.holder_id
                >= 0);
            assert(!pool.owner(p as int).holders().contains(cache_holder()));
            assert(!old_t.cached(i as int).contains_key(p as int));
            assert(room.pages@[i as int] == p);
        }
    }
    t.put(n, room.pages.as_slice());
    proof {
        assert forall|i: int| 0 <= i < t.stores() implies pool_right(
            s.store(full + i).pool(),
            #[trigger] t.cached(i),
        ) by {
            reveal(windowed_pools);
            reveal(Stores::slots_unchanged_except);
            let (e, p) = (full + i, room.pages@[i] as int);
            assert(0 <= i < w && full <= e < was.count());
            assert(was.slot_alone_holds_marked(m, e));
            assert(marked_page_shared(was.store(e), s.store(e), m));
            assert(pool_right(was.store(e).pool(), old_t.cached(i)));
            was.lemma_request_slot(e, q);
            was.lemma_records();
            let holder = was.request_slot_holders()[q]->0;
            lemma_holds(
                was.store(e).pool(),
                holder.holder_id,
                was.store(e).list(q),
                holder.first_open_pages[e],
                was.page_index_in_list(m, e),
            );
            lemma_offered(was.store(e).pool(), s.store(e).pool(), old_t.cached(i), p, alone());
        }
        reveal(windowed_pools);
        reveal(Stores::slots_unchanged_except);
    }
}

/// Whether some page of mark `n` would become free, at once or after the records in flight: only
/// the cache holds it.
fn frees(t: &WindowedPages, s: &Stores, full: usize, n: u32) -> bool
    requires
        t.inv() && s.inv() && windowed_pools(*t, *s, full as int) && t.mark_pages(n as int) is Some,
{
    let (w, stores) = (t.count(), s.stores());
    let mut i: usize = 0;
    proof {
        reveal(windowed_pools);
    }
    while i < w
        invariant
            i <= w == t.stores() && stores == s.count() == full + w && t.inv() && s.inv()
                && windowed_pools(*t, *s, full as int) && t.mark_pages(n as int) is Some,
        decreases w - i,
    {
        let p = t.page(n, i);
        proof {
            reveal(windowed_pools);
            reveal(pool_right);
            t.lemma_inv();
            assert(t.has(n as int, i as int, p as int));
            assert(pool_right(s.store(full + i as int).pool(), t.cached(i as int)));
        }
        if s.only_cache_holds_page(full + i, p) {
            return true;
        }
        i += 1;
    }
    false
}

/// **Takes pages from marks, in the order of `order`, until `want` pages of each windowed store are
/// free or will be.** The marks stay in the tree. A mark is passed over if requests still read its
/// pages in every store, since taking them would free nothing. `false`: too few could be freed.
pub fn thin(
    t: &mut WindowedPages,
    s: &mut Stores,
    full: usize,
    order: &[u32],
    want: usize,
    room: &mut WindowedScratch,
) -> (ok: bool)
    requires
        old(t).inv() && old(s).inv() && windowed_pools(*old(t), *old(s), full as int),
    ensures
        final(t).inv() && windowed_pools(*final(t), *final(s), full as int) && only_windowed_stores(
            *old(s),
            *final(s),
            full as int,
        ),
        final(t).stores() == old(t).stores() && final(t).marks() == old(t).marks(),
        forall|n: int|
            (#[trigger] final(t).mark_pages(n)) is Some ==> final(t).mark_pages(n) == old(
                t,
            ).mark_pages(n),
        ok ==> forall|e: int|
            full <= e < final(s).count() ==> #[trigger] final(s).lack(e, want as int) <= 0,
{
    proof {
        reveal(only_windowed_stores);
        reveal(WindowedPages::but);
    }
    let ghost (was, first) = (*t, *s);
    proof {
        reveal(windowed_pools);
        lemma_but_itself(first);
        was.lemma_inv();
    }
    let stores = s.stores();
    let mut k: usize = 0;
    while k < order.len() && s.lacks(full, stores, want) > 0
        invariant
            k <= order@.len() && t.inv() && s.inv() && windowed_pools(*t, *s, full as int)
                && only_windowed_stores(first, *s, full as int) && full <= stores == s.count()
                == first.count(),
            t.stores() == was.stores() && t.marks() == was.marks(),
            forall|n: int|
                (#[trigger] t.mark_pages(n)) is Some ==> t.mark_pages(n) == was.mark_pages(n),
        decreases order@.len() - k,
    {
        proof {
            reveal(only_windowed_stores);
            reveal(WindowedPages::but);
        }
        let n = order[k];
        if t.has_windowed_pages(n) && frees(t, s, full, n) {
            let ghost (before, mid) = (*s, *t);
            let_go(t, s, full, n, room);
            proof {
                lemma_but_twice(first, before, *s, -1, -1);
                assert(s.count() == first.count()) by {
                    reveal(Stores::slots_unchanged_except);
                }
                assert forall|x: int| (#[trigger] t.mark_pages(x)) is Some implies t.mark_pages(x)
                    == was.mark_pages(x) by {
                    assert(x != n ==> t.mark_pages(x) == mid.mark_pages(x));
                }
            }
        }
        k += 1;
    }
    s.lacks(full, stores, want) == 0
}

} // verus!
