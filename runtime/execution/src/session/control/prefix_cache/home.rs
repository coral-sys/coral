//! **A restored page returns to its mark** (`PrefixCacheCoordinator::cache_restored_page`). By then
//! the page pool holds the page for the cache (`RequestSlotPages::page_stays`). Here the tree
//! records it too, so that after the call the two agree.
use super::super::marks::{CachedPageId, PrefixMarks};
#[cfg(verus_keep_ghost)]
use super::super::marks::{parent_mark, entry_of};
#[cfg(verus_keep_ghost)]
use super::tiered_marks::mark_restored_at;
use super::tiered_marks::{TieredMarks, MarkId};
use super::PrefixCacheCoordinator;
#[cfg(verus_keep_ghost)]
use super::{has_pages, lemma_mark_has_request_slot_pages, maps};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::{
    cached::{states_distinct, pool_right, state_is_there, states_right},
    held::holds_pages,
    request_slots::{
        marked_page_shared,
        ways::{no_front_released, lemma_fronts_stay, lemma_offered, pools_right},
    },
};
use coral_memory_pools::request_slots::{PageToOffer, Stores};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::units::RecurrentStatePool;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::StepFact;
use vstd::prelude::*;
use vstd::resource::Loc;

verus! {

/// **A restored page**: the mark that it is for, and the request slot that holds it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
pub(super) ghost struct RestoredPage {
    /// The mark. Its tokens are those that its step took in.
    pub(super) mark_id: MarkId,
    /// The page's number. `at`: the request slot that holds the page, and its place in the token
    /// sequence.
    pub(super) page: CachedPageId,
    pub(super) slot_page: PageToOffer,
}

impl RestoredPage {
    /// The page is in the request slot's list at its place, and is not yet a page of the cache.
    pub(super) open spec fn in_slot_uncached<C: PrefixMarks>(
        self,
        c: TieredMarks<C>,
        s: Stores,
    ) -> bool {
        let (q, k, p) = (
            self.slot_page.request_slot as int,
            self.slot_page.page_index as int,
            self.page.0,
        );
        &&& 0 < s.count() && q < s.request_slot_holders().len()
            && s.request_slot_holders()[q] is Some && k < s.store(0).list(q).len() && s.store(
            0,
        ).list(q)[k] == p
        &&& c.is_mark(self.mark_id) && (c.fact_of(self.mark_id).token_ids matches Some(w) && (k + 1)
            * c.page_token_bytes() == w.len()) && !c.cached(0).contains_key(p as int)
    }
}

impl<C: PrefixMarks> PrefixCacheCoordinator<TieredMarks<C>> {
    /// **Records that mark `of` lies at `page` again**, as `h` describes. `s`: the stores before
    /// they held the page for the cache too; `t`: after that. Earlier search results are out of
    /// date, since a page was added.
    pub(super) fn cache_restored_page(
        &mut self,
        of: MarkId,
        page: CachedPageId,
        Ghost(h): Ghost<RestoredPage>,
        Ghost(s): Ghost<Stores>,
        Ghost(t): Ghost<Stores>,
        Ghost(run): Ghost<Loc>,
    )
        requires
            old(self).right(s, run) && s.inv() && old(self).cache().stores_per_mark() == 1,
            h.mark_id == of && h.page == page && old(self).cache().can_restore(of, page)
                && h.in_slot_uncached(old(self).cache(), s),
            forall|p: int| #[trigger]
                old(self).cache().cached(0).contains_key(p) ==> old(self).cache().cached(
                    0,
                )[p].state_step != Some(of.step as nat),
            t.unchanged_except(s, -1) && marked_page_shared(s.store(0), t.store(0), h.slot_page),
        ensures
            final(self).right(t, run) && final(self).keeps_hits(old(self)) && final(self).late()
                == old(self).late(),
            forall|u: Option<RecurrentStatePool>| #[trigger]
                old(self).states_kept(u) ==> final(self).states_kept(u),
            final(self).records_evictions() == old(self).records_evictions()
                && final(self).untaken_evicted_marks() == old(self).untaken_evicted_marks(),
            mark_restored_at(old(self).cache(), final(self).cache(), of, page) && has_pages(
                final(self).cache(),
                t,
                h.slot_page.request_slot as int,
                old(self).cache().fact_of(of).token_ids->0,
                h.slot_page.page_index as int,
            ),
            final(self).cache().has_host_cache() && forall|f: StepFact| #[trigger]
                final(self).cache().kept(f) == old(self).cache().kept(f),
            forall|o: MarkId| #[trigger]
                final(self).cache().fact_of(o) == old(self).cache().fact_of(o)
                    && final(self).cache().fact_before(o) == old(self).cache().fact_before(o)
                    && final(self).cache().is_mark(o) == old(self).cache().is_mark(o),
    {
        let ghost (c, own) = (self.cache, *self);
        let _there = self.cache.record_restored(of, page);
        let ghost d = self.cache;
        proof {
            assert(mark_restored_at(c, d, of, page));
            assert(d.inv() && d.stores_per_mark() == 1 && d.page_token_bytes()
                == c.page_token_bytes() && d.run() == c.run() && d.evicted_count()
                == c.evicted_count()) by {
                reveal(mark_restored_at);
            }
        }
        let ghost mid = *self;
        proof {
            assert(mid.snapshots == own.snapshots);
            assert(mid.keeps_hits(&own));
        }
        self.advance_generation();
        proof {
            self.lemma_hits_kept(&mid, &own);
            lemma_restored_pools_right(c, d, s, t, h, None);
            lemma_restored_page_has_mark(c, d, s, t, h);
            assert(self.right(t, run));
            assert forall|u: Option<RecurrentStatePool>| #[trigger]
                own.states_kept(u) implies self.states_kept(u) by {
                lemma_restored_pools_right(c, d, s, t, h, u);
            }
        }
    }
}

/// The pools and the recurrent states `units` are right for the tree with the page.
proof fn lemma_restored_pools_right<C: PrefixMarks>(
    c: TieredMarks<C>,
    d: TieredMarks<C>,
    s: Stores,
    t: Stores,
    h: RestoredPage,
    units: Option<RecurrentStatePool>,
)
    requires
        c.inv() && c.stores_per_mark() == 1 && 0 < s.count() && no_front_released(s, 1)
            && pools_right(s, maps(c)) && (units matches Some(u) ==> states_right(u, c.cached(0))),
        mark_restored_at(c, d, h.mark_id, h.page) && s.inv() && h.in_slot_uncached(c, s),
        forall|p: int| #[trigger]
            c.cached(0).contains_key(p) ==> c.cached(0)[p].state_step != Some(
                h.mark_id.step as nat,
            ),
        t.unchanged_except(s, -1) && marked_page_shared(s.store(0), t.store(0), h.slot_page),
    ensures
        t.count() == s.count() && no_front_released(t, 1) && pools_right(t, maps(d)) && (
        units matches Some(u) ==> states_right(u, d.cached(0))),
{
    reveal(mark_restored_at);
    reveal(pools_right);
    let (a, b, p, q) = (
        s.store(0).pool(),
        t.store(0).pool(),
        h.page.0 as int,
        h.slot_page.request_slot as int,
    );
    let e = entry_of(parent_mark(d.marks_by_page(), p), d.marks_by_page()[p], 0);
    assert(t.count() == s.count()) by {
        reveal(Stores::slots_unchanged_except);
    }
    lemma_fronts_stay(s, t, 1, -1);
    assert(s.store(0).first(q) == 0) by {
        reveal(no_front_released);
    }
    s.lemma_request_slot(0, q);
    assert(0 <= p < a.pages()) by {
        reveal(holds_pages);
    }
    assert(maps(c)[0] == c.cached(0) && pool_right(a, maps(c)[0]) && maps(d)[0] == d.cached(0));
    d.lemma_end(p);
    if let Some(x) = d.marks_by_page()[p].before {
        // `x` is another mark, since it has fewer tokens; so it was there before.
        assert(x != p);
        c.lemma_end(x);
        assert(c.cached(0).contains_key(c.marks_by_page()[x].pages[0]));
    }
    lemma_offered(a, b, c.cached(0), p, e);
    assert(d.cached(0) == c.cached(0).insert(p, e));
    if let Some(u) = units {
        reveal(states_right);
        reveal(states_distinct);
        reveal(state_is_there);
        let (x, y) = (c.cached(0), d.cached(0));
        assert forall|n: nat| #[trigger] u.claimed(n) implies state_is_there(y, n) by {
            assert(state_is_there(x, n));
            let i = choose|i: int| #[trigger] x.contains_key(i) && x[i].state_step == Some(n);
            assert(y.contains_key(i) && y[i] == x[i]);
        }
        assert(states_distinct(y)) by {
            assert forall|i: int, j: int| #[trigger]
                y.contains_key(i) && #[trigger] y.contains_key(j) && i != j
                    && y[i].state_step is Some implies y[i].state_step != y[j].state_step by {
                assert(i != p ==> x.contains_key(i) && y[i] == x[i]);
                assert(j != p ==> x.contains_key(j) && y[j] == x[j]);
            }
        }
    }
}

/// The request slot's page belongs to the mark.
proof fn lemma_restored_page_has_mark<C: PrefixMarks>(
    c: TieredMarks<C>,
    d: TieredMarks<C>,
    s: Stores,
    t: Stores,
    h: RestoredPage,
)
    requires
        c.inv() && c.stores_per_mark() == 1 && mark_restored_at(c, d, h.mark_id, h.page)
            && t.unchanged_except(s, -1) && h.in_slot_uncached(c, s),
    ensures
        has_pages(
            d,
            t,
            h.slot_page.request_slot as int,
            c.fact_of(h.mark_id).token_ids->0,
            h.slot_page.page_index as int,
        ),
{
    reveal(mark_restored_at);
    let (m, w, p) = (h.slot_page, c.fact_of(h.mark_id).token_ids->0, h.page.0 as int);
    assert(w.subrange(0, (m.page_index + 1) * d.page_token_bytes()) =~= w);
    assert(t.store(0).list(m.request_slot as int) == s.store(0).list(m.request_slot as int)) by {
        reveal(Stores::slots_unchanged_except);
    }
    lemma_mark_has_request_slot_pages(
        d,
        t,
        m.request_slot as int,
        w,
        m.page_index as int,
        d.marks_by_page()[p],
    );
}

} // verus!
