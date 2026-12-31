//! **The prefix cache of a model that reads some page stores through a sliding window**
//! ([`Windowed`]): the tree and its calls ([`PrefixCacheCoordinator`]) for the stores that keep
//! every page, and beside it the table of the windowed pages ([`WindowedPages`]). Each call changes
//! both, so that after it the cache holds in every store exactly what the tree or the table has.
//!
//! A request resumes after the farthest mark whose last pages are all in the table. A mark without
//! them stays in the tree: it leads to those after it, and no request resumes there.
use super::windowed_pages::WindowedPages;
#[cfg(verus_keep_ghost)]
use super::windowed_pages::window_page_count;
#[cfg(verus_keep_ghost)]
use super::windowed_pools::let_go;
use super::windowed_pools::{WindowedScratch, adopt_windowed_pages};
#[cfg(verus_keep_ghost)]
use super::windowed_pools::{windowed_pools, only_windowed_stores};
use super::{PrefixHit, ReuseRefused, OfferedPage, PrefixCacheCoordinator};
#[cfg(verus_keep_ghost)]
use super::{
    all_steps_in_use, cached_parent_of, no_front_released, has_page, has_pages, hit_mark, hit_of,
    hit_right, is_step_in_use, joins_on, lemma_hit_pages_cached_and_distinct, maps, page_inserted,
    slot_page_matches_mark, is_evicted_step, way_pages,
};
use crate::session::control::marks::order::WindowedPageOrder;
use crate::session::control::marks::{CachedPageId, PrefixMarks};
#[cfg(verus_keep_ghost)]
use super::super::marks::{as_mark, marks_subset, kept_less, kept_more};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::request_cells::shared::claims_stay;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::cached::{pool_right, CachedPages};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::held::{lemma_holds, moves_on, pass_positions_stay, holder_unaffected};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::pool::{cache_holder, PageOwner};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::ways::{
    lemma_but_itself, lemma_but_twice, pools_right, cached_path_ok,
};
use coral_memory_pools::request_slots::{PageToOffer, Stores};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::stays_cached;
use coral_runtime_session_tables::lineage::{Lineage, StepHandle};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_inequality;
use vstd::prelude::*;
use vstd::resource::Loc;

mod leaves;
mod room;
pub(super) mod tiered_marks;

verus! {

/// The prefix cache of a model with windowed stores: the tree's coordinator and the table of
/// windowed pages.
pub struct Windowed<C: PrefixMarks> {
    prefix_cache: PrefixCacheCoordinator<C>,
    windowed_pages: WindowedPages,
    /// How many of a token sequence's last pages the next step reads: the window in pages, rounded
    /// up.
    back: usize,
    /// Scratch lists.
    room: WindowedScratch,
    way: Vec<u32>,
    list: Vec<u32>,
    /// Which windowed pages are freed first: those that their token sequence left behind its
    /// window, then those used longest ago.
    order: C::WindowedOrder,
}

/// Only marks of the tree have pages in the table, except those in `left`, which are still to be
/// removed from the table.
#[verifier::opaque]
pub open spec fn of_marks(t: WindowedPages, first: CachedPages, left: Seq<u32>) -> bool {
    forall|n: int|
        (#[trigger] t.mark_pages(n)) is Some ==> first.contains_key(n) || has_page(left, n)
}

/// The table is unchanged, except for marks that lost their pages.
#[verifier::opaque]
pub open spec fn fewer(now: WindowedPages, was: WindowedPages) -> bool {
    now.stores() == was.stores() && now.marks() == was.marks() && forall|n: int|
        (#[trigger] now.mark_pages(n)) is Some ==> now.mark_pages(n) == was.mark_pages(n)
}

/// A windowed page of mark `n` is in a list of request slot `q`.
spec fn listed(t: WindowedPages, s: Stores, full: int, q: int, n: int) -> bool {
    t.mark_pages(n) matches Some(ps) && exists|i: int|
        0 <= i < t.stores() && (#[trigger] s.store(full + i)).list(q).contains(ps[i])
}

/// A change that touches no request slot keeps every list.
proof fn lemma_lists_stay(was: Stores, now: Stores, q: int)
    requires
        now.unchanged_except(was, -1) && 0 <= q < was.request_slot_holders().len(),
    ensures
        now.count() == was.count() && forall|e: int|
            0 <= e < was.count() ==> (#[trigger] now.store(e)).list(q) == was.store(e).list(q),
{
    reveal(Stores::slots_unchanged_except);
    reveal(Stores::pass_positions_stay);
}

impl<C: PrefixMarks> Windowed<C> {
    /// The tree's coordinator.
    pub closed spec fn prefix_cache(&self) -> PrefixCacheCoordinator<C> {
        self.prefix_cache
    }

    /// The table of windowed pages.
    pub closed spec fn windowed_pages(&self) -> WindowedPages {
        self.windowed_pages
    }

    /// The window in pages.
    pub closed spec fn back(&self) -> int {
        self.back as int
    }

    /// The tree's coordinator, for reading.
    pub fn prefix_cache_ref(&self) -> (r: &PrefixCacheCoordinator<C>)
        ensures
            *r == self.prefix_cache(),
    {
        &self.prefix_cache
    }

    /// The table, for reading.
    pub fn windowed_pages_ref(&self) -> (r: &WindowedPages)
        ensures
            *r == self.windowed_pages(),
    {
        &self.windowed_pages
    }

    /// How many stores keep every page.
    // verus-lint: allow(no-new-open-spec): one name for a number of the tree
    pub open spec fn full_store_total(&self) -> int {
        self.prefix_cache().cache().stores_per_mark()
    }

    /// `right`, while removed marks of the tree may still have pages in the table.
    spec fn tied(&self, s: Stores, run: Loc) -> bool {
        &&& self.prefix_cache.right(s, run) && self.prefix_cache.records_evictions() && s.inv()
            && s.units() is None
        &&& self.windowed_pages.inv() && self.windowed_pages.marks() >= s.store(0).pool().pages()
            && self.back > 0 && self.order.inv()
        &&& windowed_pools(self.windowed_pages, s, self.full_store_total()) && of_marks(
            self.windowed_pages,
            self.prefix_cache.cache().cached(0),
            self.prefix_cache.untaken_evicted_marks(),
        )
    }

    /// **What holds between any two calls**: in the stores that keep every page, the cache holds
    /// the pages of the tree's marks, and in the others those of the table. The table has no page
    /// of a removed mark.
    pub closed spec fn right(&self, s: Stores, run: Loc) -> bool {
        self.tied(s, run) && self.prefix_cache.untaken_evicted_marks().len() == 0
    }

    /// A cache around an empty tree with an empty table. `back`: the window in pages, rounded up.
    /// `windowed_pages`: has room for as many marks as the first store has pages.
    pub fn new(
        prefix_cache: PrefixCacheCoordinator<C>,
        windowed_pages: WindowedPages,
        order: C::WindowedOrder,
        back: usize,
        pages: usize,
        Ghost(s): Ghost<Stores>,
        Ghost(run): Ghost<Loc>,
    ) -> (r: Self)
        requires
            order.inv(),
            prefix_cache.right(s, run) && prefix_cache.records_evictions()
                && prefix_cache.untaken_evicted_marks().len() == 0 && s.inv() && s.units() is None,
            windowed_pages.inv() && windowed_pages.marks() >= s.store(0).pool().pages() && back > 0
                && (forall|n: int| #[trigger] windowed_pages.mark_pages(n) is None),
            windowed_pools(windowed_pages, s, prefix_cache.cache().stores_per_mark()),
        ensures
            r.right(s, run) && r.prefix_cache() == prefix_cache && r.windowed_pages()
                == windowed_pages && r.back() == back,
    {
        proof {
            reveal(of_marks);
        }
        let stores = windowed_pages.count();
        Windowed {
            prefix_cache,
            windowed_pages,
            back,
            room: WindowedScratch::new(stores),
            way: Vec::with_capacity(pages),
            list: Vec::with_capacity(back),
            order,
        }
    }

    /// A mark of the table is below the number of marks, and below `u32::MAX`.
    proof fn lemma_mark_number(&self, s: Stores, run: Loc, m: int)
        requires
            self.right(s, run) && self.windowed_pages.mark_pages(m) is Some,
        ensures
            0 <= m < self.windowed_pages.marks() && m < u32::MAX,
    {
        reveal(of_marks);
        reveal(has_page);
        reveal(pools_right);
        reveal(pool_right);
        self.windowed_pages.lemma_inv();
        self.prefix_cache.lemma_some(s, run);
        self.prefix_cache.lemma_pools(s, run);
        assert(self.prefix_cache.cache().cached(0).contains_key(m));
        assert(maps(self.prefix_cache.cache())[0] == self.prefix_cache.cache().cached(0));
        assert(pool_right(s.store(0).pool(), maps(self.prefix_cache.cache())[0]));
        s.lemma_records();
        s.store(0).pool().lemma_pages();
    }

    /// After marks were removed from the tree and its stores were told, `tied` holds: only the
    /// table still has them.
    proof fn lemma_left(&self, was: &Self, before: Stores, now: Stores, run: Loc)
        requires
            was.right(before, run) && self.windowed_pages == was.windowed_pages && self.back
                == was.back && self.order == was.order,
            self.prefix_cache.right(now, run) && now.inv() && now.units() is None
                && now.unchanged_except(before, -1) && self.prefix_cache.evictions_recorded(
                &was.prefix_cache,
            ) && self.prefix_cache.cache().stores_per_mark()
                == was.prefix_cache.cache().stores_per_mark(),
            forall|e: int|
                was.full_store_total() <= e < before.count() ==> #[trigger] now.store(e)
                    == before.store(e),
        ensures
            self.tied(now, run),
    {
        reveal(marks_subset);
        reveal(of_marks);
        reveal(has_page);
        reveal(windowed_pools);
        reveal(Stores::slots_unchanged_except);
        reveal(Stores::pass_positions_stay);
        reveal(super::recorded_between);
        reveal(moves_on);
        reveal(pass_positions_stay);
        assert forall|n: int|
            (#[trigger] self.windowed_pages.mark_pages(
                n,
            )) is Some implies self.prefix_cache.cache().cached(0).contains_key(n) || has_page(
            self.prefix_cache.untaken_evicted_marks(),
            n,
        ) by {
            assert(was.windowed_pages.mark_pages(n) is Some);
            assert(!has_page(was.prefix_cache.untaken_evicted_marks(), n));
            assert(was.prefix_cache.cache().cached(0).contains_key(n));
        }
    }

    /// **What the cache has of `text`**, within its first `upto` bytes, and after how many of its
    /// pages a request can continue: as far as the last pages are all in the table.
    pub fn look(
        &mut self,
        s: &Stores,
        text: &[u8],
        upto: usize,
        now: u64,
        Ghost(run): Ghost<Loc>,
    ) -> (hit: PrefixHit<C::Place>)
        requires
            old(self).right(*s, run) && upto <= text@.len() && s.units() is None,
        ensures
            final(self).right(*s, run) && final(self).back() == old(self).back()
                && final(self).windowed_pages() == old(self).windowed_pages()
                && final(self).full_store_total() == old(self).full_store_total(),
            final(self).prefix_cache().cache().same(&old(self).prefix_cache().cache()),
            final(self).prefix_cache().found(hit, text@) && final(self).prefix_cache().keeps_hits(
                &old(self).prefix_cache(),
            ) && hit_right(final(self).prefix_cache().cache(), hit, text@) && hit.matched_bytes
                <= hit.longest_match_bytes <= upto,
            final(self).windowed_pages().goes_on(
                way_pages(
                    final(self).prefix_cache().cache(),
                    as_mark(hit.last),
                    hit.resumable_pages as int,
                    0,
                ),
                hit.resumable_pages as int,
                final(self).back(),
            ),
            forall|n: usize|
                n * final(self).prefix_cache().cache().page_token_bytes() <= hit.matched_bytes
                    ==> final(self).prefix_cache().found(#[trigger] hit_of(hit, n), text@),
    {
        proof {
            reveal(of_marks);
        }
        let ghost me = *self;
        let windowed_pages = &self.windowed_pages;
        // Of equal ways, the one whose last pages are all in the table, up to the farthest such
        // mark.
        let mut hit = self.prefix_cache.look_with(
            s,
            text,
            upto,
            now,
            (
                self.back,
                |n: u32, _number: u64, _state: bool| -> (b: bool)
                    { windowed_pages.has_windowed_pages(n) },
            ),
            Ghost(run),
        );
        proof {
            self.prefix_cache.cache().lemma_same(&me.prefix_cache.cache());
            self.prefix_cache.cache().lemma_page();
            self.prefix_cache.lemma_some(*s, run);
            assert(self.prefix_cache.cache().cached(0) == me.prefix_cache.cache().cached(0));
        }
        self.prefix_cache.way(&hit, Ghost(text@), Ghost(*s), Ghost(run), &mut self.way);
        let n = self.windowed_pages.farthest(self.way.as_slice(), self.back);
        proof {
            let c = self.prefix_cache.cache();
            let last = as_mark(hit.last);
            let (long, short) = (
                way_pages(c, last, hit.resumable_pages as int, 0),
                way_pages(c, last, n as int, 0),
            );
            reveal(WindowedPages::goes_on);
            assert(self.way@ == long && short.len() == n);
            assert forall|k: int|
                n - window_page_count(n as int, self.back as int) <= k
                    < n implies self.windowed_pages.mark_pages(
                #[trigger] short[k] as int,
            ) is Some by {
                assert(long[k] == short[k]);
            }
            lemma_mul_inequality(n as int, hit.resumable_pages as int, c.page_token_bytes() as int);
            self.prefix_cache.lemma_shorter(hit, n, text@);
        }
        let ghost all = hit;
        hit.resumable_pages = n;
        self.asked_for(n);
        assert forall|m: usize|
            m * self.prefix_cache.cache().page_token_bytes()
                <= hit.matched_bytes implies self.prefix_cache.found(
            #[trigger] hit_of(hit, m),
            text@,
        ) by {
            assert(hit_of(hit, m) == hit_of(all, m));
        }
        hit
    }

    /// The last pages of a way of `n` pages, which the next step reads, were just used. The marks
    /// before them on the way count as passed, for those after which others begin.
    fn asked_for(&mut self, n: usize)
        requires
            old(self).order.inv(),
        ensures
            final(self).order.inv() && *final(self) == (Windowed {
                order: final(self).order,
                ..*old(self)
            }),
    {
        let back = n.saturating_sub(self.back);
        let mut k: usize = 0;
        while k < back && k < self.way.len()
            invariant
                self.order.inv() && *self == (Windowed { order: self.order, ..*old(self) }),
            decreases back - k,
        {
            self.order.passes(self.way[k]);
            k += 1;
        }
        let mut k = back;
        while k < n && k < self.way.len()
            invariant
                self.order.inv() && *self == (Windowed { order: self.order, ..*old(self) }),
            decreases n - k,
        {
            self.order.note_mark_used(self.way[k]);
            k += 1;
        }
    }

    /// **The request in slot `q`, which has no page yet, resumes after the pages of its hit** in
    /// every store: in those that keep every page with all of them, in the others with only the
    /// last ones and the number of those before them ([`Stores::first_page_index`]). `Stale`: pages
    /// were inserted or evicted, or the table lost one that is needed, and nothing changed.
    /// `TooManyHolders`: the caller empties the slot.
    pub fn begin(
        &mut self,
        s: &mut Stores,
        line: &Lineage,
        q: usize,
        hit: &PrefixHit<C::Place>,
        Ghost(text): Ghost<Seq<u8>>,
    ) -> (r: Result<(StepHandle, u64), ReuseRefused>)
        requires
            old(self).right(*old(s), line.name()) && line.inv() && old(s).units() is None,
            old(self).prefix_cache().found(*hit, text) && hit.resumable_pages > 0,
            q < old(s).request_slot_holders().len() && old(
                s,
            ).request_slot_holders()[q as int] is Some && old(
                s,
            ).request_slot_holders()[q as int]->0.first_open_pages.len() == old(s).count() && old(
                s,
            ).unjudged(q as int) == 0,
            forall|e: int|
                0 <= e < old(s).count() ==> #[trigger] old(s).holds_exactly_closed_pages(
                    e,
                    q as int,
                    Seq::empty(),
                ),
            forall|i: int|
                0 <= i < old(s).marks().len() ==> (#[trigger] old(s).marks()[i]).request_slot != q,
        ensures
            final(self).right(*final(s), line.name()) && final(self).back() == old(self).back()
                && final(self).windowed_pages() == old(self).windowed_pages()
                && final(self).prefix_cache().cache() == old(self).prefix_cache().cache(),
            final(self).prefix_cache().keeps_hits(&old(self).prefix_cache())
                && final(s).unchanged_except(*old(s), q as int) && final(s).marks() == old(
                s,
            ).marks(),
            final(s).inv() && final(s).units() == old(s).units(),
            // The request still has the slot, whatever the result.
            final(s).request_slot_holders()[q as int] is Some
                && final(s).request_slot_holders()[q as int]->0.holder_id == old(
                s,
            ).request_slot_holders()[q as int]->0.holder_id && final(s).unjudged(q as int) == 0
                && final(s).request_slot_holders()[q as int]->0.first_open_pages.len() == old(
                s,
            ).count(),
            r matches Err(ReuseRefused::Stale) ==> *final(s) == *old(s),
            r matches Ok((t, number)) ==> {
                let (c, n) = (old(self).prefix_cache().cache(), hit.resumable_pages as int);
                let (w, m) = (text.subrange(0, n * c.page_token_bytes()), hit_mark(c, *hit));
                &&& n <= u32::MAX && hit_right(c, *hit, text)
                &&& line.is_claimed(t) && line.fact(t) is Some && line.fact(t)->0.step == Some(
                    StepId(number as nat),
                ) && line.fact(t)->0.token_ids == Some(w) && c.marks_by_page().contains_key(m)
                    && c.marks_by_page()[m].fact == line.fact(t)->0
                &&& forall|e: int|
                    0 <= e < c.stores_per_mark() ==> #[trigger] final(s).holds_exactly_closed_pages(
                        e,
                        q as int,
                        way_pages(c, as_mark(hit.last), n, e),
                    )
                &&& old(self).windowed_pages().goes_on(
                    way_pages(c, as_mark(hit.last), n, 0),
                    n,
                    old(self).back(),
                )
                &&& forall|i: int|
                    0 <= i < old(self).windowed_pages().stores()
                        ==> final(s).holds_exactly_closed_pages(
                        c.stores_per_mark() + i,
                        q as int,
                        #[trigger] old(self).windowed_pages().list_of(
                            way_pages(c, as_mark(hit.last), n, 0),
                            n,
                            old(self).back(),
                            i,
                        ),
                    )
                &&& forall|e: int|
                    c.stores_per_mark() <= e < old(s).count() ==> #[trigger] final(s).store(
                        e,
                    ).first(q as int) == n - window_page_count(n, old(self).back())
            },
    {
        proof {
            reveal(Stores::only_slot_started);
        }
        let run: Ghost<Loc> = Ghost(line.name());
        let ghost (me, first, c, n, last) = (
            *self,
            *s,
            self.prefix_cache.cache(),
            hit.resumable_pages as int,
            as_mark(hit.last),
        );
        proof {
            self.prefix_cache.lemma_hits_kept(&self.prefix_cache, &self.prefix_cache);
            lemma_itself(first, q as int);
        }
        if hit.resumable_pages > u32::MAX as usize || !self.prefix_cache.holds(
            hit,
            Ghost(text),
            Ghost(*s),
            run,
        ) {
            return Err(ReuseRefused::Stale);
        }
        self.prefix_cache.way(hit, Ghost(text), Ghost(*s), run, &mut self.way);
        if !self.windowed_pages.may_go_on(self.way.as_slice(), hit.resumable_pages, self.back) {
            return Err(ReuseRefused::Stale);
        }
        let ghost (full, more) = (self.full_store_total(), self.windowed_pages.stores());
        proof {
            c.lemma_page();
            lemma_mul_inequality(1, n, c.page_token_bytes() as int);
            lemma_hit_pages_cached_and_distinct(c, *hit, text, 0);
            reveal(cached_path_ok);
        }
        let r = match self.prefix_cache.begin(s, line, q, hit, false, Ghost(text)) {
            Ok(r) => r,
            Err(e) => {
                proof {
                    lemma_windowed_stays(self.windowed_pages, first, *s, full);
                }
                return Err(e);
            },
        };
        proof {
            lemma_windowed_stays(self.windowed_pages, first, *s, full);
            assert(first.count() == full + more && s.count() == first.count()
                && s.request_slot_holders().len() == first.request_slot_holders().len()) by {
                reveal(windowed_pools);
                reveal(Stores::slots_unchanged_except);
                reveal(Stores::pass_positions_stay);
            }
            assert forall|i: int| 0 <= i < more implies #[trigger] s.holds_exactly_closed_pages(
                full + i,
                q as int,
                Seq::empty(),
            ) by {
                assert(first.holds_exactly_closed_pages(full + i, q as int, Seq::empty())
                    && s.untouched(first, full + i, q as int));
            }
        }
        let ghost (whole, had) = (*s, *self);
        assert(had.full_store_total() == full && whole.request_slot_holders()[q as int] is Some);
        let ok = self.begin_windows(s, q, hit.resumable_pages, run);
        proof {
            lemma_but_twice(first, whole, *s, q as int, q as int);
            assert(s.count() == first.count()) by {
                reveal(Stores::slots_unchanged_except);
                reveal(Stores::pass_positions_stay);
            }
            assert forall|e: int| 0 <= e < full implies s.untouched(whole, e, q as int)
                && #[trigger] s.holds_exactly_closed_pages(e, q as int, way_pages(c, last, n, e))
                == whole.holds_exactly_closed_pages(e, q as int, way_pages(c, last, n, e)) by {
                assert(0 <= e < had.full_store_total());
                assert(s.untouched(whole, e, q as int));
                assert(s.request_slot_holders()[q as int] is Some);
            }
        }
        if !ok {
            return Err(ReuseRefused::TooManyHolders);
        }
        Ok(r)
    }

    /// **The rest of [`Windowed::begin`]: request slot `q` begins in each windowed store** with the
    /// pages there of the last of the `pages` marks in `way`, and is told how many precede them.
    /// `false`: one of them has more holders than can be counted.
    fn begin_windows(
        &mut self,
        s: &mut Stores,
        q: usize,
        pages: usize,
        Ghost(run): Ghost<Loc>,
    ) -> (ok: bool)
        requires
            old(self).right(*old(s), run) && old(self).windowed_pages.goes_on(
                old(self).way@,
                pages as int,
                old(self).back as int,
            ) && old(self).way@.no_duplicates(),
            q < old(s).request_slot_holders().len() && old(
                s,
            ).request_slot_holders()[q as int] is Some && old(
                s,
            ).request_slot_holders()[q as int]->0.first_open_pages.len() == old(s).count(),
            forall|k: int|
                0 <= k < old(s).marks().len() ==> (#[trigger] old(s).marks()[k]).request_slot != q,
            forall|i: int|
                0 <= i < old(self).windowed_pages.stores() ==> #[trigger] old(
                    s,
                ).holds_exactly_closed_pages(
                    old(self).full_store_total() + i,
                    q as int,
                    Seq::empty(),
                ),
        ensures
            final(self).right(*final(s), run) && *final(self) == (Windowed {
                list: final(self).list,
                ..*old(self)
            }),
            final(s).unchanged_except(*old(s), q as int) && final(s).marks() == old(s).marks(),
            final(s).request_slot_holders()[q as int] is Some
                && final(s).request_slot_holders()[q as int]->0.holder_id == old(
                s,
            ).request_slot_holders()[q as int]->0.holder_id
                && final(s).request_slot_holders()[q as int]->0.first_open_pages.len() == old(
                s,
            ).count(),
            forall|e: int|
                0 <= e < old(self).full_store_total() ==> #[trigger] final(s).untouched(
                    *old(s),
                    e,
                    q as int,
                ),
            ok ==> forall|i: int|
                0 <= i < old(self).windowed_pages.stores() ==> final(s).holds_exactly_closed_pages(
                    old(self).full_store_total() + i,
                    q as int,
                    #[trigger] old(self).windowed_pages.list_of(
                        old(self).way@,
                        pages as int,
                        old(self).back as int,
                        i,
                    ),
                ),
            ok ==> forall|e: int|
                old(self).full_store_total() <= e < old(s).count() ==> #[trigger] final(s).store(
                    e,
                ).first(q as int) == pages - window_page_count(pages as int, old(self).back as int),
    {
        let (full, more, stores) = (
            self.prefix_cache.full_stores(),
            self.windowed_pages.count(),
            s.stores(),
        );
        let before = pages.saturating_sub(self.back);
        let ghost (me, first, way, n, back) = (
            *self,
            *s,
            self.way@,
            pages as int,
            self.back as int,
        );
        let ghost all = maps(me.prefix_cache.cache()) + Seq::new(
            more as nat,
            |i: int| me.windowed_pages.cached(i),
        );
        proof {
            reveal(WindowedPages::goes_on);
            lemma_itself(first, q as int);
            self.lemma_all_pools(first, run);
            assert(first.count() == full + more) by {
                reveal(windowed_pools);
            }
        }
        let mut i: usize = 0;
        while i < more
            invariant
                me == *old(self) && first == *old(s) && *self == (Windowed {
                    list: self.list,
                    ..me
                }) && way == me.way@ && n == pages <= way.len() && back == me.back,
                i <= more == me.windowed_pages.stores() && full == me.full_store_total() && stores
                    == first.count() == full + more && s.count() == first.count()
                    && s.request_slot_holders().len() == first.request_slot_holders().len()
                    && me.windowed_pages.inv(),
                way.no_duplicates() && me.windowed_pages.goes_on(way, n, back) && before == n
                    - window_page_count(n, back),
                self.right(*s, run) && s.unchanged_except(first, q as int) && s.marks()
                    == first.marks(),
                q < s.request_slot_holders().len() && s.request_slot_holders()[q as int] is Some
                    && s.request_slot_holders()[q as int]->0.first_open_pages.len() == s.count()
                    && s.request_slot_holders()[q as int]->0.holder_id
                    == first.request_slot_holders()[q as int]->0.holder_id,
                forall|k: int|
                    0 <= k < first.marks().len() ==> (#[trigger] first.marks()[k]).request_slot
                        != q,
                all == maps(me.prefix_cache.cache()) + Seq::new(
                    more as nat,
                    |i: int| me.windowed_pages.cached(i),
                ) && pools_right(*s, all),
                forall|e: int| 0 <= e < full ==> #[trigger] s.untouched(first, e, q as int),
                forall|x: int|
                    0 <= x < i ==> s.holds_exactly_closed_pages(
                        full + x,
                        q as int,
                        #[trigger] me.windowed_pages.list_of(way, n, back, x),
                    ),
                forall|e: int|
                    full <= e < full + i ==> #[trigger] s.store(e).first(q as int) == before,
                forall|x: int|
                    i <= x < more ==> #[trigger] s.holds_exactly_closed_pages(
                        full + x,
                        q as int,
                        Seq::empty(),
                    ),
            decreases more - i,
        {
            let ghost had = *s;
            self.list.clear();
            self.windowed_pages.list(self.way.as_slice(), pages, self.back, i, &mut self.list);
            proof {
                reveal(Stores::only_slot_started);
                assert(self.list@ =~= me.windowed_pages.list_of(way, n, back, i as int));
                me.windowed_pages.lemma_list(way, n, back, i as int);
                assert(all[full + i as int] == me.windowed_pages.cached(i as int));
                assert(cached_path_ok(self.list@, all[full + i as int])) by {
                    reveal(cached_path_ok);
                }
                assert(s.holds_exactly_closed_pages(full + i as int, q as int, Seq::empty()));
            }
            let ok = s.begin_in(full + i, q, self.list.as_slice(), Ghost(all));
            let ghost mid = *s;
            proof {
                lemma_but_twice(first, had, mid, q as int, q as int);
                self.lemma_right_moves(had, mid, q as int, run);
                assert(mid.count() == first.count() && mid.request_slot_holders().len()
                    == first.request_slot_holders().len()) by {
                    reveal(Stores::slots_unchanged_except);
                    reveal(Stores::pass_positions_stay);
                }
                assert forall|e: int| 0 <= e < full implies #[trigger] mid.untouched(
                    first,
                    e,
                    q as int,
                ) by {
                    assert(had.untouched(first, e, q as int) && mid.untouched(had, e, q as int));
                }
            }
            if !ok {
                return false;
            }
            s.set_first_page(full + i, q, before);
            proof {
                lemma_but_twice(first, mid, *s, q as int, q as int);
                self.lemma_right_moves(mid, *s, q as int, run);
                assert(s.count() == first.count() && s.request_slot_holders().len()
                    == first.request_slot_holders().len()) by {
                    reveal(Stores::slots_unchanged_except);
                    reveal(Stores::pass_positions_stay);
                }
                self.lemma_all_pools(*s, run);
                assert forall|e: int| 0 <= e < full implies #[trigger] s.untouched(
                    first,
                    e,
                    q as int,
                ) by {
                    assert(mid.untouched(first, e, q as int) && s.store(e) == mid.store(e));
                }
                assert forall|x: int| 0 <= x < i + 1 implies s.holds_exactly_closed_pages(
                    full + x,
                    q as int,
                    #[trigger] me.windowed_pages.list_of(way, n, back, x),
                ) by {
                    if x < i {
                        assert(had.holds_exactly_closed_pages(
                            full + x,
                            q as int,
                            me.windowed_pages.list_of(way, n, back, x),
                        ));
                        assert(mid.untouched(had, full + x, q as int) && s.store(full + x)
                            == mid.store(full + x));
                    }
                }
                assert forall|e: int| full <= e < full + i + 1 implies #[trigger] s.store(e).first(
                    q as int,
                ) == before by {
                    if e < full + i {
                        assert(had.store(e).first(q as int) == before && mid.store(e).first(
                            q as int,
                        ) == had.store(e).first(q as int) && s.store(e) == mid.store(e));
                    }
                }
                assert forall|x: int|
                    i + 1 <= x < more implies #[trigger] s.holds_exactly_closed_pages(
                    full + x,
                    q as int,
                    Seq::empty(),
                ) by {
                    assert(had.holds_exactly_closed_pages(full + x, q as int, Seq::empty()));
                    assert(mid.untouched(had, full + x, q as int) && s.store(full + x) == mid.store(
                        full + x,
                    ));
                }
            }
            i += 1;
        }
        true
    }

    /// **What `right` says**, for a user that has clauses of its own over the cache's pages.
    pub proof fn lemma_right(&self, s: Stores, run: Loc)
        requires
            self.right(s, run),
        ensures
            self.prefix_cache().right(s, run) && self.prefix_cache().untaken_evicted_marks().len()
                == 0 && s.inv() && s.units() is None,
            self.windowed_pages().inv() && self.back() > 0 && self.windowed_pages().marks()
                >= s.store(0).pool().pages(),
            windowed_pools(self.windowed_pages(), s, self.full_store_total()) && of_marks(
                self.windowed_pages(),
                self.prefix_cache().cache().cached(0),
                Seq::empty(),
            ),
    {
        assert(self.prefix_cache.untaken_evicted_marks() =~= Seq::empty());
    }

    /// **The steps of evicted pages are released**, once a scheduler iteration, after the launch
    /// ([`PrefixCacheCoordinator::release_evicted_steps`]). No page changes.
    pub fn release_evicted_steps(
        &mut self,
        line: &mut Lineage,
        on: &[usize],
        Ghost(s): Ghost<Stores>,
    )
        requires
            old(line).inv() && old(self).right(s, old(line).name()) && old(
                self,
            ).prefix_cache().matches_lineage(*old(line)),
        ensures
            final(line).inv() && final(line).same_run(*old(line)),
            final(self).right(s, final(line).name()) && final(self).prefix_cache().matches_lineage(
                *final(line),
            ) && final(self).prefix_cache().keeps_hits(&old(self).prefix_cache()),
            final(self).prefix_cache().cache() == old(self).prefix_cache().cache()
                && all_steps_in_use(final(self).prefix_cache().late(), on@),
            final(self).windowed_pages() == old(self).windowed_pages() && final(self).back() == old(
                self,
            ).back(),
            forall|u: StepHandle| #[trigger]
                old(line).fact(u) is Some && (!old(line).is_claimed(u) || !is_evicted_step(
                    old(self).prefix_cache().late(),
                    u,
                ) || is_step_in_use(on@, old(line).fact(u)->0)) ==> final(line).keeps(
                    *old(line),
                    u,
                ),
    {
        self.prefix_cache.release_evicted_steps(line, on, Ghost(s));
    }

    /// The tree's pages and the table's are together the cache's pages in all stores.
    proof fn lemma_all_pools(&self, s: Stores, run: Loc)
        requires
            self.right(s, run),
        ensures
            pools_right(
                s,
                maps(self.prefix_cache.cache()) + Seq::new(
                    self.windowed_pages.stores() as nat,
                    |i: int| self.windowed_pages.cached(i),
                ),
            ),
    {
        reveal(windowed_pools);
        reveal(pools_right);
        self.prefix_cache.lemma_pools(s, run);
        let (c, full) = (self.prefix_cache.cache(), self.full_store_total());
        let all = maps(c) + Seq::new(
            self.windowed_pages.stores() as nat,
            |i: int| self.windowed_pages.cached(i),
        );
        assert forall|e: int| 0 <= e < all.len() implies pool_right(
            #[trigger] s.store(e).pool(),
            all[e],
        ) by {
            if e >= full {
                assert(all[e] == self.windowed_pages.cached(e - full));
                assert(s.store(full + (e - full)) == s.store(e));
            } else {
                assert(all[e] == maps(c)[e]);
            }
        }
    }

    /// **The invariant holds after every change of one request slot that keeps the cache's pages,
    /// and in the first stores the number of the request's first page**
    /// ([`PrefixCacheCoordinator::lemma_right_stays`]).
    pub proof fn lemma_right_moves(&self, was: Stores, now: Stores, q: int, run: Loc)
        requires
            self.right(was, run) && now.inv() && now.unchanged_except(was, q) && stays_cached(
                was,
                now,
            ) && now.units() == was.units(),
            0 <= q < was.request_slot_holders().len() ==> forall|e: int|
                0 <= e < self.full_store_total() ==> (#[trigger] now.store(e)).first(q)
                    == was.store(e).first(q),
        ensures
            self.right(now, run),
    {
        self.prefix_cache.lemma_some(was, run);
        lemma_windowed_stays(self.windowed_pages, was, now, self.full_store_total());
        self.prefix_cache.lemma_right_stays(was, now, q, run);
    }

    /// **The invariant also holds after any number of changes of the request slots** that keep the
    /// cache's pages, as long as every request slot still has all its pages of the first stores.
    pub proof fn lemma_right_kept(&self, was: Stores, now: Stores, run: Loc)
        requires
            self.right(was, run) && now.inv() && stays_cached(was, now) && claims_stay(
                was.units(),
                now.units(),
            ) && no_front_released(now, self.full_store_total()),
        ensures
            self.right(now, run),
    {
        reveal(claims_stay);
        self.prefix_cache.lemma_some(was, run);
        lemma_windowed_stays(self.windowed_pages, was, now, self.full_store_total());
        self.prefix_cache.lemma_right_kept(was, now, run);
    }

    /// **Inserts the first waiting page of a request into the cache in every store, or in none**
    /// ([`PrefixCacheCoordinator::offer`]). An equal page that the cache already has stays beside
    /// it, even one that lost its windowed pages.
    pub fn offer(
        &mut self,
        s: &mut Stores,
        line: &mut Lineage,
        t: StepHandle,
        page: &OfferedPage<'_>,
        now: u64,
    ) -> (r: Result<(), StepHandle>)
        requires
            old(self).right(*old(s), old(line).name()) && old(line).inv() && old(line).width() == 4
                && old(self).prefix_cache().matches_lineage(*old(line)),
            old(s).marks().len() > 0 && old(s).marks()[0] == (PageToOffer {
                request_slot: page.request_slot,
                page_index: page.page,
            }),
            page.tokens_end_with_page(old(self).prefix_cache().cache().page_token_bytes()),
            page.page > 0 ==> slot_page_matches_mark(
                old(self).prefix_cache().cache(),
                *old(s),
                page.request_slot as int,
                page.text@,
                page.page - 1,
            ),
            joins_on(old(self).prefix_cache().cache(), *old(s), *page, old(line).fact(t)->0.chain),
            old(line).fact(t) matches Some(f) && f.step == Some(StepId(page.number as nat))
                && f.token_ids == Some(page.text@),
        ensures
            final(self).right(*final(s), final(line).name()) && final(self).back() == old(
                self,
            ).back() && final(line).inv() && final(self).prefix_cache().matches_lineage(
                *final(line),
            ),
            final(line).same_run(*old(line)) && forall|u: StepHandle| #[trigger]
                old(line).fact(u) is Some && u.place() != t.place() ==> final(line).keeps(
                    *old(line),
                    u,
                ),
            final(s).unchanged_except(*old(s), -1) && final(s).request_slot_holders() == old(
                s,
            ).request_slot_holders() && final(s).marks() == old(s).marks().drop_first(),
            final(s).inv() && final(s).units() == old(s).units(),
            final(self).prefix_cache().keeps_hits(&old(self).prefix_cache())
                && final(self).full_store_total() == old(self).full_store_total()
                && final(self).prefix_cache().cache().page_token_bytes() == old(
                self,
            ).prefix_cache().cache().page_token_bytes(),
            match r {
                Ok(_) => {
                    let (w, n) = (
                        page.text@,
                        old(s).store(0).list(page.request_slot as int)[page.page as int] as int,
                    );
                    let (c, d) = (
                        old(self).prefix_cache().cache(),
                        final(self).prefix_cache().cache(),
                    );
                    &&& final(line).is_claimed(t) && !c.marks_by_page().contains_key(n)
                        && d.marks_by_page().contains_key(n) && d.marks_by_page()
                        == c.marks_by_page().insert(n, d.marks_by_page()[n])
                    &&& d.marks_by_page()[n].fact == old(line).fact(t)->0
                        && d.marks_by_page()[n].before == cached_parent_of(*old(s), *page)
                    &&& kept_more(
                        final(self).prefix_cache().cache(),
                        old(self).prefix_cache().cache(),
                        old(line).fact(t)->0,
                    )
                    &&& has_pages(
                        final(self).prefix_cache().cache(),
                        *final(s),
                        page.request_slot as int,
                        w,
                        page.page as int,
                    )
                    &&& page.page > 0 ==> has_pages(
                        old(self).prefix_cache().cache(),
                        *old(s),
                        page.request_slot as int,
                        w,
                        page.page - 1,
                    )
                    &&& final(self).windowed_pages().but(&old(self).windowed_pages(), n)
                    &&& final(self).windowed_pages().mark_pages(n) matches Some(ps) && forall|
                        i: int,
                    |
                        0 <= i < ps.len() ==> #[trigger] ps[i] == final(s).store(
                            old(self).full_store_total() + i,
                        ).list(page.request_slot as int)[page.page - final(s).store(
                            old(self).full_store_total() + i,
                        ).first(page.request_slot as int)]
                },
                Err(back) => {
                    &&& back == t && final(line).fact(t) == old(line).fact(t)
                        && final(line).is_claimed(t) == old(line).is_claimed(t)
                    &&& final(self).windowed_pages() == old(self).windowed_pages() && kept_less(
                        final(self).prefix_cache().cache(),
                        old(self).prefix_cache().cache(),
                    ) && final(self).prefix_cache().cache().marks_by_page() == old(
                        self,
                    ).prefix_cache().cache().marks_by_page()
                    &&& forall|e: int|
                        0 <= e < old(s).count() ==> #[trigger] final(s).store(e) == old(s).store(e)
                },
            },
    {
        proof {
            reveal(marks_subset);
        }
        proof {
            reveal(kept_less);
            reveal(kept_more);
        }
        proof {
            reveal(of_marks);
            reveal(has_page);
            reveal(has_pages);
            reveal(page_inserted);
            reveal(WindowedPages::but);
        }
        let ghost (me, first, w) = (*self, *s, page.text@);
        let m = PageToOffer { request_slot: page.request_slot, page_index: page.page };
        let ghost run = line.name();
        let full = self.prefix_cache.full_stores();
        proof {
            self.lemma_new_mark(
                first,
                run,
                m,
                first.store(0).list(page.request_slot as int)[page.page as int] as int,
            );
            self.prefix_cache.lemma_some(first, run);
        }
        let n = s.pages_of(0, page.request_slot)[page.page];
        // Whose page it is, and whether its client supplied all tokens up to its end. Only the
        // order uses this.
        let by = match line.request(&t) {
            Some(q) => q.0,
            None => 0,
        };
        let given = line.input_steps(&t).is_some();
        match self.prefix_cache.offer(s, line, t, page, now) {
            Ok(()) => {
                adopt_windowed_pages(
                    &mut self.windowed_pages,
                    s,
                    full,
                    n,
                    m,
                    &mut self.room,
                    Ghost(first),
                );
                proof {
                    let c = self.prefix_cache.cache();
                    self.prefix_cache.lemma_some(*s, line.name());
                    assert(has_pages(c, *s, page.request_slot as int, w, page.page as int));
                    c.lemma_end(n as int);
                    assert(marks_subset(
                        me.prefix_cache.cache().marks_by_page(),
                        c.marks_by_page(),
                    ));
                    assert(s.store(0).list(page.request_slot as int) == first.store(0).list(
                        page.request_slot as int,
                    )) by {
                        reveal(Stores::slots_unchanged_except);
                        reveal(Stores::pass_positions_stay);
                    }
                    assert(c.cached(0).contains_key(n as int));
                    assert forall|x: int|
                        (#[trigger] self.windowed_pages.mark_pages(x)) is Some implies c.cached(
                        0,
                    ).contains_key(x) by {
                        if x != n {
                            assert(me.windowed_pages.mark_pages(x) is Some);
                            me.lemma_ends_stay(self, x);
                        }
                    }
                    assert(self.prefix_cache.untaken_evicted_marks().len() == 0);
                    reveal(Stores::slots_unchanged_except);
                    reveal(Stores::pass_positions_stay);
                    reveal(moves_on);
                    reveal(pass_positions_stay);
                }
                let (list, k) = (s.pages_of(0, page.request_slot), page.page);
                self.order.insert(list, k, self.back, by, given, page.diverges);
                // Other requests may begin before the end of a prompt, and this request does not
                // read the windowed pages there any more once its answer is long enough. So they
                // are offloaded at once, and not only when the token sequence is idle.
                let ghost put = self.prefix_cache;
                if self.order.ends_a_prompt(list, k) && 0 < k && k <= list.len() {
                    self.prefix_cache.copy_may_begin(s, list[k - 1], Ghost(line.name()));
                }
                proof {
                    put.cache().lemma_same_self();
                    if self.prefix_cache != put {
                        self.prefix_cache.cache().lemma_same(&put.cache());
                    }
                    self.prefix_cache.lemma_hits_kept(&put, &me.prefix_cache);
                    self.prefix_cache.lemma_some(*s, line.name());
                    reveal(PrefixCacheCoordinator::matches_lineage);
                    assert(self.prefix_cache.cache().cached(0) == put.cache().cached(0));
                    assert(self.prefix_cache.cache().marks_by_page()
                        == put.cache().marks_by_page());
                }
                Ok(())
            },
            Err(t) => {
                proof {
                    let c = self.prefix_cache.cache();
                    self.prefix_cache.lemma_some(*s, line.name());
                    assert forall|x: int|
                        (#[trigger] self.windowed_pages.mark_pages(x)) is Some implies c.cached(
                        0,
                    ).contains_key(x) by {
                        me.lemma_ends_stay(self, x);
                    }
                    reveal(windowed_pools);
                    reveal(Stores::slots_unchanged_except);
                    reveal(Stores::pass_positions_stay);
                    reveal(moves_on);
                    reveal(pass_positions_stay);
                }
                Err(t)
            },
        }
    }

    /// A page of the first store that belonged to a mark still does, if no mark was removed.
    proof fn lemma_ends_stay(&self, now: &Self, p: int)
        requires
            self.prefix_cache.cache().inv() && now.prefix_cache.cache().inv()
                && self.full_store_total() > 0 && now.full_store_total() == self.full_store_total()
                && self.prefix_cache.cache().cached(0).contains_key(p),
            marks_subset(
                self.prefix_cache.cache().marks_by_page(),
                now.prefix_cache.cache().marks_by_page(),
            ),
        ensures
            now.prefix_cache.cache().cached(0).contains_key(p),
    {
        reveal(marks_subset);
        let n = self.prefix_cache.cache().lemma_page_end(0, p);
        self.prefix_cache.cache().lemma_end(n);
        now.prefix_cache.cache().lemma_end(n);
        assert(now.prefix_cache.cache().cached(0).contains_key(
            now.prefix_cache.cache().marks_by_page()[n].pages[0],
        ));
    }

    /// The offered page waits, so it belongs to its request slot alone in every store, and the
    /// table has nothing under its number.
    proof fn lemma_new_mark(&self, s: Stores, run: Loc, m: PageToOffer, n: int)
        requires
            self.right(s, run) && s.marks().len() > 0 && s.marks()[0] == m && n == s.store(0).list(
                m.request_slot as int,
            )[m.page_index as int],
        ensures
            self.windowed_pages.mark_pages(n) is None && 0 <= n < self.windowed_pages.marks(),
            m.request_slot < s.request_slot_holders().len()
                && s.request_slot_holders()[m.request_slot as int] is Some && m.page_index
                < s.store(0).list(m.request_slot as int).len(),
            forall|e: int| 0 <= e < s.count() ==> #[trigger] s.slot_alone_holds_marked(m, e),
    {
        reveal(of_marks);
        reveal(has_page);
        let q = m.request_slot as int;
        s.lemma_mark(0);
        self.prefix_cache.lemma_some(s, run);
        self.prefix_cache.lemma_pools(s, run);
        assert(s.may_wait(m, 0) && s.store(0).first(q) == 0);
        s.lemma_request_slot(0, q);
        lemma_holds(
            s.store(0).pool(),
            s.request_slot_holders()[q]->0.holder_id,
            s.store(0).list(q),
            s.request_slot_holders()[q]->0.first_open_pages[0],
            m.page_index as int,
        );
        reveal(pools_right);
        assert(s.page_index_in_list(m, 0) == m.page_index);
        assert(s.store(0).pool().owner(n) == (PageOwner::SoleWriter {
            holder: s.request_slot_holders()[q]->0.holder_id,
        }));
        assert(!s.store(0).pool().owner(n).holders().contains(cache_holder()));
        reveal(pool_right);
        assert(maps(self.prefix_cache.cache())[0] == self.prefix_cache.cache().cached(0));
        assert(pool_right(s.store(0).pool(), maps(self.prefix_cache.cache())[0]));
        assert(!self.prefix_cache.cache().cached(0).contains_key(n));
        assert forall|e: int| 0 <= e < s.count() implies #[trigger] s.slot_alone_holds_marked(
            m,
            e,
        ) by {
            assert(s.may_wait(m, e));
        }
    }
}

/// A page of a list with one more entry, if it is not that entry, is in the list without it.
proof fn lemma_still_there(list: Seq<u32>, last: u32, p: int)
    requires
        has_page(list.push(last), p) && p != last,
    ensures
        has_page(list, p),
{
    reveal(has_page);
    let all = list.push(last);
    let i = choose|i: int| 0 <= i < all.len() && #[trigger] all[i] == p;
    assert(list[i] == p);
}

/// `Stores::unchanged_except` holds between equal stores, for any request slot `q`.
proof fn lemma_itself(s: Stores, q: int)
    ensures
        s.unchanged_except(s, q),
{
    reveal(Stores::slots_unchanged_except);
    reveal(Stores::pass_positions_stay);
    reveal(moves_on);
    reveal(pass_positions_stay);
}

/// The table's pages stay the cache's after a change that keeps the cache's pages.
pub(super) proof fn lemma_windowed_stays(t: WindowedPages, was: Stores, now: Stores, full: int)
    requires
        windowed_pools(t, was, full) && stays_cached(was, now) && 0 <= full,
    ensures
        windowed_pools(t, now, full),
        forall|e: int|
            0 <= e < was.count() ==> (#[trigger] now.store(e)).pool().pages() == was.store(
                e,
            ).pool().pages(),
{
    reveal(windowed_pools);
    reveal(stays_cached);
    reveal(holder_unaffected);
    reveal(pool_right);
    reveal(Stores::slots_unchanged_except);
    reveal(Stores::pass_positions_stay);
    reveal(moves_on);
    reveal(pass_positions_stay);
    assert forall|e: int| 0 <= e < was.count() implies (#[trigger] now.store(e)).pool().pages()
        == was.store(e).pool().pages() by {
        assert(holder_unaffected(was.store(e).pool(), now.store(e).pool(), cache_holder()));
    }
    assert forall|i: int| 0 <= i < t.stores() implies pool_right(
        now.store(full + i).pool(),
        #[trigger] t.cached(i),
    ) by {
        assert(pool_right(was.store(full + i).pool(), t.cached(i)));
        assert(holder_unaffected(
            was.store(full + i).pool(),
            now.store(full + i).pool(),
            cache_holder(),
        ));
    }
}

} // verus!
#[cfg(test)]
impl<C: PrefixMarks> Windowed<C> {
    /// What the order was made with.
    pub(super) fn order(&self) -> &C::WindowedOrder {
        &self.order
    }
}

#[cfg(test)]
mod tests {
    //! Which windowed pages are freed, with the real stores and a stand-in for the tree. A step
    //! reads two pages back.
    use super::super::tiered_marks::{HostCachePlaces, TieredMarks};
    use super::super::transfer_requests::tests::{run, step_of, List, WindowInTurn, BEGINS, HELD};
    use super::super::transfer_requests::OutCopies;
    use super::super::windowed_pools::let_go;
    use super::{WindowedPages, PrefixCacheCoordinator, Stores, Windowed};
    use crate::session::control::marks::order::WindowedPageOrder;
    use crate::session::control::marks::{PagePut, PrefixMarks};
    use coral_memory_pools::host_cache::HostCachePools;
    use crate::session::control::Lineage;
    use coral_memory_pools::request_slots::PageToOffer;
    use vstd::prelude::Ghost;

    /// An empty cache with room for `windowed_pages` windowed pages, for `request_slots` request
    /// slots.
    fn empty(windowed_pages: u32, request_slots: usize) -> (Windowed<List>, Stores) {
        let all = 64;
        let s = Stores::new(&[all, windowed_pages], request_slots, 16, None);
        let t = WindowedPages::new(all as usize, 1).expect("one store behind a window");
        let order = WindowInTurn::new(all as usize, false).expect("so many marks");
        let prefix_cache = PrefixCacheCoordinator::new(
            List::default(),
            all as usize,
            1,
            true,
            Ghost::assume_new(),
            Ghost::assume_new(),
        );
        (
            Windowed::new(
                prefix_cache,
                t,
                order,
                2,
                windowed_pages as usize,
                Ghost::assume_new(),
                Ghost::assume_new(),
            ),
            s,
        )
    }

    /// The next `pages` pages of the prompt in request slot `q` are full and inserted into the
    /// cache. The request slot still holds them all, as a running step does. Returns the marks of
    /// all its pages.
    fn runs(w: &mut Windowed<List>, s: &mut Stores, q: usize, pages: usize) -> Vec<u32> {
        let from = s.pages_of(0, q).len();
        for _ in 0..pages {
            assert!(s.grow(0, q) && s.grow(1, q));
        }
        s.judged(q, Ghost::assume_new());
        for page in from..from + pages {
            s.queue_page_for_cache(PageToOffer {
                request_slot: q,
                page_index: page,
            });
            assert!(s.offer(1));
            let (list, p) = (s.pages_of(0, q).to_vec(), s.pages_of(1, q)[page]);
            w.windowed_pages.put(list[page], &[p]);
            w.order.insert(&list, page, 2, q as u64, true, false);
        }
        s.pages_of(0, q).to_vec()
    }

    /// Which of the marks still have their windowed page.
    fn have_pages(w: &Windowed<List>, marks: &[u32]) -> Vec<bool> {
        marks
            .iter()
            .map(|n| w.windowed_pages.has_windowed_pages(*n))
            .collect()
    }

    /// **A page that a token sequence left behind is freed first, even if a step still read it when
    /// room was needed before.** A request's step holds all four of its pages, so the page of
    /// another request that paused earlier is freed. Later the first request pauses too: it loses
    /// what it left behind and keeps its end.
    #[test]
    fn a_page_out_of_the_window_that_was_still_held_goes_first() {
        let (mut w, mut s) = empty(8, 2);
        let other = runs(&mut w, &mut s, 1, 1);
        s.release_whole_request_slot(1);
        let one = runs(&mut w, &mut s, 0, 4);
        assert!(w.make_windowed_room(&mut s, 4, Ghost::assume_new()));
        assert_eq!(
            (have_pages(&w, &one), have_pages(&w, &other)),
            (vec![true; 4], vec![false])
        );
        s.release_whole_request_slot(0);
        assert!(w.make_windowed_room(&mut s, 6, Ghost::assume_new()));
        assert_eq!(have_pages(&w, &one), [false, false, true, true]);
    }

    /// **A call asks each mark once**: if every page is held it returns `false`, and a page that
    /// can be freed is found after all that are held.
    #[test]
    fn a_call_asks_every_mark_and_ends() {
        let (mut w, mut s) = empty(16, 3);
        let held = [runs(&mut w, &mut s, 0, 6), runs(&mut w, &mut s, 1, 6)].concat();
        assert!(!w.make_windowed_room(&mut s, 5, Ghost::assume_new()));
        let last = runs(&mut w, &mut s, 2, 2);
        s.release_whole_request_slot(2);
        assert!(w.make_windowed_room(&mut s, 4, Ghost::assume_new()));
        assert_eq!(
            (have_pages(&w, &held), have_pages(&w, &last)),
            (vec![true; 12], vec![false; 2])
        );
    }

    /// **A mark that is removed from the cache is removed from the order**, whether its page was
    /// evicted from the tree or its request had a fault.
    #[test]
    fn who_leaves_the_cache_leaves_the_order() {
        let (mut w, mut s) = empty(8, 2);
        let one = runs(&mut w, &mut s, 0, 3);
        let other = runs(&mut w, &mut s, 1, 3);
        w.drop_listed(&mut s, 0, Ghost::assume_new());
        assert_eq!(have_pages(&w, &one), [false; 3]);
        w.prefix_cache.went.extend_from_slice(&other);
        w.drain(&mut s, Ghost::assume_new());
        assert_eq!(
            (have_pages(&w, &other), w.order.oldest()),
            (vec![false; 3], None)
        );
    }

    /// **A duplicate is evicted only if the way that stays serves as well**, at each of its pages
    /// and not only at the last one. An older request has ended, and another one computed the same
    /// three pages. A step reads two pages back.
    #[test]
    fn a_copy_with_its_window_does_not_go_for_a_way_with_a_gap() {
        // Which page of the newer way lost its windowed page, and which duplicates stay.
        for (lost, stay) in [
            (None, [false; 3]),
            (Some(0), [true, true, false]),
            (Some(1), [true; 3]),
            (Some(2), [true; 3]),
        ] {
            let (mut w, mut s) = empty(16, 2);
            let old = runs(&mut w, &mut s, 1, 3);
            s.release_whole_request_slot(1);
            let new = runs(&mut w, &mut s, 0, 3);
            let mut line = run();
            for (k, (a, b)) in old.iter().zip(&new).enumerate() {
                w.prefix_cache.cache.stand_equal(
                    (*a, step_of(&mut line, 2 * k as u32).0),
                    (*b, step_of(&mut line, 2 * k as u32 + 1).0),
                );
            }
            if let Some(k) = lost {
                let_go(&mut w.windowed_pages, &mut s, 1, new[k], &mut w.room);
            }
            w.evict_duplicates(
                &mut s,
                PageToOffer {
                    request_slot: 0,
                    page_index: 2,
                },
                Ghost::assume_new(),
            );
            assert_eq!(
                (have_pages(&w, &old), w.prefix_cache.cache.stand(&old)),
                (stay.to_vec(), stay.to_vec()),
                "lost: {lost:?}"
            );
            assert_eq!(w.prefix_cache.cache.stand(&new), [true; 3]);
        }
    }

    /// **A windowed page whose writer still runs is not dropped for lack of a copy**, just as a
    /// page of the first store is not: it is offloaded once that record is over. It is dropped only
    /// if the host's memory has no place.
    #[test]
    fn a_page_behind_the_window_waits_for_its_writer() {
        for running in [false, true] {
            for (copies, kept) in [
                (OutCopies::MayGo, true),
                (OutCopies::InFlight, true),
                (OutCopies::Full, false),
            ] {
                let (mut line, mut s) = (run(), Stores::new(&[2, 1], 1, 8, None));
                let table = TieredMarks::new(List::default(), 16, 2, 1, 0).expect("so few marks");
                let prefix_cache = PrefixCacheCoordinator::new(
                    table,
                    2,
                    1,
                    true,
                    Ghost::assume_new(),
                    Ghost::assume_new(),
                );
                let windowed_pages = WindowedPages::new(2, 1).expect("one store behind a window");
                let order = WindowInTurn::new(2, false).expect("so many marks");
                let mut w = Windowed::new(
                    prefix_cache,
                    windowed_pages,
                    order,
                    2,
                    1,
                    Ghost::assume_new(),
                    Ghost::assume_new(),
                );
                // One page of each store: record 1 wrote them, and their request is over.
                assert!(s.try_assign_request_slot(0) && s.grow(0, 0) && s.grow(1, 0));
                let (n, p) = (s.pages_of(0, 0)[0], s.pages_of(1, 0)[0]);
                s.launch(1, &[], &mut vec![], Ghost::assume_new());
                s.judged(0, Ghost::assume_new());
                s.queue_page_for_cache(PageToOffer {
                    request_slot: 0,
                    page_index: 0,
                });
                assert!(s.offer(1));
                let ((step, number), tail) = (step_of(&mut line, 0), 0_u32.to_le_bytes());
                let new = PagePut {
                    tail: &tail,
                    number,
                    pages: &[n],
                    recurrent_state: false,
                    diverges: false,
                    now: number,
                };
                assert!(w
                    .prefix_cache
                    .cache
                    .put(Ghost::assume_new(), &(), Ghost::assume_new(), step, &new)
                    .is_ok());
                w.windowed_pages.put(n, &[p]);
                w.order.insert(&[n], 0, 2, 1, true, false);
                s.release_whole_request_slot(0);
                if !running {
                    s.finish_invocation_in_stores(1);
                }
                w.makes_room(&mut s, (0, 1), None, 0, copies, Ghost::assume_new());
                assert_eq!(
                    w.windowed_pages.has_windowed_pages(n),
                    kept,
                    "writer running: {running}, kept: {kept}"
                );
            }
        }
    }

    /// A prompt of one page whose answer is still being written: its request holds the page of the
    /// first store and released the windowed one, which is before the end of the prompt. `said`: an
    /// offload may begin there. The third value is the page of the first store.
    fn a_prompts_end_beside_its_answer(
        said: bool,
    ) -> (Windowed<TieredMarks<List>>, Stores, u32, Lineage) {
        let (mut line, mut s) = (run(), Stores::new(&[2, 1], 1, 8, None));
        let table = TieredMarks::new(List::default(), 16, 2, 4, 0)
            .expect("so few marks")
            .with_window(4);
        let prefix_cache = PrefixCacheCoordinator::new(
            table,
            2,
            1,
            true,
            Ghost::assume_new(),
            Ghost::assume_new(),
        );
        let windowed_pages = WindowedPages::new(2, 1).expect("one store behind a window");
        let order = WindowInTurn::new(2, true).expect("so many marks");
        let mut w = Windowed::new(
            prefix_cache,
            windowed_pages,
            order,
            2,
            1,
            Ghost::assume_new(),
            Ghost::assume_new(),
        );
        assert!(s.try_assign_request_slot(0) && s.grow(0, 0) && s.grow(1, 0));
        let (n, p) = (s.pages_of(0, 0)[0], s.pages_of(1, 0)[0]);
        s.launch(1, &[], &mut vec![], Ghost::assume_new());
        s.judged(0, Ghost::assume_new());
        s.queue_page_for_cache(PageToOffer {
            request_slot: 0,
            page_index: 0,
        });
        assert!(s.offer(1));
        let ((step, number), tail) = (step_of(&mut line, 0), 0_u32.to_le_bytes());
        let new = PagePut {
            tail: &tail,
            number,
            pages: &[n],
            recurrent_state: false,
            diverges: false,
            now: number,
        };
        assert!(w
            .prefix_cache
            .cache
            .put(Ghost::assume_new(), &(), Ghost::assume_new(), step, &new)
            .is_ok());
        w.windowed_pages.put(n, &[p]);
        // The other page is the first one of the answer.
        let list = [n, 1 - n];
        w.order.insert(&list, 0, 2, 1, true, false);
        w.order.insert(&list, 1, 2, 1, false, false);
        assert!(w.order.ends_a_prompt(&list, 1) && w.order.is_before_last_prompt_end(n));
        if said {
            w.prefix_cache.copy_may_begin(&s, n, Ghost::assume_new());
        }
        s.pass(1, 0, 1);
        s.finish_invocation_in_stores(1);
        (w, s, n, line)
    }

    /// **The pages before the end of a prompt are not dropped while they can still be offloaded**,
    /// although the answer is still being written and the token sequence is not idle. They are
    /// dropped if nothing said that an offload may begin there, or if the host's memory has no
    /// place.
    #[test]
    fn a_prompts_end_waits_for_its_copy_beside_its_answer() {
        for (said, copies, kept) in [
            (true, OutCopies::MayGo, true),
            (true, OutCopies::InFlight, true),
            (true, OutCopies::Full, false),
            (false, OutCopies::MayGo, false),
        ] {
            let (mut w, mut s, n, _line) = a_prompts_end_beside_its_answer(said);
            w.makes_room(&mut s, (0, 1), None, 0, copies, Ghost::assume_new());
            assert_eq!(
                w.windowed_pages.has_windowed_pages(n),
                kept,
                "told: {said}, kept: {kept}"
            );
        }
    }

    /// **No request waits forever for such an offload**: the page is offloaded with its windowed
    /// page, or, if the host's memory has no free place for it, the piece says that none can start,
    /// and a request that lacks room gets it.
    #[test]
    fn whoever_waits_for_a_copy_that_cannot_go_is_told() {
        for places in [1, 0] {
            let (mut w, mut s, n, _line) = a_prompts_end_beside_its_answer(true);
            let mut host = HostCachePools::new(&[places, 4]);
            let p = w.next_piece(&mut s, &mut host, 8, Ghost::assume_new());
            let went = places as usize;
            assert_eq!(
                (p.device_pages.len(), p.windows.len(), p.full),
                (went, went, places == 0),
                "{places} free places"
            );
            let copies = if p.full {
                OutCopies::Full
            } else {
                OutCopies::InFlight
            };
            w.makes_room(&mut s, (0, 1), None, 0, copies, Ghost::assume_new());
            assert_eq!(w.windowed_pages.has_windowed_pages(n), places > 0);
        }
    }

    /// **Of a token sequence that is still in use, only the pages before the end of its last prompt
    /// are offloaded.** Those before them stay where they are, however many places are free: they
    /// are safe on the GPU, and in the host's memory they would only take the places of others.
    #[test]
    fn of_a_text_that_goes_on_only_its_prompts_end_goes() {
        for ends in [true, false] {
            let (mut w, mut s, n, _line) = a_prompts_end_beside_its_answer(true);
            if !ends {
                // An offload may still begin there, but another prompt is the last one.
                w.order = WindowInTurn::new(2, true).expect("so many marks");
            }
            let mut host = HostCachePools::new(&[4, 4]);
            let p = w.next_piece(&mut s, &mut host, 8, Ghost::assume_new());
            assert_eq!(
                (p.device_pages, p.full),
                (if ends { vec![n] } else { vec![] }, false),
                "its last end: {ends}"
            );
        }
    }

    /// **Only the end of a token sequence's last prompt keeps its place in the host's memory while
    /// its page is on the GPU.** Its request holds the pages of all earlier turns too, and no
    /// request continues from those.
    #[test]
    fn only_the_last_prompts_end_keeps_its_place_while_it_is_on_the_card() {
        for ends in [true, false] {
            let (mut w, mut s, n, _line) = a_prompts_end_beside_its_answer(true);
            assert!(!s.only_cache_holds_page(0, n), "a request holds it");
            if !ends {
                w.order = WindowInTurn::new(2, true).expect("so many marks");
            }
            HELD.set(usize::MAX);
            let _ok = w.prefix_cache.window_gives(|p| w.order.is_before_an_end(p));
            assert_eq!(HELD.get(), usize::from(ends), "its last end: {ends}");
            // The order is asked in this way when an offload finds no place for a windowed page.
            if ends {
                HELD.set(usize::MAX);
                let p = w.next_piece(
                    &mut s,
                    &mut HostCachePools::new(&[4, 0]),
                    8,
                    Ghost::assume_new(),
                );
                assert_eq!((HELD.get(), p.full), (1, true));
            }
        }
    }

    /// **Once its request is over, a token sequence's last prompt end is no longer passed over**,
    /// even while its page is on the GPU: otherwise the prompt ends of all conversations that are
    /// over would fill the host's memory, and the end of each new answer would be the first to go.
    /// Control: while the answer is being written, it is.
    #[test]
    fn a_prompts_end_is_passed_over_only_while_its_answer_is_written() {
        for over in [false, true] {
            let (mut w, mut s, n, _line) = a_prompts_end_beside_its_answer(true);
            if over {
                s.release_whole_request_slot(0);
            }
            assert_eq!(s.only_cache_holds_page(0, n), over);
            HELD.set(usize::MAX);
            let _piece = w.next_piece(
                &mut s,
                &mut HostCachePools::new(&[4, 0]),
                8,
                Ghost::assume_new(),
            );
            assert_eq!(HELD.get(), usize::from(!over), "the answer is over: {over}");
        }
    }

    /// **A full host cache makes room for the end of a prompt as for the end of an idle token
    /// sequence**: the token sequence that was evicted from the GPU longest ago loses its place. A
    /// host cache is full after a while, and stays full.
    #[test]
    fn a_prompts_end_gets_its_place_in_a_full_host() {
        let (mut w, mut s, n, mut line) = a_prompts_end_beside_its_answer(true);
        let mut host = HostCachePools::new(&[1, 4]);
        let cache = &mut w.prefix_cache.cache;
        let ((step, number), tail) = (step_of(&mut line, 9), 9_u32.to_le_bytes());
        let old = PagePut {
            tail: &tail,
            number,
            pages: &[1 - n],
            recurrent_state: false,
            diverges: false,
            now: number,
        };
        assert!(cache
            .put(Ghost::assume_new(), &(), Ghost::assume_new(), step, &old)
            .is_ok());
        let out = cache
            .choose_mark_to_offload(|p| p != n)
            .expect("the other text rests");
        cache.start_offload(out.mark_id, false);
        let page = host.take(0).expect("a place in the host cache");
        assert!(host.keep_filled_place(0, page));
        assert!(cache.record_offloaded(
            out.mark_id,
            HostCachePlaces {
                page,
                recurrent_state: None,
                window: None
            }
        ));
        assert!(
            cache.evict_offloaded_page(|p| p != n),
            "its page leaves the card"
        );
        assert_eq!((cache.counts(), host.free_count(0)), ((2, 1), 0));
        let p = w.next_piece(&mut s, &mut host, 8, Ghost::assume_new());
        assert_eq!(
            (p.device_pages, p.windows.len(), p.full),
            (vec![n], 1, false),
            "the end goes"
        );
        assert_eq!(
            w.prefix_cache.cache.counts(),
            (1, 1),
            "and the old text is gone"
        );
    }

    /// **The host cache keeps the copy of a page before the end of the last prompt after the GPU
    /// evicted that page**: its token sequence is idle again, and the host cache's order is told
    /// that a request may begin there. If the ends of prompts are not offloaded, there is no such
    /// copy.
    #[test]
    fn the_copy_before_a_prompts_end_outlives_its_page_on_the_card() {
        for ends in [true, false] {
            let mut line = run();
            let table = TieredMarks::new(List::default(), 16, 4, 4, 0)
                .expect("so few marks")
                .with_window(4);
            let prefix_cache = PrefixCacheCoordinator::new(
                table,
                4,
                1,
                true,
                Ghost::assume_new(),
                Ghost::assume_new(),
            );
            let windowed_pages = WindowedPages::new(4, 1).expect("one store behind a window");
            let order = WindowInTurn::new(4, ends).expect("so many marks");
            let mut w = Windowed::new(
                prefix_cache,
                windowed_pages,
                order,
                2,
                1,
                Ghost::assume_new(),
                Ghost::assume_new(),
            );
            let ((step, number), tail) = (step_of(&mut line, 0), 0_u32.to_le_bytes());
            let new = PagePut {
                tail: &tail,
                number,
                pages: &[0],
                recurrent_state: false,
                diverges: false,
                now: number,
            };
            assert!(w
                .prefix_cache
                .cache
                .put(Ghost::assume_new(), &(), Ghost::assume_new(), step, &new)
                .is_ok());
            // Page 0 is the prompt, page 1 the first of its answer.
            w.order.insert(&[0, 1], 0, 2, 1, true, false);
            w.order.insert(&[0, 1], 1, 2, 1, false, false);
            assert_eq!(
                w.order.is_before_last_prompt_end(0),
                ends,
                "a copy of it is made"
            );
            w.order.evict(0);
            BEGINS.set(None);
            w.rests(0, Ghost::assume_new(), Ghost::assume_new());
            assert_eq!(BEGINS.get(), Some(ends));
        }
    }
}
