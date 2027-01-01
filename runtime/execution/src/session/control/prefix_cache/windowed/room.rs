//! How a windowed model makes room: which pages thin out behind the window, and which doubles go,
//! before a request begins or a page is offered.
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::ways::{lemma_but_itself, lemma_but_twice};
#[cfg(verus_keep_ghost)]
use super::{fewer, lemma_lists_stay, of_marks};
#[cfg(verus_keep_ghost)]
use super::super::has_page;
#[cfg(verus_keep_ghost)]
use super::super::super::marks::{kept_less, kept_more, marks_subset};
#[cfg(verus_keep_ghost)]
use super::super::windowed_pools::only_windowed_stores;
use coral_memory_pools::request_slots::{PageToOffer, StateUnits, Stores};
use crate::session::control::marks::order::WindowedPageOrder;
use crate::session::control::marks::{CachedPageId, PrefixMarks};
use super::Windowed;
use super::super::windowed_pools::thin;
use vstd::prelude::*;
use vstd::resource::Loc;

verus! {

impl<C: PrefixMarks> Windowed<C> {
    /// **Pages are evicted until `want` are free in each store that keeps every page**
    /// ([`super::super::PrefixCacheCoordinator::make_room`]).
    pub fn make_room(&mut self, s: &mut Stores, want: usize, Ghost(run): Ghost<Loc>) -> (ok: bool)
        requires
            old(self).right(*old(s), run),
        ensures
            final(self).right(*final(s), run) && final(self).back() == old(self).back()
                && final(self).full_store_total() == old(self).full_store_total()
                && final(self).prefix_cache().cache().page_token_bytes() == old(
                self,
            ).prefix_cache().cache().page_token_bytes(),
            final(s).inv() && final(s).unchanged_except(*old(s), -1)
                && final(s).request_slot_holders() == old(s).request_slot_holders()
                && final(s).marks() == old(s).marks(),
            marks_subset(
                final(self).prefix_cache().cache().marks_by_page(),
                old(self).prefix_cache().cache().marks_by_page(),
            ),
            kept_less(final(self).prefix_cache().cache(), old(self).prefix_cache().cache()),
            ok ==> forall|e: int|
                0 <= e < final(self).full_store_total() ==> #[trigger] final(s).lack(e, want as int)
                    <= 0,
            final(self).prefix_cache().keeps_hits(&old(self).prefix_cache()) && fewer(
                final(self).windowed_pages(),
                old(self).windowed_pages(),
            ),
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
            reveal(fewer);
            reveal(has_page);
            reveal(only_windowed_stores);
        }
        let ghost (me, first) = (*self, *s);
        // A model whose steps read a store through a window keeps no states.
        let mut none = StateUnits::new(0, None);
        let ok = self.prefix_cache.make_room(s, &mut none, want, Ghost(run));
        proof {
            self.lemma_left(&me, first, *s, run);
        }
        let ghost mid = *s;
        self.drain(s, Ghost(run));
        proof {
            lemma_but_twice(first, mid, *s, -1, -1);
            assert forall|e: int| 0 <= e < self.full_store_total() implies #[trigger] s.lack(
                e,
                want as int,
            ) == mid.lack(e, want as int) by {
                assert(s.store(e) == mid.store(e));
            }
        }
        ok
    }

    /// **Frees windowed pages of marks until `want` are free in each windowed store**: first those
    /// with which nothing is lost, because no token sequence reads them any more or they are in the
    /// host's memory too.
    pub fn make_windowed_room(
        &mut self,
        s: &mut Stores,
        want: usize,
        Ghost(run): Ghost<Loc>,
    ) -> (ok: bool)
        requires
            old(self).right(*old(s), run),
        ensures
            final(self).right(*final(s), run) && final(self).back() == old(self).back(),
            final(self).prefix_cache() == old(self).prefix_cache() && fewer(
                final(self).windowed_pages(),
                old(self).windowed_pages(),
            ) && only_windowed_stores(*old(s), *final(s), old(self).full_store_total()),
            ok ==> forall|e: int|
                old(self).full_store_total() <= e < final(s).count() ==> #[trigger] final(s).lack(
                    e,
                    want as int,
                ) <= 0,
    {
        let ghost (me, first) = (*self, *s);
        let ok = self.thins(s, want, true, Ghost(run));
        if ok {
            return true;
        }
        let ghost (mid, before) = (*self, *s);
        let ok = self.thins(s, want, false, Ghost(run));
        proof {
            reveal(fewer);
            reveal(only_windowed_stores);
            lemma_but_twice(first, before, *s, -1, -1);
        }
        ok
    }

    /// Frees windowed pages in the order of [`WindowedPageOrder`] ([`thin`]), of all marks, or with
    /// `copied` only of those with which nothing is lost. The marks stay in the tree, and every hit
    /// stays valid: a request that begins checks the table again. Each mark is asked once, and one
    /// whose pages requests read keeps its position.
    pub(super) fn thins(
        &mut self,
        s: &mut Stores,
        want: usize,
        copied: bool,
        Ghost(run): Ghost<Loc>,
    ) -> (ok: bool)
        requires
            old(self).right(*old(s), run),
        ensures
            final(self).right(*final(s), run) && final(self).back() == old(self).back(),
            final(self).prefix_cache() == old(self).prefix_cache() && fewer(
                final(self).windowed_pages(),
                old(self).windowed_pages(),
            ) && only_windowed_stores(*old(s), *final(s), old(self).full_store_total()),
            ok ==> forall|e: int|
                old(self).full_store_total() <= e < final(s).count() ==> #[trigger] final(s).lack(
                    e,
                    want as int,
                ) <= 0,
    {
        let ghost (me, first) = (*self, *s);
        proof {
            reveal(fewer);
            reveal(only_windowed_stores);
            lemma_but_itself(first);
        }
        let full = self.prefix_cache.full_stores();
        let mut tries = self.windowed_pages.room();
        let mut next = self.order.oldest();
        self.list.clear();
        let mut ok = thin(
            &mut self.windowed_pages,
            s,
            full,
            self.list.as_slice(),
            want,
            &mut self.room,
        );
        proof {
            self.prefix_cache.lemma_right_first(first, *s, run);
            self.lemma_thinned(&me);
        }
        while !ok && tries > 0
            invariant
                me == *old(self) && first == *old(s) && self.right(*s, run) && self.back == me.back
                    && self.prefix_cache == me.prefix_cache && full == me.full_store_total(),
                fewer(self.windowed_pages, me.windowed_pages) && only_windowed_stores(
                    first,
                    *s,
                    full as int,
                ),
                ok ==> forall|e: int|
                    full <= e < s.count() ==> #[trigger] s.lack(e, want as int) <= 0,
            decreases tries,
        {
            tries -= 1;
            let Some(n) = next else {
                return false;
            };
            next = self.order.next_in_order(n);
            if copied && !self.order.is_left(n) && !self.is_copied(n, Ghost(*s), Ghost(run)) {
                continue;
            }
            let ghost (mid, before) = (*self, *s);
            self.list.clear();
            self.list.push(n);
            ok =
            thin(&mut self.windowed_pages, s, full, self.list.as_slice(), want, &mut self.room);
            if !self.windowed_pages.has_windowed_pages(n) {
                self.order.evict(n);
            }
            proof {
                reveal(fewer);
                reveal(only_windowed_stores);
                self.prefix_cache.lemma_right_first(before, *s, run);
                self.lemma_thinned(&mid);
                lemma_but_twice(first, before, *s, -1, -1);
            }
        }
        ok
    }

    /// Whether the windowed page of mark `n` is in the host's memory too.
    pub(super) fn is_copied(&self, n: u32, Ghost(s): Ghost<Stores>, Ghost(run): Ghost<Loc>) -> (b:
        bool)
        requires
            self.right(s, run),
    {
        proof {
            self.prefix_cache.lemma_some(s, run);
        }
        self.prefix_cache.cache.window_page_in_host_cache(CachedPageId(n))
    }

    /// **Makes room in every store**: `want` pages in those that keep every page, and
    /// `windowed_pages` in each windowed one.
    pub fn make_all_room(
        &mut self,
        s: &mut Stores,
        want: usize,
        windowed_pages: usize,
        Ghost(run): Ghost<Loc>,
    ) -> (ok: bool)
        requires
            old(self).right(*old(s), run),
        ensures
            final(self).right(*final(s), run) && final(self).back() == old(self).back()
                && final(self).full_store_total() == old(self).full_store_total()
                && final(self).prefix_cache().cache().page_token_bytes() == old(
                self,
            ).prefix_cache().cache().page_token_bytes(),
            final(s).inv() && final(s).unchanged_except(*old(s), -1)
                && final(s).request_slot_holders() == old(s).request_slot_holders()
                && final(s).marks() == old(s).marks(),
            marks_subset(
                final(self).prefix_cache().cache().marks_by_page(),
                old(self).prefix_cache().cache().marks_by_page(),
            ),
            kept_less(final(self).prefix_cache().cache(), old(self).prefix_cache().cache()),
            final(self).prefix_cache().keeps_hits(&old(self).prefix_cache()) && fewer(
                final(self).windowed_pages(),
                old(self).windowed_pages(),
            ),
    {
        proof {
            reveal(marks_subset);
        }
        proof {
            reveal(kept_less);
            reveal(kept_more);
        }
        let ghost first = *s;
        let ok = self.make_room(s, want, Ghost(run));
        let ghost mid = *s;
        let windowed_ok = self.make_windowed_room(s, windowed_pages, Ghost(run));
        proof {
            reveal(fewer);
            reveal(only_windowed_stores);
            lemma_but_twice(first, mid, *s, -1, -1);
        }
        ok && windowed_ok
    }

    /// **Evicts duplicate pages that serve no request at once**, as in
    /// [`super::super::PrefixCacheCoordinator::evict_duplicates`]: those of page `at.page` of
    /// request slot `at.request_slot`, which was just inserted, then of those before it. The way
    /// that stays, the request's own, has to serve as well at each of them: a request can resume
    /// from there, because the last pages of the window are all in the table. If one of them is
    /// missing, the duplicate stays, since its own windowed pages may be complete, and so do those
    /// before it.
    pub fn evict_duplicates(&mut self, s: &mut Stores, at: PageToOffer, Ghost(run): Ghost<Loc>)
        requires
            old(self).right(*old(s), run) && at.request_slot < old(s).request_slot_holders().len()
                && at.page_index < old(s).store(0).list(at.request_slot as int).len(),
        ensures
            final(self).right(*final(s), run) && final(self).back() == old(self).back()
                && final(self).full_store_total() == old(self).full_store_total()
                && final(self).prefix_cache().cache().page_token_bytes() == old(
                self,
            ).prefix_cache().cache().page_token_bytes(),
            final(s).inv() && final(s).unchanged_except(*old(s), -1)
                && final(s).request_slot_holders() == old(s).request_slot_holders()
                && final(s).marks() == old(s).marks(),
            marks_subset(
                final(self).prefix_cache().cache().marks_by_page(),
                old(self).prefix_cache().cache().marks_by_page(),
            ),
            kept_less(final(self).prefix_cache().cache(), old(self).prefix_cache().cache()),
            final(self).prefix_cache().keeps_hits(&old(self).prefix_cache()) && fewer(
                final(self).windowed_pages(),
                old(self).windowed_pages(),
            ),
    {
        proof {
            reveal(marks_subset);
        }
        let ghost (me, first) = (*self, *s);
        proof {
            reveal(kept_less);
            reveal(fewer);
            lemma_but_itself(first);
            self.prefix_cache.lemma_some(first, run);
            self.prefix_cache.lemma_hits_kept(&self.prefix_cache, &self.prefix_cache);
        }
        let mut k = at.page_index;
        loop
            invariant
                me == *old(self) && first == *old(s) && self.right(*s, run) && self.back == me.back
                    && self.full_store_total() == me.full_store_total() && 0 < me.full_store_total()
                    <= first.count(),
                s.unchanged_except(first, -1) && s.request_slot_holders()
                    == first.request_slot_holders() && s.marks() == first.marks()
                    && self.prefix_cache.cache().page_token_bytes()
                    == me.prefix_cache.cache().page_token_bytes(),
                marks_subset(
                    self.prefix_cache.cache().marks_by_page(),
                    me.prefix_cache.cache().marks_by_page(),
                ) && kept_less(self.prefix_cache.cache(), me.prefix_cache.cache()),
                self.prefix_cache.keeps_hits(&me.prefix_cache) && fewer(
                    self.windowed_pages,
                    me.windowed_pages,
                ),
                at.request_slot < first.request_slot_holders().len() && k <= at.page_index
                    < first.store(0).list(at.request_slot as int).len(),
            decreases k,
        {
            proof {
                reveal(marks_subset);
            }
            proof {
                lemma_lists_stay(first, *s, at.request_slot as int);
            }
            let way = s.pages_of(0, at.request_slot);
            if k >= way.len() || !self.windowed_pages.may_go_on(way, k + 1, self.back) {
                return;
            }
            let n = way[k];
            let ghost (mid, before) = (*self, *s);
            // A model whose steps read a store through a window keeps no states.
            let mut none = StateUnits::new(0, None);
            let went = self.prefix_cache.evict_unshared_duplicate(s, &mut none, n, Ghost(run));
            proof {
                self.lemma_left(&mid, before, *s, run);
                self.prefix_cache.lemma_hits_kept(&mid.prefix_cache, &me.prefix_cache);
                lemma_but_twice(first, before, *s, -1, -1);
            }
            let ghost (cut, left) = (*self, *s);
            self.drain(s, Ghost(run));
            proof {
                reveal(kept_less);
                reveal(fewer);
                reveal(only_windowed_stores);
                self.prefix_cache.lemma_hits_kept(&cut.prefix_cache, &me.prefix_cache);
                lemma_but_twice(first, left, *s, -1, -1);
            }
            if !went || k == 0 {
                return;
            }
            k -= 1;
        }
    }

    /// After some marks lost their pages, the table still has pages only of the tree's marks.
    pub(super) proof fn lemma_thinned(&self, was: &Self)
        requires
            self.windowed_pages.stores() == was.windowed_pages.stores()
                && self.windowed_pages.marks() == was.windowed_pages.marks(),
            of_marks(
                was.windowed_pages,
                was.prefix_cache.cache().cached(0),
                was.prefix_cache.untaken_evicted_marks(),
            ) && self.prefix_cache == was.prefix_cache,
            forall|n: int|
                (#[trigger] self.windowed_pages.mark_pages(n)) is Some
                    ==> self.windowed_pages.mark_pages(n) == was.windowed_pages.mark_pages(n),
        ensures
            fewer(self.windowed_pages, was.windowed_pages) && of_marks(
                self.windowed_pages,
                self.prefix_cache.cache().cached(0),
                self.prefix_cache.untaken_evicted_marks(),
            ),
    {
        reveal(of_marks);
        reveal(fewer);
    }
}

} // verus!
