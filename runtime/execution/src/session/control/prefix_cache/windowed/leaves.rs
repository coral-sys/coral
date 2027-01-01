//! What leaves the cache of a windowed model: pages behind the window, a text that goes, and the
//! marks that are taken off the order.
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::ways::{lemma_but_itself, lemma_but_twice};
#[cfg(verus_keep_ghost)]
use super::{fewer, lemma_lists_stay, lemma_still_there, listed, of_marks};
#[cfg(verus_keep_ghost)]
use super::super::{has_page, slot_pages_match_marks};
#[cfg(verus_keep_ghost)]
use super::super::super::marks::{kept_less, kept_more, marks_subset};
#[cfg(verus_keep_ghost)]
use super::super::windowed_pages::WindowedPages;
#[cfg(verus_keep_ghost)]
use super::super::windowed_pools::{only_windowed_stores, windowed_pools};
use coral_memory_pools::request_slots::{StateUnits, Stores};
use crate::session::control::marks::order::WindowedPageOrder;
use crate::session::control::marks::PrefixMarks;
use super::Windowed;
use super::super::windowed_pools::let_go;
use vstd::prelude::*;
use vstd::resource::Loc;

verus! {

impl<C: PrefixMarks> Windowed<C> {
    /// Removes from the table every mark that was removed from the tree.
    pub(super) fn drain(&mut self, s: &mut Stores, Ghost(run): Ghost<Loc>)
        requires
            old(self).tied(*old(s), run),
        ensures
            final(self).right(*final(s), run) && final(self).back == old(self).back,
            final(self).prefix_cache.cache() == old(self).prefix_cache.cache()
                && final(self).prefix_cache.late() == old(self).prefix_cache.late()
                && final(self).prefix_cache.keeps_hits(&old(self).prefix_cache),
            fewer(final(self).windowed_pages, old(self).windowed_pages) && only_windowed_stores(
                *old(s),
                *final(s),
                old(self).full_store_total(),
            ),
    {
        proof {
            reveal(of_marks);
            reveal(fewer);
            reveal(has_page);
            reveal(only_windowed_stores);
            reveal(WindowedPages::but);
        }
        let full = self.prefix_cache.full_stores();
        let ghost (me, first) = (*self, *s);
        proof {
            lemma_but_itself(first);
        }
        while let Some(n) = self.prefix_cache.next_evicted()
            invariant
                self.tied(*s, run) && self.back == me.back && full == me.full_store_total()
                    == self.full_store_total(),
                self.prefix_cache.cache() == me.prefix_cache.cache() && self.prefix_cache.late()
                    == me.prefix_cache.late() && self.prefix_cache.keeps_hits(&me.prefix_cache),
                fewer(self.windowed_pages, me.windowed_pages) && only_windowed_stores(
                    first,
                    *s,
                    full as int,
                ),
            ensures
                self.prefix_cache.untaken_evicted_marks().len() == 0,
            decreases self.prefix_cache.untaken_evicted_marks().len(),
        {
            proof {
                reveal(of_marks);
                reveal(fewer);
                reveal(has_page);
                reveal(only_windowed_stores);
                reveal(WindowedPages::but);
            }
            let ghost (before, had) = (*s, self.windowed_pages);
            let ghost left = self.prefix_cache.untaken_evicted_marks();
            let_go(&mut self.windowed_pages, s, full, n, &mut self.room);
            proof {
                lemma_but_twice(first, before, *s, -1, -1);
                self.prefix_cache.lemma_right_first(before, *s, run);
                assert forall|x: int|
                    (#[trigger] self.windowed_pages.mark_pages(
                        x,
                    )) is Some implies self.prefix_cache.cache().cached(0).contains_key(x)
                    || has_page(left, x) by {
                    assert(x != n && self.windowed_pages.mark_pages(x) == had.mark_pages(x));
                    if !self.prefix_cache.cache().cached(0).contains_key(x) {
                        lemma_still_there(left, n, x);
                    }
                }
            }
            self.order.gone(n);
        }
    }

    /// **The request in slot `q` had a fault**: removes from the cache every page that it holds, in
    /// any store, and every page after one of them
    /// ([`super::super::PrefixCacheCoordinator::invalidate`]). Its windowed pages are searched for
    /// in the table, mark by mark: a fault is rare, so no list says to which marks they belong.
    pub fn invalidate(
        &mut self,
        s: &mut Stores,
        q: usize,
        Ghost(text): Ghost<Seq<u8>>,
        Ghost(run): Ghost<Loc>,
    )
        requires
            old(self).right(*old(s), run),
            q < old(s).request_slot_holders().len() && (old(self).full_store_total() > 1
                ==> slot_pages_match_marks(
                old(self).prefix_cache().cache(),
                *old(s),
                q as int,
                text,
            )),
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
            forall|e: int, i: int|
                0 <= e < old(self).full_store_total() && 0 <= i < old(s).store(e).list(
                    q as int,
                ).len() ==> !final(self).prefix_cache().cache().cached(e).contains_key(
                    #[trigger] old(s).store(e).list(q as int)[i] as int,
                ),
            forall|i: int, k: int|
                #![trigger old(s).store(old(self).full_store_total() + i).list(q as int)[k]]
                0 <= i < old(self).windowed_pages().stores() && 0 <= k < old(s).store(
                    old(self).full_store_total() + i,
                ).list(q as int).len() ==> !final(self).windowed_pages().cached(i).contains_key(
                    old(s).store(old(self).full_store_total() + i).list(q as int)[k] as int,
                ),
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
        self.prefix_cache.invalidate(s, &mut none, q, Ghost(text), Ghost(run));
        proof {
            self.lemma_left(&me, first, *s, run);
        }
        proof {
            me.prefix_cache.lemma_some(first, run);
        }
        let ghost mid = *s;
        self.drain(s, Ghost(run));
        proof {
            lemma_but_twice(first, mid, *s, -1, -1);
        }
        let ghost drained = *s;
        self.drop_listed(s, q, Ghost(run));
        proof {
            lemma_but_twice(first, drained, *s, -1, -1);
            assert forall|i: int, k: int|
                #![trigger first.store(me.full_store_total() + i).list(q as int)[k]]
                0 <= i < me.windowed_pages.stores() && 0 <= k < first.store(
                    me.full_store_total() + i,
                ).list(q as int).len() implies !self.windowed_pages.cached(i).contains_key(
                first.store(me.full_store_total() + i).list(q as int)[k] as int,
            ) by {
                assert(s.store(me.full_store_total() + i).list(q as int) == first.store(
                    me.full_store_total() + i,
                ).list(q as int)) by {
                    reveal(windowed_pools);
                    lemma_lists_stay(first, *s, q as int);
                }
                assert(!self.windowed_pages.cached(i).contains_key(
                    s.store(me.full_store_total() + i).list(q as int)[k] as int,
                ));
            }
        }
    }

    /// Removes from the table every mark that has a windowed page in a list of request slot `q`.
    pub(super) fn drop_listed(&mut self, s: &mut Stores, q: usize, Ghost(run): Ghost<Loc>)
        requires
            old(self).right(*old(s), run) && q < old(s).request_slot_holders().len(),
        ensures
            final(self).right(*final(s), run) && final(self).back == old(self).back
                && final(self).prefix_cache == old(self).prefix_cache,
            fewer(final(self).windowed_pages, old(self).windowed_pages) && only_windowed_stores(
                *old(s),
                *final(s),
                old(self).full_store_total(),
            ),
            forall|i: int, k: int|
                #![trigger final(s).store(old(self).full_store_total() + i).list(q as int)[k]]
                0 <= i < old(self).windowed_pages.stores() && 0 <= k < final(s).store(
                    old(self).full_store_total() + i,
                ).list(q as int).len() ==> !final(self).windowed_pages.cached(i).contains_key(
                    final(s).store(old(self).full_store_total() + i).list(q as int)[k] as int,
                ),
    {
        let ghost (me, first) = (*self, *s);
        proof {
            reveal(fewer);
            reveal(only_windowed_stores);
            lemma_but_itself(first);
        }
        let (full, marks) = (self.prefix_cache.full_stores(), self.windowed_pages.room());
        let mut n: usize = 0;
        while n < marks && n < u32::MAX as usize
            invariant
                n <= marks == self.windowed_pages.marks() && n <= u32::MAX && self.right(*s, run)
                    && self.back == me.back && self.prefix_cache == me.prefix_cache && full
                    == me.full_store_total(),
                fewer(self.windowed_pages, me.windowed_pages) && only_windowed_stores(
                    first,
                    *s,
                    full as int,
                ) && q < first.request_slot_holders().len(),
                forall|m: int|
                    0 <= m < n ==> !#[trigger] listed(
                        self.windowed_pages,
                        *s,
                        full as int,
                        q as int,
                        m,
                    ),
            decreases marks - n,
        {
            proof {
                reveal(of_marks);
                reveal(fewer);
                reveal(only_windowed_stores);
                reveal(WindowedPages::but);
            }
            let ghost (before, had) = (*s, self.windowed_pages);
            if self.windowed_pages.has_windowed_pages(n as u32) && self.is_listed(
                s,
                full,
                q,
                n as u32,
                Ghost(run),
            ) {
                let_go(&mut self.windowed_pages, s, full, n as u32, &mut self.room);
                self.order.evict(n as u32);
                proof {
                    lemma_but_twice(first, before, *s, -1, -1);
                    self.prefix_cache.lemma_right_first(before, *s, run);
                }
            }
            proof {
                lemma_but_itself(before);
                lemma_lists_stay(before, *s, q as int);
                assert(s.count() == full + self.windowed_pages.stores() && before.count()
                    == s.count()) by {
                    reveal(windowed_pools);
                    reveal(Stores::slots_unchanged_except);
                    reveal(Stores::pass_positions_stay);
                }
                assert forall|m: int| 0 <= m < n + 1 implies !#[trigger] listed(
                    self.windowed_pages,
                    *s,
                    full as int,
                    q as int,
                    m,
                ) by {
                    if m < n {
                        assert(!listed(had, before, full as int, q as int, m));
                    }
                }
            }
            n += 1;
        }
        proof {
            reveal(fewer);
            self.windowed_pages.lemma_inv();
            assert forall|i: int, k: int|
                #![trigger s.store(me.full_store_total() + i).list(q as int)[k]]
                0 <= i < me.windowed_pages.stores() && 0 <= k < s.store(
                    me.full_store_total() + i,
                ).list(q as int).len() implies !self.windowed_pages.cached(i).contains_key(
                s.store(me.full_store_total() + i).list(q as int)[k] as int,
            ) by {
                let list = s.store(me.full_store_total() + i).list(q as int);
                if self.windowed_pages.cached(i).contains_key(list[k] as int) {
                    let m = self.windowed_pages.lemma_whose(i, list[k] as int);
                    self.lemma_mark_number(*s, run, m);
                    assert(list.contains(self.windowed_pages.mark_pages(m)->0[i]));
                    assert(listed(self.windowed_pages, *s, full as int, q as int, m));
                }
            }
        }
    }

    /// Whether mark `n` has a windowed page in a list of request slot `q`.
    pub(super) fn is_listed(
        &self,
        s: &Stores,
        full: usize,
        q: usize,
        n: u32,
        Ghost(run): Ghost<Loc>,
    ) -> (b: bool)
        requires
            self.right(*s, run) && q < s.request_slot_holders().len() && full
                == self.full_store_total() && self.windowed_pages.mark_pages(n as int) is Some,
        ensures
            b == listed(self.windowed_pages, *s, full as int, q as int, n as int),
    {
        proof {
            reveal(windowed_pools);
        }
        let ghost ps = self.windowed_pages.mark_pages(n as int)->0;
        let (w, stores) = (self.windowed_pages.count(), s.stores());
        let mut i: usize = 0;
        while i < w
            invariant
                i <= w == self.windowed_pages.stores() && self.windowed_pages.inv() && s.inv()
                    && stores == s.count() == full + w && q < s.request_slot_holders().len()
                    && self.windowed_pages.mark_pages(n as int) == Some(ps),
                forall|x: int|
                    0 <= x < i ==> !(#[trigger] s.store(full + x)).list(q as int).contains(ps[x]),
            decreases w - i,
        {
            let (p, list) = (self.windowed_pages.page(n, i), s.pages_of(full + i, q));
            assert(p == ps[i as int]);
            let mut k: usize = 0;
            while k < list.len()
                invariant
                    k <= list@.len() && list@ == s.store(full + i as int).list(q as int) && i < w
                        && p == ps[i as int] && w == self.windowed_pages.stores()
                        && self.windowed_pages.mark_pages(n as int) == Some(ps),
                    forall|x: int| 0 <= x < k ==> #[trigger] list@[x] != p,
                decreases list@.len() - k,
            {
                if list[k] == p {
                    assert(s.store(full + i as int).list(q as int).contains(ps[i as int]));
                    return true;
                }
                k += 1;
            }
            i += 1;
        }
        false
    }
}

} // verus!
