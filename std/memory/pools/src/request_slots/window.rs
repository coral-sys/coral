//! **Pages leave a request slot once they are outside a store's window** ([`Stores::pass`]). In a
//! store of which steps read only the last positions, the request slot lets go of its first pages
//! while it goes on, so what it holds there does not grow with its token sequence.
#[cfg(verus_keep_ghost)]
use super::{holder_ids_distinct, holder_id_unused, stays_cached};
use super::{RequestSlotHolder, RequestSlotStore, Stores};
use crate::front::leave_front;
use crate::pass_positions::PagesLooked;
#[cfg(verus_keep_ghost)]
use crate::held::{
    holds_no_pages, lemma_others, moves_on, rises, pass_positions_stay, holder_unaffected,
};
#[cfg(verus_keep_ghost)]
use crate::pool::{cache_holder, PageOwner, PagePool};
use vstd::prelude::*;

verus! {

/// The holders after `k` pages of store `e` left request slot `q`: its open page there is `k`
/// places closer to the front.
// verus-lint: allow(no-new-open-spec): the request slots with one number changed
pub open spec fn open_pages_shifted(
    request_slot_holders: Seq<Option<RequestSlotHolder>>,
    e: int,
    q: int,
    k: int,
) -> Seq<Option<RequestSlotHolder>> {
    let s = request_slot_holders[q]->0;
    request_slot_holders.update(
        q,
        Some(
            RequestSlotHolder {
                holder_id: s.holder_id,
                first_open_pages: s.first_open_pages.update(e, s.first_open_pages[e] - k),
            },
        ),
    )
}

impl RequestSlotStore {
    /// The first `k` pages of request slot `q` leave, none of which is open.
    fn pass(
        &mut self,
        q: usize,
        k: usize,
        Ghost(request_slot_holders): Ghost<Seq<Option<RequestSlotHolder>>>,
        Ghost(e): Ghost<int>,
    )
        requires
            old(self).right(request_slot_holders, e) && q < request_slot_holders.len()
                && request_slot_holders[q as int] is Some && holder_ids_distinct(
                request_slot_holders,
            ) && 0 <= e < request_slot_holders[q as int]->0.first_open_pages.len(),
            k <= old(self).list(q as int).len() && k
                <= request_slot_holders[q as int]->0.first_open_pages[e] && old(self).first(
                q as int,
            ) + k <= usize::MAX,
        ensures
            final(self).right(open_pages_shifted(request_slot_holders, e, q as int, k as int), e),
            final(self).list(q as int) == old(self).list(q as int).skip(k as int),
            final(self).pool().last_launched_invocation() == old(
                self,
            ).pool().last_launched_invocation() && final(self).pool().last_finished_invocation()
                == old(self).pool().last_finished_invocation(),
            forall|x: int|
                0 <= x < request_slot_holders.len() && x != q ==> #[trigger] final(self).list(x)
                    == old(self).list(x),
            final(self).first(q as int) == old(self).first(q as int) + k && forall|x: int|
                0 <= x < request_slot_holders.len() && x != q ==> #[trigger] final(self).first(x)
                    == old(self).first(x),
            forall|j: int|
                k <= j < old(self).list(q as int).len() ==> final(self).pool().owner(
                    #[trigger] old(self).list(q as int)[j] as int,
                ) == old(self).pool().owner(old(self).list(q as int)[j] as int),
            rises(old(self).pool(), final(self).pool()),
            forall|p: int|
                0 <= p < old(self).pool().pages() && old(self).pool().owner(p) is SoleWriter && old(
                    self,
                ).pool().owner(p)->holder != request_slot_holders[q as int]->0.holder_id
                    ==> #[trigger] final(self).pool().owner(p) == old(self).pool().owner(p),
            holder_unaffected(old(self).pool(), final(self).pool(), cache_holder()),
    {
        proof {
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(holder_id_unused);
            reveal(moves_on);
            reveal(pass_positions_stay);
            reveal(holder_unaffected);
        }
        let ghost was = *self;
        let ghost s = request_slot_holders[q as int]->0;
        proof {
            reveal(RequestSlotStore::right);
            assert(was.request_slot_pages_ok(request_slot_holders, e, q as int));
        }
        leave_front(
            &mut self.pages,
            &mut self.lists[q].list,
            k,
            Ghost(s.holder_id),
            Ghost(s.first_open_pages[e]),
        );
        self.released_front_pages[q] += k;
        self.lists[q].reach = PagesLooked::none();
        proof {
            let now = open_pages_shifted(request_slot_holders, e, q as int, k as int);
            self.lemma_reaches_beside(was, request_slot_holders, e, q as int);
            assert(holder_unaffected(was.pages, self.pages, s.holder_id + 1));
            assert forall|p: int|
                0 <= p < was.pages.pages() && was.pages.owner(p) is SoleWriter && was.pages.owner(
                    p,
                )->holder != s.holder_id implies #[trigger] self.pages.owner(p) == was.pages.owner(
                p,
            ) by {
                assert(holder_unaffected(was.pages, self.pages, was.pages.owner(p)->holder));
            }
            assert forall|x: int| 0 <= x < now.len() implies #[trigger] self.request_slot_pages_ok(
                now,
                e,
                x,
            ) by {
                assert(was.request_slot_pages_ok(request_slot_holders, e, x));
                if x != q && request_slot_holders[x] is Some {
                    assert(request_slot_holders[x]->0.holder_id != s.holder_id);
                    lemma_others(
                        was.pages,
                        self.pages,
                        request_slot_holders[x]->0.holder_id,
                        was.list(x),
                        request_slot_holders[x]->0.first_open_pages[e],
                    );
                }
            }
            assert forall|h: int|
                h >= 0 && holder_id_unused(now, h) implies #[trigger] holds_no_pages(
                self.pages,
                h,
            ) by {
                assert(now[q as int] is Some);
                assert(h != s.holder_id);
                assert forall|x: int|
                    0 <= x < request_slot_holders.len() && (
                    #[trigger] request_slot_holders[x]) is Some implies request_slot_holders[x]->0.holder_id
                    != h by {
                    if x != q {
                        assert(now[x] == request_slot_holders[x]);
                    }
                }
                super::lemma_none_stays(was.pages, self.pages, h);
            }
            assert(holder_unaffected(was.pages, self.pages, cache_holder()));
        }
    }
}

impl Stores {
    /// **The first `k` pages of store `e` leave request slot `q`**, since none of its later steps
    /// reads them. Its list there is the rest, and everything else of it stays. A record in flight
    /// may still read what left, so such a page is given to nobody until that record is over.
    ///
    /// A page that still waits to be offered to the prefix cache stays.
    pub fn pass(&mut self, e: usize, q: usize, k: usize)
        requires
            old(self).inv() && e < old(self).count() && q < old(self).request_slot_holders().len()
                && old(self).request_slot_holders()[q as int] is Some,
            old(self).request_slot_holders()[q as int]->0.first_open_pages.len() == old(
                self,
            ).count(),
            k <= old(self).store(e as int).list(q as int).len() && k <= old(
                self,
            ).request_slot_holders()[q as int]->0.first_open_pages[e as int],
            old(self).store(e as int).first(q as int) + k <= usize::MAX,
            forall|i: int|
                0 <= i < old(self).marks().len() && (#[trigger] old(self).marks()[i]).request_slot
                    == q ==> k <= old(self).page_index_in_list(old(self).marks()[i], e as int),
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), q as int)
                && final(self).marks() == old(self).marks() && final(self).units() == old(
                self,
            ).units() && final(self).next() == old(self).next(),
            final(self).request_slot_holders() == open_pages_shifted(
                old(self).request_slot_holders(),
                e as int,
                q as int,
                k as int,
            ),
            final(self).store(e as int).list(q as int) == old(self).store(e as int).list(
                q as int,
            ).skip(k as int),
            final(self).store(e as int).first(q as int) == old(self).store(e as int).first(q as int)
                + k,
            forall|x: int|
                0 <= x < old(self).count() && x != e ==> #[trigger] final(self).store(x) == old(
                    self,
                ).store(x),
            stays_cached(*old(self), *final(self)),
    {
        proof {
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(holder_id_unused);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost was = *self;
        assert(was.store_right(was.request_slot_holders@, e as int));
        self.stores[e].pass(q, k, Ghost(was.request_slot_holders@), Ghost(e as int));
        proof {
            let now = open_pages_shifted(was.request_slot_holders@, e as int, q as int, k as int);
            self.request_slot_holders@ = now;
            assert forall|x: int| 0 <= x < self.stores@.len() implies #[trigger] self.store_right(
                now,
                x,
            ) by {
                assert(was.store_right(was.request_slot_holders@, x));
                if x != e {
                    was.stores@[x].lemma_other_open(
                        was.request_slot_holders@,
                        x,
                        q as int,
                        e as int,
                        k as int,
                    );
                }
            }
            assert forall|x: int| 0 <= x < now.len() implies (#[trigger] now[x] is Some) == (
            was.request_slot_holders@[x] is Some) by {}
            assert(self.units_right(now)) by {
                if self.units is Some {
                    assert forall|x: int|
                        0 <= x < now.len() implies #[trigger] self.units->0.is_allocated(x) == (
                    now[x] is Some) by {
                        assert(was.units->0.is_allocated(x) == (
                        was.request_slot_holders@[x] is Some));
                    }
                }
            }
            assert(self.numbers_right()) by {
                assert forall|a: int, b: int|
                    #![trigger now[a], now[b]]
                    0 <= a < now.len() && 0 <= b < now.len() && a != b && now[a] is Some
                        && now[b] is Some implies now[a]->0.holder_id != now[b]->0.holder_id by {
                    assert(was.request_slot_holders@[a]->0.holder_id
                        != was.request_slot_holders@[b]->0.holder_id);
                }
                assert forall|x: int| 0 <= x < now.len() && (#[trigger] now[x]) is Some implies 0
                    <= now[x]->0.holder_id < self.next@ by {
                    assert(was.request_slot_holders@[x] is Some);
                }
            }
            assert forall|i: int| 0 <= i < self.marks@.len() implies self.mark_right(
                #[trigger] self.marks@[i],
            ) by {
                let m = was.marks@[i];
                assert(m == was.marks()[i]);
                assert(was.mark_right(m));
                assert(m.request_slot != q
                    ==> was.request_slot_holders@[m.request_slot as int]->0.holder_id
                    != was.request_slot_holders@[q as int]->0.holder_id);
                assert forall|x: int| 0 <= x < self.stores@.len() implies #[trigger] self.may_wait(
                    m,
                    x,
                ) by {
                    assert(was.may_wait(m, x));
                    let at = was.page_index_in_list(m, x);
                    was.lemma_page_there(x, m.request_slot as int, at);
                    if m.request_slot == q && x == e {
                        assert(self.store(x).list(q as int)[at - k] == was.store(x).list(
                            q as int,
                        )[at]);
                    }
                }
            }
            assert forall|x: int|
                0 <= x < was.request_slot_holders().len() && x
                    != q implies #[trigger] self.request_slot_holders()[x]
                == was.request_slot_holders()[x] by {}
            reveal(stays_cached);
            reveal(holder_unaffected);
        }
    }

    /// **The list of request slot `q` in store `e` begins at page `first` of its text**, and the
    /// pages before are not in it. This is for a request that goes on after pages of the prefix
    /// cache.
    pub fn set_first_page(&mut self, e: usize, q: usize, first: usize)
        requires
            old(self).inv() && e < old(self).count() && q < old(self).request_slot_holders().len()
                && old(self).request_slot_holders()[q as int] is Some,
            forall|i: int|
                0 <= i < old(self).marks().len() ==> (#[trigger] old(self).marks()[i]).request_slot
                    != q,
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), q as int)
                && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).marks() == old(self).marks(),
            final(self).units() == old(self).units() && final(self).next() == old(self).next(),
            forall|x: int|
                0 <= x < old(self).count() && x != e ==> #[trigger] final(self).store(x) == old(
                    self,
                ).store(x),
            stays_cached(*old(self), *final(self)),
            final(self).store(e as int).pool() == old(self).store(e as int).pool()
                && final(self).store(e as int).list(q as int) == old(self).store(e as int).list(
                q as int,
            ),
            final(self).store(e as int).first(q as int) == first,
    {
        proof {
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(moves_on);
            reveal(pass_positions_stay);
            reveal(RequestSlotStore::right);
            reveal(stays_cached);
            reveal(holder_unaffected);
        }
        let ghost was = *self;
        assert(was.store_right(was.request_slot_holders@, e as int));
        self.stores[e].released_front_pages[q] = first;
        self.stores[e].lists[q].reach = PagesLooked::none();
        proof {
            assert forall|x: int| 0 <= x < self.stores@.len() implies #[trigger] self.store_right(
                self.request_slot_holders@,
                x,
            ) by {
                assert(was.store_right(was.request_slot_holders@, x));
                if x == e {
                    let (a, b) = (was.stores@[x], self.stores@[x]);
                    assert forall|y: int|
                        0 <= y
                            < was.request_slot_holders@.len() implies #[trigger] b.request_slot_pages_ok(
                    was.request_slot_holders@, x, y) by {
                        assert(a.request_slot_pages_ok(was.request_slot_holders@, x, y));
                    }
                    assert forall|y: int|
                        0 <= y < was.request_slot_holders@.len() implies #[trigger] b.reach_right(
                        y,
                    ) by {
                        assert(a.reach_right(y));
                        if y != q {
                            a.lemma_reach_list(b, y);
                        }
                    }
                }
            }
            assert forall|i: int| 0 <= i < self.marks@.len() implies self.mark_right(
                #[trigger] self.marks@[i],
            ) by {
                let m = was.marks@[i];
                assert(m == was.marks()[i]);
                assert(was.mark_right(m));
                assert forall|x: int| 0 <= x < self.stores@.len() implies #[trigger] self.may_wait(
                    m,
                    x,
                ) by {
                    assert(was.may_wait(m, x));
                }
            }
        }
    }
}

impl RequestSlotStore {
    /// What a request slot has in one store does not depend on its open page in another.
    proof fn lemma_other_open(
        self,
        request_slot_holders: Seq<Option<RequestSlotHolder>>,
        x: int,
        q: int,
        e: int,
        k: int,
    )
        requires
            self.right(request_slot_holders, x) && x != e && 0 <= q < request_slot_holders.len()
                && request_slot_holders[q] is Some,
        ensures
            self.right(open_pages_shifted(request_slot_holders, e, q, k), x),
    {
        reveal(holder_ids_distinct);
        reveal(holds_no_pages);
        reveal(holder_id_unused);
        reveal(RequestSlotStore::right);
        let now = open_pages_shifted(request_slot_holders, e, q, k);
        assert forall|y: int| 0 <= y < now.len() implies #[trigger] self.request_slot_pages_ok(
            now,
            x,
            y,
        ) by {
            assert(self.request_slot_pages_ok(request_slot_holders, x, y));
        }
        assert forall|h: int| h >= 0 && holder_id_unused(now, h) implies #[trigger] holds_no_pages(
            self.pages,
            h,
        ) by {
            assert forall|y: int|
                0 <= y < request_slot_holders.len() && (
                #[trigger] request_slot_holders[y]) is Some implies request_slot_holders[y]->0.holder_id
                != h by {
                assert(now[y] is Some);
            }
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    //! What a long request does, page by page, with a store of which steps read only the last
    //! positions.
    use super::super::PageToOffer;
    use super::Stores;
    use vstd::prelude::Ghost;

    /// Store 0 keeps all pages, store 1 lets go of two in three. Every page of the request still
    /// goes into the prefix cache in both stores, also those that wait while an older one leaves.
    #[test]
    fn a_chat_whose_first_pages_left_still_shares_its_later_ones() {
        let mut s = Stores::new(&[8, 8], 2, 8, None);
        assert!(s.try_assign_request_slot(0));
        for e in [0, 1, 0, 1, 0, 1] {
            assert!(s.grow(e, 0));
        }
        s.judged(0, Ghost::assume_new());
        let (all, windowed) = (s.pages_of(0, 0).to_vec(), s.pages_of(1, 0).to_vec());
        s.queue_page_for_cache(PageToOffer {
            request_slot: 0,
            page_index: 0,
        });
        assert!(s.offer(1));
        s.pass(1, 0, 1);
        assert_eq!((s.first_page_index(0, 0), s.first_page_index(1, 0)), (0, 1));
        s.queue_page_for_cache(PageToOffer {
            request_slot: 0,
            page_index: 1,
        });
        s.queue_page_for_cache(PageToOffer {
            request_slot: 0,
            page_index: 2,
        });
        assert!(s.offer(1));
        s.pass(1, 0, 1);
        assert_eq!(
            (s.pages_of(0, 0), s.pages_of(1, 0), s.first_page_index(1, 0)),
            (&all[..], &windowed[2..], 2)
        );
        assert!(s.offer(1));
        // The request is over: what is left is the cache's, three pages in each store.
        s.release_whole_request_slot(0);
        assert_eq!(
            (
                s.free_pages_in(0),
                s.free_pages_in(1),
                s.first_page_index(1, 0)
            ),
            (5, 5, 0)
        );
        // Another request begins after the last of them.
        assert!(s.try_assign_request_slot(0));
        s.set_first_page(1, 0, 2);
        assert!(s.begin(1, 0, windowed[2]));
        assert_eq!(
            (s.pages_of(1, 0), s.first_page_index(1, 0)),
            (&windowed[2..], 2)
        );
    }
}
