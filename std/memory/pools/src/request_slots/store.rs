//! One store's pages: how a request slot takes, shares and leaves them, and that every page keeps
//! its owner.
#[cfg(verus_keep_ghost)]
use crate::held::{
    holds_no_pages, lemma_begins, lemma_fewer_open, lemma_holds, lemma_others, lemma_place,
    moves_on, names, pass_positions_stay, rises, holder_unaffected,
};
#[cfg(verus_keep_ghost)]
use crate::pass_positions::none_noted;
#[cfg(verus_keep_ghost)]
use crate::pool::cache_holder;
#[cfg(verus_keep_ghost)]
use super::{Stores, holder_ids_distinct, held_page, lemma_none_stays, holder_id_unused, units_went};
use crate::held::{keep_one, release_all_pages, take_page_for, share_cached_page};
use crate::pass_positions::PagesLooked;
use crate::pool::PagePool;
use super::{PageList, RequestSlotHolder, RequestSlotStore};
use vstd::prelude::*;

verus! {

impl RequestSlotStore {
    /// A pool of `pages` pages, of which the first `reserved_pages` are given to no request, and
    /// `request_slots` empty request slots, each with room for `most` pages.
    pub(super) fn new(
        pages: u32,
        reserved_pages: u32,
        parts: u32,
        request_slots: usize,
        most: usize,
        Ghost(e): Ghost<int>,
    ) -> (s: RequestSlotStore)
        requires
            reserved_pages <= pages,
        ensures
            s.right(Seq::new(request_slots as nat, |q: int| None::<RequestSlotHolder>), e)
                && s.pool().last_launched_invocation() == 0 && s.pool().last_finished_invocation()
                == 0,
            s.pool().pages() == pages && s.pool().reserved_pages() == reserved_pages
                && s.pool().free_page_count() == pages - reserved_pages,
            forall|p: int| reserved_pages <= p < pages ==> #[trigger] s.pool().owner(p) is Free,
            forall|p: int| 0 <= p < pages ==> #[trigger] s.pool().positions_of(p) == none_noted(0),
    {
        proof {
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
            reveal(holder_id_unused);
        }
        let mut lists: Vec<PageList> = Vec::with_capacity(request_slots);
        let mut left: Vec<usize> = Vec::with_capacity(request_slots);
        while lists.len() < request_slots
            invariant
                lists@.len() <= request_slots && left@.len() == lists@.len() && forall|q: int|
                    0 <= q < lists@.len() ==> (#[trigger] lists@[q]).list@.len() == 0
                        && lists@[q].reach.cells == 0,
                forall|q: int| 0 <= q < left@.len() ==> #[trigger] left@[q] == 0,
            decreases request_slots - lists@.len(),
        {
            proof {
                reveal(holder_ids_distinct);
                reveal(holds_no_pages);
                reveal(names);
                reveal(holder_id_unused);
            }
            lists.push(PageList { list: Vec::with_capacity(most), reach: PagesLooked::none() });
            left.push(0);
        }
        let s = RequestSlotStore {
            pages: PagePool::with_reserved_pages(pages, reserved_pages, parts),
            lists,
            released_front_pages: left,
        };
        proof {
            reveal(RequestSlotStore::right);
            assert forall|q: int| 0 <= q < request_slots implies #[trigger] s.reach_right(q) by {
                assert(s.lists@[q].reach.cells == 0);
            }
        }
        s
    }

    /// The request slot whose list has page `p`.
    pub(super) proof fn lemma_whose(
        self,
        request_slot_holders: Seq<Option<RequestSlotHolder>>,
        p: int,
    ) -> (q: int)
        requires
            exists|q: int|
                0 <= q < request_slot_holders.len() && request_slot_holders[q] is Some && names(
                    #[trigger] self.list(q),
                    p,
                ),
        ensures
            0 <= q < request_slot_holders.len() && request_slot_holders[q] is Some && names(
                self.list(q),
                p,
            ),
    {
        choose|q: int|
            0 <= q < request_slot_holders.len() && request_slot_holders[q] is Some && names(
                #[trigger] self.list(q),
                p,
            )
    }

    /// So somebody holds each page of a list.
    pub(crate) proof fn lemma_listed_held(
        self,
        request_slot_holders: Seq<Option<RequestSlotHolder>>,
        e: int,
        p: int,
    )
        requires
            self.right(request_slot_holders, e),
            exists|q: int|
                0 <= q < request_slot_holders.len() && request_slot_holders[q] is Some && names(
                    #[trigger] self.list(q),
                    p,
                ),
        ensures
            held_page(self.pool(), p),
    {
        reveal(RequestSlotStore::right);
        let q = self.lemma_whose(request_slot_holders, p);
        let i = lemma_place(self.list(q), p);
        assert(self.request_slot_pages_ok(request_slot_holders, e, q));
        lemma_holds(
            self.pages,
            request_slot_holders[q]->0.holder_id,
            self.list(q),
            request_slot_holders[q]->0.first_open_pages[e],
            i,
        );
    }

    /// Request slot `q` gets a holder with a number that nobody had, so it holds no page.
    pub(super) proof fn lemma_new_holder(
        self,
        request_slot_holders: Seq<Option<RequestSlotHolder>>,
        e: int,
        q: int,
        s: RequestSlotHolder,
    )
        requires
            self.right(request_slot_holders, e) && 0 <= q < request_slot_holders.len()
                && request_slot_holders[q] is None,
            s.holder_id >= 0 && holder_id_unused(request_slot_holders, s.holder_id)
                && s.first_open_pages[e] == 0,
        ensures
            self.right(request_slot_holders.update(q, Some(s)), e) && self.list(q).len() == 0
                && self.first(q) == 0,
    {
        reveal(holder_ids_distinct);
        reveal(holds_no_pages);
        reveal(names);
        reveal(holder_id_unused);
        reveal(RequestSlotStore::right);
        let now = request_slot_holders.update(q, Some(s));
        assert(self.request_slot_pages_ok(request_slot_holders, e, q));
        assert(holds_no_pages(self.pages, s.holder_id));
        lemma_begins(self.pages, s.holder_id, s.first_open_pages[e]);
        assert(self.list(q) =~= Seq::empty());
        assert forall|x: int| 0 <= x < now.len() implies #[trigger] self.request_slot_pages_ok(
            now,
            e,
            x,
        ) by {
            assert(self.request_slot_pages_ok(request_slot_holders, e, x));
        }
        assert forall|h: int| h >= 0 && holder_id_unused(now, h) implies #[trigger] holds_no_pages(
            self.pages,
            h,
        ) by {
            assert forall|x: int|
                0 <= x < request_slot_holders.len() && (
                #[trigger] request_slot_holders[x]) is Some implies request_slot_holders[x]->0.holder_id
                != h by {
                assert(now[x] == request_slot_holders[x]);
            }
        }
    }

    /// Request slot `q`, which has no page of its own, begins after one more page of the prefix
    /// cache, `p`. `open`: its open page then.
    pub(super) fn begin(
        &mut self,
        q: usize,
        p: u32,
        Ghost(request_slot_holders): Ghost<Seq<Option<RequestSlotHolder>>>,
        Ghost(e): Ghost<int>,
        Ghost(open): Ghost<Seq<int>>,
    ) -> (ok: bool)
        requires
            old(self).right(request_slot_holders, e) && q < request_slot_holders.len()
                && request_slot_holders[q as int] is Some && holder_ids_distinct(
                request_slot_holders,
            ),
            request_slot_holders[q as int]->0.first_open_pages[e] == old(self).list(q as int).len()
                && open[e] == old(self).list(q as int).len() + 1,
            p < old(self).pool().pages() && old(self).pool().owner(p as int) is SharedPage && old(
                self,
            ).pool().owner(p as int).holders().contains(cache_holder()),
            !old(self).pool().owner(p as int).holders().contains(
                request_slot_holders[q as int]->0.holder_id,
            ),
        ensures
            final(self).right(
                if ok {
                    request_slot_holders.update(
                        q as int,
                        Some(
                            RequestSlotHolder {
                                holder_id: request_slot_holders[q as int]->0.holder_id,
                                first_open_pages: open,
                            },
                        ),
                    )
                } else {
                    request_slot_holders
                },
                e,
            ),
            final(self).pool().last_launched_invocation() == old(
                self,
            ).pool().last_launched_invocation() && final(self).pool().last_finished_invocation()
                == old(self).pool().last_finished_invocation(),
            final(self).firsts() == old(self).firsts(),
            forall|x: int|
                0 <= x < request_slot_holders.len() && x != q ==> #[trigger] final(self).list(x)
                    == old(self).list(x),
            final(self).list(q as int) == if ok {
                old(self).list(q as int).push(p)
            } else {
                old(self).list(q as int)
            },
            rises(old(self).pool(), final(self).pool()),
            forall|x: int|
                0 <= x < old(self).pool().pages() && old(self).pool().owner(x) is SoleWriter
                    ==> #[trigger] final(self).pool().owner(x) == old(self).pool().owner(x),
            ok == (old(self).pool().owner(p as int).holders().len() < u32::MAX),
            forall|x: int|
                0 <= x < old(self).pool().pages() && x != p ==> #[trigger] final(self).pool().owner(
                    x,
                ) == old(self).pool().owner(x),
            holder_unaffected(old(self).pool(), final(self).pool(), cache_holder()),
    {
        proof {
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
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
        let ok = share_cached_page(&mut self.pages, &mut self.lists[q].list, p, Ghost(s.holder_id));
        proof {
            let now = if ok {
                request_slot_holders.update(
                    q as int,
                    Some(RequestSlotHolder { holder_id: s.holder_id, first_open_pages: open }),
                )
            } else {
                request_slot_holders
            };
            self.lemma_reaches_beside(was, request_slot_holders, e, q as int);
            was.lemma_reach_on(*self, q as int, s, e);
            assert forall|x: int| 0 <= x < now.len() implies #[trigger] self.request_slot_pages_ok(
                now,
                e,
                x,
            ) by {
                assert(was.request_slot_pages_ok(request_slot_holders, e, x));
                if x != q && request_slot_holders[x] is Some && ok {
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
                assert(now[q as int]->0.holder_id == s.holder_id);
                assert forall|x: int|
                    0 <= x < request_slot_holders.len() && (
                    #[trigger] request_slot_holders[x]) is Some implies request_slot_holders[x]->0.holder_id
                    != h by {
                    assert(now[x] is Some && now[x]->0.holder_id
                        == request_slot_holders[x]->0.holder_id);
                }
                if ok {
                    lemma_none_stays(was.pages, self.pages, h);
                }
            }
        }
        ok
    }

    /// Fewer pages of request slot `q` are open now.
    pub(super) proof fn lemma_judged(
        self,
        request_slot_holders: Seq<Option<RequestSlotHolder>>,
        e: int,
        q: int,
        open: Seq<int>,
    )
        requires
            self.right(request_slot_holders, e) && 0 <= q < request_slot_holders.len()
                && request_slot_holders[q] is Some && request_slot_holders[q]->0.first_open_pages[e]
                <= open[e] && open[e] <= self.list(q).len(),
        ensures
            self.right(
                request_slot_holders.update(
                    q,
                    Some(
                        RequestSlotHolder {
                            holder_id: request_slot_holders[q]->0.holder_id,
                            first_open_pages: open,
                        },
                    ),
                ),
                e,
            ),
    {
        reveal(holder_ids_distinct);
        reveal(holds_no_pages);
        reveal(names);
        reveal(holder_id_unused);
        reveal(RequestSlotStore::right);
        let now = request_slot_holders.update(
            q,
            Some(
                RequestSlotHolder {
                    holder_id: request_slot_holders[q]->0.holder_id,
                    first_open_pages: open,
                },
            ),
        );
        assert(self.request_slot_pages_ok(request_slot_holders, e, q));
        lemma_fewer_open(
            self.pages,
            request_slot_holders[q]->0.holder_id,
            self.list(q),
            request_slot_holders[q]->0.first_open_pages[e],
            open[e],
        );
        assert forall|x: int| 0 <= x < now.len() implies #[trigger] self.request_slot_pages_ok(
            now,
            e,
            x,
        ) by {
            assert(self.request_slot_pages_ok(request_slot_holders, e, x));
        }
        assert forall|h: int| h >= 0 && holder_id_unused(now, h) implies #[trigger] holds_no_pages(
            self.pages,
            h,
        ) by {
            assert forall|x: int|
                0 <= x < request_slot_holders.len() && (
                #[trigger] request_slot_holders[x]) is Some implies request_slot_holders[x]->0.holder_id
                != h by {
                assert(now[x] is Some && now[x]->0.holder_id
                    == request_slot_holders[x]->0.holder_id);
            }
        }
    }

    /// The request slot gives all its pages back.
    pub(super) fn leave(
        &mut self,
        q: usize,
        Ghost(request_slot_holders): Ghost<Seq<Option<RequestSlotHolder>>>,
        Ghost(e): Ghost<int>,
    )
        requires
            old(self).right(request_slot_holders, e) && q < request_slot_holders.len()
                && request_slot_holders[q as int] is Some && holder_ids_distinct(
                request_slot_holders,
            ),
        ensures
            final(self).right(request_slot_holders.update(q as int, None), e),
            final(self).pool().last_launched_invocation() == old(
                self,
            ).pool().last_launched_invocation() && final(self).pool().last_finished_invocation()
                == old(self).pool().last_finished_invocation(),
            forall|x: int|
                0 <= x < request_slot_holders.len() && x != q ==> #[trigger] final(self).first(x)
                    == old(self).first(x),
            forall|x: int|
                0 <= x < request_slot_holders.len() && x != q ==> #[trigger] final(self).list(x)
                    == old(self).list(x),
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
            reveal(names);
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
        release_all_pages(
            &mut self.pages,
            &mut self.lists[q].list,
            Ghost(s.holder_id),
            Ghost(s.first_open_pages[e]),
        );
        self.released_front_pages[q] = 0;
        self.lists[q].reach = PagesLooked::none();
        proof {
            let now = request_slot_holders.update(q as int, None);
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
                if h != s.holder_id {
                    assert forall|x: int|
                        0 <= x < request_slot_holders.len() && (
                        #[trigger] request_slot_holders[x]) is Some implies request_slot_holders[x]->0.holder_id
                        != h by {
                        if x != q {
                            assert(now[x] == request_slot_holders[x]);
                        }
                    }
                    lemma_none_stays(was.pages, self.pages, h);
                }
            }
            assert(holder_unaffected(was.pages, self.pages, cache_holder()));
        }
    }

    /// Adds one page for request slot `q` after those that it has. `false`: none is free, and
    /// nothing changed.
    pub(super) fn grow(
        &mut self,
        q: usize,
        Ghost(request_slot_holders): Ghost<Seq<Option<RequestSlotHolder>>>,
        Ghost(e): Ghost<int>,
    ) -> (ok: bool)
        requires
            old(self).right(request_slot_holders, e) && q < request_slot_holders.len()
                && request_slot_holders[q as int] is Some && holder_ids_distinct(
                request_slot_holders,
            ),
        ensures
            final(self).right(request_slot_holders, e) && ok == (old(self).pool().free_page_count()
                > 0) && final(self).pool().free_page_count() == old(self).pool().free_page_count()
                - if ok {
                1int
            } else {
                0
            },
            final(self).pool().last_launched_invocation() == old(
                self,
            ).pool().last_launched_invocation() && final(self).pool().last_finished_invocation()
                == old(self).pool().last_finished_invocation(),
            final(self).firsts() == old(self).firsts(),
            forall|x: int|
                0 <= x < request_slot_holders.len() && x != q ==> #[trigger] final(self).list(x)
                    == old(self).list(x),
            old(self).list(q as int).is_prefix_of(final(self).list(q as int)) && final(self).list(
                q as int,
            ).len() == old(self).list(q as int).len() + if ok {
                1int
            } else {
                0
            },
            !ok ==> final(self).pool() == old(self).pool() && final(self).list(q as int) == old(
                self,
            ).list(q as int),
            rises(old(self).pool(), final(self).pool()),
            forall|p: int|
                0 <= p < old(self).pool().pages() && !(old(self).pool().owner(p) is Free)
                    ==> #[trigger] final(self).pool().owner(p) == old(self).pool().owner(p),
            holder_unaffected(old(self).pool(), final(self).pool(), cache_holder()),
    {
        proof {
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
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
        let ok = take_page_for(
            &mut self.pages,
            &mut self.lists[q].list,
            Ghost(s.holder_id),
            Ghost(s.first_open_pages[e]),
        );
        proof {
            self.lemma_reaches_beside(was, request_slot_holders, e, q as int);
            was.lemma_reach_on(*self, q as int, s, e);
            assert forall|x: int|
                0 <= x < request_slot_holders.len() implies #[trigger] self.request_slot_pages_ok(
                request_slot_holders,
                e,
                x,
            ) by {
                assert(was.request_slot_pages_ok(request_slot_holders, e, x));
                if x != q && request_slot_holders[x] is Some && ok {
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
                h >= 0 && holder_id_unused(
                    request_slot_holders,
                    h,
                ) implies #[trigger] holds_no_pages(self.pages, h) by {
                assert(holds_no_pages(was.pages, h));
                if ok {
                    assert(h != s.holder_id);
                    lemma_none_stays(was.pages, self.pages, h);
                }
            }
            assert(holder_unaffected(was.pages, self.pages, cache_holder()));
        }
        ok
    }

    /// Whether the prefix cache holds the page before page `k` of request slot `q`, or there is
    /// none before.
    pub(super) fn reaches(
        &self,
        q: usize,
        k: usize,
        Ghost(request_slot_holders): Ghost<Seq<Option<RequestSlotHolder>>>,
        Ghost(e): Ghost<int>,
    ) -> (ok: bool)
        requires
            self.right(request_slot_holders, e) && q < request_slot_holders.len()
                && request_slot_holders[q as int] is Some && k < self.list(q as int).len(),
        ensures
            ok <==> (k > 0 ==> self.pool().owner(
                self.list(q as int)[k - 1] as int,
            ).holders().contains(cache_holder())),
    {
        proof {
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
            reveal(holder_id_unused);
        }
        proof {
            reveal(RequestSlotStore::right);
            assert(self.request_slot_pages_ok(request_slot_holders, e, q as int));
            if k > 0 {
                lemma_holds(
                    self.pages,
                    request_slot_holders[q as int]->0.holder_id,
                    self.list(q as int),
                    request_slot_holders[q as int]->0.first_open_pages[e],
                    k - 1,
                );
            }
        }
        k == 0 || self.pages.in_cache(self.lists[q].list[k - 1])
    }

    /// Page `k` of request slot `q` goes to the prefix cache too. `false`, and nothing changed: the
    /// cache does not have the page before it. That is checked only with `needs_cached_parent`.
    pub(super) fn keep(
        &mut self,
        q: usize,
        k: usize,
        needs_cached_parent: bool,
        Ghost(request_slot_holders): Ghost<Seq<Option<RequestSlotHolder>>>,
        Ghost(e): Ghost<int>,
    ) -> (ok: bool)
        requires
            old(self).right(request_slot_holders, e) && q < request_slot_holders.len()
                && request_slot_holders[q as int] is Some && holder_ids_distinct(
                request_slot_holders,
            ),
            k < old(self).list(q as int).len() && k
                < request_slot_holders[q as int]->0.first_open_pages[e],
            old(self).pool().owner(old(self).list(q as int)[k as int] as int).has_holder() && old(
                self,
            ).pool().owner(old(self).list(q as int)[k as int] as int).holders()
                == set![request_slot_holders[q as int]->0.holder_id],
        ensures
            final(self).right(request_slot_holders, e),
            final(self).pool().last_launched_invocation() == old(
                self,
            ).pool().last_launched_invocation() && final(self).pool().last_finished_invocation()
                == old(self).pool().last_finished_invocation(),
            final(self).firsts() == old(self).firsts(),
            forall|x: int|
                0 <= x < request_slot_holders.len() ==> #[trigger] final(self).list(x) == old(
                    self,
                ).list(x),
            ok <==> (needs_cached_parent && k > 0 ==> old(self).pool().owner(
                old(self).list(q as int)[k - 1] as int,
            ).holders().contains(cache_holder())),
            !ok ==> *final(self) == *old(self),
            ok ==> final(self).pool().owner(
                old(self).list(q as int)[k as int] as int,
            ).holders().contains(cache_holder()) && final(self).pool().unchanged_except(
                old(self).pool(),
                old(self).list(q as int)[k as int] as int,
            ),
            rises(old(self).pool(), final(self).pool()),
            forall|p: int|
                0 <= p < old(self).pool().pages() && p != old(self).list(q as int)[k as int]
                    ==> #[trigger] final(self).pool().owner(p) == old(self).pool().owner(p),
    {
        proof {
            reveal(PagePool::unchanged_except);
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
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
        let ok = keep_one(
            &mut self.pages,
            self.lists[q].list.as_slice(),
            k,
            needs_cached_parent,
            Ghost(s.holder_id),
            Ghost(s.first_open_pages[e]),
        );
        proof {
            self.lemma_reaches_beside(was, request_slot_holders, e, q as int);
            was.lemma_reach_on(*self, q as int, s, e);
            assert forall|x: int|
                0 <= x < request_slot_holders.len() implies #[trigger] self.request_slot_pages_ok(
                request_slot_holders,
                e,
                x,
            ) by {
                assert(was.request_slot_pages_ok(request_slot_holders, e, x));
                if x != q && request_slot_holders[x] is Some && ok {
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
                h >= 0 && holder_id_unused(
                    request_slot_holders,
                    h,
                ) implies #[trigger] holds_no_pages(self.pages, h) by {
                assert(holds_no_pages(was.pages, h));
                if ok {
                    assert(h != s.holder_id);
                    lemma_none_stays(was.pages, self.pages, h);
                }
            }
        }
        ok
    }

    /// Record `record` goes out, and it uses the pages `uses`, each in the list of a request slot
    /// that has a holder.
    pub(super) fn launch(
        &mut self,
        record: u64,
        Ghost(uses): Ghost<Set<int>>,
        Ghost(request_slot_holders): Ghost<Seq<Option<RequestSlotHolder>>>,
        Ghost(e): Ghost<int>,
    )
        requires
            old(self).right(request_slot_holders, e) && record > old(
                self,
            ).pool().last_launched_invocation(),
            forall|p: int| #[trigger] uses.contains(p) ==> held_page(old(self).pool(), p),
        ensures
            final(self).right(request_slot_holders, e)
                && final(self).pool().last_launched_invocation() == record
                && final(self).pool().last_finished_invocation() == old(
                self,
            ).pool().last_finished_invocation() && final(self).firsts() == old(self).firsts(),
            forall|q: int|
                0 <= q < request_slot_holders.len() ==> #[trigger] final(self).list(q) == old(
                    self,
                ).list(q),
            forall|p: int| #[trigger] uses.contains(p) ==> final(self).pool().used(p) == record,
            forall|p: int| #[trigger]
                uses.contains(p) && !old(self).pool().owner(p).holders().contains(cache_holder())
                    ==> final(self).pool().last_write_of(p) == record,
            rises(old(self).pool(), final(self).pool()),
            forall|p: int|
                0 <= p < old(self).pool().pages() ==> #[trigger] final(self).pool().owner(p) == old(
                    self,
                ).pool().owner(p),
    {
        proof {
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
            reveal(holder_id_unused);
            reveal(moves_on);
            reveal(pass_positions_stay);
            reveal(units_went);
        }
        let ghost was = *self;
        proof {
            reveal(RequestSlotStore::right);
            was.pages.lemma_used();
        }
        self.pages.launch(record, Ghost(uses));
        proof {
            self.lemma_same_owners(was, request_slot_holders, e);
        }
    }

    /// Record `record` is over, and with it all before it.
    pub(super) fn finish_invocation_in_store(
        &mut self,
        record: u64,
        Ghost(request_slot_holders): Ghost<Seq<Option<RequestSlotHolder>>>,
        Ghost(e): Ghost<int>,
    )
        requires
            old(self).right(request_slot_holders, e) && old(self).pool().last_finished_invocation()
                <= record <= old(self).pool().last_launched_invocation(),
        ensures
            final(self).right(request_slot_holders, e)
                && final(self).pool().last_finished_invocation() == record
                && final(self).pool().last_launched_invocation() == old(
                self,
            ).pool().last_launched_invocation() && final(self).firsts() == old(self).firsts(),
            rises(old(self).pool(), final(self).pool()),
            forall|p: int|
                0 <= p < old(self).pool().pages() && old(self).pool().owner(p) is SoleWriter
                    ==> #[trigger] final(self).pool().owner(p) == old(self).pool().owner(p),
            forall|q: int|
                0 <= q < request_slot_holders.len() ==> #[trigger] final(self).list(q) == old(
                    self,
                ).list(q),
            holder_unaffected(old(self).pool(), final(self).pool(), cache_holder()),
    {
        proof {
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
            reveal(holder_id_unused);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost was = *self;
        proof {
            reveal(RequestSlotStore::right);
        }
        self.pages.done_with(record);
        proof {
            assert forall|p: int| 0 <= p < was.pages.pages() implies (#[trigger] self.pages.owner(
                p,
            )).holders() =~= was.pages.owner(p).holders() && (was.pages.owner(p) is SoleWriter
                ==> self.pages.owner(p) == was.pages.owner(p)) by {
                let waited = was.pages.owner(p).waits_until(record as nat);
            }
            self.lemma_same_owners(was, request_slot_holders, e);
            assert(holder_unaffected(was.pages, self.pages, cache_holder())) by {
                reveal(holder_unaffected);
            }
        }
    }

    /// The same pages with the same holders are right for the same request slots.
    pub(super) proof fn lemma_same_owners(
        self,
        was: RequestSlotStore,
        request_slot_holders: Seq<Option<RequestSlotHolder>>,
        e: int,
    )
        requires
            was.right(request_slot_holders, e) && self.pages.inv() && self.lists == was.lists
                && self.released_front_pages == was.released_front_pages && self.pages.pages()
                == was.pages.pages(),
            forall|p: int|
                0 <= p < was.pages.pages() ==> (#[trigger] self.pages.owner(p)).holders()
                    =~= was.pages.owner(p).holders(),
            forall|p: int|
                0 <= p < was.pages.pages() && was.pages.owner(p) is SoleWriter
                    ==> #[trigger] self.pages.owner(p) == was.pages.owner(p),
            forall|p: int|
                0 <= p < was.pages.pages() ==> #[trigger] self.pages.positions_of(p)
                    == was.pages.positions_of(p),
        ensures
            self.right(request_slot_holders, e),
    {
        reveal(holder_ids_distinct);
        reveal(holds_no_pages);
        reveal(names);
        reveal(holder_id_unused);
        reveal(holder_unaffected);
        reveal(RequestSlotStore::right);
        assert forall|h: int| #[trigger] holder_unaffected(was.pages, self.pages, h) by {}
        assert forall|x: int|
            0 <= x < request_slot_holders.len() implies #[trigger] self.reach_right(x) by {
            assert(was.reach_right(x));
            was.lemma_list_in(request_slot_holders, e, x);
            was.lemma_reach_list(self, x);
        }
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
            h >= 0 && holder_id_unused(request_slot_holders, h) implies #[trigger] holds_no_pages(
            self.pages,
            h,
        ) by {
            assert(holds_no_pages(was.pages, h));
        }
    }
}

} // verus!
