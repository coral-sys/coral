//! The positions of a pass in one store: which pages it wrote, which it reads again, and what a
//! hole hides.
#[cfg(verus_keep_ghost)]
use coral_collections::row_major::lemma_row_inside;
#[cfg(verus_keep_ghost)]
use crate::held::{holds_no_pages, holds_pages, lemma_place, names};
#[cfg(verus_keep_ghost)]
use crate::pass_positions::{PassPositionRun, run_not_shrunk, none_noted};
#[cfg(verus_keep_ghost)]
use crate::pool::{PagePool, lemma_only};
#[cfg(verus_keep_ghost)]
use super::{lemma_not_of_pass, lemma_page_by, lemma_same_whose, pass_positions_then, within};
#[cfg(verus_keep_ghost)]
use super::super::{holder_ids_distinct, holder_id_unused};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
};
use crate::pass_positions::PagesLooked;
use super::compute_position_in_page;
use super::super::{RequestSlotHolder, RequestSlotStore};
use vstd::prelude::*;

verus! {

impl RequestSlotStore {
    /// Checks the first `upto` cached positions of request slot `q`, going on from what was checked
    /// before, and returns how far. The result has `cells` 0 if the pages that left the store's
    /// window reach past `upto`.
    pub(super) fn looked(&self, q: usize, upto: usize, cells: usize) -> (r: PagesLooked)
        requires
            self.pages.inv() && q < self.lists@.len() && self.lists@.len()
                == self.released_front_pages@.len() && self.reach_right(q as int) && 0 < cells
                <= u32::MAX,
            forall|j: int|
                0 <= j < self.list(q as int).len() ==> #[trigger] self.list(q as int)[j]
                    < self.pages.pages(),
        ensures
            r.cells > 0 ==> r.cells == cells && self.first(q as int) <= r.page_end <= upto as int
                / cells as int && self.positions_readable_between(
                q as int,
                cells as int,
                r.first as int,
                r.page_end * cells,
            ),
    {
        let left = self.released_front_pages[q];
        let full = upto / cells;
        proof {
            lemma_fundamental_div_mod(upto as int, cells as int);
            lemma_mul_is_commutative(cells as int, (upto as int) / (cells as int));
            lemma_div_pos_is_pos(upto as int, cells as int);
        }
        if full < left {
            return PagesLooked::none();
        }
        let mut r = self.lists[q].reach;
        proof {
            lemma_mul_inequality(left as int, full as int, cells as int);
            if r.page_end > full {
                lemma_mul_inequality(full as int, r.page_end as int, cells as int);
            }
            reveal(RequestSlotStore::positions_readable_between);
        }
        if r.cells != cells || r.page_end > full && r.first > full * cells {
            // Nothing was checked, or what was found begins after `upto`: then nothing is known of
            // what is before it.
            r = PagesLooked { cells, first: left * cells, page_end: left };
        } else if r.page_end > full {
            r.page_end = full;
        }
        while r.page_end < full && r.page_end - left < self.lists[q].list.len()
            invariant
                self.pages.inv() && q < self.lists@.len() && self.lists@.len()
                    == self.released_front_pages@.len() && 0 < cells <= u32::MAX && left
                    == self.first(q as int) && full * cells <= upto,
                forall|j: int|
                    0 <= j < self.list(q as int).len() ==> #[trigger] self.list(q as int)[j]
                        < self.pages.pages(),
                r.cells == cells && left <= r.page_end <= full && self.positions_readable_between(
                    q as int,
                    cells as int,
                    r.first as int,
                    r.page_end * cells,
                ),
            decreases full - r.page_end,
        {
            let k = r.page_end;
            let ghost first = r.first as int;
            assert(self.list(q as int)[k - left] < self.pages.pages());
            let run = self.pages.position_run_of(self.lists[q].list[k - left]);
            proof {
                lemma_mul_inequality(k + 1, full as int, cells as int);
                lemma_mul_is_distributive_add_other_way(cells as int, k as int, 1);
            }
            let begins = k * cells;
            if (run.hi as usize) < cells {
                r.first = begins + cells;
            } else if run.lo > 0 {
                if run.lo as usize >= cells {
                    r.first = begins + cells;
                } else {
                    r.first = begins + run.lo as usize;
                }
            }
            r.page_end = k + 1;
            proof {
                reveal(RequestSlotStore::positions_readable_between);
                assert forall|x: int, i: int|
                    0 <= x && 0 <= i < cells && r.first <= x * (cells as int) + i < r.page_end
                        * cells implies #[trigger] self.has_made(q as int, x, i) by {
                    if x < k as int {
                        lemma_row_inside(x, k as int, cells as int);
                    } else if x > k as int {
                        lemma_row_inside(k as int, x, cells as int);
                    }
                    if x < k {
                        assert(first <= x * (cells as int) + i < k * cells);
                    } else {
                        assert(x == k);
                        assert(run.has(i));
                    }
                }
            }
        }
        r
    }

    /// `Stores::first_row`, for this store.
    pub(super) fn first_row(
        &self,
        q: usize,
        old: usize,
        cells: usize,
        Ghost(request_slot_holders): Ghost<Seq<Option<RequestSlotHolder>>>,
        Ghost(e): Ghost<int>,
    ) -> (f: usize)
        requires
            self.right(request_slot_holders, e) && q < request_slot_holders.len() && 0 < cells
                <= u32::MAX,
        ensures
            f <= old && self.positions_readable_between(
                q as int,
                cells as int,
                f as int,
                old as int,
            ),
    {
        proof {
            self.lemma_list_in(request_slot_holders, e, q as int);
            lemma_fundamental_div_mod(old as int, cells as int);
            lemma_mul_is_commutative(cells as int, (old as int) / (cells as int));
            lemma_div_pos_is_pos(old as int, cells as int);
            reveal(RequestSlotStore::positions_readable_between);
        }
        let r = self.looked(q, old, cells);
        let (page, rest) = (old / cells, old % cells);
        if r.cells == 0 || r.page_end < page {
            return old;
        }
        let whole = if r.first < old {
            r.first
        } else {
            old
        };
        if rest == 0 {
            return whole;
        }
        let left = self.released_front_pages[q];
        if page - left >= self.lists[q].list.len() {
            return old;
        }
        assert(self.list(q as int)[page - left] < self.pages.pages());
        let run = self.pages.position_run_of(self.lists[q].list[page - left]);
        if (run.hi as usize) < rest || run.lo as usize >= rest {
            return old;
        }
        let f = if run.lo > 0 {
            page * cells + run.lo as usize
        } else {
            whole
        };
        proof {
            assert forall|x: int, i: int|
                0 <= x && 0 <= i < cells && f <= x * (cells as int) + i
                    < old implies #[trigger] self.has_made(q as int, x, i) by {
                if x < page as int {
                    lemma_row_inside(x, page as int, cells as int);
                } else if x > page as int {
                    lemma_row_inside(page as int, x, cells as int);
                }
                if x < page {
                    assert(r.first <= x * (cells as int) + i < r.page_end * cells);
                } else {
                    assert(x == page);
                    assert(run.has(i));
                }
            }
        }
        f
    }

    /// The pages of request slot `q` are pages of the pool, and what was checked of it counts.
    pub(in crate::request_slots) proof fn lemma_list_in(
        self,
        request_slot_holders: Seq<Option<RequestSlotHolder>>,
        e: int,
        q: int,
    )
        requires
            self.right(request_slot_holders, e) && 0 <= q < request_slot_holders.len(),
        ensures
            self.pages.inv() && q < self.lists@.len() && self.lists@.len()
                == self.released_front_pages@.len() && self.reach_right(q) && self.list(
                q,
            ).no_duplicates(),
            forall|j: int|
                0 <= j < self.list(q).len() ==> #[trigger] self.list(q)[j] < self.pages.pages() && (
                request_slot_holders[q] matches Some(s) && self.pages.owner(
                    self.list(q)[j] as int,
                ).holders().contains(s.holder_id)),
    {
        reveal(RequestSlotStore::right);
        reveal(holds_pages);
        assert(self.request_slot_pages_ok(request_slot_holders, e, q) && self.reach_right(q));
    }

    /// Which passes are named in page `p` after the pass of `passed_in`. `of`: the number of
    /// positions in a page, and the pass.
    pub(super) proof fn lemma_page_named(
        self,
        was: RequestSlotStore,
        q: int,
        at: (int, int, int),
        of: (int, nat),
        p: int,
    )
        requires
            self.passed_in(was, q, at, of.0, of.1) && 0 < of.0 <= u32::MAX && at.0 <= at.1 <= at.2
                && 0 <= p < was.pool().pages(),
        ensures
            forall|i: int| #[trigger]
                self.pool().positions_of(p).made_by_pass.contains_key(i) ==> {
                    ||| was.pool().positions_of(p).made_by_pass.contains_key(i)
                        && was.pool().positions_of(p).made_by_pass[i] == self.pool().positions_of(
                        p,
                    ).made_by_pass[i]
                    ||| self.pool().positions_of(p).made_by_pass[i] == of.1 && was.of_text(
                        q,
                        (at.0, at.1),
                        of.0,
                        p,
                        i,
                    )
                },
    {
        reveal(RequestSlotStore::passed_in);
        reveal(RequestSlotStore::of_text);
        let (old, now) = (was.pool().positions_of(p), self.pool().positions_of(p));
        if names(was.list(q), p) {
            let n = lemma_place(was.list(q), p);
            let k = n + was.first(q);
            assert(k - was.first(q) == n && was.list(q)[k - was.first(q)] == p);
            assert(now == pass_positions_then(was, q, at, of.0, of.1, k, true));
            lemma_page_by(old, at, k * of.0, of.0, of.1);
        }
    }

    /// No position of the page that the pass may have written names an older pass.
    pub(super) proof fn lemma_page_written(
        self,
        was: RequestSlotStore,
        q: int,
        at: (int, int, int),
        of: (int, nat),
        p: int,
    )
        requires
            self.passed_in(was, q, at, of.0, of.1) && 0 < of.0 <= u32::MAX && at.0 <= at.1 <= at.2
                && 0 <= p < was.pool().pages(),
        ensures
            forall|i: int| #[trigger]
                was.of_text(q, (at.0, at.2), of.0, p, i) && self.pool().positions_of(
                    p,
                ).made_by_pass.contains_key(i) ==> self.pool().positions_of(p).made_by_pass[i]
                    == of.1,
    {
        reveal(RequestSlotStore::passed_in);
        reveal(RequestSlotStore::of_text);
        let (old, now) = (was.pool().positions_of(p), self.pool().positions_of(p));
        assert forall|i: int| #[trigger]
            was.of_text(q, (at.0, at.2), of.0, p, i) && now.made_by_pass.contains_key(
                i,
            ) implies now.made_by_pass[i] == of.1 by {
            let k = choose|k: int|
                0 <= k - was.first(q) < was.list(q).len() && #[trigger] was.list(q)[k - was.first(
                    q,
                )] == p && at.0 <= k * of.0 + i < at.2;
            assert(now == pass_positions_then(was, q, at, of.0, of.1, k, true));
            lemma_page_by(old, at, k * of.0, of.0, of.1);
        }
    }

    /// Such a store is as right as it was, if what was checked still counts.
    pub(super) proof fn lemma_right_on(
        self,
        was: RequestSlotStore,
        request_slot_holders: Seq<Option<RequestSlotHolder>>,
        e: int,
    )
        requires
            was.right(request_slot_holders, e) && self.same_but_pass_positions(was)
                && self.pages.inv() && self.lists@.len() == was.lists@.len(),
            forall|x: int| 0 <= x < request_slot_holders.len() ==> #[trigger] self.reach_right(x),
        ensures
            self.right(request_slot_holders, e),
    {
        reveal(RequestSlotStore::same_but_pass_positions);
        reveal(RequestSlotStore::right);
        assert(self.released_front_pages@ == was.released_front_pages@);
        assert forall|x: int|
            0 <= x < request_slot_holders.len() implies #[trigger] self.request_slot_pages_ok(
            request_slot_holders,
            e,
            x,
        ) by {
            assert(was.request_slot_pages_ok(request_slot_holders, e, x));
            assert(self.list(x) == was.list(x) && self.first(x) == was.first(x));
            if let Some(s) = request_slot_holders[x] {
                lemma_same_whose(
                    was.pages,
                    self.pages,
                    s.holder_id,
                    was.list(x),
                    s.first_open_pages[e],
                );
            }
        }
        assert forall|h: int|
            h >= 0 && holder_id_unused(request_slot_holders, h) implies #[trigger] holds_no_pages(
            self.pages,
            h,
        ) by {
            lemma_same_whose(was.pages, self.pages, h, Seq::empty(), 0);
        }
    }

    /// The cached positions of page `n` of the list of request slot `q` changed, with `kept` as the
    /// pool says (`PagePool::note_pass`). What was checked still counts: for `q` before that page,
    /// and for the others if `kept`.
    pub(super) proof fn lemma_one_page(
        self,
        was: RequestSlotStore,
        request_slot_holders: Seq<Option<RequestSlotHolder>>,
        e: int,
        q: int,
        n: int,
        kept: bool,
    )
        requires
            was.right(request_slot_holders, e) && holder_ids_distinct(request_slot_holders) && 0
                <= q < request_slot_holders.len() && request_slot_holders[q] is Some && 0 <= n
                < was.list(q).len(),
            self.lists == was.lists && self.released_front_pages == was.released_front_pages
                && self.pages.same_but_pass_positions(was.pages, was.list(q)[n] as int),
            was.lists@[q].reach.page_end <= was.first(q) + n,
            kept ==> run_not_shrunk(
                was.pages.positions_of(was.list(q)[n] as int),
                self.pages.positions_of(was.list(q)[n] as int),
            ) || was.pages.owner(was.list(q)[n] as int).holders().len() <= 1,
        ensures
            self.reach_right(q),
            kept ==> forall|x: int|
                0 <= x < request_slot_holders.len() ==> #[trigger] self.reach_right(x),
    {
        reveal(PagePool::same_but_pass_positions);
        let p = was.list(q)[n] as int;
        was.lemma_list_in(request_slot_holders, e, q);
        let r = was.lists@[q].reach;
        assert(self.reach_right(q)) by {
            reveal(RequestSlotStore::positions_readable_between);
            if r.cells > 0 {
                assert forall|k: int, i: int|
                    0 <= k && 0 <= i < r.cells && r.first <= k * (r.cells as int) + i < r.page_end
                        * r.cells implies #[trigger] self.has_made(q, k, i) by {
                    assert(was.has_made(q, k, i));
                    if k < r.page_end as int {
                        lemma_row_inside(k, r.page_end as int, r.cells as int);
                    } else if k > r.page_end as int {
                        lemma_row_inside(r.page_end as int, k, r.cells as int);
                    }
                    assert(k < r.page_end);
                    assert(was.list(q)[k - was.first(q)] != was.list(q)[n]);
                    assert(was.list(q)[k - was.first(q)] < was.pages.pages());
                }
            }
        }
        if kept {
            assert forall|x: int|
                0 <= x < request_slot_holders.len() implies #[trigger] self.reach_right(x) by {
                if x != q {
                    was.lemma_list_in(request_slot_holders, e, x);
                    assert forall|j: int| 0 <= j < was.list(x).len() implies self.list(x)[j]
                        == was.list(x)[j] && run_not_shrunk(
                        was.pages.positions_of(#[trigger] was.list(x)[j] as int),
                        self.pages.positions_of(was.list(x)[j] as int),
                    ) by {
                        let u = was.list(x)[j] as int;
                        assert(u < was.pages.pages());
                        if u == p {
                            reveal(holder_ids_distinct);
                            assert(was.pages.owner(u).holders().contains(
                                request_slot_holders[x]->0.holder_id,
                            ));
                            assert(was.pages.owner(was.list(q)[n] as int).holders().contains(
                                request_slot_holders[q]->0.holder_id,
                            ));
                            assert(request_slot_holders[x]->0.holder_id
                                != request_slot_holders[q]->0.holder_id);
                            // The page has two holders, so it is not one that a single holder has.
                            let by = was.pages.owner(p).holders();
                            if by.len() == 0 {
                                by.lemma_len0_is_empty();
                            } else if by.len() == 1 {
                                lemma_only(by, request_slot_holders[q]->0.holder_id);
                            }
                        }
                    }
                    was.lemma_reach_list(self, x);
                }
            }
        }
    }

    /// Forgets how far the lists were checked: the next pass of each request slot checks again.
    pub(super) fn clear_checked_extents(&mut self)
        ensures
            final(self).pages == old(self).pages && final(self).released_front_pages == old(
                self,
            ).released_front_pages && final(self).lists@.len() == old(self).lists@.len(),
            forall|x: int|
                0 <= x < old(self).lists@.len() ==> #[trigger] final(self).list(x) == old(
                    self,
                ).list(x),
            forall|x: int|
                0 <= x < old(self).lists@.len() ==> #[trigger] final(self).reach_right(x),
            forall|x: int|
                0 <= x < old(self).lists@.len() ==> (
                #[trigger] final(self).lists@[x]).reach.page_end == 0,
    {
        let ghost was = *self;
        let mut x: usize = 0;
        while x < self.lists.len()
            invariant
                x <= self.lists@.len() && self.lists@.len() == was.lists@.len() && self.pages
                    == was.pages && self.released_front_pages == was.released_front_pages,
                forall|y: int|
                    0 <= y < self.lists@.len() ==> (#[trigger] self.lists@[y]).list
                        == was.lists@[y].list,
                forall|y: int|
                    0 <= y < x ==> (#[trigger] self.lists@[y]).reach == (PagesLooked {
                        cells: 0,
                        first: 0,
                        page_end: 0,
                    }),
            decreases self.lists@.len() - x,
        {
            self.lists[x].reach = PagesLooked::none();
            x += 1;
        }
    }

    /// `same_but_pass_positions` holds over two such changes, one after the other.
    pub(super) proof fn lemma_rows_twice(
        a: RequestSlotStore,
        b: RequestSlotStore,
        c: RequestSlotStore,
    )
        requires
            b.same_but_pass_positions(a) && c.same_but_pass_positions(b),
        ensures
            c.same_but_pass_positions(a),
    {
        reveal(RequestSlotStore::same_but_pass_positions);
        assert forall|x: int| 0 <= x < a.firsts().len() implies #[trigger] c.list(x) == a.list(
            x,
        ) by {
            assert(b.list(x) == a.list(x));
        }
        assert forall|p: int| #[trigger] c.pool().owner(p) == a.pool().owner(p) by {
            assert(b.pool().owner(p) == a.pool().owner(p));
        }
        assert forall|p: int| #[trigger] c.pool().used(p) == a.pool().used(p) by {
            assert(b.pool().used(p) == a.pool().used(p));
        }
        assert forall|p: int| #[trigger] c.pool().last_write_of(p) == a.pool().last_write_of(p) by {
            assert(b.pool().last_write_of(p) == a.pool().last_write_of(p));
        }
    }

    /// Tells the pool about page `n` of the list of request slot `q`, which was checked up to that
    /// page at most: that a pass made and wrote the positions `rows` (`PagePool::note_pass`), or,
    /// for `None`, that a copy brings the page back.
    pub(super) fn update_page_positions(
        &mut self,
        q: usize,
        n: usize,
        rows: Option<(u32, u32, u32)>,
        Ghost(record): Ghost<nat>,
        Ghost(request_slot_holders): Ghost<Seq<Option<RequestSlotHolder>>>,
        Ghost(e): Ghost<int>,
    )
        requires
            old(self).right(request_slot_holders, e) && holder_ids_distinct(request_slot_holders)
                && q < request_slot_holders.len() && request_slot_holders[q as int] is Some && n
                < old(self).list(q as int).len(),
            old(self).lists@.len() == request_slot_holders.len() && old(
                self,
            ).lists@[q as int].reach.page_end <= old(self).first(q as int) + n,
            rows matches Some(w) ==> w.0 <= w.1 <= w.2 && record > old(
                self,
            ).pool().last_launched_invocation(),
        ensures
            final(self).right(request_slot_holders, e) && final(self).same_but_pass_positions(
                *old(self),
            ) && final(self).lists@.len() == old(self).lists@.len(),
            final(self).lists@[q as int].reach.page_end <= old(
                self,
            ).lists@[q as int].reach.page_end,
            ({
                let p = old(self).list(q as int)[n as int] as int;
                &&& final(self).pool().positions_of(p) == match rows {
                    Some(w) => old(self).pool().positions_of(p).after(w.0, w.1, w.2, record),
                    None => none_noted(old(self).pool().last_launched_invocation()),
                }
                &&& forall|x: int|
                    0 <= x < old(self).pool().pages() && x != p
                        ==> #[trigger] final(self).pool().positions_of(x) == old(
                        self,
                    ).pool().positions_of(x)
            }),
    {
        proof {
            reveal(RequestSlotStore::same_but_pass_positions);
            reveal(PagePool::same_but_pass_positions);
        }
        let ghost was = *self;
        proof {
            was.lemma_list_in(request_slot_holders, e, q as int);
            assert(was.list(q as int)[n as int] < was.pages.pages());
        }
        let page = self.lists[q].list[n];
        let kept = match rows {
            Some(w) => self.pages.note_pass(page, w, Ghost(record)),
            None => self.pages.note_page_restored(page),
        };
        proof {
            self.lemma_one_page(was, request_slot_holders, e, q as int, n as int, kept);
        }
        if !kept {
            self.clear_checked_extents();
        }
        proof {
            self.lemma_right_on(was, request_slot_holders, e);
        }
    }

    /// One more page is done (`update_page_positions`), of those that the pass has positions in.
    pub(super) proof fn lemma_page_passed(
        self,
        before: RequestSlotStore,
        was: RequestSlotStore,
        q: int,
        at: (int, int, int),
        of: (int, nat),
        page: int,
    )
        requires
            before.passed_to(was, q, at, of, page) && 0 < of.0 <= u32::MAX && 0 <= at.0 <= at.1
                <= at.2 && at.0 < at.2 && at.0 / of.0 <= page && page * of.0 < at.2,
            0 <= page - was.first(q) < was.list(q).len() && was.list(q).no_duplicates()
                && self.pool().pages() == was.pool().pages() == before.pool().pages(),
            forall|j: int|
                0 <= j < was.list(q).len() ==> #[trigger] was.list(q)[j] < was.pool().pages(),
            ({
                let (p, begins) = (was.list(q)[page - was.first(q)] as int, page * of.0);
                &&& self.pool().positions_of(p) == before.pool().positions_of(p).after(
                    within(at.0, begins, of.0) as u32,
                    within(at.1, begins, of.0) as u32,
                    within(at.2, begins, of.0) as u32,
                    of.1,
                )
                &&& forall|x: int|
                    0 <= x < before.pool().pages() && x != p
                        ==> #[trigger] self.pool().positions_of(x) == before.pool().positions_of(x)
            }),
        ensures
            self.passed_to(was, q, at, of, page + 1),
    {
        reveal(RequestSlotStore::passed_to);
        reveal(names);
        let (cells, n) = (of.0, page - was.first(q));
        lemma_fundamental_div_mod(at.0, cells);
        lemma_mul_is_commutative(cells, at.0 / cells);
        lemma_mod_bound(at.0, cells);
        lemma_mul_inequality(at.0 / cells + 1, page + 1, cells);
        lemma_mul_is_distributive_add_other_way(cells, page, 1);
        lemma_mul_is_distributive_add_other_way(cells, at.0 / cells, 1);
        assert forall|k: int|
            #![trigger was.list(q)[k - was.first(q)]]
            0 <= k - was.first(q) < was.list(q).len() implies self.pool().positions_of(
            was.list(q)[k - was.first(q)] as int,
        ) == pass_positions_then(was, q, at, cells, of.1, k, at.0 / cells <= k < page + 1) by {
            if k != page {
                assert(was.list(q)[k - was.first(q)] != was.list(q)[n]);
            }
        }
        assert forall|p: int|
            0 <= p < was.pool().pages() && !names(
                was.list(q),
                p,
            ) implies #[trigger] self.pool().positions_of(p) == was.pool().positions_of(p) by {
            assert(p != was.list(q)[n] as int);
        }
    }

    /// Tells the pool of each page that the pass has positions in. What was checked ends before the
    /// first of them.
    pub(super) fn mark_pages(
        &mut self,
        q: usize,
        at: (usize, usize, usize),
        cells: usize,
        Ghost(record): Ghost<nat>,
        Ghost(request_slot_holders): Ghost<Seq<Option<RequestSlotHolder>>>,
        Ghost(e): Ghost<int>,
    )
        requires
            old(self).right(request_slot_holders, e) && holder_ids_distinct(request_slot_holders)
                && q < request_slot_holders.len() && request_slot_holders[q as int] is Some,
            0 < cells <= u32::MAX && at.0 <= at.1 <= at.2 && at.0 < at.2 && record > old(
                self,
            ).pool().last_launched_invocation() && old(self).lists@[q as int].reach.page_end
                <= at.0 as int / cells as int,
        ensures
            final(self).right(request_slot_holders, e) && final(self).same_but_pass_positions(
                *old(self),
            ),
            final(self).passed_in(
                *old(self),
                q as int,
                (at.0 as int, at.1 as int, at.2 as int),
                cells as int,
                record,
            ),
    {
        proof {
            reveal(RequestSlotStore::same_but_pass_positions);
            reveal(RequestSlotStore::passed_in);
        }
        let ghost was = *self;
        let ghost had = (at.0 as int, at.1 as int, at.2 as int);
        proof {
            was.lemma_list_in(request_slot_holders, e, q as int);
            lemma_fundamental_div_mod(at.2 - 1, cells as int);
            lemma_mul_is_commutative(cells as int, (at.2 - 1) / (cells as int));
            lemma_mod_bound(at.2 - 1, cells as int);
            lemma_div_pos_is_pos(at.0 as int, cells as int);
            lemma_div_pos_is_pos(at.2 - 1, cells as int);
            reveal(RequestSlotStore::right);
            reveal(RequestSlotStore::passed_to);
        }
        let left = self.released_front_pages[q];
        let (from, last) = (at.0 / cells, (at.2 - 1) / cells);
        let mut page = if from < left {
            left
        } else {
            from
        };
        proof {
            lemma_mul_inequality(1, cells as int, last as int);
            lemma_mul_is_commutative(cells as int, last as int);
        }
        while page <= last && page - left < self.lists[q].list.len()
            invariant
                self.right(request_slot_holders, e) && self.same_but_pass_positions(was)
                    && self.lists@.len() == was.lists@.len() == request_slot_holders.len()
                    && was.firsts().len() == request_slot_holders.len() && was.right(
                    request_slot_holders,
                    e,
                ) && holder_ids_distinct(request_slot_holders),
                q < request_slot_holders.len() && request_slot_holders[q as int] is Some && 0
                    < cells <= u32::MAX && had == (at.0 as int, at.1 as int, at.2 as int) && at.0
                    <= at.1 <= at.2 && at.0 < at.2,
                record > was.pool().last_launched_invocation() && left == was.first(q as int)
                    && left <= page && from <= page && last * cells < at.2 && last < usize::MAX,
                from == at.0 as int / cells as int && last == (at.2 - 1) as int / cells as int
                    && self.lists@[q as int].reach.page_end <= from,
                self.passed_to(was, q as int, had, (cells as int, record), page as int),
            decreases last + 1 - page,
        {
            let ghost before = *self;
            proof {
                reveal(RequestSlotStore::same_but_pass_positions);
                before.lemma_list_in(request_slot_holders, e, q as int);
                lemma_mul_inequality(page as int, last as int, cells as int);
                assert(self.list(q as int) == was.list(q as int));
            }
            let begins = page * cells;
            let (a, b, c) = (
                compute_position_in_page(at.0, begins, cells),
                compute_position_in_page(at.1, begins, cells),
                compute_position_in_page(at.2, begins, cells),
            );
            self.update_page_positions(
                q,
                page - left,
                Some((a, b, c)),
                Ghost(record),
                Ghost(request_slot_holders),
                Ghost(e),
            );
            proof {
                Self::lemma_rows_twice(was, before, *self);
                self.lemma_page_passed(
                    before,
                    was,
                    q as int,
                    had,
                    (cells as int, record),
                    page as int,
                );
            }
            page += 1;
        }
        proof {
            assert(self.list(q as int) == was.list(q as int));
            reveal(RequestSlotStore::passed_to);
            assert forall|k: int|
                #![trigger was.list(q as int)[k - was.first(q as int)]]
                0 <= k - was.first(q as int) < was.list(
                    q as int,
                ).len() implies self.pool().positions_of(
                was.list(q as int)[k - was.first(q as int)] as int,
            ) == pass_positions_then(was, q as int, had, cells as int, record, k, true) by {
                if !(from <= k < page) {
                    lemma_not_of_pass(was, q as int, had, cells as int, record, k);
                }
            }
        }
    }

    /// `Stores::pass_went`, for this store.
    pub(super) fn pass_went(
        &mut self,
        q: usize,
        at: (usize, usize, usize),
        cells: usize,
        Ghost(record): Ghost<nat>,
        Ghost(request_slot_holders): Ghost<Seq<Option<RequestSlotHolder>>>,
        Ghost(e): Ghost<int>,
    )
        requires
            old(self).right(request_slot_holders, e) && holder_ids_distinct(request_slot_holders)
                && q < request_slot_holders.len() && request_slot_holders[q as int] is Some,
            0 < cells <= u32::MAX && at.0 <= at.1 <= at.2 && at.0 < at.2 && record > old(
                self,
            ).pool().last_launched_invocation(),
        ensures
            final(self).right(request_slot_holders, e) && final(self).same_but_pass_positions(
                *old(self),
            ),
            final(self).passed_in(
                *old(self),
                q as int,
                (at.0 as int, at.1 as int, at.2 as int),
                cells as int,
                record,
            ),
    {
        proof {
            reveal(RequestSlotStore::same_but_pass_positions);
            reveal(RequestSlotStore::passed_in);
        }
        let ghost was = *self;
        proof {
            was.lemma_list_in(request_slot_holders, e, q as int);
            lemma_div_pos_is_pos(at.0 as int, cells as int);
        }
        if self.lists[q].reach.page_end > at.0 / cells {
            self.lists[q].reach = PagesLooked::none();
        }
        let ghost cut = *self;
        proof {
            self.lemma_first_cut(was, request_slot_holders, e, q as int);
            self.lemma_right_on(was, request_slot_holders, e);
        }
        self.mark_pages(q, at, cells, Ghost(record), Ghost(request_slot_holders), Ghost(e));
        let ghost marked = *self;
        self.look_on(q, at.1, cells, Ghost(request_slot_holders), Ghost(e));
        proof {
            Self::lemma_rows_twice(was, cut, marked);
            Self::lemma_rows_twice(was, marked, *self);
            assert(cut.list(q as int) == was.list(q as int) && cut.first(q as int) == was.first(
                q as int,
            ) && cut.pool() == was.pool());
        }
    }

    /// Checks the first `upto` cached positions of request slot `q`, going on from what was checked
    /// before, and records how far.
    pub(super) fn look_on(
        &mut self,
        q: usize,
        upto: usize,
        cells: usize,
        Ghost(request_slot_holders): Ghost<Seq<Option<RequestSlotHolder>>>,
        Ghost(e): Ghost<int>,
    )
        requires
            old(self).right(request_slot_holders, e) && q < request_slot_holders.len() && 0 < cells
                <= u32::MAX,
        ensures
            final(self).right(request_slot_holders, e) && final(self).same_but_pass_positions(
                *old(self),
            ) && final(self).pool() == old(self).pool(),
    {
        proof {
            reveal(RequestSlotStore::same_but_pass_positions);
        }
        let ghost was = *self;
        proof {
            was.lemma_list_in(request_slot_holders, e, q as int);
        }
        let r = self.looked(q, upto, cells);
        self.lists[q].reach = r;
        proof {
            self.lemma_new_reach(was, request_slot_holders, e, q as int);
            self.lemma_right_on(was, request_slot_holders, e);
        }
    }

    /// Only the checked extent of request slot `q` changed, and the new one is right.
    pub(super) proof fn lemma_new_reach(
        self,
        was: RequestSlotStore,
        request_slot_holders: Seq<Option<RequestSlotHolder>>,
        e: int,
        q: int,
    )
        requires
            was.right(request_slot_holders, e) && 0 <= q < request_slot_holders.len() && self.pages
                == was.pages && self.released_front_pages == was.released_front_pages
                && self.lists@.len() == was.lists@.len(),
            self.lists@[q].list == was.lists@[q].list && forall|x: int|
                0 <= x < was.lists@.len() && x != q ==> #[trigger] self.lists@[x] == was.lists@[x],
            ({
                let r = self.lists@[q].reach;
                r.cells > 0 ==> was.first(q) <= r.page_end && was.positions_readable_between(
                    q,
                    r.cells as int,
                    r.first as int,
                    r.page_end * r.cells,
                )
            }),
        ensures
            forall|x: int| 0 <= x < request_slot_holders.len() ==> #[trigger] self.reach_right(x),
            self.same_but_pass_positions(was),
    {
        reveal(RequestSlotStore::same_but_pass_positions);
        reveal(RequestSlotStore::right);
        reveal(RequestSlotStore::positions_readable_between);
        assert forall|x: int|
            0 <= x < request_slot_holders.len() implies #[trigger] self.reach_right(x) by {
            assert(was.reach_right(x));
            let r = self.lists@[x].reach;
            if r.cells > 0 {
                assert forall|k: int, i: int|
                    0 <= k && 0 <= i < r.cells && r.first <= k * (r.cells as int) + i < r.page_end
                        * r.cells implies #[trigger] self.has_made(x, k, i) by {
                    assert(was.has_made(x, k, i));
                }
            }
        }
        assert forall|x: int| 0 <= x < was.firsts().len() implies #[trigger] self.list(x)
            == was.list(x) by {
            assert(self.lists@[x].list == was.lists@[x].list);
        }
    }

    /// A copy brings back the pages `from` up to `to` of the text of request slot `q`
    /// (`Stores::note_pages_restored`).
    pub(super) fn come_back(
        &mut self,
        q: usize,
        from: usize,
        to: usize,
        Ghost(request_slot_holders): Ghost<Seq<Option<RequestSlotHolder>>>,
        Ghost(e): Ghost<int>,
    )
        requires
            old(self).right(request_slot_holders, e) && holder_ids_distinct(request_slot_holders)
                && q < request_slot_holders.len() && request_slot_holders[q as int] is Some,
        ensures
            final(self).right(request_slot_holders, e) && final(self).same_but_pass_positions(
                *old(self),
            ),
            forall|p: int|
                0 <= p < old(self).pool().pages() ==> (#[trigger] final(self).pool().positions_of(p)
                    == old(self).pool().positions_of(p) || final(self).pool().positions_of(p)
                    == none_noted(final(self).pool().positions_of(p).since)),
            forall|k: int|
                from <= k < to && 0 <= k - old(self).first(q as int) < old(self).list(
                    q as int,
                ).len() ==> final(self).pool().positions_of(
                    (#[trigger] old(self).list(q as int)[k - old(self).first(q as int)]) as int,
                ).run == (PassPositionRun { lo: 0, hi: 0 }),
    {
        proof {
            reveal(RequestSlotStore::same_but_pass_positions);
        }
        let ghost was = *self;
        proof {
            was.lemma_list_in(request_slot_holders, e, q as int);
            reveal(RequestSlotStore::right);
        }
        let left = self.released_front_pages[q];
        if self.lists[q].reach.page_end > from {
            self.lists[q].reach = PagesLooked::none();
        }
        let mut page = if from < left {
            left
        } else {
            from
        };
        proof {
            self.lemma_first_cut(was, request_slot_holders, e, q as int);
            self.lemma_right_on(was, request_slot_holders, e);
        }
        while page < to && page - left < self.lists[q].list.len()
            invariant
                self.right(request_slot_holders, e) && self.same_but_pass_positions(was)
                    && self.lists@.len() == was.lists@.len() == request_slot_holders.len()
                    && was.firsts().len() == request_slot_holders.len() && was.right(
                    request_slot_holders,
                    e,
                ) && holder_ids_distinct(request_slot_holders),
                q < request_slot_holders.len() && request_slot_holders[q as int] is Some && left
                    == was.first(q as int) && left <= page && from <= page
                    && self.lists@[q as int].reach.page_end <= from,
                forall|p: int|
                    0 <= p < was.pool().pages() ==> (#[trigger] self.pool().positions_of(p)
                        == was.pool().positions_of(p) || self.pool().positions_of(p) == none_noted(
                        self.pool().positions_of(p).since,
                    )),
                forall|k: int|
                    from <= k < page && 0 <= k - was.first(q as int) < was.list(q as int).len()
                        ==> self.pool().positions_of(
                        (#[trigger] was.list(q as int)[k - was.first(q as int)]) as int,
                    ).run == (PassPositionRun { lo: 0, hi: 0 }),
            decreases to - page,
        {
            let ghost before = *self;
            proof {
                reveal(RequestSlotStore::same_but_pass_positions);
                before.lemma_list_in(request_slot_holders, e, q as int);
                assert(self.list(q as int) == was.list(q as int));
            }
            let n = page - left;
            self.update_page_positions(q, n, None, Ghost(0), Ghost(request_slot_holders), Ghost(e));
            proof {
                Self::lemma_rows_twice(was, before, *self);
                assert forall|k: int|
                    from <= k < page + 1 && 0 <= k - was.first(q as int) < was.list(
                        q as int,
                    ).len() implies self.pool().positions_of(
                    (#[trigger] was.list(q as int)[k - was.first(q as int)]) as int,
                ).run == (PassPositionRun { lo: 0, hi: 0 }) by {
                    assert(before.list(q as int)[k - was.first(q as int)] < before.pages.pages());
                    if k != page {
                        assert(was.list(q as int)[k - was.first(q as int)] != was.list(
                            q as int,
                        )[n as int]);
                    }
                }
            }
            page += 1;
        }
        assert(self.list(q as int) == was.list(q as int));
    }

    /// If the check of request slot `q` has to begin again, nothing else changed.
    pub(super) proof fn lemma_first_cut(
        self,
        was: RequestSlotStore,
        request_slot_holders: Seq<Option<RequestSlotHolder>>,
        e: int,
        q: int,
    )
        requires
            was.right(request_slot_holders, e) && 0 <= q < request_slot_holders.len() && self.pages
                == was.pages && self.released_front_pages == was.released_front_pages
                && self.lists@.len() == was.lists@.len(),
            self.lists@[q].list == was.lists@[q].list && forall|x: int|
                0 <= x < was.lists@.len() && x != q ==> #[trigger] self.lists@[x] == was.lists@[x],
            self.lists@[q].reach.cells == 0 || self.lists@[q].reach == was.lists@[q].reach,
        ensures
            forall|x: int| 0 <= x < request_slot_holders.len() ==> #[trigger] self.reach_right(x),
            self.same_but_pass_positions(was) && self.pages.inv(),
    {
        was.lemma_list_in(request_slot_holders, e, q);
        self.lemma_new_reach(was, request_slot_holders, e, q);
    }
}

} // verus!
