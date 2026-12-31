//! **Whose pages a copy takes** (`EngineHandle::cache_run`): how many marks of the piece belong to
//! one token sequence, that sequence's steps, and the pages of the GPU that hold them.
use super::super::tiered_marks::TieredMarks;
#[cfg(verus_keep_ghost)]
use super::super::tiered_marks::MarkId;
use super::super::transfer_requests::Piece;
#[cfg(verus_keep_ghost)]
use super::super::{
    cells::pages_to,
    tiered_marks::run::stands_at,
    windowed_cells::{
        page_holds_chain_end, lemma_one_chain, windowed_page_holds, windowed_pages_kept,
    },
    windowed_pools::windowed_pools,
    transfers::lemma_list_held,
    windowed::tiered_marks::batch_windows_match_table,
};
#[cfg(verus_keep_ghost)]
use super::restore::WINDOW;
use super::super::transfers::RequestTextPages;
use super::*;

verus! {

/// The way to the mark `last` on the device, as the copy needs it: its steps, and the pages of the
/// GPU on it. The store that keeps every page has one for each mark on it, a windowed one has those
/// that the table still lists.
spec fn whose_way<C: PrefixMarks>(f: MarksKept<TieredMarks<C>>, last: int) -> RequestTextPages {
    let c = f.prefix_cache().cache();
    let on = way_pages(c, Some(last), pages_to(c, last), 0);
    RequestTextPages {
        chain: c.marks_by_page()[last].fact.chain,
        way: |k: int, p: int|
            if !(0 <= p < pages_to(c, last)) {
                None
            } else if k == 0 {
                Some(on[p])
            } else if k == WINDOW {
                behind(f, on[p] as int)
            } else {
                None
            },
    }
}

/// The windowed page of mark `n` on the device, if it has one.
spec fn behind<C: PrefixMarks>(f: MarksKept<TieredMarks<C>>, n: int) -> Option<u32> {
    match f {
        MarksKept::Whole(_) => None,
        MarksKept::Windowed(w) => match w.windowed_pages().mark_pages(n) {
            Some(pages) => Some(pages[0]),
            None => None,
        },
    }
}

/// **The first `n` marks of the piece, and their windowed pages, are pages of the token sequence
/// `w`**: mark `i` is page `place - i` of it, in the first store and, if its windowed page is
/// offloaded too, in that store. No windowed page is listed twice.
pub(in crate::session::control::prefix_cache) open spec fn all_of(
    w: RequestTextPages,
    x: RequestSlotPages,
    p: Piece,
    n: int,
    place: int,
) -> bool {
    &&& forall|i: int|
        0 <= i < n ==> w.page_at(x, 0, place - i, p.device_pages@[i], (#[trigger] p.marks@[i]).step)
    &&& forall|j: int|
        0 <= j < p.windows@.len() && (#[trigger] p.windows@[j]).0 < n ==> w.page_at(
            x,
            WINDOW as int,
            place - p.windows@[j].0,
            p.windows@[j].1,
            p.marks@[p.windows@[j].0 as int].step,
        )
    &&& forall|j: int, l: int|
        0 <= j < l < p.windows@.len() ==> (#[trigger] p.windows@[j]).1 != (
        #[trigger] p.windows@[l]).1
}

impl<C: PrefixMarks> Cache<TieredMarks<C>> {
    /// **Each windowed page of the piece belongs to its mark.** For a model without such a store
    /// there is none.
    pub(in crate::session::control::prefix_cache) open(super) spec fn windowed_pages_owned(
        &self,
        p: Piece,
    ) -> bool {
        match self.prefix_cache {
            MarksKept::Whole(_) => p.windows@.len() == 0,
            MarksKept::Windowed(w) => batch_windows_match_table(p, w.windowed_pages()),
        }
    }
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// **How many marks of the piece belong to one token sequence**, from its end backwards; how
    /// many pages of it precede the first mark, which is its last page; and whose they are
    /// (`all_of`). `None`: not even the first mark is there.
    pub(in crate::session::control::prefix_cache) fn cache_run<C: PrefixMarks>(
        &self,
        f: &Cache<TieredMarks<C>>,
        p: &Piece,
    ) -> (r: Option<(usize, usize, Ghost<RequestTextPages>)>)
        requires
            self.inv() && f.inv(self.name()) && p.is_well_formed() && f.windowed_pages_owned(*p),
        ensures
            r matches Some((n, place, w)) ==> {
                &&& 0 < n <= p.marks@.len() && n <= place + 1 && w@.chain.len() == (place + 1)
                    * self.pages().sizes()[0] && w@.right(self.steps(), self.pages())
                &&& all_of(w@, self.pages(), *p, n as int, place as int)
            },
    {
        proof {
            self.lemma_catch_up(f);
            reveal(cache_right);
            self.lemma_pages();
            f.prefix_cache.lemma_right(self.pages.stores(), self.steps.name());
        }
        let c = match &f.prefix_cache {
            MarksKept::Whole(s) => &s.cache,
            MarksKept::Windowed(w) => &w.prefix_cache_ref().cache,
        };
        // No mark ends at the load step.
        if !c.can_offload() || p.marks.is_empty() || p.marks[0].step == 0 {
            return None;
        }
        let (n, place) = c.run_of(p.marks.as_slice(), p.device_pages.as_slice())?;
        let ghost o = whose_way(f.prefix_cache, p.device_pages@[0] as int);
        proof {
            let last = p.device_pages@[0] as int;
            assert(stands_at(*c, last, place - 0, p.marks@[0], p.device_pages@[0]));
            self.lemma_whose(f.prefix_cache, last);
            assert forall|i: int| 0 <= i < n implies o.page_at(
                self.pages,
                0,
                place - i,
                p.device_pages@[i],
                (#[trigger] p.marks@[i]).step,
            ) by {
                assert(stands_at(*c, last, place - i, p.marks@[i], p.device_pages@[i]));
                self.lemma_whose_page(
                    f.prefix_cache,
                    last,
                    place - i,
                    p.marks@[i],
                    p.device_pages@[i],
                );
            }
            assert(o.page_at(self.pages, 0, place - 0, p.device_pages@[0], p.marks@[0].step));
            reveal(RequestTextPages::right);
            assert forall|j: int|
                0 <= j < p.windows@.len() && (#[trigger] p.windows@[j]).0 < n implies o.page_at(
                self.pages,
                WINDOW as int,
                place - p.windows@[j].0,
                p.windows@[j].1,
                p.marks@[p.windows@[j].0 as int].step,
            ) by {
                let i = p.windows@[j].0 as int;
                assert(stands_at(*c, last, place - i, p.marks@[i], p.device_pages@[i]));
                self.lemma_whose_window(
                    f.prefix_cache,
                    last,
                    place - i,
                    p.marks@[i],
                    (p.device_pages@[i], p.windows@[j].1),
                );
            }
            f.lemma_windows_apart(*p, self.pages.stores(), self.steps.name());
        }
        Some((n, place, Ghost(o)))
    }

    /// The steps of mark `last` are the run's, and the pages on its way hold them, in each store
    /// those that it has.
    proof fn lemma_whose<C: PrefixMarks>(&self, f: MarksKept<TieredMarks<C>>, last: int)
        requires
            self.inv() && cache_right(self.now(), f) && f.prefix_cache().cache().inv()
                && f.prefix_cache().cache().marks_by_page().contains_key(last),
        ensures
            ({
                let (o, x, k) = (
                    whose_way(f, last),
                    self.pages,
                    pages_to(f.prefix_cache().cache(), last),
                );
                &&& chain_true(self.steps.step_graph(), self.steps.schema(), o.chain) && 0
                    < x.sizes()[0] && o.chain.len() == k * x.sizes()[0]
                &&& o.pages_held(x.log().held, x.sizes())
            }),
    {
        reveal(cache_right);
        let (c, x, held) = (f.prefix_cache().cache(), self.pages, self.pages.log().held);
        lemma_cells_begin(c, x, self.steps.step_graph(), self.steps.schema(), last, 0);
        self.lemma_pages();
        assert(0 < x.sizes().len());
        let (o, k, size) = (whose_way(f, last), pages_to(c, last), x.sizes()[0] as int);
        let on = way_pages(c, Some(last), k, 0);
        assert forall|e: int, p: int| (#[trigger] (o.way)(e, p)) is Some implies {
            &&& 0 <= e < x.sizes().len() && x.sizes()[e] == size && 0 <= p && (p + 1) * size
                <= o.chain.len()
            &&& page_holds_chain_end(held, e, size, (o.way)(e, p)->0, o.chain.take((p + 1) * size))
        } by {
            lemma_list_held(held, 0, size, on, o.chain, p);
            if e != 0 {
                self.lemma_behind(f, last, p);
            }
        }
        assert(o.pages_held(held, x.sizes())) by {
            reveal(RequestTextPages::pages_held);
        }
    }

    /// **The windowed page of the mark at place `p` of the way holds the steps of page `p` of the
    /// token sequence**: it holds the last steps of its mark's chain (`windowed_pages_kept`), and
    /// that chain is a prefix of the sequence's.
    proof fn lemma_behind<C: PrefixMarks>(&self, f: MarksKept<TieredMarks<C>>, last: int, p: int)
        requires
            self.inv() && cache_right(self.now(), f) && f.prefix_cache().cache().inv()
                && f.prefix_cache().cache().marks_by_page().contains_key(last),
            (whose_way(f, last).way)(WINDOW as int, p) is Some,
        ensures
            ({
                let (o, x) = (whose_way(f, last), self.pages);
                &&& WINDOW < x.sizes().len() == x.stores().count() && x.sizes()[WINDOW as int]
                    == x.sizes()[0]
                &&& page_holds_chain_end(
                    x.log().held,
                    WINDOW as int,
                    x.sizes()[0] as int,
                    (o.way)(WINDOW as int, p)->0,
                    o.chain.take((p + 1) * x.sizes()[0]),
                )
            }),
    {
        reveal(cache_right);
        reveal(windowed_pages_right);
        let (c, x) = (f.prefix_cache().cache(), self.pages);
        self.lemma_pages();
        f.lemma_right(x.stores(), self.steps.name());
        let t = f->Windowed_0.windowed_pages();
        f->Windowed_0.lemma_right(x.stores(), self.steps.name());
        t.lemma_inv();
        assert(x.store_window_within(WINDOW as int, f->Windowed_0.back()));
        lemma_one_chain(c, x, self.steps.step_graph(), self.steps.schema(), last, p + 1);
        let n = way_to(c.marks_by_page(), last)[p];
        c.lemma_end(n);
        assert(way_pages(c, Some(last), pages_to(c, last), 0)[p] == n);
        reveal(windowed_pages_kept);
        reveal(windowed_page_holds);
        assert(windowed_page_holds(t, c, x, n, 0));
    }

    /// Page `p` of the way is that of its mark: it is at `device_page`, and its last step is the
    /// mark's.
    proof fn lemma_whose_page<C: PrefixMarks>(
        &self,
        f: MarksKept<TieredMarks<C>>,
        last: int,
        p: int,
        of: MarkId,
        device_page: u32,
    )
        requires
            self.inv() && cache_right(self.now(), f),
            ({
                let c = f.prefix_cache().cache();
                c.inv() && c.has_host_cache() && c.marks_by_page().contains_key(last) && stands_at(
                    c,
                    last,
                    p,
                    of,
                    device_page,
                )
            }),
        ensures
            whose_way(f, last).page_at(self.pages, 0, p, device_page, of.step),
    {
        let (c, x) = (f.prefix_cache().cache(), self.pages);
        let size = x.sizes()[0] as int;
        reveal(cache_right);
        self.lemma_whose(f, last);
        f.lemma_right(x.stores(), self.steps.name());
        // The chain of the mark there is a prefix of the whole chain, and its step is the last one
        // of that prefix.
        lemma_one_chain(c, x, self.steps.step_graph(), self.steps.schema(), last, p + 1);
        lemma_mark_step(c, x, self.steps.step_graph(), self.steps.schema(), device_page as int);
        let (all, front) = (
            c.marks_by_page()[last].fact.chain,
            c.marks_by_page()[device_page as int].fact.chain,
        );
        lemma_mul_inequality(1, p + 1, size);
        assert(front == all.take((p + 1) * size));
        assert(front.last() == all[(p + 1) * size - 1]);
        assert(device_page < x.stores().store(0).pool().pages()) by {
            reveal(pools_right);
            reveal(pool_right);
            c.lemma_end(device_page as int);
            assert(maps(c)[0] == c.cached(0) && pool_right(x.stores().store(0).pool(), maps(c)[0]));
        }
        assert(way_pages(c, Some(last), pages_to(c, last), 0)[p] == device_page) by {
            c.lemma_end(device_page as int);
        }
    }

    /// The windowed page `at.1` of the mark at `at.0` is the same page of the token sequence, in
    /// the windowed store.
    proof fn lemma_whose_window<C: PrefixMarks>(
        &self,
        f: MarksKept<TieredMarks<C>>,
        last: int,
        p: int,
        of: MarkId,
        at: (u32, u32),
    )
        requires
            self.inv() && cache_right(self.now(), f) && behind(f, at.0 as int) == Some(at.1),
            ({
                let c = f.prefix_cache().cache();
                c.inv() && c.has_host_cache() && c.marks_by_page().contains_key(last) && stands_at(
                    c,
                    last,
                    p,
                    of,
                    at.0,
                )
            }),
        ensures
            whose_way(f, last).page_at(self.pages, WINDOW as int, p, at.1, of.step),
    {
        let x = self.pages;
        self.lemma_whose_page(f, last, p, of, at.0);
        self.lemma_behind(f, last, p);
        reveal(cache_right);
        f.lemma_right(x.stores(), self.steps.name());
        let w = f->Windowed_0;
        let t = w.windowed_pages();
        w.lemma_right(x.stores(), self.steps.name());
        t.lemma_inv();
        assert(t.has(at.0 as int, 0, at.1 as int));
        assert(at.1 < x.stores().store(WINDOW as int).pool().pages()) by {
            reveal(windowed_pools);
            reveal(pool_right);
            assert(pool_right(x.stores().store(1int + 0).pool(), t.cached(0)));
        }
    }
}

impl<C: PrefixMarks> Cache<TieredMarks<C>> {
    /// No windowed page belongs to two marks, so none is listed twice.
    proof fn lemma_windows_apart(&self, p: Piece, s: Stores, run: Loc)
        requires
            self.windowed_pages_owned(p) && p.is_well_formed() && self.prefix_cache.right(s, run),
        ensures
            forall|j: int, l: int|
                0 <= j < l < p.windows@.len() ==> (#[trigger] p.windows@[j]).1 != (
                #[trigger] p.windows@[l]).1,
    {
        if let MarksKept::Windowed(w) = self.prefix_cache {
            w.lemma_right(s, run);
            let t = w.windowed_pages();
            t.lemma_inv();
            assert forall|j: int, l: int| 0 <= j < l < p.windows@.len() implies (
            #[trigger] p.windows@[j]).1 != (#[trigger] p.windows@[l]).1 by {
                let ((a, u), (b, v)) = (p.windows@[j], p.windows@[l]);
                assert(a < b && p.device_pages@[a as int] != p.device_pages@[b as int]);
                assert(t.has(p.device_pages@[a as int] as int, 0, u as int) && t.has(
                    p.device_pages@[b as int] as int,
                    0,
                    v as int,
                ));
            }
        }
    }
}

} // verus!
