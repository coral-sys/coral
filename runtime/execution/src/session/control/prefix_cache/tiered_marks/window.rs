//! **The windowed pages in the host's memory** ([`TieredMarks`] for a model with a store that steps
//! read through a window). A mark has such a page there or not, in addition to its page of the
//! store that keeps every page. These pages have places of their own kind, and far fewer, since a
//! token sequence needs only its last pages of that store. So such a page can be freed without its
//! mark.
//!
//! The table's type guarantees that a place belongs to one mark ([`PlacesOf`]). The order decides
//! which page is freed next and which are offloaded at all ([`PageOrder`]); nothing is promised
//! about that choice. How much a request can reuse is a hint too, since the session checks what
//! filled each place before it reads there. But the marks that are named do stand at their stated
//! places on the way to the end that was reached ([`TieredMarks::leads_behind`]).
use crate::session::control::marks::order::LaterReader;
#[cfg(verus_keep_ghost)]
use super::super::super::marks::lemma_one_way;
#[cfg(verus_keep_ghost)]
use super::super::windowed_pages::window_page_count;
#[cfg(verus_keep_ghost)]
use super::reach::lemma_way_token_ids;
use super::*;

verus! {

impl WindowReach {
    /// For a model without such a store.
    pub fn none() -> (w: WindowReach)
        ensures
            w.missing@.len() == 0 && w.device_page_count == 0,
    {
        WindowReach { from: 0, device_page_count: 0, missing: Vec::new() }
    }
}

impl<C: PrefixMarks> TieredMarks<C> {
    /// The same table for a model with a windowed store, whose pages have `places` places in the
    /// host's memory.
    pub fn with_window(self, places: u32) -> (r: Self)
        requires
            self.inv(),
        ensures
            r.same(&self) && r.marks_by_page() == self.marks_by_page() && r.cached(0)
                == self.cached(0) && r.has_host_cache() == self.has_host_cache(),
            r.inv() && r.run() == self.run() && r.stores_per_mark() == self.stores_per_mark()
                && r.page_token_bytes() == self.page_token_bytes() && r.evicted_count()
                == self.evicted_count() && forall|f: StepFact| #[trigger] r.kept(f) == self.kept(f),
    {
        proof {
            self.lemma_same_self();
            self.tree.lemma_same_self();
        }
        if !self.has_host_cache {
            return self;
        }
        let ghost was = self;
        let marks = self.entries.len();
        let r = TieredMarks { window: PlacesOf::new(marks, places as usize), ..self };
        proof {
            r.lemma_times(&was);
        }
        r
    }

    /// Frees the place of mark `n`'s windowed page in the host's memory, and records it among the
    /// evicted ones. `false`: it had none.
    pub(super) fn evict_window_page(&mut self, n: u32) -> (ok: bool)
        requires
            n < old(self).entries@.len(),
        ensures
            *final(self) == (TieredMarks {
                window: final(self).window,
                host_evictions: final(self).host_evictions,
                ..*old(self)
            }),
            final(self).window_at(
                MarkId { mark: n, step: old(self).entries@[n as int].step },
            ) is None,
    {
        let of = MarkId { mark: n, step: self.entries[n as usize].step };
        match self.window.remove(of) {
            Some(p) => {
                self.host_evictions.push(
                    HostCachePlaces { page: NONE, recurrent_state: None, window: Some(p) },
                );
                true
            },
            None => false,
        }
    }

    /// Whether the windowed page of mark `of` is offloaded together with its page, which was handed
    /// out ([`TieredMarks::start_offload`]).
    pub fn should_offload_window_page(&self, of: MarkId, back: usize) -> (b: bool)
        requires
            self.inv(),
    {
        self.has_host_cache && self.find_current_mark(of).is_some() && self.window.at(of).is_none()
            && self.order.should_offload_window_page(
            &Seen { entries: &self.entries, tree: &self.tree },
            of.mark,
            back,
        )
    }

    /// **Frees the place of one windowed page in the host's memory**, by the order. The mark stays
    /// there, and so does its page. `false`: there is none. `held`, for a page of the GPU: the
    /// page is before the end of its token sequence's last prompt, whose answer is being written.
    pub fn window_gives<F: Fn(u32) -> bool>(&mut self, held: F) -> (ok: bool)
        requires
            old(self).inv() && forall|p: u32| #[trigger] held.requires((p,)),
        ensures
            final(self).same(old(self)),
    {
        let ghost was = *self;
        proof {
            self.lemma_same_self();
            self.tree.lemma_same_self();
        }
        if !self.has_host_cache {
            return false;
        }
        let at = &self.entries;
        let named = self.order.next_window_gives(
            &Seen { entries: at, tree: &self.tree },
            &|n: u32| -> (b: bool)
                requires
                    forall|p: u32| #[trigger] held.requires((p,)),
                {
                    (n as usize) < at.len() && at[n as usize].device_page != NONE && held(
                        at[n as usize].device_page,
                    )
                },
        );
        let mut ok = false;
        if let Some(n) = named {
            if (n as usize) < self.entries.len() {
                ok = self.evict_window_page(n);
            }
        }
        proof {
            self.lemma_times(&was);
        }
        ok
    }

    /// **An offload may begin at page `p` of the GPU, although its token sequence is still in use**
    /// ([`PageOrder::grows`]).
    pub fn grows(&mut self, p: u32)
        requires
            old(self).inv(),
        ensures
            final(self).same(old(self)),
    {
        let ghost was = *self;
        proof {
            self.lemma_same_self();
            self.tree.lemma_same_self();
        }
        if !self.has_host_cache {
            return;
        }
        if let Some(n) = self.mark_at(p) {
            self.order.grows(&Seen { entries: &self.entries, tree: &self.tree }, n);
        }
        proof {
            self.lemma_times(&was);
        }
    }

    /// **The token sequence with page `p` of the GPU is idle**: the order may evict first what is
    /// `back` pages before it or earlier. `begins` tells for a page of the GPU who may continue
    /// there, and for a page that is not on the GPU it is asked with `NONE`.
    pub fn window_passed<F: Fn(u32) -> LaterReader>(&mut self, p: u32, back: usize, begins: F)
        requires
            old(self).inv() && forall|p: u32| #[trigger] begins.requires((p,)),
        ensures
            final(self).same(old(self)),
    {
        let ghost was = *self;
        proof {
            self.lemma_same_self();
            self.tree.lemma_same_self();
        }
        if !self.has_host_cache {
            return;
        }
        if let Some(n) = self.mark_at(p) {
            let at = &self.entries;
            self.order.window_passed(
                &Seen { entries: at, tree: &self.tree },
                n,
                back,
                &|n: u32| -> (b: LaterReader)
                    requires
                        forall|p: u32| #[trigger] begins.requires((p,)),
                    {
                        begins(
                            if (n as usize) < at.len() {
                                at[n as usize].device_page
                            } else {
                                NONE
                            },
                        )
                    },
            );
        }
        proof {
            self.lemma_times(&was);
        }
    }

    /// **What `r` takes through a window of `back` pages**: the last pages before its end. The
    /// first of these are on the GPU, and each of the others is given by the mark at its place on
    /// the way to that end.
    pub closed spec fn leads_behind(&self, r: &ReusablePrefix<C::Place>, back: int) -> bool {
        r.pages > 0 ==> {
            let w = r.window;
            &&& w.from + w.device_page_count + w.missing@.len() == r.pages && w.from == r.pages
                - window_page_count(r.pages as int, back)
            &&& r.last matches Some(last) && forall|j: int|
                0 <= j < w.missing@.len() ==> self.is_mark((#[trigger] w.missing@[j]).0)
                    && self.stands_on(last, w.missing@[j].0, w.from + w.device_page_count + j + 1)
        }
    }

    /// So such a mark took in the token sequence up to its place, its chain is a prefix of the
    /// end's, and it is kept.
    pub proof fn lemma_behind(&self, r: &ReusablePrefix<C::Place>, back: int, text: Seq<u8>, j: int)
        requires
            self.reached(r, text) && self.has_host_cache() && self.leads_behind(r, back) && 0 <= j
                < r.window.missing@.len() && r.pages > 0,
        ensures
            ({
                let (of, k) = (
                    r.window.missing@[j].0,
                    r.window.from + r.window.device_page_count + j + 1,
                );
                &&& r.last matches Some(last) && self.fact_of(of).chain.is_prefix_of(
                    self.fact_of(last).chain,
                )
                &&& self.mark_has_token_ids(of, text.subrange(0, k * self.page_token_bytes()))
                    && self.kept(self.fact_of(of)) && k <= r.pages
            }),
    {
        let (last, of, k) = (
            r.last->0,
            r.window.missing@[j].0,
            r.window.from + r.window.device_page_count + j + 1,
        );
        let w = text.subrange(0, r.pages * self.page_token_bytes());
        self.tree.lemma_page();
        self.lemma_there(last.mark as int);
        assert(self.mark_has_token_ids(last, w));
        self.lemma_chains(last, of, w, k);
        lemma_mul_inequality(k, r.pages as int, self.page_token_bytes() as int);
        assert(w.subrange(0, k * self.page_token_bytes()) =~= text.subrange(
            0,
            k * self.page_token_bytes(),
        ));
    }

    /// **How much of `text` a request can reuse if steps read a store through a window of `back`
    /// pages** ([`TieredMarks::reach`] for the other models). It ends at the farthest mark for
    /// which each of the last pages has its page of that store on the GPU, as `here` tells for a
    /// mark by its page of the GPU, or in the host's memory. Those on the GPU come first, without a
    /// gap, and all others must be in the host's memory. Among equal ways it takes the one that
    /// reaches farthest.
    pub fn reach_window<F: Fn(u32) -> bool>(
        &mut self,
        text: &[u8],
        upto: usize,
        now: u64,
        back: usize,
        here: F,
    ) -> (r: ReusablePrefix<C::Place>)
        requires
            old(self).inv() && upto <= text@.len() && 0 < back && forall|p: u32| #[trigger]
                here.requires((p,)),
        ensures
            final(self).same(old(self)) && final(self).reached(&r, text@),
            r.device_pages <= r.pages && r.pages * old(self).page_token_bytes()
                <= r.longest_match_bytes <= upto && r.missing@.len() == r.pages - r.device_pages,
            final(self).has_host_cache() ==> final(self).leads(&r, text@)
                && final(self).leads_behind(&r, back as int),
            // The pages on the GPU have their page of the first store there too, and `here`
            // confirmed each: they are the marks at these places on the way to the last one on the
            // device.
            final(self).has_host_cache() && r.window.device_page_count > 0 ==> (
            r.last_device_page matches Some(p) && r.window.from + r.window.device_page_count
                <= r.device_pages && forall|k: int|
                r.window.from <= k < r.window.from + r.window.device_page_count ==> here.ensures(
                    (#[trigger] way_to(final(self).marks_by_page(), p as int)[k] as u32,),
                    true,
                )),
    {
        let ghost (was, w) = (*self, text@);
        if !self.has_host_cache {
            return self.reach(text, upto, now, false, |_step: u64| -> (b: bool) { true });
        }
        let (found, most, parts) = self.find_marks_on_path(
            text,
            upto,
            now,
            back,
            |x: &MarkTableEntry, in_host_cache: bool| -> (b: bool)
                requires
                    forall|p: u32| #[trigger] here.requires((p,)),
                { in_host_cache || (x.device_page != NONE && here(x.device_page)) },
        );
        let mut pages = self.way.len();
        let mut window = WindowReach::none();
        while pages > 0
            invariant
                self.has_host_cache && self.tables() && self.on_way() && pages <= self.way@.len()
                    && 0 < back && forall|p: u32| #[trigger] here.requires((p,)),
                forall|i: int|
                    found <= i < self.way@.len() ==> self.device_page(
                        #[trigger] self.way@[i] as int,
                    ) is None,
            ensures
                pages > 0 ==> self.is_behind(window, pages as int, back as int) && self.are_here(
                    window,
                    &here,
                ),
            decreases pages,
        {
            match self.window_of(pages, back, &here) {
                Ok(x) => {
                    window = x;
                    break;
                },
                // Every end after that page and up to this one reads it.
                Err(bad) => pages = bad,
            }
        }
        let ghost mid = *self;
        self.order.asked(
            &Seen { entries: &self.entries, tree: &self.tree },
            self.way.as_slice(),
            pages,
            back,
            now,
        );
        proof {
            self.tree.lemma_same_self();
            self.lemma_times(&mid);
            self.lemma_same_on(&mid, &was);
            self.tree.lemma_page();
        }
        let ghost read = window;
        let r = self.build_reusable_prefix(
            if found < pages {
                found
            } else {
                pages
            },
            pages,
            (None, window),
            (most, parts),
            Ghost(w),
        );
        proof {
            if r.pages > 0 {
                self.lemma_stands_on(r.last->0, pages as int);
                if read.device_page_count > 0 {
                    let (from, till) = (read.from as int, read.from + read.device_page_count);
                    assert(self.device_page(self.way@[till - 1] as int) is Some);
                    assert(till <= found);
                    assert forall|k: int| from <= k < till implies here.ensures(
                        (#[trigger]
                            way_to(self.marks_by_page(), r.last_device_page->0 as int)[k] as u32,
                        ),
                        true,
                    ) by {
                        self.lemma_window_way_on_device(r.device_pages as int, k);
                        assert(self.device_page(self.way@[k] as int) is Some);
                    }
                }
                assert forall|j: int| 0 <= j < r.window.missing@.len() implies self.is_mark(
                    (#[trigger] r.window.missing@[j]).0,
                ) && self.stands_on(
                    r.last->0,
                    r.window.missing@[j].0,
                    r.window.from + r.window.device_page_count + j + 1,
                ) by {
                    assert(mid.is_mark(read.missing@[j].0));
                }
            }
        }
        r
    }

    /// `w` is what a request that resumes after `pages` marks of the way reads: each mark to
    /// restore is the one at its place.
    spec fn is_behind(&self, w: WindowReach, pages: int, back: int) -> bool {
        &&& w.from + w.device_page_count + w.missing@.len() == pages && w.from == pages
            - window_page_count(pages, back)
        &&& forall|j: int|
            0 <= j < w.missing@.len() ==> (#[trigger] w.missing@[j]).0.mark == self.way@[w.from
                + w.device_page_count + j] && self.is_mark(w.missing@[j].0)
    }

    /// The pages on the device have their page of the first store on the GPU, and `here` confirmed
    /// each.
    #[verifier::prophetic]
    spec fn are_here<F: Fn(u32) -> bool>(&self, w: WindowReach, here: &F) -> bool {
        forall|k: int|
            w.from <= k < w.from + w.device_page_count ==> self.device_page(
                #[trigger] self.way@[k] as int,
            ) is Some && here.ensures((self.entries@[self.way@[k] as int].device_page,), true)
    }

    /// The windowed pages for an end after `pages` pages. `Err`: the index of a page that is in
    /// neither memory.
    fn window_of<F: Fn(u32) -> bool>(&self, pages: usize, back: usize, here: &F) -> (r: Result<
        WindowReach,
        usize,
    >)
        requires
            self.has_host_cache && self.tables() && self.on_way() && 0 < pages <= self.way@.len()
                && forall|p: u32| #[trigger] here.requires((p,)),
        ensures
            r matches Ok(w) ==> self.is_behind(w, pages as int, back as int) && self.are_here(
                w,
                here,
            ),
            r matches Err(bad) ==> bad < pages,
    {
        let from = pages.saturating_sub(back);
        let mut w = WindowReach { from, device_page_count: 0, missing: Vec::new() };
        let mut i = from;
        while i < pages
            invariant
                self.has_host_cache && self.tables() && self.on_way() && from <= i <= pages
                    <= self.way@.len() && forall|p: u32| #[trigger] here.requires((p,)),
                w.from == from && from + w.device_page_count + w.missing@.len() == i
                    && self.are_here(w, here),
                forall|j: int|
                    0 <= j < w.missing@.len() ==> (#[trigger] w.missing@[j]).0.mark
                        == self.way@[from + w.device_page_count + j] && self.is_mark(
                        w.missing@[j].0,
                    ),
            decreases pages - i,
        {
            proof {
                self.lemma_way(i + 1);
            }
            let n = self.way[i];
            let x = &self.entries[n as usize];
            if w.missing.is_empty() && x.device_page != NONE && here(x.device_page) {
                w.device_page_count += 1;
            } else {
                let of = MarkId { mark: n, step: x.step };
                let Some(p) = self.window.at(of) else {
                    return Err(i);
                };
                w.missing.push((of, p));
            }
            i += 1;
        }
        Ok(w)
    }

    /// The way to mark number `pages` of the way is its prefix.
    proof fn lemma_way_there(&self, pages: int)
        requires
            self.has_host_cache && self.tables() && self.on_way() && 0 < pages <= self.way@.len(),
        ensures
            way_to(self.tree.marks_by_page(), self.way@[pages - 1] as int) == Seq::new(
                pages as nat,
                |i: int| self.way@[i] as int,
            ),
    {
        let ns = Seq::new(self.way@.len(), |i: int| self.way@[i] as int);
        let up = Seq::new(pages as nat, |i: int| self.way@[i] as int);
        assert(is_way(self.tree.marks_by_page(), up)) by {
            reveal(is_way);
            assert forall|i: int| 0 <= i < up.len() implies self.tree.marks_by_page().contains_key(
                #[trigger] up[i],
            ) && self.tree.marks_by_page()[up[i]].before == (if i == 0 {
                None
            } else {
                Some(up[i - 1])
            }) by {
                assert(up[i] == ns[i] && (i > 0 ==> up[i - 1] == ns[i - 1]));
            }
        }
        self.lemma_way(pages);
        let n = self.way@[pages - 1] as int;
        lemma_way_to(self.tree, n);
        lemma_one_way(self.tree.marks_by_page(), way_to(self.tree.marks_by_page(), n), up);
    }

    /// **The chain of each mark on the way to a mark is a prefix of that mark's chain**: its tokens
    /// are the first `k` pages if it is number `k` on the way.
    pub proof fn lemma_chains(&self, of: MarkId, before: MarkId, w: Seq<u8>, k: int)
        requires
            self.inv() && self.has_host_cache() && self.mark_has_token_ids(of, w) && self.is_mark(
                before,
            ) && self.stands_on(of, before, k),
        ensures
            0 < k && k * self.page_token_bytes() <= w.len() && self.mark_has_token_ids(
                before,
                w.subrange(0, k * self.page_token_bytes()),
            ) && self.fact_of(before).chain.is_prefix_of(self.fact_of(of).chain) && self.kept(
                self.fact_of(before),
            ),
    {
        let (ns, p) = (
            way_to(self.tree.marks_by_page(), of.mark as int),
            self.tree.page_token_bytes() as int,
        );
        self.lemma_there(of.mark as int);
        self.lemma_there(before.mark as int);
        assert(w.subrange(0, w.len() as int) =~= w);
        lemma_way_token_ids(self.tree, Some(of.mark as int), w, w.len() as int);
        crate::session::control::marks::lemma_way_to(self.tree, of.mark as int);
        lemma_mul_inequality(k, ns.len() as int, p);
        assert(has_token_ids(
            self.tree.marks_by_page(),
            Some(ns[k - 1]),
            w.subrange(0, (k - 1 + 1) * p),
        ));
        self.lemma_way_chain(ns, k - 1, ns.len() - 1);
    }

    /// The chain of each mark of a way is a prefix of the chains after it.
    proof fn lemma_way_chain(&self, ns: Seq<int>, i: int, k: int)
        requires
            self.tables() && is_way(self.tree.marks_by_page(), ns) && 0 <= i <= k < ns.len(),
        ensures
            self.tree.marks_by_page()[ns[i]].fact.chain.is_prefix_of(
                self.tree.marks_by_page()[ns[k]].fact.chain,
            ),
        decreases k - i,
    {
        if i < k {
            self.lemma_way_chain(ns, i, k - 1);
            reveal(is_way);
            assert(self.tree.marks_by_page().contains_key(ns[k])
                && self.tree.marks_by_page()[ns[k]].before == Some(ns[k - 1]));
            self.lemma_mark(ns[k]);
            self.lemma_there(ns[k]);
            let (a, b, c) = (
                self.tree.marks_by_page()[ns[i]].fact.chain,
                self.tree.marks_by_page()[ns[k - 1]].fact.chain,
                self.tree.marks_by_page()[ns[k]].fact.chain,
            );
            assert(c.subrange(0, a.len() as int) =~= b.subrange(0, a.len() as int));
        }
    }

    /// Mark `b` is mark number `k`, counted from 1, on the way to mark `a`.
    pub closed spec fn stands_on(&self, a: MarkId, b: MarkId, k: int) -> bool {
        let way = way_to(self.tree.marks_by_page(), a.mark as int);
        1 <= k <= way.len() && way[k - 1] == b.mark
    }

    /// Each mark of the way stands at its place on the way to mark number `pages`.
    proof fn lemma_stands_on(&self, last: MarkId, pages: int)
        requires
            self.has_host_cache && self.tables() && self.on_way() && 0 < pages <= self.way@.len()
                && last.mark == self.way@[pages - 1],
        ensures
            forall|of: MarkId, k: int|
                1 <= k <= pages && of.mark == self.way@[k - 1] ==> #[trigger] self.stands_on(
                    last,
                    of,
                    k,
                ),
    {
        self.lemma_way_there(pages);
    }

    /// The same on the GPU, by the marks' pages there, if mark number `device_pages` is on the GPU.
    proof fn lemma_window_way_on_device(&self, device_pages: int, k: int)
        requires
            self.has_host_cache && self.tables() && self.on_way() && 0 <= k < device_pages
                <= self.way@.len() && self.device_page(self.way@[device_pages - 1] as int) is Some,
        ensures
            self.device_page(self.way@[k] as int) == Some(
                way_to(
                    self.marks_by_page(),
                    self.device_page(self.way@[device_pages - 1] as int)->0,
                )[k],
            ),
    {
        let (n, all) = (
            self.way@[device_pages - 1] as int,
            way_to(self.tree.marks_by_page(), self.way@[device_pages - 1] as int),
        );
        self.lemma_way_there(device_pages);
        self.lemma_device_mark_cached(n);
        self.lemma_within(self.device_page(n)->0);
        assert(all[k] == self.way@[k]);
    }
}

} // verus!
