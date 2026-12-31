//! **How much of a token sequence can be reused** from the device and the host cache together, and
//! how room is made in either memory.
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::super::marks::lemma_way_to;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod_converse,
    mul::{lemma_mul_basics, lemma_mul_inequality, lemma_mul_nonnegative},
};

verus! {

impl<C: PrefixMarks> TieredMarks<C> {
    /// The mark that has page `p` of the GPU, by its number and its step, for the tests.
    pub fn mark_of(&self, p: u32) -> (r: Option<MarkId>)
        requires
            self.inv(),
    {
        if !self.has_host_cache {
            return None;
        }
        let mark = self.mark_at(p)?;
        Some(MarkId { mark, step: self.entries[mark as usize].step })
    }

    /// **From how far into `text` a request can start**, with the device and the host cache
    /// together. `recurrent_states`: the model keeps states, and `stays` says for a step's number
    /// whether the state after it is still on the device. Among equal ways it is the one on which
    /// the request can start the farthest, at once or after a restore.
    pub fn reach<F: Fn(u64) -> bool>(
        &mut self,
        text: &[u8],
        upto: usize,
        now: u64,
        recurrent_states: bool,
        stays: F,
    ) -> (r: ReusablePrefix<C::Place>)
        requires
            old(self).inv() && upto <= text@.len(),
            forall|s: u64| #[trigger] stays.requires((s,)),
        ensures
            final(self).same(old(self)) && final(self).reached(&r, text@),
            r.device_pages <= r.pages && r.pages * old(self).page_token_bytes()
                <= r.longest_match_bytes <= upto && r.missing@.len() == r.pages - r.device_pages,
            final(self).has_host_cache() ==> final(self).leads(&r, text@),
    {
        let ghost was = *self;
        let ghost (w, p) = (text@, self.tree.page_token_bytes() as int);
        let back: usize = if recurrent_states {
            1
        } else {
            0
        };
        if !self.has_host_cache {
            let looked = self.tree.look(
                text,
                upto,
                now,
                back,
                |_p: u32, number: u64, recurrent_state: bool| -> (b: bool)
                    requires
                        forall|s: u64| #[trigger] stays.requires((s,)),
                    { recurrent_state && stays(number) },
            );
            let (place, last, found, most, parts) = (
                looked.place,
                looked.last,
                looked.matched_bytes,
                looked.longest_match_bytes,
                looked.diverges,
            );
            let at: Ghost<Option<int>> = Ghost(as_mark(last));
            proof {
                self.tree.lemma_same(&was.tree);
                lemma_way_token_ids(self.tree, as_mark(last), w, found as int);
            }
            let pages = if recurrent_states {
                self.tree.farthest(&place, at, stays)
            } else {
                self.tree.pages_in(found)
            };
            proof {
                lemma_mul_inequality(
                    pages as int,
                    way_of(self.tree.marks_by_page(), at@).len() as int,
                    p,
                );
            }
            // The mark after which the request starts may come before the end of the way.
            if let Some((_, step, _, mark)) = self.tree.step(&place, at, pages) {
                if let Some(place) = self.tree.place(mark) {
                    proof {
                        assert(has_token_ids(
                            self.tree.marks_by_page(),
                            Some(way_of(self.tree.marks_by_page(), at@)[pages - 1]),
                            w.subrange(0, (pages - 1 + 1) * p),
                        ));
                    }
                    return ReusablePrefix {
                        device_pages: pages,
                        last_device_page: None,
                        pages,
                        missing: Vec::new(),
                        recurrent_state: None,
                        window: WindowReach::none(),
                        last: Some(MarkId { mark, step }),
                        place,
                        longest_match_bytes: most,
                        diverges: parts,
                    };
                }
            }
            proof {
                // No page is found: zero pages take no more bytes than `most`.
                lemma_mul_basics(p);
                assert(0 * p == 0);
            }
            return self.nothing(most, parts, Ghost(w));
        }
        let (found, most, parts) = if recurrent_states {
            self.find_marks_on_path(
                text,
                upto,
                now,
                back,
                |x: &MarkTableEntry, _window: bool| -> (b: bool)
                    requires
                        forall|s: u64| #[trigger] stays.requires((s,)),
                    { x.recurrent_state && (stays(x.step) || x.host_state != NONE) },
            )
        } else {
            self.known_nearest(text, upto, now)
        };
        let (pages, recurrent_state) = self.resumable_pages(recurrent_states, stays);
        proof {
            self.tree.lemma_same(&was.tree);
            self.tree.lemma_page();
            lemma_mul_inequality(pages as int, self.way@.len() as int, p);
        }
        self.build_reusable_prefix(
            if found < pages {
                found
            } else {
                pages
            },
            pages,
            (recurrent_state, WindowReach::none()),
            (most, parts),
            Ghost(w),
        )
    }

    /// **A request starts after mark `pages` of the way**, whose first `device_pages` marks are on
    /// the device: gives that mark and the marks to restore. `beside`: the state at its end, and
    /// what the request takes from the stores that are read through a window.
    pub(super) fn build_reusable_prefix(
        &self,
        device_pages: usize,
        pages: usize,
        beside: (Option<u32>, WindowReach),
        most: (usize, bool),
        Ghost(w): Ghost<Seq<u8>>,
    ) -> (r: ReusablePrefix<C::Place>)
        requires
            self.has_host_cache && self.tables() && self.on_way() && device_pages <= pages
                <= self.way@.len() && self.way@.len() * self.tree.page_token_bytes() <= most.0
                <= w.len(),
            forall|k: int|
                1 <= k <= self.way@.len() ==> has_token_ids(
                    self.tree.marks_by_page(),
                    Some(#[trigger] self.way@[k - 1] as int),
                    w.subrange(0, k * self.tree.page_token_bytes()),
                ),
            forall|i: int|
                0 <= i < device_pages ==> self.device_page(#[trigger] self.way@[i] as int) is Some,
        ensures
            self.reached(&r, w) && self.leads(&r, w) && r.longest_match_bytes == most.0,
            r.device_pages <= r.pages && r.pages * self.tree.page_token_bytes()
                <= r.longest_match_bytes && r.missing@.len() == r.pages - r.device_pages,
            r.pages == 0 || r.pages == pages && r.window == beside.1 && (r.last matches Some(of)
                && of.mark == self.way@[pages - 1] && self.is_mark(of)),
            r.pages == 0 ==> r.window.missing@.len() == 0 && r.window.device_page_count == 0,
            r.pages > 0 ==> r.device_pages == device_pages && (device_pages > 0 ==> (
            r.last_device_page matches Some(p) && self.device_page(
                self.way@[device_pages - 1] as int,
            ) == Some(p as int))),
    {
        let (most, parts) = most;
        proof {
            self.tree.lemma_page();
            lemma_mul_inequality(
                pages as int,
                self.way@.len() as int,
                self.tree.page_token_bytes() as int,
            );
        }
        if pages == 0 {
            return self.nothing(most, parts, Ghost(w));
        }
        proof {
            self.lemma_way(pages as int);
        }
        let ahead = if device_pages > 0 {
            proof {
                self.lemma_way(device_pages as int);
            }
            Some(self.entries[self.way[device_pages - 1] as usize].device_page)
        } else {
            None
        };
        let missing = self.between(device_pages, pages);
        let mark = self.way[pages - 1];
        let Some(place) = self.tree.place(mark) else {
            return self.nothing(most, parts, Ghost(w));
        };
        let r = ReusablePrefix {
            device_pages,
            last_device_page: ahead,
            pages,
            missing,
            recurrent_state: beside.0,
            window: beside.1,
            last: Some(MarkId { mark, step: self.entries[mark as usize].step }),
            place,
            longest_match_bytes: most,
            diverges: parts,
        };
        proof {
            self.lemma_leads(&r, w);
        }
        r
    }

    /// `r.ahead`, the last page of the way on the device, is shown by `ends` with the tokens and
    /// the step of its mark.
    proof fn lemma_leads_ahead(&self, r: &ReusablePrefix<C::Place>, w: Seq<u8>)
        requires
            self.has_host_cache && self.tables() && self.on_way() && 0 < r.device_pages
                <= self.way@.len(),
            has_token_ids(
                self.tree.marks_by_page(),
                Some(self.way@[r.device_pages - 1] as int),
                w.subrange(0, r.device_pages * self.tree.page_token_bytes()),
            ),
            r.last_device_page matches Some(p) && self.device_page(
                self.way@[r.device_pages - 1] as int,
            ) == Some(p as int),
        ensures
            r.last_device_page matches Some(p) && has_token_ids(
                self.marks_by_page(),
                Some(p as int),
                w.subrange(0, r.device_pages * self.page_token_bytes()),
            ) && self.marks_by_page()[p as int].fact
                == self.tree.marks_by_page()[self.way@[r.device_pages - 1] as int].fact,
    {
        hide(TieredMarks::tables);
        hide(TieredMarks::on_way);
        self.lemma_device_page_shown(self.way@[r.device_pages - 1] as int);
    }

    /// Mark `k` of the way, counted from 1, took in the token sequence up to the end of its page.
    proof fn lemma_way_marks(&self, of: MarkId, k: int, w: Seq<u8>)
        requires
            self.has_host_cache && self.tables() && self.on_way() && 1 <= k <= self.way@.len()
                && of.mark == self.way@[k - 1] && self.is_mark(of),
            has_token_ids(
                self.tree.marks_by_page(),
                Some(self.way@[k - 1] as int),
                w.subrange(0, k * self.tree.page_token_bytes()),
            ),
        ensures
            self.mark_has_token_ids(of, w.subrange(0, k * self.page_token_bytes())),
    {
        hide(TieredMarks::tables);
        hide(TieredMarks::on_way);
        self.lemma_way(k);
    }

    /// Of two adjacent marks of the way, the first is the predecessor of the second.
    proof fn lemma_way_follows(&self, a: MarkId, b: MarkId, k: int)
        requires
            self.has_host_cache && self.tables() && self.on_way() && 1 < k <= self.way@.len()
                && a.mark == self.way@[k - 2] && b.mark == self.way@[k - 1] && self.is_mark(a)
                && self.is_mark(b),
        ensures
            self.is_parent_mark(a, b),
    {
        hide(TieredMarks::tables);
        hide(TieredMarks::on_way);
        self.lemma_way(k);
    }

    /// The first mark to restore follows the last page on the device, and the last one is the mark
    /// at the end.
    proof fn lemma_leads_missing_ends(&self, r: &ReusablePrefix<C::Place>)
        requires
            self.has_host_cache && self.tables() && self.on_way() && 0 < r.pages <= self.way@.len()
                && r.device_pages <= r.pages && r.missing@.len() == r.pages - r.device_pages
                && r.missing@.len() > 0,
            forall|j: int|
                0 <= j < r.missing@.len() ==> (#[trigger] r.missing@[j]).mark_id.mark
                    == self.way@[r.device_pages + j] && self.is_mark(r.missing@[j].mark_id),
            r.last matches Some(of) && of.mark == self.way@[r.pages - 1] && self.is_mark(of),
        ensures
            r.last == Some(r.missing@.last().mark_id),
            self.fact_before(r.missing@[0].mark_id) == (if r.device_pages == 0 {
                None
            } else {
                Some(self.tree.marks_by_page()[self.way@[r.device_pages - 1] as int].fact)
            }),
    {
        hide(TieredMarks::tables);
        hide(TieredMarks::on_way);
        let k = r.missing@.len() - 1;
        assert(r.missing@[k].mark_id.mark == self.way@[r.device_pages + k]);
        assert(r.missing@[0].mark_id.mark == self.way@[r.device_pages + 0]);
        self.lemma_way(r.device_pages + 1);
    }

    /// The mark at the end belongs to the tree, and it took in exactly the tokens that were
    /// reached.
    proof fn lemma_leads_reached(&self, r: &ReusablePrefix<C::Place>, w: Seq<u8>)
        requires
            self.has_host_cache && self.tables() && self.on_way() && 0 < r.pages <= self.way@.len()
                && r.device_pages <= r.pages && self.way@.len() * self.tree.page_token_bytes()
                <= w.len(),
            has_token_ids(
                self.tree.marks_by_page(),
                Some(self.way@[r.pages - 1] as int),
                w.subrange(0, r.pages * self.tree.page_token_bytes()),
            ),
            r.last matches Some(of) && of.mark == self.way@[r.pages - 1] && self.is_mark(of)
                && self.tree.at(r.place, Some(of.mark as int)),
        ensures
            self.reached(r, w) && (r.last matches Some(of) && self.kept(self.fact_of(of))),
    {
        hide(TieredMarks::tables);
        hide(TieredMarks::on_way);
        lemma_mul_inequality(
            r.pages as int,
            self.way@.len() as int,
            self.tree.page_token_bytes() as int,
        );
        self.lemma_way(r.pages as int);
    }

    /// **What was reached on `self.way` satisfies `leads`**, if the marks of the way took in the
    /// token sequence `w`, page by page.
    proof fn lemma_leads(&self, r: &ReusablePrefix<C::Place>, w: Seq<u8>)
        requires
            self.has_host_cache && self.tables() && self.on_way() && 0 < r.pages <= self.way@.len()
                && r.device_pages <= r.pages && r.missing@.len() == r.pages - r.device_pages
                && self.way@.len() * self.tree.page_token_bytes() <= w.len(),
            forall|k: int|
                1 <= k <= self.way@.len() ==> has_token_ids(
                    self.tree.marks_by_page(),
                    Some(#[trigger] self.way@[k - 1] as int),
                    w.subrange(0, k * self.tree.page_token_bytes()),
                ),
            forall|j: int|
                0 <= j < r.missing@.len() ==> (#[trigger] r.missing@[j]).mark_id.mark
                    == self.way@[r.device_pages + j] && self.is_mark(r.missing@[j].mark_id),
            r.last matches Some(of) && of.mark == self.way@[r.pages - 1] && self.is_mark(of)
                && self.tree.at(r.place, Some(of.mark as int)),
            r.device_pages > 0 ==> (r.last_device_page matches Some(p) && self.device_page(
                self.way@[r.device_pages - 1] as int,
            ) == Some(p as int)),
            r.device_pages == 0 ==> r.last_device_page is None,
        ensures
            self.leads(r, w) && self.reached(r, w),
    {
        hide(TieredMarks::tables);
        hide(TieredMarks::on_way);
        hide(TieredMarks::is_mark);
        hide(TieredMarks::fact_of);
        hide(TieredMarks::fact_before);
        reveal(TieredMarks::leads);
        let way = self.way@;
        assert(has_token_ids(
            self.tree.marks_by_page(),
            Some(way[r.pages - 1] as int),
            w.subrange(0, r.pages * self.tree.page_token_bytes()),
        ));
        self.lemma_leads_reached(r, w);
        if r.device_pages > 0 {
            assert(has_token_ids(
                self.tree.marks_by_page(),
                Some(way[r.device_pages - 1] as int),
                w.subrange(0, r.device_pages * self.tree.page_token_bytes()),
            ));
            self.lemma_leads_ahead(r, w);
        }
        assert forall|j: int| 0 <= j < r.missing@.len() implies self.mark_has_token_ids(
            (#[trigger] r.missing@[j]).mark_id,
            w.subrange(0, (r.device_pages + j + 1) * self.page_token_bytes()),
        ) by {
            let k = r.device_pages + j + 1;
            assert(has_token_ids(
                self.tree.marks_by_page(),
                Some(way[k - 1] as int),
                w.subrange(0, k * self.tree.page_token_bytes()),
            ));
            self.lemma_way_marks(r.missing@[j].mark_id, k, w);
        }
        assert forall|j: int| 0 < j < r.missing@.len() implies self.is_parent_mark(
            r.missing@[j - 1].mark_id,
            (#[trigger] r.missing@[j]).mark_id,
        ) by {
            assert(r.missing@[j - 1].mark_id.mark == way[r.device_pages + (j - 1)]);
            self.lemma_way_follows(
                r.missing@[j - 1].mark_id,
                r.missing@[j].mark_id,
                r.device_pages + j + 1,
            );
        }
        if r.missing@.len() > 0 {
            self.lemma_leads_missing_ends(r);
        } else {
            assert(self.marks_by_page()[r.last_device_page->0 as int].fact == self.fact_of(
                r.last->0,
            )) by {
                reveal(TieredMarks::fact_of);
            }
        }
    }

    /// `ends` shows a mark on the device by its page there, with its step.
    pub(super) proof fn lemma_device_page_shown(&self, n: int)
        requires
            self.has_host_cache && self.tables() && self.device_page(n) is Some,
        ensures
            ({
                let p = self.device_page(n)->0;
                &&& self.marks_by_page().contains_key(p) && self.marks_by_page()[p].fact
                    == self.tree.marks_by_page()[n].fact && self.marks_by_page()[p].pages == seq![p]
                    && self.marks_by_page()[p].recurrent_state == self.entries@[n].recurrent_state
                &&& self.marks_by_page()[p].before == (match self.before(n) {
                    Some(b) => self.device_page(b),
                    None => None,
                })
            }),
    {
        self.lemma_device_mark_cached(n);
        vstd::set_lib::lemma_int_range(0, self.mark_of_device_page@.len() as int);
    }

    /// A number in use is a mark of the tree, with the step and the predecessor that the table
    /// gives.
    pub(super) proof fn lemma_there(&self, n: int)
        requires
            self.tables() && self.used(n),
        ensures
            self.tree.marks_by_page().contains_key(n) && self.tree.kept(
                self.tree.marks_by_page()[n].fact,
            ) && self.tree.marks_by_page()[n].fact.step == Some(
                StepId(self.entries@[n].step as nat),
            ) && self.tree.marks_by_page()[n].fact.token_ids is Some,
            self.tree.marks_by_page()[n].before == self.before(n)
                && self.tree.marks_by_page()[n].recurrent_state == false && (self.entries@[n].place
                + 1) * self.tree.page_token_bytes()
                == self.tree.marks_by_page()[n].fact.token_ids->0.len(),
            self.before(n) matches Some(b) ==> self.used(b)
                && self.tree.marks_by_page().contains_key(b)
                && self.tree.marks_by_page()[b].fact.chain.is_prefix_of(
                self.tree.marks_by_page()[n].fact.chain,
            ),
    {
        assert(self.matches_tree(n));
        let k = self.tree.lemma_page_end(0, n);
        self.tree.lemma_end(k);
        self.tree.lemma_end(n);
        assert(self.named(n));
        self.lemma_mark(n);
        if self.before(n) is Some {
            self.lemma_mark(self.before(n)->0);
        }
    }

    /// [`TieredMarks::find_marks_on_path`] for a model without states, which can go on after any
    /// page. It gives the way that reaches the farthest, on the device or in the host cache, and of
    /// two that reach as far the one with more of its pages on the GPU. So no page is restored if
    /// an equal one is on the GPU.
    fn known_nearest(&mut self, text: &[u8], upto: usize, now: u64) -> (r: (usize, usize, bool))
        requires
            old(self).tables() && old(self).has_host_cache && upto <= text@.len(),
        ensures
            final(self).has_host_cache && final(self).tables() && final(self).same(old(self)),
            final(self).on_way() && r.0 <= final(self).way@.len() && final(self).way@.len() * old(
                self,
            ).tree.page_token_bytes() <= r.1 <= upto,
            forall|k: int|
                1 <= k <= final(self).way@.len() ==> has_token_ids(
                    final(self).tree.marks_by_page(),
                    Some(#[trigger] final(self).way@[k - 1] as int),
                    text@.subrange(0, k * old(self).tree.page_token_bytes()),
                ),
            forall|i: int|
                0 <= i < r.0 ==> final(self).device_page(
                    #[trigger] final(self).way@[i] as int,
                ) is Some,
            forall|i: int|
                r.0 <= i < final(self).way@.len() ==> final(self).device_page(
                    #[trigger] final(self).way@[i] as int,
                ) is None,
    {
        let ghost was = *self;
        let first = self.find_marks_on_path(
            text,
            upto,
            now,
            1,
            |x: &MarkTableEntry, _window: bool| -> (b: bool) { x.device_page != NONE },
        );
        proof {
            self.lemma_same(&was);
        }
        if self.way.len() * self.tree.page_bytes() == first.1 {
            return first;
        }
        // Another way reaches farther once its pages in the host cache are restored. One more page
        // on the GPU is no reason to prefer the shorter way.

        let ghost mid = *self;
        let r = self.find_marks_on_path(
            text,
            upto,
            now,
            0,
            |_x: &MarkTableEntry, _window: bool| -> (b: bool) { true },
        );
        proof {
            self.lemma_same(&mid);
            self.lemma_same_on(&mid, &was);
        }
        r
    }

    /// The answer if there is no page after which the request can start.
    fn nothing(&self, most: usize, parts: bool, text: Ghost<Seq<u8>>) -> (r: ReusablePrefix<
        C::Place,
    >)
        requires
            self.inv(),
        ensures
            r.device_pages == 0 && r.pages == 0 && r.missing@.len() == 0 && r.window.missing@.len()
                == 0 && r.window.device_page_count == 0 && r.longest_match_bytes == most
                && self.reached(&r, text@) && self.leads(&r, text@),
    {
        proof {
            lemma_mul_basics(self.tree.page_token_bytes() as int);
            reveal(TieredMarks::leads);
        }
        ReusablePrefix {
            device_pages: 0,
            last_device_page: None,
            pages: 0,
            missing: Vec::new(),
            recurrent_state: None,
            window: WindowReach::none(),
            last: None,
            place: self.tree.root(),
            longest_match_bytes: most,
            diverges: parts,
        }
    }

    /// After how many pages of the way the request can start, and where the state is that must be
    /// restored for that. Without states it is all pages. A model that keeps states can start only
    /// after a page whose state is still on the device or is in the host cache; the last such page
    /// counts.
    pub(super) fn resumable_pages<F: Fn(u64) -> bool>(
        &self,
        recurrent_states: bool,
        stays: F,
    ) -> (r: (usize, Option<u32>))
        requires
            self.tables() && self.has_host_cache && self.on_way(),
            forall|s: u64| #[trigger] stays.requires((s,)),
        ensures
            r.0 <= self.way@.len(),
    {
        let mut pages = self.way.len();
        let mut recurrent_state: Option<u32> = None;
        while recurrent_states && pages > 0
            invariant
                pages <= self.way@.len() && self.tables() && self.has_host_cache && self.on_way(),
                forall|s: u64| #[trigger] stays.requires((s,)),
            decreases pages,
        {
            proof {
                self.lemma_way(pages as int);
            }
            let x = self.entries[self.way[pages - 1] as usize];
            if x.recurrent_state {
                if stays(x.step) {
                    break;
                }
                if x.host_state != NONE {
                    recurrent_state = Some(x.host_state);
                    break;
                }
            }
            pages -= 1;
        }
        (pages, recurrent_state)
    }

    /// The marks of the way after the first `first` ones, up to mark `pages`, in their order.
    pub(super) fn between(&self, first: usize, pages: usize) -> (missing: Vec<HostOnlyMark>)
        requires
            first <= pages <= self.way@.len() && self.tables() && self.has_host_cache
                && self.on_way(),
        ensures
            missing@.len() == pages - first && forall|j: int|
                0 <= j < missing@.len() ==> (#[trigger] missing@[j]).mark_id.mark == self.way@[first
                    + j] && self.is_mark(missing@[j].mark_id),
    {
        let mut missing: Vec<HostOnlyMark> = Vec::with_capacity(pages - first);
        let mut i = first;
        while i < pages
            invariant
                forall|j: int|
                    0 <= j < missing@.len() ==> (#[trigger] missing@[j]).mark_id.mark
                        == self.way@[first + j] && self.is_mark(missing@[j].mark_id),
                first <= i <= pages <= self.way@.len() && missing@.len() == i - first
                    && self.tables() && self.has_host_cache && self.on_way(),
            decreases pages - i,
        {
            proof {
                self.lemma_way(i + 1);
            }
            let n = self.way[i];
            let x = self.entries[n as usize];
            missing.push(
                HostOnlyMark {
                    mark_id: MarkId { mark: n, step: x.step },
                    places: HostCachePlaces {
                        page: x.host_page,
                        recurrent_state: if x.host_state == NONE {
                            None
                        } else {
                            Some(x.host_state)
                        },
                        window: None,
                    },
                },
            );
            i += 1;
        }
        missing
    }

    /// Mark `k` of the way, counted from 1, is in use, and its predecessor is the mark before it on
    /// the way.
    pub(super) proof fn lemma_way(&self, k: int)
        requires
            self.tables() && self.on_way() && 1 <= k <= self.way@.len(),
        ensures
            self.used(self.way@[k - 1] as int) && self.tree.marks_by_page().contains_key(
                self.way@[k - 1] as int,
            ) && self.tree.kept(self.tree.marks_by_page()[self.way@[k - 1] as int].fact),
            self.tree.marks_by_page()[self.way@[k - 1] as int].fact.step == Some(
                StepId(self.entries@[self.way@[k - 1] as int].step as nat),
            ),
            self.before(self.way@[k - 1] as int) == (if k == 1 {
                None
            } else {
                Some(self.way@[k - 2] as int)
            }) && self.tree.marks_by_page()[self.way@[k - 1] as int].before == self.before(
                self.way@[k - 1] as int,
            ),
    {
        let ns = Seq::new(self.way@.len(), |i: int| self.way@[i] as int);
        let n = self.way@[k - 1] as int;
        reveal(is_way);
        assert(ns[k - 1] == n);
        self.lemma_mark(n);
        self.lemma_there(n);
        if k > 1 {
            assert(ns[k - 2] == self.way@[k - 2]);
        }
    }

    /// The step at the end of what was reached, and its number. **It is the step of the mark, which
    /// is held as long as the mark has a page in either memory.** `None`: nothing was reached.
    pub fn step_of(&self, r: &ReusablePrefix<C::Place>, Ghost(text): Ghost<Seq<u8>>) -> (s: Option<
        (&ClaimedStep, u64),
    >)
        requires
            self.reached(r, text),
        ensures
            s matches Some((held, number)) ==> held.name() == self.run() && held.fact().step
                == Some(StepId(number as nat)) && held.fact().token_ids == Some(
                text.subrange(0, r.pages * self.page_token_bytes()),
            ),
            s is None ==> r.pages == 0,
            s matches Some((held, _)) ==> self.kept(held.fact()) && (r.last matches Some(of)
                && held.fact() == self.fact_of(of)),
    {
        proof {
            self.tree.lemma_page();
            lemma_mul_nonnegative(r.pages as int, self.tree.page_token_bytes() as int);
            if r.pages > 0 {
                lemma_mul_inequality(1, r.pages as int, self.tree.page_token_bytes() as int);
                lemma_mul_basics(self.tree.page_token_bytes() as int);
            }
            if let Some(of) = r.last {
                lemma_way_token_ids(
                    self.tree,
                    Some(of.mark as int),
                    text,
                    r.pages * self.tree.page_token_bytes(),
                );
                let ns = way_to(self.tree.marks_by_page(), of.mark as int);
                lemma_fundamental_div_mod_converse(
                    r.pages * self.tree.page_token_bytes(),
                    self.tree.page_token_bytes() as int,
                    ns.len() as int,
                    0,
                );
                lemma_fundamental_div_mod_converse(
                    r.pages * self.tree.page_token_bytes(),
                    self.tree.page_token_bytes() as int,
                    r.pages as int,
                    0,
                );
                lemma_way_to(self.tree, of.mark as int);
                self.tree.lemma_end(of.mark as int);
            }
        }
        let of = r.last?;
        // The place in the tree shows that the mark is there.
        let (held, number, _state, _mark) = self.tree.step(
            &r.place,
            Ghost(Some(of.mark as int)),
            r.pages,
        )?;
        Some((held, number))
    }

    /// **Whether mark `of` directly follows the mark with step `last`**, read from two entries of
    /// the table.
    pub fn is_next_after(&self, of: MarkId, last: Option<u64>) -> (b: bool)
        requires
            self.inv() && self.has_host_cache(),
        ensures
            b ==> (self.fact_of(of).token_ids matches Some(w) && self.next_after_with(of, last, w)),
    {
        let Some(n) = self.find_current_mark(of) else {
            return false;
        };
        let before = self.entries[n].before;
        proof {
            self.lemma_there(n as int);
            self.tree.lemma_end(n as int);
            if before != NONE {
                self.lemma_there(before as int);
            }
        }
        match last {
            None => before == NONE,
            Some(last) => before != NONE && self.entries[before as usize].step == last,
        }
    }

    /// The GPU page of mark `of`. `None`: the page is only in the host cache, or there is no such
    /// mark.
    pub fn device_page_of(&self, of: MarkId) -> (p: Option<u32>)
        requires
            self.inv() && self.has_host_cache(),
        ensures
            p matches Some(p) ==> self.is_mark(of) && self.marks_by_page().contains_key(p as int)
                && self.marks_by_page()[p as int].fact == self.fact_of(of),
    {
        let n = self.find_current_mark(of)?;
        let device_page = self.entries[n].device_page;
        if device_page == NONE {
            return None;
        }
        proof {
            self.lemma_device_page_shown(n as int);
        }
        Some(device_page)
    }

    /// The GPU page of the predecessor of `of`. `None`: `of` has no predecessor, the predecessor's
    /// page is only in the host cache, or there is no such mark.
    pub fn parent_device_page(&self, of: MarkId) -> (p: Option<u32>)
        requires
            self.inv() && self.has_host_cache(),
        ensures
            p matches Some(p) ==> self.is_mark(of) && self.marks_by_page().contains_key(p as int)
                && self.page_before(of) == Some(p as int) && self.fact_before(of) == Some(
                self.marks_by_page()[p as int].fact,
            ),
    {
        let n = self.find_current_mark(of)?;
        let before = self.entries[n].before;
        proof {
            self.lemma_there(n as int);
        }
        if before == NONE || self.entries[before as usize].device_page == NONE {
            return None;
        }
        proof {
            self.lemma_device_page_shown(before as int);
        }
        Some(self.entries[before as usize].device_page)
    }

    /// **Only the first part of [`PrefixMarks::evict`]**: evicts from the GPU a page at the end of
    /// a token sequence whose copy is in the host cache, so nothing is lost. `false`: `free` allows
    /// no such page. An offload, in flight or still to come, may then make room without a loss,
    /// whereas `evict` would drop a token sequence from both memories. The evicted page is reported
    /// as after `evict`.
    pub fn evict_offloaded_page<F: Fn(u32) -> bool>(&mut self, free: F) -> (ok: bool)
        requires
            old(self).inv() && old(self).evicted_count() == 0,
            forall|p: u32|
                old(self).cached(0).contains_key(p as int) ==> #[trigger] free.requires((p,)),
        ensures
            ok ==> final(self).marks_removed_from(old(self)),
            !ok ==> final(self).same(old(self)),
    {
        proof {
            reveal(crate::session::control::marks::marks_subset);
        }
        let ghost was = *self;
        proof {
            self.lemma_same_self();
        }
        if !self.has_host_cache {
            return false;
        }
        self.left.clear();
        proof {
            self.tree.lemma_same_self();
            self.lemma_times(&was);
        }
        let ok = self.evict_offloaded_end(&free);
        proof {
            if !ok {
                self.tree.lemma_same_self();
                self.lemma_times(&was);
            }
        }
        ok
    }

    /// **Frees the places of one mark in the host's memory.** The order names the mark
    /// (`next_gives`). It is meant to be the one that left the GPU longest ago, and the end of a
    /// token sequence before the marks that it depends on; no statement rests on that. If the mark
    /// was restored in the meantime, only copies whose original is on the GPU are freed, and the
    /// pages there stay. Otherwise the mark is removed, and with the last state of a token sequence
    /// all of it that is only in the host's memory. `false`: there is none to free.
    ///
    /// `stays` says for a step's number whether the GPU has the state after it.
    pub fn make_host_cache_room<F: Fn(u64) -> bool>(&mut self, stays: F) -> (ok: bool)
        requires
            forall|s: u64| #[trigger] stays.requires((s,)),
            old(self).inv() && old(self).evicted_count() == 0,
        ensures
            old(self).has_host_cache() ==> final(self).marks_removed_from(old(self)),
            !old(self).has_host_cache() ==> !ok && *final(self) == *old(self),
    {
        proof {
            reveal(crate::session::control::marks::marks_subset);
        }
        let ghost was = *self;
        if !self.has_host_cache {
            return false;
        }
        self.left.clear();
        let named = self.order.next_gives(
            &Seen { entries: &self.entries, tree: &self.tree },
            &stays,
        );
        let n = match named {
            Some(n) => n,
            None => NONE,
        };
        if n as usize >= self.entries.len() {
            proof {
                self.lemma_none_left(&was);
            }
            return false;
        }
        let x = &self.entries[n as usize];
        if !x.used || x.host_page == NONE {
            proof {
                self.lemma_none_left(&was);
            }
            return false;
        }
        if x.device_page != NONE {
            self.gives_copies(n, &stays, Ghost(was));
            return true;
        }
        let first = self.order.first_dependent_page(
            &Seen { entries: &self.entries, tree: &self.tree },
            n,
        );
        // No mark after one that is not on the GPU has a page there. So this removes no page from
        // the GPU, whatever the order names.
        let alone = (first as usize) < self.entries.len() && self.entries[first as usize].used
            && self.entries[first as usize].device_page == NONE;
        let n = if alone {
            first
        } else {
            n
        };
        self.evict_with_descendants(n, Ghost(was));
        true
    }

    /// Whether a request waits for the pages of the mark whose places are next to be freed. Once
    /// they are restored, its copies are the ones to free.
    pub fn next_removal_is_awaited(&self) -> (b: bool) {
        self.order.next_eviction_is_awaited()
    }

    /// At most how many marks [`TieredMarks::make_host_cache_room`] can remove. It is never more
    /// than there are marks, whatever the order says, so a caller that asks that often terminates.
    pub fn max_evictable_marks(&self) -> (n: usize) {
        let n = self.order.max_evictable_marks();
        if n < self.entries.len() {
            n
        } else {
            self.entries.len()
        }
    }

    /// How many marks were removed from the host's memory whose places were not collected yet.
    pub fn host_evictions_len(&self) -> (n: usize) {
        self.host_evictions.len()
    }

    /// Hands over the host cache places of one mark that was removed from the host's memory.
    pub fn next_host_eviction(&mut self) -> (p: Option<HostCachePlaces>)
        requires
            old(self).inv(),
        ensures
            final(self).same(old(self)),
    {
        let ghost was = *self;
        proof {
            self.lemma_same_self();
        }
        let p = self.host_evictions.pop();
        proof {
            if self.has_host_cache {
                self.lemma_times(&was);
            }
        }
        p
    }

    /// Puts the marks on the way of `text` into `self.way`, by their numbers. The answer: how many
    /// of them are on the device, how many bytes of the token sequence some way has, and whether
    /// other tokens follow there. `can` chooses among equal ways: it is given the table's entry of
    /// a mark, and whether the mark's windowed page is in the host's memory.
    pub(super) fn find_marks_on_path<F: Fn(&MarkTableEntry, bool) -> bool>(
        &mut self,
        text: &[u8],
        upto: usize,
        now: u64,
        back: usize,
        can: F,
    ) -> (r: (usize, usize, bool))
        requires
            old(self).tables() && old(self).has_host_cache && upto <= text@.len(),
            forall|x: &MarkTableEntry, window: bool| #[trigger] can.requires((x, window)),
        ensures
            final(self).has_host_cache && final(self).tables() && final(self).same(old(self))
                && final(self).kept_as(old(self)) && final(self).host_evictions == old(
                self,
            ).host_evictions && final(self).order == old(self).order,
            final(self).on_way() && r.0 <= final(self).way@.len() && final(self).way@.len() * old(
                self,
            ).tree.page_token_bytes() <= r.1 <= upto,
            forall|k: int|
                1 <= k <= final(self).way@.len() ==> has_token_ids(
                    final(self).tree.marks_by_page(),
                    Some(#[trigger] final(self).way@[k - 1] as int),
                    text@.subrange(0, k * old(self).tree.page_token_bytes()),
                ),
            forall|i: int|
                0 <= i < r.0 ==> final(self).device_page(
                    #[trigger] final(self).way@[i] as int,
                ) is Some,
            forall|i: int|
                r.0 <= i < final(self).way@.len() ==> final(self).device_page(
                    #[trigger] final(self).way@[i] as int,
                ) is None,
    {
        let ghost was = *self;
        let ghost (w, p) = (text@, self.tree.page_token_bytes() as int);
        let (at, window) = (&self.entries, &self.window);
        let looked = self.tree.look(
            text,
            upto,
            now,
            back,
            |n: u32, _number: u64, _state: bool| -> (b: bool)
                requires
                    forall|x: &MarkTableEntry, window: bool| #[trigger] can.requires((x, window)),
                {
                    (n as usize) < at.len() && can(
                        &at[n as usize],
                        window.at(MarkId { mark: n, step: at[n as usize].step }).is_some(),
                    )
                },
        );
        let (place, last, found, most, parts) = (
            looked.place,
            looked.last,
            looked.matched_bytes,
            looked.longest_match_bytes,
            looked.diverges,
        );
        proof {
            self.tree.lemma_same(&was.tree);
            self.lemma_times(&was);
            lemma_way_token_ids(self.tree, as_mark(last), w, found as int);
        }
        let pages = self.tree.pages_in(found);
        self.way.clear();
        let ghost ns = way_of(self.tree.marks_by_page(), as_mark(last));
        self.tree.way(&place, Ghost(as_mark(last)), pages, 0, &mut self.way);
        proof {
            self.lemma_times(&was);
            assert forall|i: int| 0 <= i < self.way@.len() implies #[trigger] self.way@[i]
                == ns[i] by {
                assert(self.way@[0 + i] == self.tree.marks_by_page()[ns[i]].pages[0]);
                assert(has_token_ids(
                    self.tree.marks_by_page(),
                    Some(ns[i]),
                    w.subrange(0, (i + 1) * p),
                ));
                self.tree.lemma_end(ns[i]);
            }
            assert(Seq::new(self.way@.len(), |i: int| self.way@[i] as int) =~= ns);
            assert forall|k: int| 1 <= k <= self.way@.len() implies has_token_ids(
                self.tree.marks_by_page(),
                Some(#[trigger] self.way@[k - 1] as int),
                w.subrange(0, k * p),
            ) by {
                assert(has_token_ids(
                    self.tree.marks_by_page(),
                    Some(ns[k - 1]),
                    w.subrange(0, (k - 1 + 1) * p),
                ));
            }
        }
        let ghost full = *self;
        // The marks on the device are the first ones of the way, so a binary search finds the first
        // one that is not.
        let (mut lo, mut hi) = (0, self.way.len());
        while lo < hi
            invariant
                *self == full && lo <= hi <= self.way@.len() && self.tables() && self.has_host_cache
                    && self.on_way(),
                forall|i: int|
                    0 <= i < lo ==> self.device_page(#[trigger] self.way@[i] as int) is Some,
                forall|i: int|
                    hi <= i < self.way@.len() ==> self.device_page(
                        #[trigger] self.way@[i] as int,
                    ) is None,
            decreases hi - lo,
        {
            let m = lo + (hi - lo) / 2;
            proof {
                self.lemma_way(m + 1);
            }
            if self.entries[self.way[m] as usize].device_page != NONE {
                proof {
                    assert forall|i: int| 0 <= i < m + 1 implies self.device_page(
                        #[trigger] self.way@[i] as int,
                    ) is Some by {
                        self.lemma_device_pages_lead(m as int, i);
                    }
                }
                lo = m + 1;
            } else {
                proof {
                    assert forall|i: int| m <= i < self.way@.len() implies self.device_page(
                        #[trigger] self.way@[i] as int,
                    ) is None by {
                        if self.device_page(self.way@[i] as int) is Some {
                            self.lemma_device_pages_lead(i, m as int);
                        }
                    }
                }
                hi = m;
            }
        }
        (lo, most, parts)
    }

    /// The marks on the device are the first ones of the way.
    proof fn lemma_device_pages_lead(&self, k: int, j: int)
        requires
            self.tables() && self.on_way() && 0 <= j <= k < self.way@.len() && self.device_page(
                self.way@[k] as int,
            ) is Some,
        ensures
            self.device_page(self.way@[j] as int) is Some,
        decreases k - j,
    {
        if j < k {
            self.lemma_way(k + 1);
            self.lemma_mark(self.way@[k] as int);
            self.lemma_device_pages_lead(k - 1, j);
        }
    }

    /// `self.way` has the numbers of the marks on one way, from its beginning.
    pub(super) open spec fn on_way(&self) -> bool {
        is_way(self.tree.marks_by_page(), Seq::new(self.way@.len(), |i: int| self.way@[i] as int))
    }

    /// Appends to `out` the GPU pages on the way that `r` reached, from its beginning, not those of
    /// a sibling with the same tokens. The contract promises only that each is a page of the cache.
    /// A caller that keeps these pages from eviction loses time if one is wrong, but no token.
    pub fn device_pages_on_way(
        &self,
        r: &ReusablePrefix<C::Place>,
        Ghost(text): Ghost<Seq<u8>>,
        out: &mut Vec<u32>,
    )
        requires
            self.reached(r, text) && self.stores_per_mark() == 1,
        ensures
            final(out)@.len() <= old(out)@.len() + r.device_pages && old(out)@.is_prefix_of(
                final(out)@,
            ),
            forall|i: int|
                old(out)@.len() <= i < final(out)@.len() ==> self.cached(0).contains_key(
                    #[trigger] final(out)@[i] as int,
                ),
    {
        let last = match r.last {
            Some(of) => of.mark,
            None => return,
        };
        let ghost (had, ns) = (out@, way_to(self.tree.marks_by_page(), last as int));
        let start = out.len();
        proof {
            let p = self.tree.page_token_bytes() as int;
            self.tree.lemma_page();
            lemma_way_token_ids(self.tree, Some(last as int), text, r.pages * p);
            lemma_fundamental_div_mod_converse(r.pages * p, p, ns.len() as int, 0);
            lemma_fundamental_div_mod_converse(r.pages * p, p, r.pages as int, 0);
        }
        self.tree.way(&r.place, Ghost(Some(last as int)), r.device_pages, 0, out);
        proof {
            assert(had =~= out@.subrange(0, start as int));
            assert forall|i: int| 0 <= i < r.device_pages implies #[trigger] out@[start + i]
                == ns[i] && self.tree.marks_by_page().contains_key(ns[i]) && self.tree.cached(
                0,
            ).contains_key(ns[i]) by {
                assert(has_token_ids(
                    self.tree.marks_by_page(),
                    Some(ns[i]),
                    text.subrange(0, (i + 1) * self.tree.page_token_bytes()),
                ));
                self.tree.lemma_end(ns[i]);
            }
        }
        if !self.has_host_cache {
            proof {
                assert forall|i: int| start <= i < out@.len() implies self.cached(0).contains_key(
                    #[trigger] out@[i] as int,
                ) by {
                    assert(out@[start + (i - start)] == ns[i - start]);
                }
            }
            return;
        }
        let ghost numbers = out@;
        let mut kept = start;
        let mut i = start;
        // A page that was evicted from the GPU since then is left out.
        while i < out.len()
            invariant
                self.has_host_cache && self.tables() && start == had.len() && start <= kept <= i
                    <= out@.len() == numbers.len() && numbers.len() == start + r.device_pages
                    && had.is_prefix_of(out@),
                forall|j: int|
                    0 <= j < r.device_pages ==> #[trigger] numbers[start + j] == ns[j]
                        && self.tree.marks_by_page().contains_key(ns[j]),
                forall|j: int| i <= j < out@.len() ==> #[trigger] out@[j] == numbers[j],
                forall|j: int|
                    start <= j < kept ==> self.cached(0).contains_key(#[trigger] out@[j] as int),
            decreases out@.len() - i,
        {
            proof {
                assert(numbers[start + (i - start)] == ns[i - start]);
                self.lemma_mark(ns[i - start]);
            }
            let p = self.entries[out[i] as usize].device_page;
            if p != NONE {
                proof {
                    self.lemma_device_mark_cached(out@[i as int] as int);
                }
                out.set(kept, p);
                kept += 1;
            }
            i += 1;
        }
        out.truncate(kept);
        proof {
            assert(had.is_prefix_of(out@));
        }
    }

    /// If the trees differ only in their times and the tables are equal, the tables still agree
    /// with the tree.
    pub(super) proof fn lemma_times(&self, was: &Self)
        requires
            was.tables() && self.tree.same(&was.tree) && self.entries@ == was.entries@
                && self.mark_of_device_page@ == was.mark_of_device_page@ && self.mark_of_host_page@
                == was.mark_of_host_page@ && self.free@ == was.free@,
        ensures
            self.tables(),
            self.has_host_cache == was.has_host_cache ==> self.same(was),
    {
        self.tree.lemma_same(&was.tree);
        self.lemma_alike(was);
    }

    /// How many GPU pages can be evicted without a loss if no one reads them: they have a copy in
    /// the host's memory, and so has every page on the GPU after them. This is advice.
    pub fn lossless_eviction_count(&self) -> (n: usize) {
        self.both.count()
    }

    /// The order in which marks are evicted, for the tests.
    pub fn order(&self) -> (o: &C::Order) {
        &self.order
    }

    /// How many marks there are, and how many of them are on the device, for the tests.
    pub fn counts(&self) -> (n: (usize, usize)) {
        let (mut marks, mut device_pages, mut i) = (0_usize, 0_usize, 0_usize);
        while i < self.entries.len()
            invariant
                marks <= i <= self.entries@.len() && device_pages <= i,
            decreases self.entries@.len() - i,
        {
            if self.entries[i].used {
                marks += 1;
                if self.entries[i].device_page != NONE {
                    device_pages += 1;
                }
            }
            i += 1;
        }
        (marks, device_pages)
    }
}

/// **A way that took in the first `found` bytes of `w` has one mark for each page of them**, and
/// the mark at index `i` took in the first `i + 1` pages.
pub(super) proof fn lemma_way_token_ids<C: PrefixMarks>(
    tree: C,
    last: Option<int>,
    w: Seq<u8>,
    found: int,
)
    requires
        tree.inv() && 0 <= found <= w.len() && has_token_ids(
            tree.marks_by_page(),
            last,
            w.subrange(0, found),
        ),
    ensures
        ({
            let ns = way_of(tree.marks_by_page(), last);
            &&& tree.page_token_bytes() > 0 && ns.len() * tree.page_token_bytes() == found
                && ns.len() == found as nat / tree.page_token_bytes() && is_way(
                tree.marks_by_page(),
                ns,
            )
            &&& forall|i: int|
                0 <= i < ns.len() ==> has_token_ids(
                    tree.marks_by_page(),
                    Some(#[trigger] ns[i]),
                    w.subrange(0, (i + 1) * tree.page_token_bytes()),
                )
        }),
{
    tree.lemma_page();
    let (ns, p) = (way_of(tree.marks_by_page(), last), tree.page_token_bytes() as int);
    match last {
        None => {
            reveal(is_way);
            assert(w.subrange(0, found).len() == found);
            lemma_mul_basics(p);
            lemma_fundamental_div_mod_converse(0, p, 0, 0);
        },
        Some(n) => {
            lemma_way_to(tree, n);
            lemma_fundamental_div_mod_converse(found, p, ns.len() as int, 0);
            assert forall|i: int| 0 <= i < ns.len() implies has_token_ids(
                tree.marks_by_page(),
                Some(#[trigger] ns[i]),
                w.subrange(0, (i + 1) * p),
            ) by {
                lemma_mul_inequality(i + 1, ns.len() as int, p);
                lemma_mul_nonnegative(i + 1, p);
                assert(w.subrange(0, found).subrange(0, (i + 1) * p) =~= w.subrange(
                    0,
                    (i + 1) * p,
                ));
            }
        },
    }
}

} // verus!
