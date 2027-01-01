//! **Offloading and restoring for a model with a windowed store**, a store that steps read through
//! a window. This does what [`super::super::transfer_requests`] does for the store that keeps every
//! page, and also handles the windowed pages. A token sequence needs only its last few of them, so
//! only those are offloaded, and they have few places in the host's memory. After each call the
//! cache and the pools agree again (`Windowed::right`), whatever was chosen.
//!
//! It supports one windowed store. The places of a second one would be a kind that nothing here
//! fills, so verified startup refuses a host cache for such a model
//! (`path::open::offload_layout::check_store_layout`).
use crate::session::control::marks::order::{LaterReader, WindowedPageOrder};
#[cfg(verus_keep_ghost)]
use super::super::either::{marks_only_removed, MarksKept};
use super::super::tiered_marks::{TieredMarks, ReusablePrefix, HostPlaceEvent, MarkId};
#[cfg(verus_keep_ghost)]
use super::super::transfer_requests::{evictions_recorded_since, others_stay, same_copies};
use super::super::transfer_requests::{OutCopies, Piece};
#[cfg(verus_keep_ghost)]
use super::super::super::marks::way_to;
#[cfg(verus_keep_ghost)]
use super::super::tiered_marks::mark_restored_at;
use super::super::home::RestoredPage;
use super::*;
use coral_memory_pools::host_cache::HostCachePools;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::marked_page_shared;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::StepFact;

verus! {

/// Each windowed page of `p` is the one that table `t` has for its mark.
pub(in crate::session::control::prefix_cache) open spec fn batch_windows_match_table(
    p: Piece,
    t: WindowedPages,
) -> bool {
    forall|i: int|
        0 <= i < p.windows@.len() ==> {
            let (k, page) = #[trigger] p.windows@[i];
            k < p.device_pages@.len() && t.mark_pages(p.device_pages@[k as int] as int) is Some
                && t.mark_pages(p.device_pages@[k as int] as int)->0[0] == page
        }
}

/// Whether every record that wrote page `p` of store `e` is over (`Stores::is_settled`).
/// `Stores::has_piece` checks this again when the page is taken. `false` if there is no such page.
fn settles(s: &Stores, e: usize, p: u32) -> (b: bool)
    requires
        s.inv(),
{
    e < s.stores() && (p as usize) < s.size(e) && s.is_settled(e, p)
}

/// **The windowed pages that are offloaded in this piece**: the first ones of `ask`, as many as
/// have a free place; and how many of the piece's `all` pages are offloaded with them. A windowed
/// page without a place has to wait, and so do its own page and all later pages of the piece. The
/// same holds for one that a record in flight wrote: it is offloaded after that record ends.
fn windows_that_go(
    s: &Stores,
    places: &HostCachePools,
    kind: usize,
    ask: &[(usize, u32)],
    all: usize,
) -> (r: (Vec<(usize, u32)>, usize))
    requires
        s.inv() && forall|j: int| 0 <= j < ask@.len() ==> (#[trigger] ask@[j]).0 < all,
        forall|i: int, j: int|
            0 <= i < j < ask@.len() ==> (#[trigger] ask@[i]).0 < (#[trigger] ask@[j]).0,
    ensures
        r.0@.len() <= ask@.len() && r.0@ == ask@.take(r.0@.len() as int) && r.1 <= all,
        forall|j: int| 0 <= j < r.0@.len() ==> (#[trigger] r.0@[j]).0 < r.1,
{
    let mut windows: Vec<(usize, u32)> = Vec::new();
    let mut i: usize = 0;
    while i < ask.len()
        invariant
            s.inv() && i <= ask@.len() && windows@ == ask@.take(i as int),
            forall|j: int| 0 <= j < ask@.len() ==> (#[trigger] ask@[j]).0 < all,
            forall|i: int, j: int|
                0 <= i < j < ask@.len() ==> (#[trigger] ask@[i]).0 < (#[trigger] ask@[j]).0,
        decreases ask@.len() - i,
    {
        if places.free_count(kind) <= i || !settles(s, kind, ask[i].1) {
            proof {
                assert forall|j: int| 0 <= j < windows@.len() implies (#[trigger] windows@[j]).0
                    < ask@[i as int].0 by {
                    assert(windows@[j] == ask@[j]);
                }
            }
            return (windows, ask[i].0);
        }
        windows.push(ask[i]);
        proof {
            assert(windows@ =~= ask@.take(i + 1));
        }
        i += 1;
    }
    proof {
        assert forall|j: int| 0 <= j < windows@.len() implies (#[trigger] windows@[j]).0 < all by {
            assert(windows@[j] == ask@[j]);
        }
    }
    (windows, all)
}

/// The first pages of a piece, with the first of the windowed pages `ask` that belong to them, form
/// a piece.
proof fn lemma_front_of_a_piece(pages: Seq<u32>, ask: Seq<(usize, u32)>, p: Piece, t: WindowedPages)
    requires
        pages.no_duplicates() && p.device_pages@.len() <= pages.len() && p.device_pages@
            == pages.take(p.device_pages@.len() as int) && p.marks@.len() == p.device_pages@.len(),
        p.device_pages@.len() == 0 ==> p.recurrent_state is None,
        p.windows@.len() <= ask.len() && p.windows@ == ask.take(p.windows@.len() as int) && forall|
            j: int,
        |
            0 <= j < p.windows@.len() ==> (#[trigger] p.windows@[j]).0 < p.marks@.len(),
        forall|i: int, j: int|
            0 <= i < j < ask.len() ==> (#[trigger] ask[i]).0 < (#[trigger] ask[j]).0,
        forall|i: int|
            0 <= i < ask.len() ==> {
                let (k, page) = #[trigger] ask[i];
                k < pages.len() && t.mark_pages(pages[k as int] as int) is Some && t.mark_pages(
                    pages[k as int] as int,
                )->0[0] == page
            },
    ensures
        p.is_well_formed() && batch_windows_match_table(p, t),
{
    assert forall|j: int, k: int| 0 <= j < k < p.windows@.len() implies (#[trigger] p.windows@[j]).0
        < (#[trigger] p.windows@[k]).0 by {
        assert(p.windows@[j] == ask[j] && p.windows@[k] == ask[k]);
    }
    assert forall|j: int| 0 <= j < p.windows@.len() implies {
        let (k, page) = #[trigger] p.windows@[j];
        k < p.device_pages@.len() && t.mark_pages(p.device_pages@[k as int] as int) is Some
            && t.mark_pages(p.device_pages@[k as int] as int)->0[0] == page
    } by {
        assert(p.windows@[j] == ask[j]);
        assert(p.device_pages@[ask[j].0 as int] == pages[ask[j].0 as int]);
    }
}

impl<C: PrefixMarks> Windowed<TieredMarks<C>> {
    /// Nothing that the prefix cache reads changed, and no other field did.
    pub(in crate::session::control::prefix_cache) closed spec fn same_windowed_state(
        &self,
        was: &Self,
    ) -> bool {
        self.prefix_cache.same_coordinator_state(&was.prefix_cache) && *self == (Windowed {
            prefix_cache: self.prefix_cache,
            ..*was
        })
    }

    /// After a quiet call the invariants still hold, and no mark was removed.
    pub(in crate::session::control::prefix_cache) proof fn lemma_quiet(
        &self,
        was: &Self,
        s: Stores,
        run: Loc,
    )
        requires
            was.right(s, run) && self.same_windowed_state(was),
        ensures
            self.right(s, run) && self.windowed_pages() == was.windowed_pages()
                && marks_only_removed(MarksKept::Windowed(*self), MarksKept::Windowed(*was), s, s),
            self.prefix_cache().cache().same(&was.prefix_cache().cache())
                && self.prefix_cache().keeps_hits(&was.prefix_cache()),
    {
        reveal(marks_only_removed);
        reveal(marks_subset);
        reveal(fewer);
        self.prefix_cache.lemma_quiet(&was.prefix_cache, s, run);
        self.prefix_cache.lemma_quiet_same(&was.prefix_cache);
        lemma_but_itself(s);
    }

    /// Removes from the table of windowed pages the marks that left the tree since `from`.
    fn drains(&mut self, s: &mut Stores, Ghost(from): Ghost<(Self, Stores)>, Ghost(run): Ghost<Loc>)
        requires
            from.0.right(from.1, run) && *old(self) == (Windowed {
                prefix_cache: old(self).prefix_cache,
                ..from.0
            }),
            old(self).prefix_cache.right(*old(s), run) && old(s).inv() && evictions_recorded_since(
                old(self).prefix_cache,
                from.0.prefix_cache,
                from.1,
                *old(s),
                None,
                None,
            ),
        ensures
            final(self).right(*final(s), run) && marks_only_removed(
                MarksKept::Windowed(*final(self)),
                MarksKept::Windowed(from.0),
                from.1,
                *final(s),
            ),
    {
        let ghost (me, mid) = (*self, *s);
        proof {
            reveal(marks_only_removed);
            reveal(marks_subset);
            reveal(others_stay);
            from.0.prefix_cache.lemma_some(from.1, run);
            self.lemma_left(&from.0, from.1, *s, run);
        }
        self.drain(s, Ghost(run));
        proof {
            reveal(kept_less);
            reveal(fewer);
            reveal(only_windowed_stores);
            lemma_but_twice(from.1, mid, *s, -1, -1);
            self.prefix_cache.lemma_hits_kept(&me.prefix_cache, &from.0.prefix_cache);
        }
    }

    /// **How much of `text` a request can reuse** ([`TieredMarks::reach_window`]).
    pub(in crate::session::control::prefix_cache) fn reaches(
        &mut self,
        text: &[u8],
        upto: usize,
        now: u64,
        Ghost(s): Ghost<Stores>,
        Ghost(run): Ghost<Loc>,
    ) -> (r: ReusablePrefix<C::Place>)
        requires
            old(self).right(s, run) && upto <= text@.len(),
        ensures
            final(self).same_windowed_state(old(self))
                && final(self).prefix_cache().cache().reached(&r, text@),
            r.device_pages <= r.pages && r.pages
                * final(self).prefix_cache().cache().page_token_bytes() <= upto && r.missing@.len()
                == r.pages - r.device_pages && r.longest_match_bytes <= upto,
            final(self).prefix_cache().cache().has_host_cache()
                ==> final(self).prefix_cache().cache().leads(&r, text@)
                && final(self).prefix_cache().cache().leads_behind(&r, final(self).back()),
            // The table has the windowed pages that are on the device.
            final(self).prefix_cache().cache().has_host_cache() && r.window.device_page_count > 0
                ==> (r.last_device_page matches Some(p) && r.window.from
                + r.window.device_page_count <= r.device_pages && forall|k: int|
                r.window.from <= k < r.window.from + r.window.device_page_count
                    ==> final(self).windowed_pages().mark_pages(
                    #[trigger] way_to(
                        final(self).prefix_cache().cache().marks_by_page(),
                        p as int,
                    )[k] as u32 as int,
                ) is Some),
    {
        proof {
            self.prefix_cache.lemma_some(s, run);
        }
        let near = &self.windowed_pages;
        self.prefix_cache.reaches_window(
            text,
            upto,
            now,
            self.back,
            |p: u32| -> (b: bool)
                ensures
                    b == near.mark_pages(p as int) is Some,
                { near.has_windowed_pages(p) },
        )
    }

    /// **What the next offload takes** ([`PrefixCacheCoordinator::next_piece`]), and with each page
    /// the windowed page that a token sequence still reads when it continues. If no place is free
    /// for a windowed page, the least useful one there is freed. If there is still none, the page
    /// waits, together with all pages of the piece after it. Otherwise the token sequence would be
    /// in the host's memory without its window.
    pub(in crate::session::control::prefix_cache) fn next_piece(
        &mut self,
        s: &mut Stores,
        places: &mut HostCachePools,
        most: usize,
        Ghost(run): Ghost<Loc>,
    ) -> (p: Piece)
        requires
            old(self).right(*old(s), run) && old(places).inv(),
        ensures
            final(self).right(*final(s), run) && marks_only_removed(
                MarksKept::Windowed(*final(self)),
                MarksKept::Windowed(*old(self)),
                *old(s),
                *final(s),
            ),
            final(places).inv() && same_copies(*final(places), *old(places)) && p.is_well_formed()
                && batch_windows_match_table(p, final(self).windowed_pages()),
    {
        let ghost (me, first, had) = (*self, *s, *places);
        proof {
            self.prefix_cache.lemma_some(first, run);
        }
        let order = &self.order;
        // A model whose steps read a store through a window keeps no states.
        let mut none = StateUnits::new(0, None);
        let mut p = self.prefix_cache.next_piece(
            s,
            &mut none,
            places,
            most,
            |p: u32| -> (b: bool) { order.is_before_last_prompt_end(p) },
            Ghost(run),
        );
        self.drains(s, Ghost((me, first)), Ghost(run));
        if p.device_pages.is_empty() {
            p.windows = Vec::new();
            return p;
        }
        let ghost mid = *self;
        self.rests(p.device_pages[0], Ghost(*s), Ghost(run));
        let ask = self.windows_asked(&p, Ghost(*s), Ghost(run));
        self.window_room(places, ask.len(), s, Ghost(run));
        proof {
            self.lemma_quiet_on(&mid, *s, run);
            self.lemma_right(*s, run);
            reveal(same_copies);
        }
        let kind = self.prefix_cache.full_stores();
        let ghost whole = p;
        let (windows, ends) = windows_that_go(s, places, kind, ask.as_slice(), p.marks.len());
        p.windows = windows;
        let ghost asked = *self;
        self.rest_waits(&mut p, ends, Ghost(*s), Ghost(run));
        if p.device_pages.is_empty() {
            p.recurrent_state = None;
            // No place becomes free for its windowed page either, so a caller that needs room
            // should not wait for a copy.
            p.full = places.lacks(kind, 1) > 0;
        }
        proof {
            self.lemma_quiet(&asked, *s, run);
            asked.lemma_quiet(&mid, *s, run);
            lemma_some_on(
                MarksKept::Windowed(me),
                MarksKept::Windowed(mid),
                MarksKept::Windowed(asked),
                first,
                *s,
                *s,
            );
            lemma_some_on(
                MarksKept::Windowed(me),
                MarksKept::Windowed(asked),
                MarksKept::Windowed(*self),
                first,
                *s,
                *s,
            );
            lemma_front_of_a_piece(whole.device_pages@, ask@, p, self.windowed_pages());
        }
        p
    }

    /// **Only the first `ends` marks of piece `p` are offloaded by this copy.** Each of the others
    /// is to be offloaded again later.
    fn rest_waits(
        &mut self,
        p: &mut Piece,
        ends: usize,
        Ghost(s): Ghost<Stores>,
        Ghost(run): Ghost<Loc>,
    )
        requires
            old(self).right(s, run) && ends <= old(p).marks@.len() == old(p).device_pages@.len(),
        ensures
            final(self).right(s, run) && final(self).same_windowed_state(old(self)),
            final(p).marks@.len() == ends && final(p).device_pages@ == old(p).device_pages@.take(
                ends as int,
            ) && final(p).windows == old(p).windows && final(p).recurrent_state == old(
                p,
            ).recurrent_state,
    {
        let ghost (asked, all) = (*self, *p);
        proof {
            self.lemma_quiet_on(self, s, run);
            assert(p.device_pages@ =~= all.device_pages@.take(p.marks@.len() as int));
        }
        while p.marks.len() > ends
            invariant
                ends <= p.marks@.len() == p.device_pages@.len() <= all.device_pages@.len()
                    && p.device_pages@ == all.device_pages@.take(p.marks@.len() as int) && p.windows
                    == all.windows && p.recurrent_state == all.recurrent_state,
                asked.right(s, run) && self.same_windowed_state(&asked) && self.right(s, run),
            decreases p.marks@.len(),
        {
            let ghost before = *self;
            if let Some(of) = p.marks.pop() {
                self.cache_stays_here(of, Ghost(s), Ghost(run));
                proof {
                    asked.prefix_cache.lemma_some(s, run);
                    self.lemma_quiet_twice(&before, &asked);
                }
            }
            p.device_pages.pop();
            proof {
                assert(p.device_pages@ =~= all.device_pages@.take(p.marks@.len() as int));
            }
        }
    }

    /// The token sequence with page `end` of the first store is idle. This updates the order in
    /// which host places are freed ([`TieredMarks::window_passed`]).
    pub(super) fn rests(&mut self, end: u32, Ghost(s): Ghost<Stores>, Ghost(run): Ghost<Loc>)
        requires
            old(self).right(s, run),
        ensures
            final(self).same_windowed_state(old(self)) && final(self).right(s, run),
    {
        let ghost was = *self;
        proof {
            self.prefix_cache.lemma_some(s, run);
        }
        let order = &self.order;
        self.prefix_cache.window_passed(
            end,
            self.back,
            |x: u32| -> (b: LaterReader) { order.later_reader(x) },
        );
        proof {
            self.lemma_quiet(&was, s, run);
        }
    }

    /// Mark `of` is to be offloaded again ([`PrefixCacheCoordinator::retry_mark_offload`]).
    fn cache_stays_here(&mut self, of: MarkId, Ghost(s): Ghost<Stores>, Ghost(run): Ghost<Loc>)
        requires
            old(self).right(s, run),
        ensures
            final(self).same_windowed_state(old(self)) && final(self).right(s, run),
    {
        let ghost was = *self;
        proof {
            self.prefix_cache.lemma_some(s, run);
        }
        self.prefix_cache.retry_mark_offload(of);
        proof {
            self.lemma_quiet(&was, s, run);
        }
    }

    /// The windowed pages to offload with the pages of `p`, each with the index of its mark in `p`,
    /// in increasing order.
    fn windows_asked(&self, p: &Piece, Ghost(s): Ghost<Stores>, Ghost(run): Ghost<Loc>) -> (ask:
        Vec<(usize, u32)>)
        requires
            self.right(s, run) && p.is_well_formed(),
        ensures
            forall|i: int|
                0 <= i < ask@.len() ==> {
                    let (k, page) = #[trigger] ask@[i];
                    k < p.device_pages@.len() && self.windowed_pages().mark_pages(
                        p.device_pages@[k as int] as int,
                    ) is Some && self.windowed_pages().mark_pages(
                        p.device_pages@[k as int] as int,
                    )->0[0] == page
                },
            forall|i: int, j: int|
                0 <= i < j < ask@.len() ==> (#[trigger] ask@[i]).0 < (#[trigger] ask@[j]).0,
    {
        proof {
            self.prefix_cache.lemma_some(s, run);
            self.windowed_pages.lemma_inv();
        }
        let mut ask: Vec<(usize, u32)> = Vec::new();
        let mut k: usize = 0;
        while k < p.device_pages.len()
            invariant
                k <= p.device_pages@.len() == p.marks@.len() && self.windowed_pages.inv() && 0
                    < self.windowed_pages.stores() && self.prefix_cache.cache.inv(),
                forall|i: int|
                    0 <= i < ask@.len() ==> {
                        let (x, page) = #[trigger] ask@[i];
                        x < k && self.windowed_pages.mark_pages(
                            p.device_pages@[x as int] as int,
                        ) is Some && self.windowed_pages.mark_pages(
                            p.device_pages@[x as int] as int,
                        )->0[0] == page
                    },
                forall|i: int, j: int|
                    0 <= i < j < ask@.len() ==> (#[trigger] ask@[i]).0 < (#[trigger] ask@[j]).0,
            decreases p.device_pages@.len() - k,
        {
            let n = p.device_pages[k];
            // Before the end of a token sequence's last prompt every windowed page is offloaded,
            // wherever it is.
            let back = if self.order.is_before_last_prompt_end(n) {
                usize::MAX
            } else {
                self.back
            };
            if self.windowed_pages.has_windowed_pages(n) && self.order.is_wanted(n)
                && self.prefix_cache.cache.should_offload_window_page(p.marks[k], back) {
                ask.push((k, self.windowed_pages.page(n, 0)));
            }
            k += 1;
        }
        ask
    }

    /// Frees places of windowed pages in the host's memory until `want` and some more are free or
    /// will be. A place freed while copies run becomes available after they end, and the extra ones
    /// are there for the next piece.
    fn window_room(
        &mut self,
        places: &mut HostCachePools,
        want: usize,
        s: &Stores,
        Ghost(run): Ghost<Loc>,
    )
        requires
            old(self).right(*s, run) && old(places).inv(),
        ensures
            final(self).same_windowed_state(old(self)) && final(self).right(*s, run),
            final(places).inv() && same_copies(*final(places), *old(places)),
    {
        let ghost (was, had) = (*self, *places);
        proof {
            self.lemma_quiet_on(self, *s, run);
            reveal(same_copies);
        }
        let kind = self.prefix_cache.full_stores();
        let (some, few) = (self.back.saturating_add(self.back), places.size(kind) / 8);
        let want = want.saturating_add(
            if some < few {
                some
            } else {
                few
            },
        );
        // At most one is freed for each missing place.
        let mut left = places.lacks(kind, want);
        while left > 0 && places.lacks(kind, want) > 0
            invariant
                was.right(*s, run) && self.same_windowed_state(&was) && self.right(*s, run)
                    && places.inv() && same_copies(*places, had),
            decreases left,
        {
            left -= 1;
            let ghost (mid, there) = (*self, *places);
            proof {
                self.lemma_right(*s, run);
                self.prefix_cache.lemma_some(*s, run);
            }
            let order = &self.order;
            let ok = self.prefix_cache.window_gives(
                |p: u32| -> (b: bool)
                    {
                        order.is_before_an_end(p) && (p as usize) < s.size(0)
                            && !s.only_cache_holds_page(0, p)
                    },
            );
            let ghost gave = *self;
            self.prefix_cache.reclaim_host_places(places);
            proof {
                gave.lemma_quiet(&mid, *s, run);
                self.lemma_quiet(&gave, *s, run);
                self.lemma_quiet_twice(&gave, &mid);
                self.lemma_quiet_twice(&mid, &was);
                reveal(same_copies);
            }
            if !ok {
                break;
            }
        }
    }

    /// `same_windowed_state` is transitive.
    proof fn lemma_quiet_twice(&self, mid: &Self, was: &Self)
        requires
            self.same_windowed_state(mid) && mid.same_windowed_state(was)
                && was.prefix_cache.cache().inv(),
        ensures
            self.same_windowed_state(was),
    {
        self.prefix_cache.lemma_quiet_on(&mid.prefix_cache, &was.prefix_cache);
    }

    /// **Makes room on the GPU for `want.0` pages** ([`PrefixCacheCoordinator::makes_room`]), and
    /// in the windowed store for `want.1` pages, which running requests lack, or for all that the
    /// request with the token sequence `own` reads there, if that is more. So a request that
    /// resumes does not lack windowed pages afterwards.
    pub(in crate::session::control::prefix_cache) fn makes_room(
        &mut self,
        s: &mut Stores,
        want: (usize, usize),
        own: Option<(&[u8], usize)>,
        now: u64,
        copies: OutCopies,
        Ghost(run): Ghost<Loc>,
    )
        requires
            old(self).right(*old(s), run) && old(self).full_store_total() == 1,
        ensures
            final(self).right(*final(s), run) && marks_only_removed(
                MarksKept::Windowed(*final(self)),
                MarksKept::Windowed(*old(self)),
                *old(s),
                *final(s),
            ),
    {
        let ghost (me, first) = (*self, *s);
        proof {
            self.prefix_cache.lemma_some(first, run);
        }
        let (whole, near) = want;
        // A model whose steps read a store through a window keeps no states.
        let mut none = StateUnits::new(0, None);
        self.prefix_cache.makes_room(s, &mut none, whole, (own, now), copies, Ghost(run));
        self.drains(s, Ghost((me, first)), Ghost(run));
        proof {
            self.prefix_cache.lemma_some(*s, run);
        }
        let lacks = self.window_want(own);
        let want = if lacks < near {
            near
        } else {
            lacks
        };
        let (full, stores) = (self.prefix_cache.full_stores(), s.stores());
        if s.lacks(full, stores, want) == 0 {
            return;
        }
        let ghost (mid, t) = (*self, *s);
        let ok = self.thins(s, want, true, Ghost(run));
        proof {
            self.lemma_thins_left(&mid, t, *s);
            lemma_some_on(
                MarksKept::Windowed(me),
                MarksKept::Windowed(mid),
                MarksKept::Windowed(*self),
                first,
                t,
                *s,
            );
        }
        if ok || matches!(copies, OutCopies::InFlight) {
            return;
        }
        // As in the cache's `makes_room`: the caller learns that room is lacking and then submits
        // an offload, at once or after the record that still writes the page.

        if matches!(copies, OutCopies::MayGo) {
            let ghost mid = *self;
            let rests = self.prefix_cache.next_without_copy(s, true, Ghost(run)).is_some();
            let ghost asked = *self;
            proof {
                asked.lemma_quiet(&mid, *s, run);
            }
            // The same holds for the pages before the end of a prompt whose answer is still being
            // generated. The request no longer reads them, but resuming from that end needs every
            // one of them.
            let goes = rests || self.an_end_is_copied(s, Ghost(run));
            proof {
                if *self != asked {
                    self.lemma_quiet_twice(&asked, &mid);
                }
                self.lemma_quiet(&mid, *s, run);
                lemma_some_on(
                    MarksKept::Windowed(me),
                    MarksKept::Windowed(mid),
                    MarksKept::Windowed(*self),
                    first,
                    *s,
                    *s,
                );
            }
            if goes {
                return;
            }
        }
        let ghost (mid, t) = (*self, *s);
        self.thins(s, want, false, Ghost(run));
        proof {
            self.lemma_thins_left(&mid, t, *s);
            lemma_some_on(
                MarksKept::Windowed(me),
                MarksKept::Windowed(mid),
                MarksKept::Windowed(*self),
                first,
                t,
                *s,
            );
        }
    }

    /// Whether a windowed page before the end of a token sequence's last prompt will be copied
    /// while the sequence is in use, at once or after the record that still writes the page. The
    /// copy then makes room, and nothing is lost.
    fn an_end_is_copied(&mut self, s: &Stores, Ghost(run): Ghost<Loc>) -> (b: bool)
        requires
            old(self).right(*s, run),
        ensures
            final(self).right(*s, run) && final(self).same_windowed_state(old(self)),
    {
        let ghost was = *self;
        proof {
            self.prefix_cache.lemma_some(*s, run);
        }
        let (order, near) = (&self.order, &self.windowed_pages);
        let next = self.prefix_cache.next_beside_a_reader(
            s,
            true,
            &|p: u32| -> (b: bool)
                { order.is_before_last_prompt_end(p) && near.has_windowed_pages(p) },
            Ghost(run),
        );
        proof {
            self.lemma_quiet(&was, *s, run);
        }
        next.is_some()
    }

    /// If only the table lost pages, `marks_only_removed` holds.
    proof fn lemma_thins_left(&self, was: &Self, s: Stores, t: Stores)
        requires
            self.prefix_cache == was.prefix_cache && self.back == was.back && fewer(
                self.windowed_pages,
                was.windowed_pages,
            ) && only_windowed_stores(s, t, was.full_store_total()),
        ensures
            marks_only_removed(MarksKept::Windowed(*self), MarksKept::Windowed(*was), s, t),
    {
        reveal(marks_only_removed);
        reveal(marks_subset);
        reveal(only_windowed_stores);
        reveal(kept_less);
        self.prefix_cache.lemma_hits_kept(&self.prefix_cache, &self.prefix_cache);
    }

    /// How many marks have their windowed page both on the GPU and in the host's memory. Evicting
    /// those from the GPU loses nothing.
    pub(in crate::session::control::prefix_cache) fn copied_window_page_count(
        &self,
        Ghost(s): Ghost<Stores>,
        Ghost(run): Ghost<Loc>,
    ) -> (n: usize)
        requires
            self.right(s, run),
    {
        let (mut n, mut left, mut next) = (0usize, self.windowed_pages.room(), self.order.oldest());
        while left > 0
            invariant
                self.right(s, run),
            decreases left,
        {
            left -= 1;
            let Some(p) = next else {
                break;
            };
            if self.windowed_pages.has_windowed_pages(p) && self.is_copied(
                p,
                Ghost(s),
                Ghost(run),
            ) {
                n = n.saturating_add(1);
            }
            next = self.order.next_in_order(p);
        }
        n
    }

    /// An upper bound on how many windowed pages a request with this token sequence may lack.
    pub(in crate::session::control::prefix_cache) fn window_want(
        &self,
        own: Option<(&[u8], usize)>,
    ) -> (n: usize)
        requires
            self.prefix_cache().cache().inv(),
    {
        match own {
            Some((_, upto)) => {
                proof {
                    self.prefix_cache.cache().lemma_page();
                }
                let pages = upto / self.prefix_cache.page_bytes();
                if pages < self.back {
                    pages
                } else {
                    self.back
                }
            },
            None => 0,
        }
    }

    /// Records how the offload of mark `of` ended, or will end (`Cache::note_host_place_event`).
    pub(in crate::session::control::prefix_cache) fn note_host_place_event(
        &mut self,
        of: MarkId,
        news: HostPlaceEvent,
        Ghost(s): Ghost<Stores>,
        Ghost(run): Ghost<Loc>,
    ) -> (ok: bool)
        requires
            old(self).right(s, run),
        ensures
            final(self).same_windowed_state(old(self)),
    {
        proof {
            self.prefix_cache.lemma_some(s, run);
        }
        match news {
            HostPlaceEvent::Offloaded(at) => self.prefix_cache.record_offloaded(of, at),
            HostPlaceEvent::OffloadFailed => {
                self.prefix_cache.retry_mark_offload(of);
                false
            },
            HostPlaceEvent::IsWanted { restores_now } => {
                self.prefix_cache.is_wanted(of, restores_now);
                false
            },
        }
    }

    /// **Mark `of` is on the GPU again, at `page` of the first store**
    /// ([`PrefixCacheCoordinator::cache_restored_page`]). It has no windowed page yet.
    pub(in crate::session::control::prefix_cache) fn cache_restored_page(
        &mut self,
        of: MarkId,
        page: CachedPageId,
        Ghost(h): Ghost<RestoredPage>,
        Ghost(s): Ghost<Stores>,
        Ghost(t): Ghost<Stores>,
        Ghost(run): Ghost<Loc>,
    )
        requires
            old(self).right(s, run) && old(self).full_store_total() == 1 && t.inv(),
            h.mark_id == of && h.page == page && old(self).prefix_cache().cache().can_restore(
                of,
                page,
            ) && h.in_slot_uncached(old(self).prefix_cache().cache(), s),
            forall|p: int| #[trigger]
                old(self).prefix_cache().cache().cached(0).contains_key(p) ==> old(
                    self,
                ).prefix_cache().cache().cached(0)[p].state_step != Some(of.step as nat),
            t.unchanged_except(s, -1) && marked_page_shared(s.store(0), t.store(0), h.slot_page)
                && forall|e: int| 1 <= e < s.count() ==> #[trigger] t.store(e) == s.store(e),
        ensures
            final(self).right(t, run) && final(self).windowed_pages() == old(self).windowed_pages()
                && final(self).back() == old(self).back(),
            final(self).prefix_cache().keeps_hits(&old(self).prefix_cache())
                && final(self).prefix_cache().late() == old(self).prefix_cache().late(),
            mark_restored_at(
                old(self).prefix_cache().cache(),
                final(self).prefix_cache().cache(),
                of,
                page,
            ) && has_pages(
                final(self).prefix_cache().cache(),
                t,
                h.slot_page.request_slot as int,
                old(self).prefix_cache().cache().fact_of(of).token_ids->0,
                h.slot_page.page_index as int,
            ),
            final(self).prefix_cache().cache().has_host_cache() && forall|f: StepFact| #[trigger]
                final(self).prefix_cache().cache().kept(f) == old(self).prefix_cache().cache().kept(
                    f,
                ),
            forall|o: MarkId| #[trigger]
                final(self).prefix_cache().cache().fact_of(o) == old(
                    self,
                ).prefix_cache().cache().fact_of(o)
                    && final(self).prefix_cache().cache().fact_before(o) == old(
                    self,
                ).prefix_cache().cache().fact_before(o)
                    && final(self).prefix_cache().cache().is_mark(o) == old(
                    self,
                ).prefix_cache().cache().is_mark(o),
    {
        let ghost was = *self;
        self.prefix_cache.cache_restored_page(of, page, Ghost(h), Ghost(s), Ghost(t), Ghost(run));
        proof {
            let (c, d) = (was.prefix_cache.cache(), self.prefix_cache.cache());
            assert(d.cached(0) == c.cached(0).insert(page.0 as int, d.cached(0)[page.0 as int])
                && d.stores_per_mark() == c.stores_per_mark()) by {
                reveal(mark_restored_at);
            }
            reveal(of_marks);
            reveal(windowed_pools);
            assert(t.count() == s.count()) by {
                reveal(Stores::slots_unchanged_except);
            }
            assert(t.store(0).pool().pages() == s.store(0).pool().pages()) by {
                reveal(coral_memory_pools::pool::PagePool::unchanged_except);
            }
            assert forall|n: int|
                (#[trigger] self.windowed_pages.mark_pages(n)) is Some implies d.cached(
                0,
            ).contains_key(n) || has_page(self.prefix_cache.untaken_evicted_marks(), n) by {
                assert(c.cached(0).contains_key(n) || has_page(
                    was.prefix_cache.untaken_evicted_marks(),
                    n,
                ));
            }
        }
    }

    /// **A mark on the GPU has its windowed page again.** `n` is its page of the first store, and
    /// page `at` of a request slot now belongs to the cache too, in the windowed store. `s`: the
    /// stores before that. That the page holds the mark's steps is stated by the caller that
    /// restored it.
    pub(in crate::session::control::prefix_cache) fn window_page_restored(
        &mut self,
        t: &Stores,
        n: u32,
        at: PageToOffer,
        Ghost(s): Ghost<Stores>,
        Ghost(run): Ghost<Loc>,
    )
        requires
            old(self).right(s, run) && old(self).full_store_total() == 1 && s.count() == 2
                && t.inv(),
            old(self).prefix_cache().cache().cached(0).contains_key(n as int) && old(
                self,
            ).windowed_pages().mark_pages(n as int) is None,
            at.request_slot < s.request_slot_holders().len()
                && s.request_slot_holders()[at.request_slot as int] is Some
                && s.slot_alone_holds_marked(at, 1) && at.page_index < s.store(0).list(
                at.request_slot as int,
            ).len(),
            t.unchanged_except(s, -1) && t.store(0) == s.store(0) && marked_page_shared(
                s.store(1),
                t.store(1),
                at,
            ),
        ensures
            final(self).right(*t, run) && final(self).prefix_cache() == old(self).prefix_cache()
                && final(self).back() == old(self).back(),
            final(self).windowed_pages().but(&old(self).windowed_pages(), n as int),
            final(self).windowed_pages().mark_pages(n as int) == Some(
                seq![
                    t.store(1).list(at.request_slot as int)[at.page_index - t.store(1).first(
                        at.request_slot as int,
                    )],
                ],
            ),
    {
        let ghost was = *self;
        proof {
            was.prefix_cache.lemma_some(s, run);
            was.prefix_cache.lemma_right_first(s, *t, run);
            was.lemma_page_number(s, run, n as int);
            assert(t.count() == s.count() && t.request_slot_holders().len()
                == s.request_slot_holders().len() && t.store(0).list(at.request_slot as int)
                == s.store(0).list(at.request_slot as int)) by {
                reveal(Stores::slots_unchanged_except);
            }
            assert(was.windowed_pages.stores() == 1) by {
                reveal(windowed_pools);
            }
        }
        adopt_windowed_pages(&mut self.windowed_pages, t, 1, n, at, &mut self.room, Ghost(s));
        proof {
            reveal(WindowedPages::but);
            reveal(of_marks);
            self.windowed_pages.lemma_inv();
            assert(self.windowed_pages.mark_pages(n as int)->0 =~= seq![
                t.store(1).list(at.request_slot as int)[at.page_index - t.store(1).first(
                    at.request_slot as int,
                )],
            ]) by {
                assert(self.windowed_pages.mark_pages(n as int)->0[0] == t.store(1int + 0).list(
                    at.request_slot as int,
                )[t.page_index_in_list(at, 1int + 0)]);
            }
            assert forall|x: int|
                (#[trigger] self.windowed_pages.mark_pages(
                    x,
                )) is Some implies self.prefix_cache.cache().cached(0).contains_key(x) || has_page(
                self.prefix_cache.untaken_evicted_marks(),
                x,
            ) by {
                assert(x != n ==> self.windowed_pages.mark_pages(x)
                    == was.windowed_pages.mark_pages(x));
            }
        }
        self.order.insert(t.pages_of(0, at.request_slot), at.page_index, self.back, 0, true, false);
    }

    /// The number of a page in the tree is a valid index of the table.
    proof fn lemma_page_number(&self, s: Stores, run: Loc, n: int)
        requires
            self.right(s, run) && self.prefix_cache.cache().cached(0).contains_key(n),
        ensures
            0 <= n < self.windowed_pages.marks(),
    {
        reveal(pools_right);
        reveal(pool_right);
        self.prefix_cache.lemma_some(s, run);
        self.prefix_cache.lemma_pools(s, run);
        assert(maps(self.prefix_cache.cache())[0] == self.prefix_cache.cache().cached(0));
        assert(pool_right(s.store(0).pool(), maps(self.prefix_cache.cache())[0]));
    }

    /// `same_windowed_state` is reflexive and transitive.
    proof fn lemma_quiet_on(&self, was: &Self, s: Stores, run: Loc)
        requires
            was.right(s, run),
        ensures
            was.same_windowed_state(was),
            forall|x: &Self, y: &Self| #[trigger]
                x.same_windowed_state(y) && #[trigger] y.same_windowed_state(was)
                    ==> x.same_windowed_state(was),
    {
        was.prefix_cache.lemma_some(s, run);
        was.prefix_cache.lemma_quiet_on(&was.prefix_cache, &was.prefix_cache);
        assert forall|x: &Self, y: &Self| #[trigger]
            x.same_windowed_state(y) && #[trigger] y.same_windowed_state(
                was,
            ) implies x.same_windowed_state(was) by {
            x.lemma_quiet_twice(y, was);
        }
    }
}

/// `marks_only_removed` is transitive.
proof fn lemma_some_on<C: PrefixMarks>(
    f: MarksKept<C>,
    g: MarksKept<C>,
    h: MarksKept<C>,
    a: Stores,
    b: Stores,
    c: Stores,
)
    requires
        marks_only_removed(g, f, a, b) && marks_only_removed(h, g, b, c),
    ensures
        marks_only_removed(h, f, a, c),
{
    reveal(kept_less);
    reveal(marks_only_removed);
    reveal(marks_subset);
    reveal(fewer);
    lemma_but_twice(a, b, c, -1, -1);
    h.prefix_cache().lemma_hits_kept(&g.prefix_cache(), &f.prefix_cache());
    let (x, y, z) = (
        f.prefix_cache().cache().marks_by_page(),
        g.prefix_cache().cache().marks_by_page(),
        h.prefix_cache().cache().marks_by_page(),
    );
    assert forall|n: int| #[trigger] z.contains_key(n) implies x.contains_key(n) && z[n]
        == x[n] by {
        assert(y.contains_key(n));
    }
}

} // verus!
