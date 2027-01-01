//! **What offloading and restoring need from the prefix cache** ([`PrefixCacheCoordinator`] over
//! [`TieredMarks`]): which page is offloaded next, room in the host cache, and room on the device.
//! After each call the cache, the page pools and the state units agree again
//! (`PrefixCacheCoordinator::right`, `PrefixCacheCoordinator::states_kept`), as after the
//! coordinator's own calls. Changes in the host cache alone are not reported to the coordinator,
//! and every hit found before stays valid (`PrefixCacheCoordinator::same_coordinator_state`).
use crate::session::control::marks::order::LaterReader;
use super::super::marks::PrefixMarks;
#[cfg(verus_keep_ghost)]
use super::super::marks::{kept_less, kept_more, way_to};
#[cfg(verus_keep_ghost)]
use super::either::{marks_only_removed, MarksKept};
#[cfg(verus_keep_ghost)]
use super::windowed::fewer;
use super::tiered_marks::{TieredMarks, HostCachePlaces, OffloadCandidate, MarkId, ReusablePrefix};
use super::PrefixCacheCoordinator;
#[cfg(verus_keep_ghost)]
use super::{
    lemma_no_eviction_to_record, lemma_recorded_evictions_compose, lemma_units_same,
    lemma_units_twice, maps,
};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::cached::pool_right;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::ways::{lemma_but_itself, lemma_but_twice, pools_right};
use coral_memory_pools::host_cache::HostCachePools;
use coral_memory_pools::request_slots::{StateUnits, Stores};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::{
    lemma_same_slots_itself, lemma_same_slots_twice, same_slots, units_stand,
};
use coral_memory_pools::units::RecurrentStatePool;
use vstd::prelude::*;
use vstd::resource::Loc;

verus! {

/// The kind of the host cache's places for pages of the store that keeps every page.
pub const PAGE: usize = 0;

/// The kind of the host cache's places for recurrent states.
pub const STATE: usize = 1;

/// The state of the offloads, for a caller that needs room on the GPU.
#[derive(Clone, Copy)]
pub(super) enum OutCopies {
    /// One is in flight. After it ends, pages can be evicted without a loss.
    InFlight,
    /// No offload is in flight. If too few pages are free, the caller submits the next one
    /// (`choose_offload`, whatever is free).
    MayGo,
    /// None is in flight, and the last attempt found nothing that could be offloaded
    /// (`HostCache::full`). So nobody waits for one.
    Full,
}

/// **What one offload takes**: marks with their pages, each page once, from the end of a token
/// sequence backwards.
pub(super) struct Piece {
    pub(super) marks: Vec<MarkId>,
    pub(super) device_pages: Vec<u32>,
    /// The step whose recurrent state is offloaded too: the state after the page at `state_after`.
    pub(super) recurrent_state: Option<u64>,
    /// The index of that page in this piece. The pages of an answer are before it: they come after
    /// the state in the token sequence. It says nothing in a piece without a state.
    pub(super) state_after: usize,
    /// The windowed pages that are offloaded too: for each the index in `of` of its mark, and its
    /// page of the windowed store, in the order of those marks.
    pub(super) windows: Vec<(usize, u32)>,
    /// There is a page to offload, but no place for it in the host's memory, and none becomes free
    /// after a copy in flight.
    pub(super) full: bool,
}

impl Piece {
    /// A piece without pages.
    pub(super) fn none() -> (p: Piece)
        ensures
            p.is_well_formed() && p.windows@.len() == 0,
    {
        Piece {
            marks: Vec::new(),
            device_pages: Vec::new(),
            recurrent_state: None,
            state_after: 0,
            windows: Vec::new(),
            full: false,
        }
    }

    /// Each page is listed once, with its mark, and each windowed page belongs to one of these
    /// marks.
    pub(super) open spec fn is_well_formed(&self) -> bool {
        &&& forall|i: int|
            0 <= i < self.windows@.len() ==> (#[trigger] self.windows@[i]).0 < self.marks@.len()
        &&& forall|i: int, j: int|
            0 <= i < j < self.windows@.len() ==> (#[trigger] self.windows@[i]).0 < (
            #[trigger] self.windows@[j]).0
        &&& self.marks@.len() == self.device_pages@.len() && self.device_pages@.no_duplicates() && (
        self.device_pages@.len() == 0 ==> self.recurrent_state is None)
    }
}

/// **Marks were removed from the tree of `was`, or none was** ([`marks_only_removed`]). Each
/// removal is recorded for whoever keeps pages of its own beside the tree's, no store changed of
/// which the tree has no page, and the units `su` became `tu` with no state new.
pub(super) open spec fn evictions_recorded_since<C: PrefixMarks>(
    now: PrefixCacheCoordinator<TieredMarks<C>>,
    was: PrefixCacheCoordinator<TieredMarks<C>>,
    s: Stores,
    t: Stores,
    su: Option<RecurrentStatePool>,
    tu: Option<RecurrentStatePool>,
) -> bool {
    marks_only_removed(MarksKept::Whole(now), MarksKept::Whole(was), s, t) && others_stay(
        now,
        was,
        s,
        t,
    ) && units_stand(su, tu, -1) && same_slots(su, tu)
}

/// What `evictions_recorded_since` says in addition to [`marks_only_removed`].
#[verifier::opaque]
pub(super) open spec fn others_stay<C: PrefixMarks>(
    now: PrefixCacheCoordinator<C>,
    was: PrefixCacheCoordinator<C>,
    s: Stores,
    t: Stores,
) -> bool {
    0 < was.cache().stores_per_mark() && now.evictions_recorded(&was) && forall|e: int|
        was.cache().stores_per_mark() <= e < s.count() ==> #[trigger] t.store(e) == s.store(e)
}

/// Each kind has as many places as in `was`, and has recorded the same copies.
#[verifier::opaque]
pub(super) open spec fn same_copies(now: HostCachePools, was: HostCachePools) -> bool {
    &&& now.kinds().len() == was.kinds().len()
    &&& forall|k: int|
        0 <= k < was.kinds().len() ==> (#[trigger] now.kinds()[k]).last_launched_invocation()
            == was.kinds()[k].last_launched_invocation() && now.kinds()[k].pages()
            == was.kinds()[k].pages()
}

/// Decides whether `p` is in `list`.
fn has_it(list: &[u32], p: u32) -> (b: bool)
    ensures
        b == list@.contains(p),
{
    let mut i: usize = 0;
    while i < list.len()
        invariant
            i <= list@.len() && forall|j: int| 0 <= j < i ==> list@[j] != p,
        decreases list@.len() - i,
    {
        if list[i] == p {
            return true;
        }
        i += 1;
    }
    false
}

/// The cache releases a place, if it has it.
fn lets_go(places: &mut HostCachePools, kind: usize, p: u32)
    requires
        old(places).inv(),
    ensures
        final(places).inv() && same_copies(*final(places), *old(places)),
{
    let ghost was = *places;
    let there = places.release_place(kind, p);
    proof {
        reveal(same_copies);
        if there {
            places.lemma_but(was, kind as int, p as int);
        }
    }
}

/// Sets the flag of page `p`.
fn mark(marked: &mut Vec<bool>, p: u32) {
    let p = p as usize;
    while marked.len() <= p
        decreases p + 1 - marked@.len(),
    {
        marked.push(false);
    }
    marked[p] = true;
}

/// Whether the flag of page `p` is set.
fn is_marked(marked: &[bool], p: u32) -> (b: bool) {
    (p as usize) < marked.len() && marked[p as usize]
}

impl<C: PrefixMarks> PrefixCacheCoordinator<TieredMarks<C>> {
    /// See `TieredMarks::lossless_eviction_count`.
    pub(super) fn lossless_eviction_count(&self) -> (n: usize) {
        self.cache.lossless_eviction_count()
    }

    /// Nothing that the coordinator reads changed, and none of its own fields did.
    pub(super) closed spec fn same_coordinator_state(&self, was: &Self) -> bool {
        self.cache.same(&was.cache) && *self == (PrefixCacheCoordinator {
            cache: self.cache,
            ..*was
        })
    }

    /// If the coordinator is right for the stores, the invariants of its cache hold.
    pub(super) proof fn lemma_right_inv(&self, s: Stores, run: Loc)
        requires
            self.right(s, run),
        ensures
            self.cache.inv() && self.cache().inv(),
    {
    }

    /// After a quiet call, the coordinator is still right and every hit stays valid.
    pub(super) proof fn lemma_quiet(&self, was: &Self, s: Stores, run: Loc)
        requires
            was.right(s, run) && self.same_coordinator_state(was),
        ensures
            self.right(s, run) && self.keeps_hits(was),
            kept_less(self.cache(), was.cache()),
            self.cache().page_token_bytes() == was.cache().page_token_bytes()
                && self.cache().stores_per_mark() == was.cache().stores_per_mark()
                && self.cache().marks_by_page() == was.cache().marks_by_page(),
            self.cache().cached(0) == was.cache().cached(0) && self.records_evictions()
                == was.records_evictions() && self.untaken_evicted_marks()
                == was.untaken_evicted_marks() && self.late() == was.late(),
    {
        reveal(crate::session::control::marks::marks_subset);
        reveal(kept_less);
        self.cache.lemma_same(&was.cache);
        assert(maps(self.cache) =~= maps(was.cache));
        if let Some(n) = was.generation {
            self.cache.lemma_same_on(&was.cache, &was.snapshots@[n]);
        }
    }

    /// After a quiet call, the cache is the same to the coordinator.
    pub(super) proof fn lemma_quiet_same(&self, was: &Self)
        requires
            self.same_coordinator_state(was),
        ensures
            self.cache().same(&was.cache()),
    {
    }

    /// `same_coordinator_state` is reflexive and transitive.
    pub(super) proof fn lemma_quiet_on(&self, mid: &Self, was: &Self)
        requires
            was.cache.inv(),
        ensures
            was.same_coordinator_state(was),
            self.same_coordinator_state(mid) && mid.same_coordinator_state(was)
                ==> self.same_coordinator_state(was),
    {
        was.cache.lemma_same_self();
        if self.same_coordinator_state(mid) && mid.same_coordinator_state(was) {
            self.cache.lemma_same_on(&mid.cache, &was.cache);
        }
    }

    /// **How much of `text` a request can reuse**, on the device and in the host cache together
    /// ([`TieredMarks::reach`]).
    pub(super) fn reaches(&mut self, units: &StateUnits, text: &[u8], upto: usize, now: u64) -> (r:
        ReusablePrefix<C::Place>)
        requires
            old(self).cache.inv() && units.inv() && upto <= text@.len(),
        ensures
            final(self).same_coordinator_state(old(self)) && final(self).cache().reached(&r, text@)
                && (final(self).cache().has_host_cache() ==> final(self).cache().leads(&r, text@)),
            r.device_pages <= r.pages && r.pages * final(self).cache().page_token_bytes() <= upto
                && r.missing@.len() == r.pages - r.device_pages && r.longest_match_bytes <= upto,
    {
        let ghost was = *self;
        let r = self.cache.reach(
            text,
            upto,
            now,
            units.keeps_states(),
            |step: u64| -> (b: bool)
                requires
                    units.inv(),
                { units.is_state_offered(step) },
        );
        proof {
            self.cache.lemma_same(&was.cache);
        }
        r
    }

    /// **The next page to offload** ([`TieredMarks::choose_mark_to_offload`]): one that nobody
    /// reads and that no record in flight writes. `None`: no copy can start at present.
    pub(super) fn next_out(&mut self, s: &Stores, Ghost(run): Ghost<Loc>) -> (g: Option<
        OffloadCandidate,
    >)
        requires
            old(self).right(*s, run) && s.inv(),
        ensures
            final(self).right(*s, run) && final(self).same_coordinator_state(old(self)),
    {
        self.next_without_copy(s, false, Ghost(run))
    }

    /// **The next page to offload of a token sequence that is still in use**
    /// ([`TieredMarks::next_beside_a_reader`]), among those that `may` admits, once no record in
    /// flight writes it. `in_flight`: also one that such a record may still write. Offloading it
    /// makes no room in the store that keeps every page, since its readers keep it. A caller that
    /// needs a page asks [`Self::next_without_copy`]; otherwise it would wait for one such copy
    /// after another.
    pub(super) fn next_beside_a_reader<F: Fn(u32) -> bool>(
        &mut self,
        s: &Stores,
        in_flight: bool,
        may: &F,
        Ghost(run): Ghost<Loc>,
    ) -> (g: Option<OffloadCandidate>)
        requires
            old(self).right(*s, run) && s.inv() && forall|p: u32| #[trigger] may.requires((p,)),
        ensures
            final(self).right(*s, run) && final(self).same_coordinator_state(old(self)),
    {
        let ghost was = *self;
        proof {
            reveal(pools_right);
            assert(maps(was.cache)[0] == was.cache.cached(0));
            assert forall|p: int| #[trigger] was.cache.cached(0).contains_key(p) implies p
                < s.store(0).pool().pages() by {
                assert(pool_right(s.store(0).pool(), maps(was.cache)[0]));
                reveal(pool_right);
            }
        }
        let next = self.cache.next_beside_a_reader(
            |p: u32| -> (b: bool)
                requires
                    p < s.store(0).pool().pages(),
                { (in_flight || s.is_settled(PAGE, p)) && may(p) },
        );
        proof {
            self.lemma_quiet(&was, *s, run);
        }
        next
    }

    /// The next page that nobody reads and that has no copy in host memory. `in_flight`: also one
    /// that a batch in flight may still write, and whose copy can start once that batch is over.
    pub(super) fn next_without_copy(
        &mut self,
        s: &Stores,
        in_flight: bool,
        Ghost(run): Ghost<Loc>,
    ) -> (g: Option<OffloadCandidate>)
        requires
            old(self).right(*s, run) && s.inv(),
        ensures
            final(self).right(*s, run) && final(self).same_coordinator_state(old(self)),
    {
        let ghost was = *self;
        proof {
            reveal(pools_right);
            assert(maps(was.cache)[0] == was.cache.cached(0));
            assert forall|p: int| #[trigger] was.cache.cached(0).contains_key(p) implies p
                < s.store(0).pool().pages() by {
                assert(pool_right(s.store(0).pool(), maps(was.cache)[0]));
                reveal(pool_right);
            }
        }
        let next = self.cache.choose_mark_to_offload(
            |p: u32| -> (b: bool)
                requires
                    p < s.store(0).pool().pages(),
                { s.only_cache_holds_page(PAGE, p) && (in_flight || s.is_settled(PAGE, p)) },
        );
        proof {
            self.lemma_quiet(&was, *s, run);
        }
        next
    }

    /// **What the next offload takes**: at most `most` pages of idle token sequences, as many as
    /// have a place in the host cache. An offload has at most one state, the one after one of its
    /// pages, since the mover holds one. `ends`: whether a page of the GPU is before the end of the
    /// last prompt of its token sequence.
    pub(super) fn next_piece<F: Fn(u32) -> bool>(
        &mut self,
        s: &mut Stores,
        u: &mut StateUnits,
        places: &mut HostCachePools,
        most: usize,
        ends: F,
        Ghost(run): Ghost<Loc>,
    ) -> (p: Piece)
        requires
            old(self).right(*old(s), run) && old(s).inv() && old(places).inv() && forall|p: u32|
             #[trigger]
                ends.requires((p,)),
            old(self).states_kept(old(u).units()) && old(u).inv(),
        ensures
            final(self).right(*final(s), run) && final(s).inv() && evictions_recorded_since(
                *final(self),
                *old(self),
                *old(s),
                *final(s),
                old(u).units(),
                final(u).units(),
            ),
            final(self).states_kept(final(u).units()) && final(u).inv(),
            final(places).inv() && same_copies(*final(places), *old(places)) && p.is_well_formed()
                && p.windows@.len() == 0,
    {
        proof {
            reveal(crate::session::control::marks::marks_subset);
        }
        let ghost (was, first, first_u, had) = (*self, *s, u.units(), *places);
        proof {
            was.lemma_some(first, run);
            lemma_nothing_left(MarksKept::Whole(was), first, first_u);
            reveal(same_copies);
        }
        self.reclaim_host_places(places);
        proof {
            self.lemma_quiet(&was, first, run);
            lemma_quiet_left(was, was, *self, first, first, first_u, first_u);
        }
        let mut p = Piece::none();
        let (mut last, mut beside): (usize, bool) = (0, false);
        while p.device_pages.len() < most
            invariant
                self.right(*s, run) && s.inv() && places.inv() && same_copies(*places, had)
                    && p.is_well_formed() && p.windows@.len() == 0,
                self.states_kept(u.units()) && u.inv(),
                evictions_recorded_since(*self, was, first, *s, first_u, u.units()) && forall|
                    p: u32,
                | #[trigger]
                    ends.requires((p,)),
            decreases most - p.device_pages@.len(),
        {
            proof {
                reveal(crate::session::control::marks::marks_subset);
            }
            let ghost mid = *self;
            let next = self.next_out(s, Ghost(run));
            proof {
                lemma_quiet_left(was, mid, *self, first, *s, first_u, u.units());
            }
            let n = p.device_pages.len();
            // Idle token sequences go first. If none can, take one that is still in use, for a
            // model with a window: the pages before the end of its prompt, and no others. The
            // earlier pages are safe on the GPU while the token sequence is in use, and their
            // copies would only fill the host's memory.
            let ghost rested = *self;
            proof {
                rested.lemma_right_inv(*s, run);
                rested.lemma_quiet_on(&rested, &rested);
            }
            let mut next = next;
            if next.is_none() && self.full_stores() < s.stores() {
                next = self.next_beside_a_reader(s, false, &ends, Ghost(run));
                beside = next.is_some();
            }
            proof {
                lemma_quiet_left(was, rested, *self, first, *s, first_u, u.units());
            }
            let Some(g) = next else {
                break;
            };
            // One offload is about one token sequence, from a page back to those before it. Another
            // token sequence gets an offload of its own, and keeps its place in the queue.
            if beside && n > 0 && g.place.saturating_add(1) != last {
                break;
            }
            last = g.place;
            // Its state may be gone by now. Then the page is offloaded alone, and no request can
            // resume directly after it.
            let with = g.recurrent_state && u.is_state_offered(g.mark_id.step) && (!g.if_free
                || places.free_count(places.states()) > 0);
            // A state that a record in flight uses is offloaded after that record ends, together
            // with its page.
            if with && !u.is_state_rested(g.mark_id.step) {
                break;
            }
            // A second state is left to the next offload, together with its page. And the pools are
            // asked for nothing that they could refuse.

            let fits = !has_it(p.device_pages.as_slice(), g.device_page) && (
            p.recurrent_state.is_none() || !with);
            let room = fits && self.room_on(
                s,
                u,
                places,
                (PAGE, n + 1),
                Ghost((was, first, first_u)),
                Ghost(run),
            ) && (!with || self.room_on(
                s,
                u,
                places,
                (places.states(), 1),
                Ghost((was, first, first_u)),
                Ghost(run),
            ));
            // The page has to wait if its place becomes free after a copy in flight, or if the
            // token sequence whose places are next to be freed is being restored and frees them
            // then.
            let restores_now = self.next_evicted_is_awaited(places) || places.lacks(PAGE, n + 1)
                == 0 && (!with || places.lacks(places.states(), 1) == 0);
            proof {
                reveal(same_copies);
            }
            if !room {
                // `full` also holds if every place for a state has the only copy for a request that
                // is idle on the GPU. Then nothing is offloaded until the GPU runs out of pages and
                // the longest idle token sequence is evicted from it completely.
                p.full = n == 0 && !restores_now;
                break;
            }
            let ghost mid = *self;
            self.start_offload(g.mark_id, with);
            proof {
                self.lemma_quiet(&mid, *s, run);
                lemma_quiet_left(was, mid, *self, first, *s, first_u, u.units());
            }
            if with {
                p.recurrent_state = Some(g.mark_id.step);
                p.state_after = n;
            }
            let ghost pages = p.device_pages@;
            p.marks.push(g.mark_id);
            p.device_pages.push(g.device_page);
            proof {
                assert forall|i: int, j: int|
                    0 <= i < j < p.device_pages@.len() implies p.device_pages@[i]
                    != p.device_pages@[j] by {
                    assert(p.device_pages@[i] == pages[i]);
                }
            }
        }
        p
    }

    /// `PrefixCacheCoordinator::make_host_room`, as one of several calls since `from`.
    fn room_on(
        &mut self,
        s: &mut Stores,
        u: &mut StateUnits,
        places: &mut HostCachePools,
        want: (usize, usize),
        Ghost(from): Ghost<(Self, Stores, Option<RecurrentStatePool>)>,
        Ghost(run): Ghost<Loc>,
    ) -> (ok: bool)
        requires
            old(self).right(*old(s), run) && old(s).inv() && old(places).inv()
                && evictions_recorded_since(
                *old(self),
                from.0,
                from.1,
                *old(s),
                from.2,
                old(u).units(),
            ),
            old(self).states_kept(old(u).units()) && old(u).inv(),
        ensures
            final(self).right(*final(s), run) && final(s).inv() && evictions_recorded_since(
                *final(self),
                from.0,
                from.1,
                *final(s),
                from.2,
                final(u).units(),
            ),
            final(self).states_kept(final(u).units()) && final(u).inv(),
            final(places).inv() && same_copies(*final(places), *old(places)),
    {
        proof {
            reveal(crate::session::control::marks::marks_subset);
        }
        let ghost (was, first, first_u) = from;
        let ghost (mid, t, tu) = (*self, *s, u.units());
        let (kind, n) = want;
        let ok = self.make_host_room(places, s, u, kind, n, Ghost(run));
        proof {
            lemma_left_on(was, mid, *self, (first, first_u), (t, tu), (*s, u.units()));
            reveal(marks_only_removed);
        }
        ok
    }

    /// Flags for the cache's pages that a request for `text` would reuse, since evicting them would
    /// only mean restoring them again. They are the pages of the way that the request reaches, and
    /// not a sibling's with the same tokens.
    fn flag_reused_pages(
        &mut self,
        units: &StateUnits,
        text: &[u8],
        upto: usize,
        now: u64,
    ) -> (stay: Vec<bool>)
        requires
            old(self).cache.inv() && units.inv() && old(self).cache.stores_per_mark() == 1 && upto
                <= text@.len(),
        ensures
            final(self).same_coordinator_state(old(self)),
    {
        let ghost was = *self;
        let r = self.reaches(units, text, upto, now);
        proof {
            self.cache.lemma_same(&was.cache);
        }
        let mut list: Vec<u32> = Vec::new();
        let mut stay: Vec<bool> = Vec::new();
        self.cache.device_pages_on_way(&r, Ghost(text@), &mut list);
        let mut i: usize = 0;
        while i < list.len()
            decreases list@.len() - i,
        {
            mark(&mut stay, list[i]);
            i += 1;
        }
        stay
    }

    /// **Makes room on the GPU for `want` pages.** Pages that are in the host cache too are evicted
    /// first, since nothing is lost with them. A token sequence without a copy is dropped only if
    /// no offload helps: none is in flight (`copies`), and none can start, because the host's
    /// memory is full or every token sequence has a copy. `own`: a token sequence whose pages stay.
    pub(super) fn makes_room(
        &mut self,
        s: &mut Stores,
        u: &mut StateUnits,
        want: usize,
        own: (Option<(&[u8], usize)>, u64),
        copies: OutCopies,
        Ghost(run): Ghost<Loc>,
    )
        requires
            old(self).right(*old(s), run) && old(s).inv() && old(self).cache().stores_per_mark()
                == 1,
            old(self).states_kept(old(u).units()) && old(u).inv(),
        ensures
            final(self).right(*final(s), run) && final(s).inv() && evictions_recorded_since(
                *final(self),
                *old(self),
                *old(s),
                *final(s),
                old(u).units(),
                final(u).units(),
            ),
            final(self).states_kept(final(u).units()) && final(u).inv(),
    {
        proof {
            reveal(crate::session::control::marks::marks_subset);
        }
        let ghost (was, first, first_u) = (*self, *s, u.units());
        proof {
            was.lemma_some(first, run);
            lemma_nothing_left(MarksKept::Whole(was), first, first_u);
        }
        if s.lacks(PAGE, PAGE + 1, want) == 0 {
            return;
        }
        let mut stay: Vec<bool> = Vec::new();
        let (own, now) = own;
        if let Some((text, upto)) = own {
            if upto <= text.len() {
                stay = self.flag_reused_pages(u, text, upto, now);
                proof {
                    self.lemma_quiet(&was, first, run);
                    lemma_quiet_left(was, was, *self, first, first, first_u, first_u);
                }
            }
        }
        let ghost mid = *self;
        self.evict_until_free(s, u, want, stay.as_slice(), true, Ghost(run));
        proof {
            lemma_left_on(was, mid, *self, (first, first_u), (first, first_u), (*s, u.units()));
            reveal(marks_only_removed);
        }
        if matches!(copies, OutCopies::InFlight) || s.lacks(PAGE, PAGE + 1, want) == 0 {
            return;
        }
        let ghost (mid, t, tu) = (*self, *s, u.units());
        // Every page that is also in the host cache and can be evicted is evicted by now. A page
        // still counted there precedes a last page without a copy, so offloading that last page
        // makes room without a loss. That holds too if a batch in flight may still write that page:
        // its offload starts once the batch is over.
        let goes = matches!(copies, OutCopies::MayGo);
        let can = goes && self.next_without_copy(s, true, Ghost(run)).is_some();
        proof {
            if goes {
                lemma_quiet_left(was, mid, *self, first, *s, first_u, u.units());
            }
        }
        if can {
            return;
        }
        let ghost mid = *self;
        self.evict_until_free(s, u, want, stay.as_slice(), false, Ghost(run));
        proof {
            lemma_left_on(was, mid, *self, (first, first_u), (t, tu), (*s, u.units()));
        }
    }

    /// The offload of the mark starts. `recurrent_state`: together with its state
    /// ([`TieredMarks::start_offload`]).
    fn start_offload(&mut self, of: MarkId, recurrent_state: bool)
        requires
            old(self).cache.inv(),
        ensures
            final(self).same_coordinator_state(old(self)) && final(self).cache.inv(),
    {
        let ghost was = *self;
        self.cache.start_offload(of, recurrent_state);
        proof {
            self.cache.lemma_same(&was.cache);
        }
    }

    /// How much of `text` a request can reuse if steps read a store through a window of `back`
    /// pages ([`TieredMarks::reach_window`]). `here` tells for a mark, by its page, whether its
    /// page of that store is on the GPU.
    pub(super) fn reaches_window<F: Fn(u32) -> bool>(
        &mut self,
        text: &[u8],
        upto: usize,
        now: u64,
        back: usize,
        here: F,
    ) -> (r: ReusablePrefix<C::Place>)
        requires
            old(self).cache.inv() && upto <= text@.len() && 0 < back && forall|p: u32| #[trigger]
                here.requires((p,)),
        ensures
            final(self).same_coordinator_state(old(self)) && final(self).cache.inv()
                && final(self).cache().reached(&r, text@),
            r.device_pages <= r.pages && r.pages * final(self).cache().page_token_bytes() <= upto
                && r.missing@.len() == r.pages - r.device_pages && r.longest_match_bytes <= upto,
            final(self).cache().has_host_cache() ==> final(self).cache().leads(&r, text@)
                && final(self).cache().leads_behind(&r, back as int),
            final(self).cache().has_host_cache() && r.window.device_page_count > 0 ==> (
            r.last_device_page matches Some(p) && r.window.from + r.window.device_page_count
                <= r.device_pages && forall|k: int|
                r.window.from <= k < r.window.from + r.window.device_page_count ==> here.ensures(
                    (#[trigger] way_to(final(self).cache().marks_by_page(), p as int)[k] as u32,),
                    true,
                )),
    {
        let ghost was = *self;
        let r = self.cache.reach_window(text, upto, now, back, here);
        proof {
            self.cache.lemma_same(&was.cache);
        }
        r
    }

    /// The token sequence with page `end` is idle ([`TieredMarks::window_passed`]).
    pub(super) fn window_passed<F: Fn(u32) -> LaterReader>(
        &mut self,
        end: u32,
        back: usize,
        begins: F,
    )
        requires
            old(self).cache.inv() && forall|p: u32| #[trigger] begins.requires((p,)),
        ensures
            final(self).same_coordinator_state(old(self)) && final(self).cache.inv(),
    {
        let ghost was = *self;
        self.cache.window_passed(end, back, begins);
        proof {
            self.cache.lemma_same(&was.cache);
        }
    }

    /// Frees the place of one windowed page in the host's memory ([`TieredMarks::window_gives`]).
    /// `ends`: whether a page of the GPU is before the end of the last prompt of its token
    /// sequence, and a request holds it, so its answer is being written. Only those are passed
    /// over. Once the token sequence is idle they give up their places by their age, which counts
    /// from then ([`TieredMarks::window_passed`]): of an idle conversation the end of its answer is
    /// needed as much, and the ends of conversations that are over would fill the host's memory.
    /// Pages before the ends of earlier prompts are not asked for.
    pub(super) fn window_gives<F: Fn(u32) -> bool>(&mut self, ends: F) -> (ok: bool)
        requires
            old(self).cache.inv() && forall|p: u32| #[trigger] ends.requires((p,)),
        ensures
            final(self).same_coordinator_state(old(self)) && final(self).cache.inv(),
    {
        let ghost was = *self;
        let ok = self.cache.window_gives(ends);
        proof {
            self.cache.lemma_same(&was.cache);
        }
        ok
    }

    /// The mark is to be offloaded again: its offload did not start, or failed.
    pub(super) fn retry_mark_offload(&mut self, of: MarkId)
        requires
            old(self).cache.inv(),
        ensures
            final(self).same_coordinator_state(old(self)) && final(self).cache.inv(),
    {
        let ghost was = *self;
        self.cache.retry_mark_offload(of);
        proof {
            self.cache.lemma_same(&was.cache);
        }
    }

    /// A request will continue from the mark ([`TieredMarks::is_wanted`]).
    pub(super) fn is_wanted(&mut self, of: MarkId, restores_now: bool)
        requires
            old(self).cache.inv(),
        ensures
            final(self).same_coordinator_state(old(self)) && final(self).cache.inv(),
    {
        let ghost was = *self;
        self.cache.is_wanted(of, restores_now);
        proof {
            self.cache.lemma_same(&was.cache);
        }
    }

    /// Records that the mark is also at `at`, if the mark still exists
    /// ([`TieredMarks::record_offloaded`]).
    pub(super) fn record_offloaded(&mut self, of: MarkId, at: HostCachePlaces) -> (ok: bool)
        requires
            old(self).cache.inv(),
        ensures
            final(self).same_coordinator_state(old(self)) && final(self).cache.inv(),
    {
        let ghost was = *self;
        let ok = self.cache.record_offloaded(of, at);
        proof {
            self.cache.lemma_same(&was.cache);
        }
        ok
    }

    /// Returns the places of the marks that left the host's memory to the pools. They are reused
    /// once no copy reads them.
    pub(super) fn reclaim_host_places(&mut self, places: &mut HostCachePools)
        requires
            old(self).cache.inv() && old(places).inv(),
        ensures
            final(self).same_coordinator_state(old(self)) && final(self).cache.inv(),
            final(places).inv() && same_copies(*final(places), *old(places)),
    {
        let ghost (was, had) = (*self, *places);
        proof {
            reveal(same_copies);
            self.lemma_quiet_on(self, self);
        }
        let mut left = self.cache.host_evictions_len();
        while left > 0
            invariant
                self.same_coordinator_state(&was) && was.cache.inv() && self.cache.inv()
                    && places.inv() && same_copies(*places, had),
            decreases left,
        {
            left -= 1;
            let ghost mid = *self;
            let Some(at) = self.cache.next_host_eviction() else {
                proof {
                    self.cache.lemma_same(&mid.cache);
                    self.lemma_quiet_on(&mid, &was);
                }
                break;
            };
            proof {
                self.cache.lemma_same(&mid.cache);
                self.lemma_quiet_on(&mid, &was);
                reveal(same_copies);
            }
            if at.page != u32::MAX {
                lets_go(places, PAGE, at.page);
            }
            if let Some(p) = at.recurrent_state {
                lets_go(places, places.states(), p);
            }
            if let Some(p) = at.window {
                // The first store after those that keep every page.
                lets_go(places, self.full_store_count, p);
            }
        }
    }

    /// Frees places of states that the order ranks below every mark, until `n` are free or will be,
    /// or none is left.
    fn states_give(&mut self, places: &mut HostCachePools, n: usize)
        requires
            old(self).cache.inv() && old(places).inv(),
        ensures
            final(self).same_coordinator_state(old(self)) && final(self).cache.inv(),
            final(places).inv() && same_copies(*final(places), *old(places)),
    {
        let ghost (was, had) = (*self, *places);
        proof {
            reveal(same_copies);
            self.lemma_quiet_on(self, self);
        }
        let mut left = places.lacks(places.states(), n);
        while left > 0 && places.lacks(places.states(), n) > 0
            invariant
                self.same_coordinator_state(&was) && was.cache.inv() && self.cache.inv()
                    && places.inv() && same_copies(*places, had),
            decreases left,
        {
            left -= 1;
            let ghost mid = *self;
            let ok = self.cache.state_gives();
            proof {
                self.cache.lemma_same(&mid.cache);
                self.lemma_quiet_on(&mid, &was);
            }
            if !ok {
                break;
            }
            let ghost (gave, there) = (*self, *places);
            self.reclaim_host_places(places);
            proof {
                self.lemma_quiet_on(&gave, &was);
                reveal(same_copies);
            }
        }
    }

    /// Whether the token sequence whose places in the host's memory are next to be freed is being
    /// restored. Then no other should be freed: the places would be free only after that copy, and
    /// by then this token sequence's own copies can be freed without a loss, while another one
    /// would have lost its end.
    fn next_evicted_is_awaited(&self, places: &HostCachePools) -> (b: bool) {
        places.has_open_copy() && self.cache.next_removal_is_awaited()
    }

    /// **Whether `n` places in the host cache of kind `kind` are free.** To make room, marks are
    /// evicted from the host cache, the one that left the GPU longest ago first. For a token
    /// sequence that was restored, only its copies are freed, all at once. Otherwise one mark is
    /// evicted for each missing place and no more: a place that a restore still reads becomes free
    /// only after that copy, and until then no other mark should be evicted for it. If a place for
    /// a state is missing, marks are evicted until one of them had a state, since a request cannot
    /// resume from a token sequence that lost its last state.
    pub(super) fn make_host_room(
        &mut self,
        places: &mut HostCachePools,
        s: &mut Stores,
        u: &mut StateUnits,
        kind: usize,
        n: usize,
        Ghost(run): Ghost<Loc>,
    ) -> (ok: bool)
        requires
            old(self).right(*old(s), run) && old(s).inv() && old(places).inv(),
            old(self).states_kept(old(u).units()) && old(u).inv(),
        ensures
            final(self).right(*final(s), run) && final(s).inv() && evictions_recorded_since(
                *final(self),
                *old(self),
                *old(s),
                *final(s),
                old(u).units(),
                final(u).units(),
            ),
            final(self).states_kept(final(u).units()) && final(u).inv(),
            final(places).inv() && same_copies(*final(places), *old(places)),
    {
        proof {
            reveal(crate::session::control::marks::marks_subset);
        }
        let ghost (was, first, first_u, had) = (*self, *s, u.units(), *places);
        proof {
            reveal(same_copies);
            was.lemma_some(first, run);
            lemma_nothing_left(MarksKept::Whole(was), first, first_u);
        }
        if u.keeps_states() && kind == places.states() {
            self.states_give(places, n);
            proof {
                self.lemma_quiet(&was, *s, run);
                lemma_quiet_left(was, was, *self, first, *s, first_u, u.units());
            }
        }
        // A token sequence on the GPU may have nothing to free. Then the next one is asked, each at
        // most once.

        let mut left = self.cache.max_evictable_marks();
        while left > 0 && places.lacks(kind, n) > 0
            invariant
                self.right(*s, run) && s.inv() && places.inv() && same_copies(*places, had),
                self.states_kept(u.units()) && u.inv(),
                evictions_recorded_since(*self, was, first, *s, first_u, u.units()),
            decreases left,
        {
            proof {
                reveal(crate::session::control::marks::marks_subset);
            }
            if !self.cache.can_offload() || self.next_evicted_is_awaited(places) {
                break;
            }
            left -= 1;
            let ghost (mid, t, tu) = (*self, *s, u.units());
            let pool: &StateUnits = u;
            let ok = self.cache.make_host_cache_room(
                |step: u64| -> (b: bool)
                    requires
                        pool.inv(),
                    { pool.is_state_offered(step) },
            );
            self.apply_evictions_since(s, u, Ghost(mid), Ghost(run));
            proof {
                lemma_left_on(was, mid, *self, (first, first_u), (t, tu), (*s, u.units()));
            }
            let ghost (sent, there) = (*self, *places);
            self.reclaim_host_places(places);
            proof {
                self.lemma_quiet(&sent, *s, run);
                lemma_quiet_left(was, sent, *self, first, *s, first_u, u.units());
                reveal(same_copies);
            }
            if !ok {
                break;
            }
        }
        places.free_count(kind) >= n
    }

    /// `PrefixCacheCoordinator::apply_evictions`, after marks were removed from the tree of `mid`.
    fn apply_evictions_since(
        &mut self,
        s: &mut Stores,
        u: &mut StateUnits,
        Ghost(mid): Ghost<Self>,
        Ghost(run): Ghost<Loc>,
    )
        requires
            mid.right(*old(s), run) && old(s).inv() && *old(self) == (PrefixCacheCoordinator {
                cache: old(self).cache,
                ..mid
            }) && old(self).cache.marks_removed_from(&mid.cache),
            mid.states_kept(old(u).units()) && old(u).inv(),
        ensures
            final(self).right(*final(s), run) && final(s).inv() && evictions_recorded_since(
                *final(self),
                mid,
                *old(s),
                *final(s),
                old(u).units(),
                final(u).units(),
            ),
            final(self).states_kept(final(u).units()) && final(u).inv(),
    {
        proof {
            reveal(crate::session::control::marks::marks_subset);
        }
        let ghost cut = *self;
        proof {
            mid.lemma_some(*s, run);
            self.cache.lemma_left(&mid.cache);
        }
        self.apply_evictions(s, u, Ghost(mid.cache), Ghost(run));
        proof {
            reveal(marks_only_removed);
            reveal(others_stay);
            reveal(kept_less);
            assert(cut.keeps_hits(&mid));
            assert(self.keeps_hits(&cut));
            self.lemma_hits_kept(&cut, &mid);
        }
    }

    /// **Evicts pages from the GPU until `want` are free, or will be**, the longest unused first,
    /// one leaf per round. It never evicts a page that a request slot reads or that `stay` flags.
    /// `copied`: only pages that are in the host cache too.
    pub(super) fn evict_until_free(
        &mut self,
        s: &mut Stores,
        u: &mut StateUnits,
        want: usize,
        stay: &[bool],
        copied: bool,
        Ghost(run): Ghost<Loc>,
    )
        requires
            old(self).right(*old(s), run) && old(s).inv(),
            old(self).states_kept(old(u).units()) && old(u).inv(),
        ensures
            final(self).right(*final(s), run) && final(s).inv() && evictions_recorded_since(
                *final(self),
                *old(self),
                *old(s),
                *final(s),
                old(u).units(),
                final(u).units(),
            ),
            final(self).states_kept(final(u).units()) && final(u).inv(),
    {
        proof {
            reveal(crate::session::control::marks::marks_subset);
        }
        let ghost (was, first, first_u) = (*self, *s, u.units());
        proof {
            was.lemma_some(first, run);
            lemma_nothing_left(MarksKept::Whole(was), first, first_u);
        }
        let mut round: usize = 0;
        while round < want && s.lacks(PAGE, PAGE + 1, want) > 0
            invariant
                self.right(*s, run) && s.inv() && was == *old(self) && first == *old(s) && first_u
                    == old(u).units(),
                self.states_kept(u.units()) && u.inv(),
                evictions_recorded_since(*self, was, first, *s, first_u, u.units()),
            decreases want - round,
        {
            proof {
                reveal(crate::session::control::marks::marks_subset);
            }
            round += 1;
            let ghost (mid, t, tu) = (*self, *s, u.units());
            let pool: &Stores = s;
            proof {
                reveal(pools_right);
                assert(maps(mid.cache)[0] == mid.cache.cached(0));
                assert forall|p: int| #[trigger] mid.cache.cached(0).contains_key(p) implies p
                    < pool.store(0).pool().pages() by {
                    assert(pool_right(pool.store(0).pool(), maps(mid.cache)[0]));
                    reveal(pool_right);
                }
            }
            let ok = if copied {
                self.cache.evict_offloaded_page(
                    |p: u32| -> (b: bool)
                        requires
                            p < pool.store(0).pool().pages(),
                        { pool.only_cache_holds_page(PAGE, p) && !is_marked(stay, p) },
                )
            } else {
                self.cache.evict(
                    |p: u32| -> (b: bool)
                        requires
                            p < pool.store(0).pool().pages(),
                        { pool.only_cache_holds_page(PAGE, p) && !is_marked(stay, p) },
                )
            };
            if copied && !ok {
                proof {
                    self.lemma_quiet(&mid, *s, run);
                    lemma_quiet_left(was, mid, *self, first, *s, first_u, u.units());
                }
                return;
            }
            self.apply_evictions_since(s, u, Ghost(mid), Ghost(run));
            proof {
                lemma_left_on(was, mid, *self, (first, first_u), (t, tu), (*s, u.units()));
            }
            if !ok {
                return;
            }
        }
    }
}

/// If nothing changed, nothing was removed.
pub(super) proof fn lemma_nothing_left<C: PrefixMarks>(
    f: MarksKept<C>,
    s: Stores,
    u: Option<RecurrentStatePool>,
)
    requires
        s.inv() && 0 < f.prefix_cache().cache().stores_per_mark(),
        u matches Some(x) ==> x.inv(),
    ensures
        marks_only_removed(f, f, s, s) && others_stay(f.prefix_cache(), f.prefix_cache(), s, s)
            && units_stand(u, u, -1) && same_slots(u, u),
{
    reveal(crate::session::control::marks::marks_subset);
    reveal(others_stay);
    lemma_no_eviction_to_record(
        f.prefix_cache().untaken_evicted_marks(),
        f.prefix_cache().cache().cached(0),
        f.prefix_cache().cache().cached(0),
    );
    reveal(kept_less);
    reveal(kept_more);
    reveal(marks_only_removed);
    reveal(fewer);
    lemma_but_itself(s);
    lemma_units_same(u, -1);
    lemma_same_slots_itself(u);
    f.prefix_cache().lemma_hits_kept(&f.prefix_cache(), &f.prefix_cache());
}

/// `evictions_recorded_since` is transitive.
proof fn lemma_left_on<C: PrefixMarks>(
    f: PrefixCacheCoordinator<TieredMarks<C>>,
    g: PrefixCacheCoordinator<TieredMarks<C>>,
    h: PrefixCacheCoordinator<TieredMarks<C>>,
    a: (Stores, Option<RecurrentStatePool>),
    b: (Stores, Option<RecurrentStatePool>),
    c: (Stores, Option<RecurrentStatePool>),
)
    requires
        evictions_recorded_since(g, f, a.0, b.0, a.1, b.1) && evictions_recorded_since(
            h,
            g,
            b.0,
            c.0,
            b.1,
            c.1,
        ),
    ensures
        evictions_recorded_since(h, f, a.0, c.0, a.1, c.1),
{
    let (a, au, b, bu, c, cu) = (a.0, a.1, b.0, b.1, c.0, c.1);
    reveal(crate::session::control::marks::marks_subset);
    reveal(kept_less);
    reveal(marks_only_removed);
    reveal(others_stay);
    if f.records_evictions() {
        lemma_recorded_evictions_compose(
            f.untaken_evicted_marks(),
            g.untaken_evicted_marks(),
            h.untaken_evicted_marks(),
            f.cache().cached(0),
            g.cache().cached(0),
            h.cache().cached(0),
        );
    }
    assert(b.count() == a.count()) by {
        reveal(Stores::slots_unchanged_except);
    }
    assert forall|e: int| f.cache().stores_per_mark() <= e < a.count() implies #[trigger] c.store(e)
        == a.store(e) by {
        assert(b.store(e) == a.store(e));
    }
    lemma_but_twice(a, b, c, -1, -1);
    lemma_units_twice(au, bu, cu, -1);
    lemma_same_slots_twice(au, bu, cu);
    h.lemma_hits_kept(&g, &f);
    assert forall|n: int| #[trigger]
        h.cache().marks_by_page().contains_key(n) implies f.cache().marks_by_page().contains_key(n)
        && h.cache().marks_by_page()[n] == f.cache().marks_by_page()[n] by {
        assert(g.cache().marks_by_page().contains_key(n));
    }
}

/// A quiet call afterwards keeps `evictions_recorded_since`.
proof fn lemma_quiet_left<C: PrefixMarks>(
    f: PrefixCacheCoordinator<TieredMarks<C>>,
    g: PrefixCacheCoordinator<TieredMarks<C>>,
    h: PrefixCacheCoordinator<TieredMarks<C>>,
    a: Stores,
    b: Stores,
    au: Option<RecurrentStatePool>,
    bu: Option<RecurrentStatePool>,
)
    requires
        evictions_recorded_since(g, f, a, b, au, bu) && h.same_coordinator_state(&g),
    ensures
        evictions_recorded_since(h, f, a, b, au, bu),
        h.cache().cached(0) == g.cache().cached(0),
{
    reveal(crate::session::control::marks::marks_subset);
    reveal(kept_less);
    reveal(marks_only_removed);
    reveal(others_stay);
    h.cache.lemma_same(&g.cache);
    assert(h.keeps_hits(&g));
    h.lemma_hits_kept(&g, &f);
    // The tree has a store, so its map there is the same.
    assert(h.cache().cached(0) == g.cache().cached(0));
}

} // verus!
#[cfg(test)]
#[path = "transfer_requests_tests.rs"]
pub(super) mod tests;
