//! **What the session asks its cache about offloads**, like `asks.rs` for all else: the hits of the
//! requests that wait stay valid.
use super::super::tiered_marks::{HostOnlyMark, TieredMarks, HostPlaceEvent, MarkId};
use super::super::transfer_requests::{OutCopies, Piece};
#[cfg(verus_keep_ghost)]
use super::super::transfer_requests::same_copies;
use super::*;
use coral_memory_pools::host_cache::HostCachePools;

verus! {

impl<C: PrefixMarks> SessionPrefixCache<TieredMarks<C>> {
    /// `Cache::lossless_eviction_count`.
    pub(in crate::session::control::prefix_cache) fn lossless_eviction_count(&self) -> (n: usize) {
        self.cache.lossless_eviction_count()
    }

    /// `Cache::note_host_place_event`.
    pub(in crate::session::control::prefix_cache) fn note_host_place_event(
        &mut self,
        of: MarkId,
        news: HostPlaceEvent,
        Ghost(session): Ghost<SessionName>,
    ) -> (ok: bool)
        requires
            old(self).inv(session),
        ensures
            final(self).inv(session),
    {
        let ghost was = *self;
        let ok = self.cache.note_host_place_event(of, news, Ghost(session));
        proof {
            self.lemma_hits_stay(&was);
        }
        ok
    }

    /// **A request will continue from the marks `of` once they are restored.** `of` begins with the
    /// first page. Other token sequences are evicted from the host's memory before them.
    /// `restores_now`: the request has its request slot, and the restore starts at once. The marks
    /// are reported from the last to the first, so that the end is still evicted before the pages
    /// that it follows.
    pub(in crate::session::control::prefix_cache) fn wants(
        &mut self,
        of: &[HostOnlyMark],
        restores_now: bool,
        Ghost(session): Ghost<SessionName>,
    )
        requires
            old(self).inv(session),
        ensures
            final(self).inv(session),
    {
        let mut i: usize = of.len();
        while i > 0
            invariant
                self.inv(session) && i <= of@.len(),
            decreases i,
        {
            i -= 1;
            let _noted = self.note_host_place_event(
                of[i].mark_id,
                HostPlaceEvent::IsWanted { restores_now },
                Ghost(session),
            );
        }
    }
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// **Whether the states that are only on the GPU leave enough room**: the free part of the
    /// places for states has to be as large as the part that `enough` pages are of the GPU's pages.
    /// A state is freed when its unit is needed, whether it was copied or not, so it has to be
    /// copied before that. At least as many places have to be free as the draft tokens of a record
    /// may want, since for these only a state with a copy is freed. `card`: how many last states
    /// can stay while every request slot is taken, the number of pages on the GPU, and that number.
    pub(in crate::session::control::prefix_cache) fn states_fit<C: PrefixMarks>(
        &self,
        a: &SessionPrefixCache<TieredMarks<C>>,
        card: (usize, usize, usize),
        enough: usize,
    ) -> (b: bool)
        requires
            self.inv() && a.inv(self.name()),
    {
        proof {
            self.lemma_pages();
            self.pages.lemma_parts();
        }
        if !self.pages.stores_now().keeps_states() {
            return true;
        }
        let (last, pages, wanted) = card;
        let room = match last.checked_mul(enough) {
            Some(n) if pages > 0 => n / pages,
            _ => last,
        };
        let room = if room < wanted {
            wanted
        } else {
            room
        };
        self.cache_alone(&a.cache, &a.worth).saturating_add(room) <= last
    }

    /// **Whether the windowed store has room without another offload**, if `enough` pages of the
    /// first store are wanted: that many, but at most a fourth of its own pages, are free or can be
    /// freed without a loss. True for a model without such a store.
    pub(in crate::session::control::prefix_cache) fn windows_fit<C: PrefixMarks>(
        &self,
        a: &SessionPrefixCache<TieredMarks<C>>,
        enough: usize,
    ) -> (b: bool)
        requires
            self.inv() && a.inv(self.name()),
    {
        proof {
            self.lemma_pages();
            self.pages.lemma_parts();
        }
        let window = 1;
        if self.pages.stores_here() <= window {
            return true;
        }
        let part = self.pages.stores_now().size(window) / 4;
        let want = if enough < part {
            enough
        } else {
            part
        };
        self.pages.spare(window) >= want || self.pages.has_room_for(
            window,
            a.cache.copied_window_page_count(Ghost(self.name())),
            want,
        )
    }

    /// `EngineHandle::cache_piece`.
    pub(in crate::session::control::prefix_cache) fn ask_piece<C: PrefixMarks>(
        &mut self,
        a: &mut SessionPrefixCache<TieredMarks<C>>,
        places: &mut HostCachePools,
        most: usize,
    ) -> (p: Piece)
        requires
            old(self).inv() && old(a).inv(old(self).name()) && old(places).inv(),
        ensures
            final(self).only_pages(*old(self)) && final(a).inv(final(self).name()),
            final(places).inv() && same_copies(*final(places), *old(places)) && p.is_well_formed()
                && final(a).windowed_pages_owned(p),
    {
        let ghost was = *a;
        let p = self.cache_piece(&mut a.cache, places, most);
        proof {
            a.lemma_hits_stay(&was);
        }
        p
    }

    /// `EngineHandle::cache_make_device_room`.
    pub(in crate::session::control::prefix_cache) fn ask_device_room<C: PrefixMarks>(
        &mut self,
        a: &mut SessionPrefixCache<TieredMarks<C>>,
        want: (usize, usize),
        own: Option<(&[u8], usize)>,
        copies: OutCopies,
    ) -> (n: (usize, (usize, usize)))
        requires
            old(self).inv() && old(a).inv(old(self).name()),
        ensures
            final(self).only_pages(*old(self)) && final(a).inv(final(self).name()),
    {
        let ghost was = *a;
        let now = a.now;
        let n = self.cache_make_device_room(&mut a.cache, want, own, now, copies);
        proof {
            a.lemma_hits_stay(&was);
        }
        n
    }
}

} // verus!
