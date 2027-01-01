//! **The cache's calls for offloading**, over [`TieredMarks`]: what the next copy takes, and room
//! on the GPU. Like every other call of the cache, they first catch up with the handle and then
//! record the state that they saw. The handle does not depend on where a mark is in the host cache,
//! so reporting that (`Cache::note_host_place_event`) needs no handle.
use super::super::tiered_marks::{TieredMarks, HostPlaceEvent, MarkId};
use super::super::transfer_requests::{OutCopies, Piece};
#[cfg(verus_keep_ghost)]
use super::super::transfer_requests::same_copies;
#[cfg(verus_keep_ghost)]
use super::restore::lemma_windowed_right_after_host_moves;
use super::*;
use coral_memory_pools::host_cache::HostCachePools;

verus! {

/// `cache_right` still holds if only the host's side of the marks changed.
pub(super) proof fn lemma_quiet_right<C: PrefixMarks>(
    h: SeenLast,
    f: PrefixCacheCoordinator<TieredMarks<C>>,
    g: PrefixCacheCoordinator<TieredMarks<C>>,
)
    requires
        cache_right(h, MarksKept::Whole(f)) && g.same_coordinator_state(&f),
    ensures
        cache_right(h, MarksKept::Whole(g)),
{
    reveal(crate::session::control::marks::marks_subset);
    reveal(kept_less);
    reveal(cache_right);
    reveal(PrefixCacheCoordinator::matches_lineage);
    reveal(windowed_pages_right);
    let x = h.pages;
    g.lemma_quiet(&f, x.stores(), h.lineage.name());
    g.lemma_right_inv(x.stores(), h.lineage.name());
    lemma_chains_less(f.cache(), g.cache(), h.lineage);
    lemma_cells_fewer(f.cache(), g.cache(), x, h.lineage.step_graph(), h.lineage.schema());
}

impl<C: PrefixMarks> Cache<TieredMarks<C>> {
    /// `TieredMarks::lossless_eviction_count`.
    pub(in crate::session::control::prefix_cache) fn lossless_eviction_count(&self) -> (n: usize) {
        match &self.prefix_cache {
            MarksKept::Whole(f) => f.lossless_eviction_count(),
            MarksKept::Windowed(w) => w.prefix_cache_ref().lossless_eviction_count(),
        }
    }

    /// `Windowed::copied_window_page_count`. 0: the model has no windowed store.
    pub(in crate::session::control::prefix_cache) fn copied_window_page_count(
        &self,
        Ghost(session): Ghost<SessionName>,
    ) -> (n: usize)
        requires
            self.inv(session),
    {
        proof {
            reveal(cache_right);
        }
        match &self.prefix_cache {
            MarksKept::Whole(_) => 0,
            MarksKept::Windowed(w) => w.copied_window_page_count(
                Ghost(self.there.seen().pages.stores()),
                Ghost(self.there.seen().lineage.name()),
            ),
        }
    }

    /// `keeps_hits` is reflexive.
    pub(in crate::session::control::prefix_cache) proof fn lemma_kept_itself(&self)
        ensures
            self.keeps_hits(self),
    {
        self.prefix_cache.prefix_cache().lemma_hits_kept(
            &self.prefix_cache.prefix_cache(),
            &self.prefix_cache.prefix_cache(),
        );
    }

    /// Records what became of mark `of`, or will (`HostPlaceEvent`). Returns whether the mark was
    /// recorded in the host cache. The caller has seen the end of the copy and answers for what the
    /// copy did.
    pub(in crate::session::control::prefix_cache) fn note_host_place_event(
        &mut self,
        of: MarkId,
        news: HostPlaceEvent,
        Ghost(session): Ghost<SessionName>,
    ) -> (ok: bool)
        requires
            old(self).inv(session),
        ensures
            final(self).inv(session) && final(self).keeps_hits(old(self)),
    {
        let ghost was = *self;
        let ok = match &mut self.prefix_cache {
            MarksKept::Whole(f) => {
                let ghost had = *f;
                proof {
                    reveal(cache_right);
                    had.lemma_right_inv(
                        was.there.seen().pages.stores(),
                        was.there.seen().lineage.name(),
                    );
                }
                let ok = match news {
                    HostPlaceEvent::Offloaded(at) => f.record_offloaded(of, at),
                    HostPlaceEvent::OffloadFailed => {
                        f.retry_mark_offload(of);
                        false
                    },
                    HostPlaceEvent::IsWanted { restores_now } => {
                        f.is_wanted(of, restores_now);
                        false
                    },
                };
                proof {
                    lemma_quiet_right(was.there.seen(), had, *f);
                    f.lemma_quiet(
                        &had,
                        was.there.seen().pages.stores(),
                        was.there.seen().lineage.name(),
                    );
                }
                ok
            },
            MarksKept::Windowed(w) => {
                let ghost had = *w;
                proof {
                    reveal(cache_right);
                }
                let ok = w.note_host_place_event(
                    of,
                    news,
                    Ghost(was.there.seen().pages.stores()),
                    Ghost(was.there.seen().lineage.name()),
                );
                proof {
                    lemma_windowed_right_after_host_moves(was.there.seen(), had, *w);
                    w.lemma_quiet(
                        &had,
                        was.there.seen().pages.stores(),
                        was.there.seen().lineage.name(),
                    );
                }
                ok
            },
        };
        proof {
            was.prefix_cache.prefix_cache().lemma_hits_kept(
                &was.prefix_cache.prefix_cache(),
                &was.prefix_cache.prefix_cache(),
            );
        }
        ok
    }
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// **What the next offload takes** (`PrefixCacheCoordinator::next_piece`).
    pub(in crate::session::control::prefix_cache) fn cache_piece<C: PrefixMarks>(
        &mut self,
        f: &mut Cache<TieredMarks<C>>,
        places: &mut HostCachePools,
        most: usize,
    ) -> (p: Piece)
        requires
            old(self).inv() && old(f).inv(old(self).name()) && old(places).inv(),
        ensures
            final(self).only_pages(*old(self)) && final(f).inv(final(self).name())
                && final(f).keeps_hits(old(f)),
            final(places).inv() && same_copies(*final(places), *old(places)) && p.is_well_formed()
                && final(f).windowed_pages_owned(p),
    {
        proof {
            reveal(crate::session::control::marks::marks_subset);
        }
        proof {
            reveal(kept_less);
            reveal(kept_more);
        }
        proof {
            reveal(PrefixCacheCoordinator::matches_lineage);
        }
        let ghost (was, prefix_cache, run, had) = (
            *self,
            f.prefix_cache,
            self.steps.name(),
            *places,
        );
        proof {
            self.lemma_catch_up(f);
            reveal(marks_only_removed);
            reveal(cache_right);
            reveal(same_copies);
            was.lemma_pages();
            was.pages.lemma_parts();
        }
        let x = &mut self.pages;
        let ghost before = *x;
        proof {
            before.lemma_units_ready();
            lemma_units_same(before.units(), -1);
            coral_memory_pools::request_slots::lemma_same_slots_itself(before.units());
        }
        let (lent, units) = x.lend_both();
        let p = match &mut f.prefix_cache {
            MarksKept::Whole(s) => s.next_piece(
                lent,
                units,
                places,
                most,
                |_p: u32| -> (b: bool) { false },
                Ghost(run),
            ),
            MarksKept::Windowed(w) => w.next_piece(lent, places, most, Ghost(run)),
        };
        proof {
            x.lemma_lent_both(before);
            self.lemma_cache_moved(was);
            lemma_cache_less(was, *self, prefix_cache, f.prefix_cache);
        }
        self.seen.see(&mut f.there, Ghost(was.now()), Ghost(self.steps), Ghost(self.pages));
        p
    }

    /// **Makes room on the device for `want.0` pages, and for `want.1` windowed pages**
    /// (`PrefixCacheCoordinator::makes_room`, `Windowed::makes_room`). Returns how many were
    /// evicted, and how many are free or will be, first in the stores that keep every page and then
    /// in the windowed one. The first of these is 0 if the windowed store has too few for the token
    /// sequence `own`, since a request that waits needs pages of both. For a model without a
    /// windowed store its number is `usize::MAX`.
    pub(in crate::session::control::prefix_cache) fn cache_make_device_room<C: PrefixMarks>(
        &mut self,
        f: &mut Cache<TieredMarks<C>>,
        want: (usize, usize),
        own: Option<(&[u8], usize)>,
        now: u64,
        copies: OutCopies,
    ) -> (n: (usize, (usize, usize)))
        requires
            old(self).inv() && old(f).inv(old(self).name()),
        ensures
            final(self).only_pages(*old(self)) && final(f).inv(final(self).name())
                && final(f).keeps_hits(old(f)),
    {
        proof {
            reveal(crate::session::control::marks::marks_subset);
        }
        proof {
            reveal(kept_less);
            reveal(kept_more);
        }
        proof {
            reveal(PrefixCacheCoordinator::matches_lineage);
        }
        let ghost (was, prefix_cache, run) = (*self, f.prefix_cache, self.steps.name());
        proof {
            self.lemma_catch_up(f);
            reveal(marks_only_removed);
            reveal(cache_right);
            was.lemma_pages();
            was.pages.lemma_parts();
        }
        let x = &mut self.pages;
        let ghost before = *x;
        proof {
            before.lemma_units_ready();
            lemma_units_same(before.units(), -1);
            coral_memory_pools::request_slots::lemma_same_slots_itself(before.units());
        }
        let (lent, units) = x.lend_both();
        proof {
            f.prefix_cache.lemma_right(*lent, run);
        }
        let had = f.prefix_cache.short_of_all(lent);
        match &mut f.prefix_cache {
            MarksKept::Whole(s) => s.makes_room(
                lent,
                units,
                want.0,
                (own, now),
                copies,
                Ghost(run),
            ),
            MarksKept::Windowed(w) => w.makes_room(lent, want, own, now, copies, Ghost(run)),
        }
        proof {
            f.prefix_cache.lemma_right(*lent, run);
        }
        let has = f.prefix_cache.short_of_all(lent);
        let reads = match &f.prefix_cache {
            MarksKept::Whole(_) => 0,
            MarksKept::Windowed(w) => {
                proof {
                    w.prefix_cache().lemma_some(*lent, run);
                }
                w.window_want(own)
            },
        };
        proof {
            x.lemma_lent_both(before);
            self.lemma_cache_moved(was);
            lemma_cache_less(was, *self, prefix_cache, f.prefix_cache);
        }
        self.seen.see(&mut f.there, Ghost(was.now()), Ghost(self.steps), Ghost(self.pages));
        let (whole, near) = (usize::MAX - has.0, usize::MAX - has.1);
        (
            had.0.saturating_sub(has.0).saturating_add(had.1.saturating_sub(has.1)),
            (
                if near < reads {
                    0
                } else {
                    whole
                },
                near,
            ),
        )
    }
}

} // verus!
