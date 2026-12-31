//! **The ends of copies**: what changes when the end of a copy was seen
//! ([`EngineHandle::observe_transfer_end`]), when a request has all that it lacked
//! ([`EngineHandle::cache_restored_prefixes`]), and what becomes of a restore that no request wants
//! any more ([`EngineHandle::cancel_restore`]).
#[cfg(verus_keep_ghost)]
use super::super::super::full;
use super::*;
use vstd::slice::slice_subrange;

verus! {

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// **The host has seen the end of copy `copy`.** `good`: its result counts. The caller states
    /// both, from the ends that the path has seen and the record's result. The copy does not hold
    /// its places any longer. `seen`: how many records were taken in. An offload consists of
    /// several records: until its last one was taken in, nothing is reported and no place is reused
    /// (`HostCache::pending_offload`).
    ///
    /// **What this copy held is released, and what the other copies hold stays held**
    /// (`RequestSlotPages::copy_holds`).
    pub fn observe_transfer_end<C: PrefixMarks>(
        &mut self,
        a: &mut SessionPrefixCache<TieredMarks<C>>,
        f: &mut HostCache,
        copy: u64,
        seen: u64,
        good: bool,
    )
        requires
            old(self).inv() && old(a).inv(old(self).name()) && old(f).inv(),
        ensures
            final(self).only_copy_completed(*old(self), copy) && final(a).inv(final(self).name())
                && final(f).inv() && final(f).same_filled_places(old(f)),
            // For the offload in flight: until all its records were taken in, nothing changes.
            old(f).pending_offload() is Some && (old(f).pending_offload()->0).0 == copy && seen < (
            old(f).pending_offload()->0).1 ==> *final(self) == *old(self)
                && final(f).pending_offload() == old(f).pending_offload(),
            old(f).pending_offload() is Some && (old(f).pending_offload()->0).0 == copy && seen >= (
            old(f).pending_offload()->0).1 ==> final(f).pending_offload() is None,
            old(f).pending_offload() is None || (old(f).pending_offload()->0).0 != copy
                ==> final(f).pending_offload() == old(f).pending_offload(),
    {
        proof {
            self.lemma_only_itself();
            self.lemma_only_copy_completed(*self, copy);
            reveal(HostCache::same_filled_places);
        }
        let out = match &f.out {
            Some(o) => o.0 == copy,
            None => false,
        };
        if out {
            if seen >= f.until {
                self.observe_offload_end(a, f, good);
            }
            return;
        }
        let mut i: usize = 0;
        while i < f.going.len() && f.going[i].copy != copy
            decreases f.going@.len() - i,
        {
            i += 1;
        }
        if i >= f.going.len() {
            return;
        }
        proof {
            lemma_rising_out(f.going@, f.newest, i as int);
        }
        let g = f.going.remove(i);
        let q = g.request_slot;
        f.set_place_read(g.from, false);
        f.frees();
        match self.observe_request_slot_transfer_end(copy, q, good) {
            TransferProgress::Runnable => if let Some(c) = taken(&mut f.rides, q) {
                f.whole.push(c);
            },
            TransferProgress::Vacated => {
                without(&mut f.waits, q);
                without(&mut f.rides, q);
                f.resolved_waits.push((q, false));
            },
            TransferProgress::Unknown | TransferProgress::InProgress => {},
        }
    }

    /// **Inserts the pages of requests whose restore is complete into the prefix cache**
    /// (`EngineHandle::cache_home`), store by store, and then reports that the request may run.
    pub fn cache_restored_prefixes<C: PrefixMarks>(
        &mut self,
        a: &mut SessionPrefixCache<TieredMarks<C>>,
        f: &mut HostCache,
    )
        requires
            old(self).inv() && old(a).inv(old(self).name()) && old(f).inv(),
        ensures
            final(self).only_pages(*old(self)) && final(a).inv(final(self).name()) && final(f).inv()
                && final(f).same_fills(old(f)),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            self.lemma_only_itself();
            reveal(HostCache::same_fills);
        }
        let mut all: Vec<RestoringSlot> = Vec::new();
        core::mem::swap(&mut all, &mut f.whole);
        let mut i: usize = 0;
        while i < all.len()
            invariant
                self.only_pages(*old(self)) && a.inv(self.name()) && f.inv() && f.same_fills(
                    old(f),
                ),
            decreases all@.len() - i,
        {
            proof {
                broadcast use crate::session::control::pass_positions::group_names;

            }
            self.insert_restored(a, all[i].request_slot, all[i].lacks.as_slice());
            f.tells(all[i].request_slot, true);
            proof {
                reveal(HostCache::same_fills);
            }
            i += 1;
        }
    }

    /// Inserts what was restored for request slot `q` into the cache, store by store in the order
    /// of the restore, since a page of a store after the first belongs to a mark that must already
    /// have its page of the first store.
    fn insert_restored<C: PrefixMarks>(
        &mut self,
        a: &mut SessionPrefixCache<TieredMarks<C>>,
        q: usize,
        lacks: &[Lacks],
    )
        requires
            old(self).inv() && old(a).inv(old(self).name()),
        ensures
            final(self).only_pages(*old(self)) && final(a).inv(final(self).name()),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            self.lemma_only_itself();
        }
        let mut i: usize = 0;
        while i < lacks.len()
            invariant
                self.only_pages(*old(self)) && a.inv(self.name()) && i <= lacks@.len(),
            decreases lacks@.len() - i,
        {
            proof {
                broadcast use crate::session::control::pass_positions::group_names;

            }
            let kind = lacks[i].kind;
            let mut to: usize = i + 1;
            while to < lacks.len() && lacks[to].kind == kind
                invariant
                    i < to <= lacks@.len(),
                decreases lacks@.len() - to,
            {
                to += 1;
            }
            self.cache_restored_pages(a, q, kind, slice_subrange(lacks, i, to));
            i = to;
        }
    }

    /// **No request wants what slot `q` waits for any more.** Returns whether a copy is in flight
    /// for it. If so, the slot keeps its places until [`EngineHandle::observe_transfer_end`], and
    /// cannot be emptied before.
    pub fn cancel_restore(&mut self, f: &mut HostCache, q: usize) -> (waits: bool)
        requires
            old(self).inv() && old(f).inv(),
        ensures
            final(self).only_pages(*old(self)) && final(f).inv() && final(f).same_fills(old(f)),
    {
        proof {
            self.lemma_pages();
            self.lemma_only_itself();
            reveal(HostCache::same_fills);
        }
        f.forgets(q);
        let x = &mut self.pages;
        let ghost was = *x;
        let waits = x.gives_up(q);
        proof {
            let now = self.pages;
            old(self).lemma_pages_waited(*self);
            self.seen.lemma_pages_kept(self.steps, was, now);
            full::lemma_same_steps(was, now);
            self.full.lemma_stays(was, now);
            self.recurrent_states.lemma_stay(was, now);
        }
        waits
    }
}

} // verus!
