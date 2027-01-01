//! **What the session asks its prefix cache** ([`SessionPrefixCache`]). The session names a request
//! by its number, and never a page. What the calls beneath (`calls.rs`) need to know is kept or
//! looked up here: what was found for each request (`SessionPrefixCache::hits`), where a request
//! slot's last page is, which page waits first, and what the step at its end took in. So no caller
//! can offer a page with the tokens, the step or the position of another one, and no premise is
//! left to code that is not proved.
use super::super::full::WaitingPage;
use super::super::marks::PrefixMarks;
use super::super::{EngineHandle, SessionName};
use super::calls::Cache;
#[cfg(verus_keep_ghost)]
use super::super::apart_rows::one_size;
#[cfg(verus_keep_ghost)]
use super::calls::waits_first;
use super::worth::StateEviction;
use crate::session::control::marks::states::{LookBack, StateName, StateOrder};
use super::{PrefixHit, ReuseRefused, OfferedPage};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::{cached::CachedPages, request_slots::PageToOffer};
use coral_runtime_session_tables::lineage::StepHandle;
use coral_graph_ir::plugin::op::OpList;
use coral_runtime_plugin::plugin::step_rule::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use super::super::marks::{has_token_ids, PrefixMarkFacts};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::StepFact;
use vstd::prelude::*;

mod restore;
mod copies;
mod run;

verus! {

/// What was found of a request's tokens.
pub struct FoundFor<P> {
    /// The place of the request's root among the steps. A record itself says whose tokens it
    /// continues, so this need not be trusted.
    pub of: (u64, u64),
    /// What was found.
    pub hit: PrefixHit<P>,
    /// The index of the last whole page of the part of the token sequence that was looked up.
    /// Advice.
    pub last: usize,
    /// The token sequence.
    pub text: Ghost<Seq<u8>>,
}

/// Up to which byte of a request's tokens the cache had pages at the lookup, although the request
/// could not continue there. The request stops there, and leaves its state or its last pages for
/// later requests with the same tokens.
#[derive(Clone, Copy)]
struct LookupStop {
    /// 0: nowhere.
    end: usize,
    /// Other tokens continued from there.
    diverges: bool,
}

/// The request could continue after all that was found.
const NOWHERE: LookupStop = LookupStop { end: 0, diverges: false };

/// The session's cache, with what is known of the requests that wait and of those that have a
/// request slot.
pub struct SessionPrefixCache<C: PrefixMarks> {
    cache: Cache<C>,
    /// What was found for each request that waits, one entry each.
    hits: Vec<FoundFor<C::Place>>,
    /// By request slot, where its request stops. Advice.
    stops: Vec<LookupStop>,
    /// The order of the states that the cache keeps.
    worth: C::States,
    /// The time that it was told last.
    now: u64,
}

impl<C: PrefixMarks> SessionPrefixCache<C> {
    /// It is right for the session with these names.
    pub closed spec fn inv(&self, session: SessionName) -> bool {
        self.cache.inv(session) && self.hits_right()
    }

    /// How many kept states were freed while the host's memory had no copy of them
    /// ([`StateOrder::evicted_without_offload`]).
    pub fn states_evicted_without_offload(&self) -> (n: u64) {
        self.worth.evicted_without_offload()
    }

    /// The tree of its cache.
    pub closed spec fn tree(&self) -> C {
        self.cache.tree()
    }

    /// Every hit was found in its token sequence.
    closed spec fn hits_right(&self) -> bool {
        forall|i: int|
            0 <= i < self.hits@.len() ==> self.cache.found(
                (#[trigger] self.hits@[i]).hit,
                self.hits@[i].text@,
            )
    }

    /// The hits stay right after a call that keeps them.
    proof fn lemma_hits_stay(&self, was: &Self)
        requires
            was.hits_right() && self.cache.keeps_hits(&was.cache) && self.hits == was.hits,
        ensures
            self.hits_right(),
    {
        assert forall|i: int| 0 <= i < self.hits@.len() implies self.cache.found(
            (#[trigger] self.hits@[i]).hit,
            self.hits@[i].text@,
        ) by {
            self.cache.lemma_hits(&was.cache, self.hits@[i].hit, self.hits@[i].text@);
        }
    }

    /// The index of the hit of request `of`.
    fn hit_of(&self, of: (u64, u64)) -> (i: Option<usize>)
        ensures
            i matches Some(i) ==> i < self.hits@.len() && self.hits@[i as int].of == of,
    {
        let mut i: usize = 0;
        while i < self.hits.len()
            decreases self.hits@.len() - i,
        {
            if self.hits[i].of.0 == of.0 && self.hits[i].of.1 == of.1 {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// Forgets what was found for request `of`.
    pub fn forget(&mut self, of: (u64, u64), Ghost(session): Ghost<SessionName>)
        requires
            old(self).inv(session),
        ensures
            final(self).inv(session),
    {
        if let Some(i) = self.hit_of(of) {
            let ghost had = self.hits@;
            let _hit = self.hits.swap_remove(i);
            assert forall|j: int| 0 <= j < self.hits@.len() implies self.cache.found(
                (#[trigger] self.hits@[j]).hit,
                self.hits@[j].text@,
            ) by {
                assert(self.hits@[j] == had[j] || self.hits@[j] == had[had.len() - 1]);
            }
        }
    }

    /// Whether token sequences diverge at the end of that page: the request slot has its stop
    /// there, and other tokens continued from it.
    fn diverges_at(&self, q: usize, end: usize) -> (b: bool) {
        q < self.stops.len() && self.stops[q].end == end && self.stops[q].diverges
    }

    /// Sets the stop of request slot `q`.
    fn set_lookup_stop(&mut self, q: usize, stop: LookupStop)
        ensures
            *final(self) == (SessionPrefixCache { stops: final(self).stops, ..*old(self) }),
    {
        if q < self.stops.len() {
            self.stops.set(q, stop);
        }
    }
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// **The session's cache** (`cache_new`), for `request_slots` request slots, over a store of
    /// `pages` pages. A token sequence keeps an intermediate checkpoint in each interval of `each`
    /// pages; 0: only its last one. `bounds`: how far a later state is searched for, and whether
    /// the windowed pages before the end of a prompt are offloaded.
    pub fn open_prefix_cache<C: PrefixMarks>(
        &mut self,
        tree: C,
        pages: usize,
        request_slots: usize,
        each: usize,
        bounds: LookBack,
    ) -> (a: Option<SessionPrefixCache<C>>)
        requires
            old(self).inv(),
            tree.inv() && tree.run() == old(self).name().steps && tree.evicted_count() == 0
                && tree.stores_per_mark() == 1 && tree.cached(0) == CachedPages::empty(),
            tree.marks_by_page() == Map::<int, PrefixMarkFacts>::empty() && forall|f: StepFact|
                !#[trigger] tree.kept(f),
        ensures
            final(self).only_pages(*old(self)),
            a matches Some(a) ==> a.inv(final(self).name()),
    {
        let units = self.state_units();
        let worth = tree.states_order(units, request_slots, each, bounds);
        let cache = self.cache_new(tree, pages, bounds.prompt_ends_offloaded)?;
        let mut stops: Vec<LookupStop> = Vec::with_capacity(request_slots);
        while stops.len() < request_slots
            decreases request_slots - stops@.len(),
        {
            stops.push(NOWHERE);
        }
        Some(
            SessionPrefixCache {
                cache,
                hits: Vec::with_capacity(request_slots),
                stops,
                worth,
                now: 0,
            },
        )
    }

    /// **What the cache has of the prompt of request `of`**, within its first `upto` bytes, as
    /// three numbers of bytes: how many the request need not run; how many the cache has pages of
    /// if other token sequences diverge there, and otherwise the first number; and how many the
    /// cache has pages of in any case. A state is useful after the second. The hit is kept until
    /// the request gets its slot ([`EngineHandle::resume_from_prefix`]).
    pub fn lookup_prefix<C: PrefixMarks>(
        &mut self,
        a: &mut SessionPrefixCache<C>,
        of: (u64, u64),
        text: &[u8],
        upto: usize,
        now: u64,
    ) -> (n: (usize, usize, usize))
        requires
            old(self).inv() && old(a).inv(old(self).name()),
        ensures
            final(self).only_pages(*old(self)) && final(a).inv(final(self).name()),
    {
        a.forget(of, Ghost(self.name()));
        a.now = now;
        let upto = if upto <= text.len() {
            upto
        } else {
            text.len()
        };
        let ghost was = *a;
        let hit = self.cache_lookup(&mut a.cache, text, upto, now);
        proof {
            a.lemma_hits_stay(&was);
        }
        let (reached, parts) = (hit.longest_match_bytes, hit.diverges);
        if let Some(step) = hit.state_step {
            // The state counts as used from here on, so that a request that gets a slot before this
            // one does not cause it to be freed.
            a.worth.used(step);
        }
        let size = self.cache_page_bytes(a);
        let usable = hit.resumable_pages.checked_mul(size).unwrap_or(0);
        let waiting = a.hits.len();
        if waiting > 0 && waiting >= a.stops.len() {
            // The oldest hit of the requests that never got a request slot is dropped. That request
            // is looked up again when it gets one.
            let ghost all = a.hits@;
            let _oldest = a.hits.remove(0);
            assert forall|j: int| 0 <= j < a.hits@.len() implies a.cache.found(
                (#[trigger] a.hits@[j]).hit,
                a.hits@[j].text@,
            ) by {
                assert(a.hits@[j] == all[j + 1]);
            }
        }
        let ghost had = a.hits@;
        let last = upto.checked_div(size).unwrap_or(0).saturating_sub(1);
        a.hits.push(FoundFor { of, hit, last, text: Ghost(text@) });
        assert forall|j: int| 0 <= j < a.hits@.len() implies a.cache.found(
            (#[trigger] a.hits@[j]).hit,
            a.hits@[j].text@,
        ) by {
            if j < had.len() {
                assert(a.hits@[j] == had[j]);
            }
        }
        // The longer part is reported only if other token sequences continued from there. The pages
        // of a request's own answer reach further in every round, and no request needs a state at
        // their end.
        (
            usable,
            if parts && reached > usable {
                reached
            } else {
                usable
            },
            reached,
        )
    }

    /// The cells of a page, in a session whose request slots can have a cache
    /// (`RequestSlotPages::reusable_prefix_shape`). `None`: no cache is possible here.
    pub fn cells_per_cache_page(&self) -> (n: Option<usize>)
        requires
            self.inv(),
        ensures
            n matches Some(n) ==> 0 < n == self.pages().sizes()[0] && one_size(self.pages(), n),
    {
        proof {
            self.lemma_pages();
        }
        let (n, _near, back) = self.pages.reusable_prefix_shape()?;
        proof {
            let p = self.pages();
            assert forall|e: int| 0 <= e < p.sizes().len() implies #[trigger] p.sizes()[e] == n by {
                if e > 0 {
                    assert(p.store_window_within(e, back as int));
                }
            }
            reveal(one_size);
        }
        Some(n)
    }

    /// The number of bytes of a page's tokens.
    pub fn cache_page_bytes<C: PrefixMarks>(&self, a: &SessionPrefixCache<C>) -> (n: usize)
        requires
            self.inv() && a.inv(self.name()),
    {
        self.cache_page(&a.cache)
    }

    /// **Request `of` takes request slot `q` and begins after what was found for it.** The request
    /// that had the slot is over.
    pub fn resume_from_prefix<C: PrefixMarks>(
        &mut self,
        a: &mut SessionPrefixCache<C>,
        of: (u64, u64),
        q: usize,
    ) -> (b: EnginePrefixReuse)
        requires
            old(self).inv() && old(a).inv(old(self).name()),
        ensures
            final(self).only_pages(*old(self)) && final(a).inv(final(self).name()),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

        }
        let Some(i) = a.hit_of(of) else {
            return EnginePrefixReuse::Stale;
        };
        // Its request slot may find no free unit, since kept states occupy the units of empty
        // request slots. If nothing was found, it takes no request slot here, and no state is freed
        // for it.
        if i < a.hits.len() && a.hits[i].hit.resumable_pages > 0 {
            self.ask_tidy(a, StateEviction::ForRequestSlot);
        }
        if i >= a.hits.len() {
            return EnginePrefixReuse::Stale;
        }
        let ghost had = a.hits@;
        let f = a.hits.swap_remove(i);
        let (hit, text, last) = (f.hit, f.text, f.last);
        assert forall|j: int| 0 <= j < a.hits@.len() implies a.cache.found(
            (#[trigger] a.hits@[j]).hit,
            a.hits@[j].text@,
        ) by {
            assert(a.hits@[j] == had[j] || a.hits@[j] == had[had.len() - 1]);
        }
        let usable = hit.resumable_pages.checked_mul(self.cache_page_bytes(a)).unwrap_or(0);
        a.set_lookup_stop(
            q,
            match hit.generation {
                Some(_) if usable < hit.longest_match_bytes => LookupStop {
                    end: hit.longest_match_bytes,
                    diverges: hit.diverges,
                },
                _ => NOWHERE,
            },
        );
        a.worth.begins(q, None, last);
        if hit.resumable_pages == 0 {
            return EnginePrefixReuse::NotReused;
        }
        let _over = self.release_request_slot(q);
        if !self.claim_request_slot(q) {
            return EnginePrefixReuse::NotReused;
        }
        let ghost was = *a;
        let r = self.cache_resume(&mut a.cache, q, &hit, false, text);
        proof {
            a.lemma_hits_stay(&was);
        }
        match r {
            Ok((t, number, n)) => {
                a.worth.used(number);
                a.worth.begins(q, Some(number), last);
                EnginePrefixReuse::Hit(t, number, n)
            },
            Err(ReuseRefused::Stale) => EnginePrefixReuse::Stale,
            Err(ReuseRefused::TooManyHolders) => EnginePrefixReuse::NotReused,
        }
    }

    /// How many states may be kept at present, beside the one that the next request to take a slot
    /// needs ([`coral_memory_pools::request_slots::StateUnits::state_places`]). 0: the model keeps
    /// none.
    pub fn ask_places(&self) -> (n: usize) {
        self.pages.units_now().state_places(false)
    }

    /// How many units are free for states. 0: the model keeps none.
    fn state_units(&self) -> (n: usize) {
        self.pages.units_now().free_units()
    }

    /// **Frees kept states** (`cache_tidy`): those that serve nobody any more, after the launch,
    /// when the waiting pages were inserted; or the oldest one, to make room.
    pub fn ask_tidy<C: PrefixMarks>(&mut self, a: &mut SessionPrefixCache<C>, which: StateEviction)
        requires
            old(self).inv() && old(a).inv(old(self).name()),
        ensures
            final(self).only_pages(*old(self)) && final(a).inv(final(self).name())
                && final(a).tree() == old(a).tree(),
    {
        let ghost was = *a;
        self.cache_tidy(&mut a.cache, &mut a.worth, which);
        proof {
            a.lemma_hits_stay(&was);
        }
    }

    /// The page that waits first: its request slot, its index there, and the number of the step at
    /// its end.
    pub fn ask_first(&self) -> (f: Option<WaitingPage>)
        requires
            self.inv(),
    {
        self.full.first(Ghost(self.pages))
    }

    /// **Offers the page that waits first, with `t`, the step at its end.** What the step took in
    /// is what the run says, and only the page's own tokens are read for it. Copies that this page
    /// makes useless are evicted at once.
    pub fn ask_offer<C: PrefixMarks>(
        &mut self,
        a: &mut SessionPrefixCache<C>,
        t: StepHandle,
        now: u64,
    ) -> (r: OfferOutcome)
        requires
            old(self).inv() && old(a).inv(old(self).name()),
        ensures
            final(self).inv() && final(self).same_session(*old(self))
                && final(self).steps().same_run(old(self).steps()),
            final(a).inv(final(self).name()),
            forall|u: StepHandle| #[trigger]
                old(self).steps().fact(u) is Some && u.place() != t.place()
                    ==> final(self).steps().keeps(old(self).steps(), u),
            r matches OfferOutcome::NotCached(back) ==> back == t && final(self).steps().fact(t)
                == old(self).steps().fact(t),
            r matches OfferOutcome::Other(back) ==> back == t && *final(self) == *old(self),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

        }
        let ghost h0 = *self;
        // A caller that does not know the time passes 0.
        let now = if now > a.now {
            now
        } else {
            a.now
        };
        let Some(first) = self.full.first(Ghost(self.pages)) else {
            return OfferOutcome::Other(t);
        };
        if !self.is_step(&t, first.number) {
            return OfferOutcome::Other(t);
        }
        let size = self.cache_page(&a.cache);
        let Some((base, rest)) = self.steps.last_token_ids(&t, size) else {
            self.drop_first_waiting_page();
            return OfferOutcome::NotCached(t);
        };
        if first.position.page_index.checked_mul(size) != Some(base) {
            self.drop_first_waiting_page();
            return OfferOutcome::NotCached(t);
        }
        let (request_slot, number) = (first.position.request_slot, first.number);
        let unit = self.state_kept(number);
        let recurrent_state = unit.is_some();
        let parts = a.diverges_at(request_slot, base.saturating_add(size));
        let ghost w = self.steps.fact(t)->0.token_ids->0;
        let page = OfferedPage {
            text: Ghost(w),
            tail: rest.as_slice(),
            request_slot,
            page: first.position.page_index,
            number,
            recurrent_state,
            diverges: parts,
        };
        proof {
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(
                size as int,
                first.position.page_index as int,
                1,
            );
            assert(page.tokens_end_with_page(size as nat));
            self.lemma_now();
            assert(first == (WaitingPage {
                position: PageToOffer { request_slot, page_index: first.position.page_index },
                number,
            }));
            assert(waits_first(self.now(), t, page, size as nat));
        }
        let ghost was = *a;
        let r = self.cache_offer(&mut a.cache, t, &page, now);
        proof {
            a.lemma_hits_stay(&was);
        }
        match r {
            Ok(()) => {
                if let Some(unit) = unit {
                    let list = self.request_pages(0, request_slot);
                    a.worth.came(
                        request_slot,
                        StateName { step: number, unit },
                        list,
                        first.position.page_index,
                        parts,
                    );
                }
                let ghost mid = *a;
                self.cache_evict_duplicates(&mut a.cache, first.position);
                proof {
                    a.lemma_hits_stay(&mid);
                }
                OfferOutcome::EnteredCache
            },
            Err(t) => {
                if let Some(unit) = unit {
                    a.worth.state_not_cached(StateName { step: number, unit });
                }
                OfferOutcome::NotCached(t)
            },
        }
    }

    /// Evicts pages from the cache until `want` pages of the first store are free, and
    /// `windowed_pages` of each windowed store (`cache_room`). Returns how many were evicted, and
    /// how many are free.
    pub fn ask_room<C: PrefixMarks>(
        &mut self,
        a: &mut SessionPrefixCache<C>,
        want: usize,
        windowed_pages: usize,
    ) -> (n: (usize, (usize, usize)))
        requires
            old(self).inv() && old(a).inv(old(self).name()),
        ensures
            final(self).only_pages(*old(self)) && final(a).inv(final(self).name()),
    {
        let ghost was = *a;
        let n = self.cache_room(&mut a.cache, want, windowed_pages);
        proof {
            a.lemma_hits_stay(&was);
        }
        n
    }

    /// How many steps were removed from the cache and wait to be released
    /// ([`EngineHandle::release_unused_evicted_steps`]).
    pub fn ask_late<C: PrefixMarks>(&self, a: &SessionPrefixCache<C>) -> (n: usize) {
        a.cache.evicted_steps_held()
    }

    /// Releases the steps that were removed from the cache (`cache_settle`), except those with a
    /// number in `on`, from which a request resumes.
    pub fn release_unused_evicted_steps<C: PrefixMarks>(
        &mut self,
        a: &mut SessionPrefixCache<C>,
        on: &[usize],
    )
        requires
            old(self).inv() && old(a).inv(old(self).name()),
        ensures
            final(self).inv() && final(self).same_session(*old(self))
                && final(self).steps().same_run(old(self).steps()),
            final(a).inv(final(self).name()),
    {
        let ghost was = *a;
        self.cache_settle(&mut a.cache, on);
        proof {
            a.lemma_hits_stay(&was);
        }
    }

    /// The request in slot `q` had a fault: no lookup finds one of its pages from here on
    /// (`cache_invalidate`).
    pub fn invalidate_cached_prefix<C: PrefixMarks>(
        &mut self,
        a: &mut SessionPrefixCache<C>,
        q: usize,
    )
        requires
            old(self).inv() && old(a).inv(old(self).name()),
        ensures
            final(self).only_pages(*old(self)) && final(a).inv(final(self).name()),
    {
        if !self.request_slot_in_use(q) {
            proof {
                self.lemma_only_itself();
            }
            return;
        }
        let ghost was = *a;
        self.cache_invalidate(&mut a.cache, q);
        proof {
            a.lemma_hits_stay(&was);
        }
    }
}

} // verus!
#[cfg(test)]
impl<C: PrefixMarks> SessionPrefixCache<C> {
    /// The cache itself, for a test that inserts a token sequence directly.
    pub(in crate::session::control::prefix_cache) fn cache_of(&mut self) -> &mut Cache<C> {
        &mut self.cache
    }
}

pub use answers::{EnginePrefixReuse, OfferOutcome};

/// The answers of the calls above.
mod answers {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use coral_runtime_session_tables::lineage::StepHandle;
    use vstd::prelude::*;

    verus! {

/// How a request begins.
pub enum EnginePrefixReuse {
    /// After this many tokens. It continues from this step, whose number is beside it.
    Hit(StepHandle, u64, usize),
    /// Pages were inserted or removed since the lookup: look it up again.
    Stale,
    /// At its first token.
    NotReused,
}

/// What became of the page that waits first.
pub enum OfferOutcome {
    /// The cache has it, with its step.
    EnteredCache,
    /// It does not wait any longer and stays its request slot's alone. Its step is returned.
    NotCached(StepHandle),
    /// The step is not the one at its end. Nothing was done.
    Other(StepHandle),
}

} // verus!
}
