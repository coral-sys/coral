//! **What the session asks its cache about a restore**: how far a request could continue after one,
//! a request slot for it, and which pages the cache has again once it is complete. The hits of the
//! requests that wait stay valid.
#[cfg(verus_keep_ghost)]
use super::super::calls::restore::extends_request_by_page;
use super::super::calls::restore::{Lacks, WINDOW};
use super::super::tiered_marks::{TieredMarks, ReusablePrefix, MarkId};
#[cfg(verus_keep_ghost)]
use super::super::hit_of;
use super::super::transfer_requests::PAGE;
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::super::marks::has_token_ids;
use coral_spec::model::graph::StepId;
use vstd::slice::slice_subrange;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_inequality;

verus! {

/// A request that took a request slot for a restore.
pub(in crate::session::control::prefix_cache) struct PendingRestore {
    /// The step from which it continues once the restore is complete.
    pub(in crate::session::control::prefix_cache) step: StepHandle,
    /// How many bytes of its token sequence it then has.
    pub(in crate::session::control::prefix_cache) bytes: usize,
    /// What it lacks for that, in the order in which it is restored: each store's pages in
    /// ascending order, and the state last.
    pub(in crate::session::control::prefix_cache) lacks: Vec<Lacks>,
}

/// Whether something has to be restored from the host cache before a request can continue there. If
/// the model keeps states, that is the state at the end: if it is on the GPU, the request begins
/// after what the GPU has.
fn needs_restore<P>(recurrent_states: bool, r: &ReusablePrefix<P>) -> (b: bool) {
    if recurrent_states {
        r.recurrent_state.is_some()
    } else {
        !r.missing.is_empty() || !r.window.missing.is_empty()
    }
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// **After how many bytes of `text` a request could continue if what the host cache has were
    /// restored**, within its first `upto`, and how many of these are on the GPU on the same way.
    /// Another way with the same tokens may have more pages on the GPU, but they do not help on
    /// this way. 0: nothing that it needs is in the host cache.
    pub(in crate::session::control::prefix_cache) fn ask_restorable_prefix<C: PrefixMarks>(
        &self,
        a: &mut SessionPrefixCache<TieredMarks<C>>,
        text: &[u8],
        upto: usize,
        now: u64,
    ) -> (n: (usize, usize))
        requires
            self.inv() && old(a).inv(self.name()) && upto <= text@.len(),
        ensures
            final(a).inv(self.name()) && n.1 <= n.0 <= upto,
    {
        proof {
            self.lemma_pages();
            self.pages.lemma_parts();
            self.pages.lemma_units_ready();
        }
        let ghost was = *a;
        let s = self.pages.units_now();
        let r = a.cache.reach(s, text, upto, now, Ghost(self.name()));
        proof {
            a.lemma_hits_stay(&was);
        }
        let Some(r) = r else {
            return (0, 0);
        };
        if needs_restore(s.keeps_states(), &r) {
            let size = self.cache_page(&a.cache);
            proof {
                lemma_mul_inequality(r.device_pages as int, r.pages as int, size as int);
            }
            let n = (r.pages * size, r.device_pages * size);
            // It has no request slot yet and may wait long: other token sequences are evicted from
            // the host's memory before its own.
            a.wants(r.missing.as_slice(), false, Ghost(self.name()));
            n
        } else {
            (0, 0)
        }
    }

    /// **How many windowed pages a request lacks of what would be restored**
    /// ([`Self::ask_restorable_prefix`]), and how many pages of that store are free. `None`: the
    /// model has no such store, or nothing is offloaded. Code that makes room asks for it:
    /// otherwise a request could hold places for its token sequence while it waits for places for
    /// its windowed pages. This is advice, and promises nothing.
    pub(in crate::session::control::prefix_cache) fn window_page_requirements<C: PrefixMarks>(
        &self,
        a: &mut SessionPrefixCache<TieredMarks<C>>,
        text: &[u8],
        upto: usize,
        now: u64,
    ) -> (n: Option<(usize, usize)>)
        requires
            self.inv() && old(a).inv(self.name()) && upto <= text@.len(),
        ensures
            final(a).inv(self.name()),
    {
        proof {
            self.lemma_pages();
            self.pages.lemma_parts();
            self.pages.lemma_units_ready();
        }
        if self.pages.stores_here() != 2 {
            return None;
        }
        let ghost was = *a;
        let r = a.cache.reach(self.pages.units_now(), text, upto, now, Ghost(self.name()));
        proof {
            a.lemma_hits_stay(&was);
        }
        Some((r?.window.missing.len(), self.pages.spare(WINDOW)))
    }

    /// **The request takes the empty request slot `q` for a restore**: after the pages of `text`
    /// that are on the GPU, with a new page for each one in the host cache, as far as there is a
    /// state to continue from. `None`: nothing that it needs is in the host cache, or a page or a
    /// unit is not free. Then the request slot is empty.
    pub(in crate::session::control::prefix_cache) fn claim_request_slot_for_restore<C: PrefixMarks>(
        &mut self,
        a: &mut SessionPrefixCache<TieredMarks<C>>,
        q: usize,
        text: &[u8],
        upto: usize,
    ) -> (r: Option<PendingRestore>)
        requires
            old(self).inv() && old(a).inv(old(self).name()) && upto <= text@.len(),
        ensures
            final(self).only_pages(*old(self)) && final(a).inv(final(self).name()),
            r matches Some(r) ==> r.bytes <= upto,
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            self.lemma_only_itself();
            self.lemma_pages();
            self.pages.lemma_parts();
            self.pages.lemma_units_ready();
        }
        let stores = self.pages.stores_here();
        if stores == 0 || self.pages.is_assigned(q) {
            return None;
        }
        let recurrent_states = self.pages.keeps_states();
        let ghost was = *a;
        let now = a.now;
        let r = a.cache.reach(self.pages.units_now(), text, upto, now, Ghost(self.name()));
        proof {
            a.lemma_hits_stay(&was);
        }
        let r = r?;
        // With one windowed store, that store has free places of its own to check.
        if !needs_restore(recurrent_states, &r) || self.pages.spare(PAGE) < r.missing.len()
            || stores > 1 && (stores != 2 || recurrent_states || self.pages.spare(WINDOW)
            < r.window.missing.len()) {
            return None;
        }
        let size = self.cache_page(&a.cache);
        let bytes = r.pages * size;
        proof {
            reveal(TieredMarks::leads);
            lemma_mul_inequality(r.device_pages as int, r.pages as int, size as int);
        }
        let (step, last) = a.cache.reached_step(&r, Ghost(text@))?;
        // This comes last, since a state may have to be freed for it.
        self.ask_tidy(a, StateEviction::ForRequestSlot);
        if !self.claim_request_slot(q) {
            return None;
        }
        // What it lacks, in the order in which it is restored.

        let mut lacks: Vec<Lacks> = Vec::with_capacity(r.missing.len());
        while lacks.len() < r.missing.len()
            invariant
                self.only_pages(*old(self)) && lacks@.len() <= r.missing@.len(),
            decreases r.missing@.len() - lacks@.len(),
        {
            proof {
                broadcast use crate::session::control::pass_positions::group_names;

            }
            let m = &r.missing[lacks.len()];
            lacks.push(Lacks { kind: PAGE, mark_id: m.mark_id, host_place: m.places.page });
        }
        // The length of a slice fits a `usize`.
        let _len = text.len();
        let begun = if stores == 1 {
            self.ask_front(a, q, text, r.device_pages, r.last_device_page)
                && self.allocate_slot_pages(PAGE, q, r.missing.len())
        } else {
            self.cache_begin_by_store(&a.cache, q, &r, lacks.as_slice(), Ghost(text@))
                && self.allocate_slot_pages(PAGE, q, r.missing.len()) && self.allocate_slot_pages(
                WINDOW,
                q,
                r.window.missing.len(),
            )
        };
        if !begun {
            let _over = self.release_request_slot(q);
            return None;
        }
        a.set_lookup_stop(
            q,
            if bytes < r.longest_match_bytes {
                LookupStop { end: r.longest_match_bytes, diverges: r.diverges }
            } else {
                NOWHERE
            },
        );
        // The restored state is its own, and not one that the cache keeps.
        a.worth.begins(q, None, upto.checked_div(size).unwrap_or(0).saturating_sub(1));
        a.wants(r.missing.as_slice(), true, Ghost(self.name()));
        let mut i: usize = 0;
        while i < r.window.missing.len()
            decreases r.window.missing@.len() - i,
        {
            let (of, host_place) = r.window.missing[i];
            lacks.push(Lacks { kind: WINDOW, mark_id: of, host_place });
            i += 1;
        }
        if let (Some(host_place), Some(of)) = (r.recurrent_state, r.last) {
            lacks.push(
                Lacks { kind: stores, mark_id: MarkId { mark: of.mark, step: last }, host_place },
            );
        }
        Some(PendingRestore { step, bytes, lacks })
    }

    /// The request in slot `q`, which has no page yet, begins after the first `device_pages` pages
    /// of `text`, without a state: after the mark with page `ahead`, which the lookup reached, and
    /// not after another one with the same tokens. `false`: the mark is gone, or one of the pages
    /// has more holders than can be counted.
    fn ask_front<C: PrefixMarks>(
        &mut self,
        a: &mut SessionPrefixCache<TieredMarks<C>>,
        q: usize,
        text: &[u8],
        device_pages: usize,
        ahead: Option<u32>,
    ) -> (ok: bool)
        requires
            old(self).inv() && old(a).inv(old(self).name()),
            device_pages * old(a).cache.tree().page_token_bytes() <= text@.len(),
            device_pages > 0 ==> (ahead matches Some(p) && has_token_ids(
                old(a).cache.tree().marks_by_page(),
                Some(p as int),
                text@.subrange(0, device_pages * old(a).cache.tree().page_token_bytes()),
            )),
            ({
                let x = old(self).pages();
                &&& q < x.stores().request_slot_holders().len()
                    && x.stores().request_slot_holders()[q as int] is Some && x.chain(
                    q as int,
                ).len() == 0 && x.state_units().unjudged(q as int) == 0 && !x.copy_in_flight(
                    q as int,
                )
                &&& x.units() matches Some(u) ==> u.prior_step(q as int) is None
                &&& forall|e: int|
                    0 <= e < x.stores().count()
                        ==> #[trigger] x.stores().holds_exactly_closed_pages(
                        e,
                        q as int,
                        Seq::empty(),
                    )
            }),
        ensures
            final(self).only_pages(*old(self)) && final(a).inv(final(self).name()),
    {
        proof {
            self.lemma_only_itself();
        }
        if device_pages == 0 {
            return true;
        }
        let ghost was = *a;
        let Some(last) = ahead else {
            return false;
        };
        // The length of a slice fits a `usize`.
        let _len = text.len();
        let Some(front) = self.cache_front(&a.cache, last, device_pages, Ghost(text@)) else {
            return false;
        };
        let begun = self.cache_resume(&mut a.cache, q, &front, true, Ghost(text@));
        proof {
            a.lemma_hits_stay(&was);
        }
        begun.is_ok()
    }

    /// Allocates `n` more pages of store `e` to request slot `q`. `false`: too few are free, and it
    /// has some of them.
    fn allocate_slot_pages(&mut self, e: usize, q: usize, n: usize) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).only_pages(*old(self)),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            self.lemma_only_itself();
        }
        let mut i: usize = 0;
        while i < n
            invariant
                self.only_pages(*old(self)),
            decreases n - i,
        {
            proof {
                broadcast use crate::session::control::pass_positions::group_names;

            }
            if !self.try_allocate_page(e, q) {
                return false;
            }
            i += 1;
        }
        true
    }

    /// `EngineHandle::cache_next`.
    pub(in crate::session::control::prefix_cache) fn ask_next<C: PrefixMarks>(
        &self,
        a: &SessionPrefixCache<TieredMarks<C>>,
        q: usize,
        of: MarkId,
    ) -> (text: Option<Ghost<Seq<StepId>>>)
        requires
            self.inv() && a.inv(self.name()) && q
                < self.pages().stores().request_slot_holders().len(),
        ensures
            text matches Some(text) ==> extends_request_by_page(
                self.now(),
                q as int,
                of.step,
                text@,
            ),
    {
        self.cache_next(&a.cache, q, of)
    }

    /// `EngineHandle::cache_had`, for the mark that `lacks[at]` names and the `behind` marks after
    /// it in the list, up to the one at the request slot's last step.
    pub(in crate::session::control::prefix_cache) fn ask_had<C: PrefixMarks>(
        &self,
        a: &SessionPrefixCache<TieredMarks<C>>,
        q: usize,
        lacks: &[Lacks],
        at: usize,
        behind: usize,
        steps: usize,
    ) -> (ok: bool)
        requires
            self.inv() && a.inv(self.name()) && q
                < self.pages().stores().request_slot_holders().len() && at < lacks@.len(),
        ensures
            ok ==> 0 < steps <= self.pages().chain(q as int).len() && self.pages().chain(
                q as int,
            )[steps - 1] == StepId(lacks@[at as int].mark_id.step as nat) && self.pages().chain(
                q as int,
            ).last().0 <= u64::MAX,
    {
        if behind >= lacks.len() - at {
            return false;
        }
        self.cache_had(&a.cache, q, slice_subrange(lacks, at, at + behind + 1), steps)
    }

    /// `EngineHandle::cache_home`, or `EngineHandle::cache_restored_window_pages` for a store after
    /// the first.
    pub(in crate::session::control::prefix_cache) fn cache_restored_pages<C: PrefixMarks>(
        &mut self,
        a: &mut SessionPrefixCache<TieredMarks<C>>,
        q: usize,
        kind: usize,
        of: &[Lacks],
    )
        requires
            old(self).inv() && old(a).inv(old(self).name()),
        ensures
            final(self).only_pages(*old(self)) && final(a).inv(final(self).name()),
    {
        proof {
            self.lemma_only_itself();
            self.lemma_pages();
        }
        // The restored pages are the end of the token sequence: `first` pages precede them.
        if q >= self.pages.request_slot_count() || kind >= self.pages.stores_here() {
            return;
        }
        let size = self.cache_page(&a.cache);
        let all = self.pages.steps_of(q).checked_mul(WORD).unwrap_or(0).checked_div(size).unwrap_or(
            0,
        );
        if all < of.len() {
            return;
        }
        let first = all - of.len();
        let ghost was = *a;
        if kind == PAGE {
            self.cache_home(&mut a.cache, q, first, of);
        } else {
            self.cache_restored_window_pages(&mut a.cache, q, kind, first, of);
        }
        proof {
            a.lemma_hits_stay(&was);
        }
    }
}

/// The bytes of a token in a request's token sequence.
const WORD: usize = 4;

} // verus!
