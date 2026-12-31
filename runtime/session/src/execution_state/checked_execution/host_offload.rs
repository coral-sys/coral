//! **Restores from the host cache, as the session's owner asks for them**: a request that is
//! restored ([`CheckedExecution::begin_restore`], [`CheckedExecution::submit_restore`]), and the
//! ends of copies ([`CheckedExecution::poll_transfers`]). Offload has a file of its own. The engine
//! decides what a copy takes along and whose its places are (`prefix_cache::transfers`); the
//! submission path sends it, on the queue of the model queue its startup chose.
//!
//! A copy has one number, the path's. The pools hold its places by that number until its own end
//! was seen here.
//!
//! A request that leaves while its copy runs: its request slot and its places are given to nobody
//! before that end was seen, and the others go on.
//!
//! **A copy that the driver refuses, or that fails, stops the session** (`copies_went`).
use super::super::names::StepName;
use super::super::request_slots::RequestSlotUpdate;
#[cfg(verus_keep_ghost)]
use super::super::{
    copies_filled::lemma_host_cache_words_itself,
    copies_held::{lemma_copy_completed, offload_in_flight},
    grown::lemma_grew_same,
    proved::readouts_lines::{copy_ended, lemma_copy_over},
};
#[cfg(verus_keep_ghost)]
use super::go::{copies_went, steps_let_go};
#[cfg(verus_keep_ghost)]
use super::paged::{lemma_let_go_none, lemma_let_go_twice};
use super::active_requests::ServedActiveRequests;
use super::*;
use coral_runtime_execution::session::readouts::collect::ReadoutCalls;
use coral_runtime_execution::session::control::prefix_cache::transfers::OffloadList;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::prefix_cache::transfers::HostCache;
use vstd::slice::slice_to_vec;

mod submit_offload;
mod out;

verus! {

/// Bytes of a token in a request's input.
const TOKEN_BYTES: usize = 4;

/// What one copy has in it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecutionTransferCounts {
    /// Pages.
    pub pages: u32,
    /// States.
    pub recurrent_states: u32,
}

/// Nothing went.
const fn no_copy_contents() -> (n: ExecutionTransferCounts) {
    ExecutionTransferCounts { pages: 0, recurrent_states: 0 }
}

/// **Names were let go, or copies went or ended, and then again**: together that is copies that
/// went or ended.
proof fn lemma_copies_twice<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    a: ExecutionState<'a, P, L, R, F, B, K, W>,
    b: ExecutionState<'a, P, L, R, F, B, K, W>,
    c: ExecutionState<'a, P, L, R, F, B, K, W>,
)
    requires
        steps_let_go(a, b) || copies_went(a, b),
        steps_let_go(b, c) || copies_went(b, c),
    ensures
        copies_went(a, c),
{
    reveal(steps_let_go);
    reveal(copies_went);
    lemma_grew_trans(a, b, c);
    assert(c.same_clients(&a)) by {
        assert forall|q: ReqId| #[trigger] c.live(q) == a.live(q) by {
            assert(b.live(q) == a.live(q));
        }
    }
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    /// The tokens of the request at `root` as bytes, and how many of them it need not run at the
    /// most: all but the last token.
    fn reusable_prompt_bytes(&self, root: StepName) -> (t: Option<(Vec<u8>, usize)>)
        requires
            self.holds(),
        ensures
            t matches Some((text, upto)) ==> upto <= text@.len(),
    {
        proof {
            self.lemma_engine_inv();
        }
        let t = self.token_of(root)?;
        let text = slice_to_vec(self.handle.input_token_ids(&t)?);
        let upto = text.len().checked_sub(TOKEN_BYTES)?;
        Some((text, upto))
    }

    /// **After how many of its tokens the request at `root` could go on if what is in the host
    /// cache came back**, and how many of these are here on the way there. 0: no further than with
    /// what is here.
    pub(super) fn lookup_restorable_prefix(&mut self, root: StepName, now: u64) -> (n: (
        usize,
        usize,
    ))
        requires
            old(self).holds(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).only_engine(
                &*old(self),
            ) && final(self).no_new_step(&*old(self)),
    {
        let ghost old = *self;
        proof {
            old.lemma_marks_begin();
        }
        // Without places in the host's memory nothing is asked, and nothing else of this file is
        // ever reached.
        if self.policy.host_cache.is_none() {
            return (0, 0);
        }
        let Some((text, upto)) = self.reusable_prompt_bytes(root) else {
            return (0, 0);
        };
        let mut n: (usize, usize) = (0, 0);
        if let Some(a) = &mut self.policy.cache {
            let (restorable, on_device) = self.handle.lookup_restorable_prefix(
                a,
                text.as_slice(),
                upto,
                now,
            );
            n = (restorable / TOKEN_BYTES, on_device / TOKEN_BYTES);
        }
        proof {
            self.lemma_marks_end(old);
        }
        n
    }

    /// **How many pages the request at `root` lacks behind a window**
    /// (`EngineHandle::missing_window_pages`). `None`: there is no such store, or nothing goes to
    /// the host's memory.
    fn missing_window_pages(&mut self, root: StepName, now: u64) -> (n: Option<usize>)
        requires
            old(self).holds(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).only_engine(
                &*old(self),
            ) && final(self).no_new_step(&*old(self)),
    {
        let ghost old = *self;
        proof {
            old.lemma_marks_begin();
        }
        let _far = self.policy.host_cache.as_ref()?;
        let (text, upto) = self.reusable_prompt_bytes(root)?;
        let mut n: Option<usize> = None;
        if let Some(a) = &mut self.policy.cache {
            if let Some((lacks, _free)) = self.handle.missing_window_pages(
                a,
                text.as_slice(),
                upto,
                now,
            ) {
                n = Some(lacks);
            }
        }
        proof {
            self.lemma_marks_end(old);
        }
        n
    }

    /// The request at `root` gets slot `q` to be restored (`EngineHandle::begin_restore`): the step
    /// that it resumes from then, and how many tokens come before that.
    fn begin_restore(&mut self, root: StepName, q: usize) -> (r: Option<(StepName, usize)>)
        requires
            old(self).holds(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).only_engine(
                &*old(self),
            ) && final(self).no_new_step(&*old(self)),
    {
        let ghost old = *self;
        proof {
            old.lemma_marks_begin();
        }
        let _far = self.policy.host_cache.as_ref()?;
        let (text, upto) = self.reusable_prompt_bytes(root)?;
        let mut begun: Option<(StepHandle, usize)> = None;
        if let Some(a) = &mut self.policy.cache {
            if let Some(f) = &mut self.policy.host_cache {
                begun = self.handle.begin_restore(a, f, q, text.as_slice(), upto);
            }
        }
        proof {
            self.lemma_marks_end(old);
        }
        let (step, token_count) = begun?;
        Some((self.step_name(&step), token_count))
    }

    /// **The number that the pools hold a copy's places by**: that of the record that it will be,
    /// plus one, so that none is 0. 0: there are no places in the host's memory, or no number is
    /// left.
    fn next_copy_number(&self) -> u64 {
        if self.path.max_copies_each_way() == 0 {
            return 0;
        }
        self.path.next_record().checked_add(1).unwrap_or(0)
    }

    /// **One copy brings back a piece of what one request lacks**, the one that has waited longest.
    fn submit_restore(&mut self) -> (n: ExecutionTransferCounts)
        requires
            old(self).holds(),
        ensures
            copies_went(*old(self), *final(self)),
    {
        let r = self.submit_next_restore();
        proof {
            reveal(copies_went);
        }
        match r {
            Ok(Some(n)) => n,
            // Nobody waits, or the session has stopped, which every call says from now on.
            _ => no_copy_contents(),
        }
    }

    /// **The oldest copy is over**, out or back, if the host has seen its end or sees it now. A
    /// copy is a record like any other, and one that fails stops the session. So what is asked is
    /// whether the session has taken that record in: with the steps' own waits, or here, if no
    /// step's record stands before it. `false`: there is no copy; or its end was not seen yet; or a
    /// step went before it, and who reads that one's tokens takes it in.
    fn poll_oldest_transfer(&mut self) -> (one: bool)
        requires
            old(self).holds(),
        ensures
            copies_went(*old(self), *final(self)),
    {
        let ghost began = *self;
        proof {
            assert(copies_went(began, began)) by {
                reveal(copies_went);
                lemma_grew_same(began);
            }
        }
        if self.fault.is_some() {
            return false;
        }
        let oldest = match &self.policy.host_cache {
            Some(f) => f.oldest(),
            None => None,
        };
        let Some((copy, until)) = oldest else {
            return false;
        };
        // The number of a copy is one more than its first record's, and its records stand one after
        // the other. So it is not over before that many are taken in, whatever the pools say of its
        // last.
        let until = if until < copy {
            copy
        } else {
            until
        };
        let mut taken_in = ReadoutCalls::collected(&self.reads);
        while taken_in < until
            invariant
                began == *old(self) && copies_went(began, *self) && self.holds()
                    && self.fault is None && taken_in == self.collected(),
            decreases
                    if taken_in < until {
                        until - taken_in
                    } else {
                        0
                    },
        {
            // One of its own is taken in here, for no step may be there that would. A step's is
            // left to who reads its tokens.
            if copy > taken_in + 1 {
                return false;
            }
            let ghost before = *self;
            let over = self.copy_over();
            proof {
                assert(copies_went(before, *self)) by {
                    reveal(copies_went);
                }
                lemma_copies_twice(began, before, *self);
            }
            if !over {
                return false;
            }
            taken_in = ReadoutCalls::collected(&self.reads);
        }
        let ghost mid = *self;
        self.observe_transfer_end(copy, taken_in);
        proof {
            assert(copies_went(mid, *self)) by {
                reveal(copies_went);
                self.lemma_clients_kept(&mid);
                self.lemma_only_engine(&mid);
            }
            lemma_copies_twice(began, mid, *self);
        }
        true
    }

    /// The end of copy `copy` was seen: the session has taken its record in and still runs, so the
    /// copy ended well (`EngineHandle::observe_transfer_end`). `seen`: so many records are taken
    /// in, all that were collected. An offload is told so only once they are all of its own
    /// (`HostCache::pending_offload`), and what every other copy holds stays held (`copies_held`):
    /// so no step goes in between.
    fn observe_transfer_end(&mut self, copy: u64, seen: u64)
        requires
            old(self).holds() && copy <= seen && seen == old(self).collected(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).only_engine(
                &*old(self),
            ) && final(self).no_new_step(&*old(self)),
            // On each GPU, whichever ended first: no half of a page is on its way still.
            forall|w: Served| #[trigger] old(self).is_run(w) ==> copy_ended(w.d, w.r, (copy, seen)),
    {
        let ghost old = *self;
        proof {
            old.lemma_marks_begin();
            assert forall|w: Served| #[trigger] old.is_run(w) implies copy_ended(
                w.d,
                w.r,
                (copy, seen),
            ) by {
                lemma_copy_over(old, w, (copy, seen));
            }
            lemma_host_cache_words_itself(old.policy.host_cache);
        }
        let ghost mut completed = false;
        if let Some(a) = &mut self.policy.cache {
            if let Some(f) = &mut self.policy.host_cache {
                self.handle.observe_transfer_end(a, f, copy, seen, true);
                proof {
                    completed = true;
                }
            }
        }
        proof {
            if completed {
                lemma_copy_completed(
                    old.copied(),
                    (old.handle.pages(), offload_in_flight(old.policy.host_cache)),
                    (self.handle.pages(), offload_in_flight(self.policy.host_cache)),
                    copy,
                    seen as nat,
                );
            }
            self.lemma_marks_words(old);
        }
    }

    /// The pages of each request that has all it lacked go into the cache too
    /// (`EngineHandle::cache_restored_prefixes`). The slots that may run now, or never will
    /// (`false`), and how many copies are still in flight, offloads and restores.
    fn collect_finished_restores(&mut self) -> (r: (Vec<(usize, bool)>, (u32, u32)))
        requires
            old(self).holds(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).only_engine(
                &*old(self),
            ) && final(self).no_new_step(&*old(self)),
    {
        let ghost old = *self;
        proof {
            old.lemma_marks_begin();
        }
        let mut resolved: Vec<(usize, bool)> = Vec::new();
        let mut n: (u32, u32) = (0, 0);
        if let Some(a) = &mut self.policy.cache {
            if let Some(f) = &mut self.policy.host_cache {
                self.handle.cache_restored_prefixes(a, f);
                resolved = f.take_resolved_waits();
                n = f.copies_in_flight();
            }
        }
        proof {
            // Two calls, one after the other: neither has a new word for a place in the host cache.
            reveal(HostCache::same_fills);
            self.lemma_marks_end(old);
        }
        (resolved, n)
    }

    /// **Nobody wants what request slot `q` waits for any more.** Whether its copy is on its way:
    /// then the request slot keeps its places until that end was seen. If not, and with `tells`,
    /// the request slot is told that it never will have all.
    fn cancel_restore(&mut self, q: usize, tells: bool) -> (waits: bool)
        requires
            old(self).holds(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).only_engine(
                &*old(self),
            ) && final(self).no_new_step(&*old(self)),
    {
        let ghost old = *self;
        proof {
            old.lemma_marks_begin();
        }
        let mut waits = false;
        if let Some(f) = &mut self.policy.host_cache {
            waits = self.handle.cancel_restore(f, q);
            if !waits && tells {
                f.tells(q, false);
            }
        }
        proof {
            // Two calls, one after the other: neither has a new word for a place in the host cache.
            reveal(HostCache::same_fills);
            self.lemma_marks_end(old);
        }
        waits
    }
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> CheckedExecution<'a, P, L, R, F, B, K, W> {
    /// `ExecutionState::cancel_restore`.
    fn cancel_restore(self, q: usize, tells: bool) -> (o: (Self, bool))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && o.0.gate()
                == self.gate(),
    {
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let waits = state.cancel_restore(q, tells);
        proof {
            state.lemma_clients_kept(&before);
            state.lemma_only_engine(&before);
            reveal(steps_let_go);
        }
        (CheckedExecution::again(state, gate, Ghost(before)), waits)
    }

    /// Frees the pages of requests that ended during a restore, before anything else. A request
    /// whose copy is in flight, or was never submitted, keeps its slot:
    /// [`CheckedExecution::poll_transfers`] alone frees one, as it reports the end, so no new
    /// request is in that slot by then and gets an end that is not its own.
    fn release_cancelled_restores(self, active_requests: &mut ServedActiveRequests<W>) -> (o: Self)
        ensures
            steps_let_go(self.execution_state(), o.execution_state()) && o.gate() == self.gate()
                && final(active_requests).there() == old(active_requests).there()
                && final(active_requests).slots_unchanged_since(old(active_requests)),
    {
        let ghost a = self.execution_state();
        proof {
            use_type_invariant(&self);
            lemma_let_go_none(a);
        }
        let gone = active_requests.take_abandoned_held_slots();
        let ghost mid = *active_requests;
        let mut owner = self;
        let mut i: usize = 0;
        while i < gone.len()
            invariant
                steps_let_go(a, owner.execution_state()) && owner.gate() == self.gate()
                    && *active_requests == mid,
            decreases gone@.len() - i,
        {
            let ghost before = owner.execution_state();
            let (next, _waits) = owner.cancel_restore(gone[i] as usize, true);
            owner = next;
            proof {
                lemma_let_go_twice(a, before, owner.execution_state());
            }
            i += 1;
        }
        let ghost before = owner.execution_state();
        let left = active_requests.take_left();
        proof {
            active_requests.lemma_slots_unchanged_since(&mid, old(active_requests));
        }
        let owner = owner.release_request_slots(left.as_slice());
        proof {
            lemma_let_go_twice(a, before, owner.execution_state());
        }
        owner
    }

    /// **What the request at `root` lacks behind a window**
    /// (`ExecutionState::missing_window_pages`): how many pages. Nothing else changes.
    pub fn missing_window_pages(self, root: StepName, now: u64) -> (o: (Self, Option<usize>))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && o.0.gate()
                == self.gate(),
    {
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let n = state.missing_window_pages(root, now);
        proof {
            state.lemma_clients_kept(&before);
            state.lemma_only_engine(&before);
            reveal(steps_let_go);
        }
        (CheckedExecution::again(state, gate, Ghost(before)), n)
    }

    /// `ExecutionState::begin_restore`.
    fn begin_restore_at_root(self, root: StepName, q: usize) -> (o: (
        Self,
        Option<(StepName, usize)>,
    ))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && o.0.gate()
                == self.gate(),
    {
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let begun = state.begin_restore(root, q);
        proof {
            state.lemma_clients_kept(&before);
            state.lemma_only_engine(&before);
            reveal(steps_let_go);
        }
        (CheckedExecution::again(state, gate, Ghost(before)), begun)
    }

    /// **Begins to restore the request in request slot `request_slot`, which was admitted and ran
    /// nothing yet**: it gets a place for every page and state that it lacks, and has no batch row
    /// before [`CheckedExecution::poll_transfers`] names it. How many tokens come before the point
    /// where it resumes then. `None`: nothing was allocated.
    pub fn begin_restore(
        self,
        active_requests: &mut ServedActiveRequests<W>,
        request_slot: u16,
    ) -> (o: (Self, Option<u32>))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && o.0.gate() == self.gate()
                && final(active_requests).there() == old(active_requests).there(),
    {
        let ghost a = self.execution_state();
        let owner = self.release_cancelled_restores(active_requests);
        let ghost b = owner.execution_state();
        let Some(root) = active_requests.unstarted_request_root(request_slot) else {
            return (owner, None);
        };
        let (owner, begun) = owner.begin_restore_at_root(root, request_slot as usize);
        let ghost c = owner.execution_state();
        proof {
            lemma_let_go_twice(a, b, c);
        }
        let Some((step, token_count)) = begun else {
            return (owner, None);
        };
        if token_count <= u32::MAX as usize && active_requests.resume_after_cached_prefix(
            request_slot,
            step,
            token_count as u32,
        ) {
            active_requests.held_by_a_copy(request_slot);
            return (owner, Some(token_count as u32));
        }
        // The request slots know of no such request there: its places go back.

        let (owner, _never_went) = owner.cancel_restore(request_slot as usize, false);
        let ghost d = owner.execution_state();
        let (owner, _left) = owner.update_request_slot(
            request_slot as usize,
            RequestSlotUpdate::Leave,
        );
        proof {
            lemma_let_go_twice(a, c, d);
            lemma_let_go_twice(a, d, owner.execution_state());
        }
        (owner, None)
    }

    /// **One copy brings back a piece of what the request lacks that has waited longest.**
    pub fn submit_restore(self, active_requests: &mut ServedActiveRequests<W>) -> (o: (
        Self,
        ExecutionTransferCounts,
    ))
        ensures
            copies_went(self.execution_state(), o.0.execution_state()) && o.0.gate() == self.gate()
                && final(active_requests).there() == old(active_requests).there(),
    {
        let ghost a = self.execution_state();
        proof {
            use_type_invariant(&self);
            lemma_let_go_none(a);
            lemma_copies_twice(a, a, a);
        }
        if self.state.policy.host_cache.is_none() {
            return (self, no_copy_contents());
        }
        let owner = self.release_cancelled_restores(active_requests);
        let ghost b = owner.execution_state();
        let (mut state, gate) = owner.apart();
        let n = state.submit_restore();
        proof {
            reveal(copies_went);
            state.lemma_clients_kept(&b);
            lemma_copies_twice(a, b, *state);
        }
        (CheckedExecution::again(state, gate, Ghost(b)), n)
    }

    /// `ExecutionState::poll_oldest_transfer`.
    fn poll_oldest_transfer(self) -> (o: (Self, bool))
        ensures
            copies_went(self.execution_state(), o.0.execution_state()) && o.0.gate() == self.gate(),
    {
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let one = state.poll_oldest_transfer();
        proof {
            reveal(copies_went);
            state.lemma_clients_kept(&before);
        }
        (CheckedExecution::again(state, gate, Ghost(before)), one)
    }

    /// `ExecutionState::collect_finished_restores`.
    #[allow(clippy::type_complexity, reason = "the owner, the request slots whose copies are over, and how many are on their way")]
    fn collect_finished_restores(self) -> (o: (Self, (Vec<(usize, bool)>, (u32, u32))))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && o.0.gate()
                == self.gate(),
    {
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let done = state.collect_finished_restores();
        proof {
            state.lemma_clients_kept(&before);
            state.lemma_only_engine(&before);
            reveal(steps_let_go);
        }
        (CheckedExecution::again(state, gate, Ghost(before)), done)
    }

    /// **Every copy whose end the host sees is over.** `came` gets the request slots that may run
    /// now, and with `false` those whose copy failed. How many copies are on their way still, out
    /// and back.
    pub fn poll_transfers(
        self,
        active_requests: &mut ServedActiveRequests<W>,
        came: &mut Vec<(u16, bool)>,
    ) -> (o: (Self, (u32, u32)))
        ensures
            copies_went(self.execution_state(), o.0.execution_state()) && o.0.gate() == self.gate()
                && final(active_requests).there() == old(active_requests).there(),
    {
        let ghost a = self.execution_state();
        proof {
            use_type_invariant(&self);
            lemma_let_go_none(a);
            lemma_copies_twice(a, a, a);
        }
        came.clear();
        if self.state.policy.host_cache.is_none() {
            return (self, (0, 0));
        }
        let ghost gate = self.gate();
        let mut owner = self.release_cancelled_restores(active_requests);
        proof {
            lemma_copies_twice(a, a, owner.execution_state());
        }
        let mut turns: usize = 0;
        // Each turn takes one copy off the list, so the bound is never met.
        while turns < usize::MAX
            invariant
                copies_went(a, owner.execution_state()) && owner.gate() == gate
                    && active_requests.there() == old(active_requests).there(),
            decreases usize::MAX - turns,
        {
            let ghost before = owner.execution_state();
            let (next, one) = owner.poll_oldest_transfer();
            owner = next;
            proof {
                lemma_copies_twice(a, before, owner.execution_state());
            }
            if !one {
                break;
            }
            turns += 1;
        }
        let ghost before = owner.execution_state();
        let (owner, (resolved, n)) = owner.collect_finished_restores();
        proof {
            lemma_copies_twice(a, before, owner.execution_state());
        }
        let mut i: usize = 0;
        while i < resolved.len()
            invariant
                active_requests.there() == old(active_requests).there(),
            decreases resolved@.len() - i,
        {
            let (q, whole) = resolved[i];
            // The request slots' numbers have 16 bits.
            if q <= u16::MAX as usize {
                came.push((q as u16, whole));
                active_requests.copy_over(q as u16);
            }
            i += 1;
        }
        (owner, n)
    }

    /// So many pages may be on their way there at once, and as many back
    /// (`PathParts::max_copies_each_way`). 0: the start asked for no places in the host's memory,
    /// or this session's cache can use none.
    pub fn max_copies(&self) -> (n: u32) {
        if self.state.policy.host_cache.is_none() {
            return 0;
        }
        self.state.path.max_copies_each_way()
    }
}

} // verus!
