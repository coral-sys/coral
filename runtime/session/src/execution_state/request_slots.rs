//! The calls of a running session on its request slots' pages ([`EngineHandle::claim_request_slot`]
//! and the others): each is a turn of the engine alone, as those of `slices.rs`.
#![allow(
    missing_docs,
    reason = "Verus generates undocumented accessors for variants that carry data"
)]
use super::*;

verus! {

/// What a caller asks of a request slot's pages.
#[derive(Clone, Copy)]
pub enum RequestSlotUpdate {
    /// Somebody takes it, without a page: for a caller that names the batched requests of a record
    /// itself. The serving loop's requests take a request slot together with their pages
    /// (`ExecutionState::try_allocate_pages`).
    Claim,
    /// So many of its steps are judged.
    Judged(usize),
    /// Of its last row so many steps stay. 0: none, and its next row goes on from the step before
    /// that one.
    Stays(usize),
    /// Its pages that no later step reads leave.
    Pass,
    /// The state after its last step stays for others.
    Hold,
    /// Its request is over.
    Leave,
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
    /// **Request slot `q` moves**, as `ask` says. `false`: it may not, and nothing changed that a
    /// request could see.
    pub(super) fn update_request_slot(&mut self, q: usize, ask: RequestSlotUpdate) -> (ok: bool)
        requires
            old(self).holds(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).only_engine(
                &*old(self),
            ) && final(self).no_new_step(&*old(self)),
    {
        let ghost old = *self;
        proof {
            old.lemma_unchanged_session();
            old.lemma_engine_inv();
        }
        let ok = match ask {
            RequestSlotUpdate::Claim => self.handle.claim_request_slot(q),
            RequestSlotUpdate::Judged(n) => self.handle.mark_steps_judged(q, n),
            RequestSlotUpdate::Stays(m) => self.handle.accept_step_prefix(q, m),
            RequestSlotUpdate::Pass => self.handle.release_out_of_window_pages(q),
            RequestSlotUpdate::Hold => self.handle.keep_recurrent_state(q),
            RequestSlotUpdate::Leave => self.handle.release_request_slot(q),
        };
        proof {
            self.lemma_engine_transition(old);
        }
        ok
    }

    /// **Pages for the request at slot `q`**, who takes it with them if nobody has it yet
    /// (`EngineHandle::try_allocate_pages`): as many of each of `stores`, at least `least` and at
    /// most `most`, or none.
    pub(super) fn try_allocate_pages(
        &mut self,
        q: usize,
        stores: &[u32],
        least: usize,
        most: usize,
    ) -> (r: Option<usize>)
        requires
            old(self).holds(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).only_engine(
                &*old(self),
            ) && final(self).no_new_step(&*old(self)) && (r matches Some(n) ==> n <= most),
    {
        let ghost old = *self;
        proof {
            old.lemma_unchanged_session();
            old.lemma_engine_inv();
        }
        let n = self.handle.try_allocate_pages(q, stores, least, most);
        proof {
            self.lemma_engine_transition(old);
        }
        n
    }

    /// Each of `stores` has `n` free pages.
    pub(super) fn has_spare(&self, stores: &[u32], n: usize) -> (b: bool)
        requires
            self.holds(),
    {
        let mut i: usize = 0;
        while i < stores.len()
            invariant
                self.holds(),
            decreases stores@.len() - i,
        {
            proof {
                self.lemma_engine_inv();
            }
            match self.free_page_count(stores[i] as usize) {
                Some(free) => if free < n {
                    return false;
                },
                None => return false,
            }
            i += 1;
        }
        true
    }

    /// Somebody has request slot `q`, as the pages know it.
    pub(super) fn request_slot_in_use(&self, q: usize) -> (b: bool)
        requires
            self.holds(),
    {
        proof {
            self.lemma_engine_inv();
        }
        self.handle.request_slot_in_use(q)
    }

    /// How many pages of store `e` are free. `None`: the model has no such store.
    pub(super) fn free_page_count(&self, e: usize) -> (n: Option<usize>)
        requires
            self.holds(),
    {
        proof {
            self.lemma_engine_inv();
        }
        self.handle.free_page_count(e)
    }
}

} // verus!
