//! **The way out, and room on the card, as the session's owner asks for them.**
use super::*;
#[cfg(verus_keep_ghost)]
use super::submit_offload::{goes_held, values_held};
#[cfg(verus_keep_ghost)]
use super::super::super::{
    copies_filled::lemma_host_cache_words_itself,
    copies_held::{lemma_offload_begins, lemma_offload_sent, offload_in_flight},
};

verus! {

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
    /// **Submits one offload**, up to `most` pages of a prefix that no request reads, unless
    /// `enough` pages are free (`EngineHandle::choose_offload`).
    fn submit_offload(&mut self, most: usize, enough: usize) -> (n: ExecutionTransferCounts)
        requires
            old(self).holds(),
        ensures
            copies_went(*old(self), *final(self)),
    {
        let ghost old = *self;
        proof {
            old.lemma_marks_begin();
            reveal(copies_went);
            lemma_host_cache_words_itself(old.policy.host_cache);
        }
        let copy = self.next_copy_number();
        let mut went: Option<OffloadList> = None;
        if copy > 0 && self.fault.is_none() {
            if let Some(a) = &mut self.policy.cache {
                if let Some(f) = &mut self.policy.host_cache {
                    went = self.handle.choose_offload(a, f, most, enough, copy);
                }
            }
        }
        proof {
            if went is Some {
                lemma_offload_begins(
                    old.copied(),
                    (old.handle.pages(), offload_in_flight(old.policy.host_cache)),
                    (self.handle.pages(), offload_in_flight(self.policy.host_cache)),
                    old.reads.collected(),
                );
            }
            self.lemma_marks_words(old);
            self.lemma_clients_kept(&old);
            self.lemma_only_engine(&old);
            assert(went matches Some(g) ==> goes_held(
                self.handle.pages(),
                offload_in_flight(self.policy.host_cache),
                g,
            )) by {
                reveal(goes_held);
                reveal(values_held);
            }
        }
        let ghost mid = *self;
        match went {
            Some(goes) => {
                let n = self.submit_offload_batches(&goes);
                let ghost sent = *self;
                proof {
                    lemma_copies_twice(old, mid, sent);
                }
                self.record_last_offload_batch();
                proof {
                    lemma_copies_twice(old, sent, *self);
                }
                n
            },
            None => no_copy_contents(),
        }
    }

    /// The copy out that has just gone is over with the last record that went, whichever way its
    /// sending ended.
    fn record_last_offload_batch(&mut self)
        requires
            old(self).holds(),
        ensures
            copies_went(*old(self), *final(self)),
    {
        let ghost old = *self;
        proof {
            old.lemma_marks_begin();
            reveal(copies_went);
            lemma_host_cache_words_itself(old.policy.host_cache);
        }
        let records = self.path.next_record();
        // In a session that stopped nothing is held any more, and no step goes.
        if self.fault.is_some() {
            return;
        }
        if let Some(f) = &mut self.policy.host_cache {
            f.set_offload_end(records);
        }
        proof {
            old.lemma_said_len();
            if let Some(offload) = offload_in_flight(old.policy.host_cache) {
                lemma_offload_sent(
                    old.copied(),
                    old.handle.pages(),
                    offload,
                    records,
                    old.reads.collected(),
                );
            }
            self.lemma_marks_words(old);
            self.lemma_clients_kept(&old);
            self.lemma_only_engine(&old);
        }
    }

    /// **Room for what the request at `root` would restore** (`EngineHandle::make_device_room`):
    /// `want` pages of whole texts, and its own stay. How many were evicted, and how many of them
    /// are free or will be once the copies in flight end.
    fn make_room_for_restore(&mut self, root: StepName, want: usize) -> (n: (usize, usize))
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
        let mut n: (usize, usize) = (0, 0);
        if let Some((text, upto)) = self.reusable_prompt_bytes(root) {
            if let Some(a) = &mut self.policy.cache {
                if let Some(f) = &self.policy.host_cache {
                    // Room behind a window is asked for by itself (`evict_prefix_pages`): it is
                    // another store's.
                    let (went, (there, _near)) = self.handle.make_device_room(
                        a,
                        f,
                        (want, 0),
                        Some((text.as_slice(), upto)),
                    );
                    n = (went, there);
                }
            }
        }
        proof {
            self.lemma_marks_end(old);
        }
        n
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
    /// **Room for what the request at `root` would restore**
    /// (`ExecutionState::make_room_for_restore`).
    pub fn make_room_for_restore(
        self,
        active_requests: &mut ServedActiveRequests<W>,
        root: StepName,
        want: usize,
    ) -> (o: (Self, (usize, usize)))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && o.0.gate() == self.gate()
                && final(active_requests).there() == old(active_requests).there(),
    {
        let ghost a = self.execution_state();
        let owner = self.release_cancelled_restores(active_requests);
        let ghost before = owner.execution_state();
        let (mut state, gate) = owner.apart();
        let n = state.make_room_for_restore(root, want);
        proof {
            state.lemma_clients_kept(&before);
            state.lemma_only_engine(&before);
            assert(steps_let_go(before, *state)) by {
                reveal(steps_let_go);
            }
            lemma_let_go_twice(a, before, *state);
        }
        (CheckedExecution::again(state, gate, Ghost(before)), n)
    }

    /// **One copy of a token sequence that rests goes to the host's memory**, at most `most` pages,
    /// from its end on. Nothing goes while `enough` pages of the card are free or lie there too;
    /// the largest number: that is not asked.
    pub fn submit_offload(
        self,
        active_requests: &mut ServedActiveRequests<W>,
        most: u32,
        enough: u32,
    ) -> (o: (Self, ExecutionTransferCounts))
        ensures
            copies_went(self.execution_state(), o.0.execution_state()) && o.0.gate() == self.gate()
                && final(active_requests).there() == old(active_requests).there(),
    {
        let ghost a = self.execution_state();
        if self.state.policy.host_cache.is_none() {
            proof {
                use_type_invariant(&self);
                lemma_let_go_none(a);
                lemma_copies_twice(a, a, a);
            }
            return (self, no_copy_contents());
        }
        let owner = self.release_cancelled_restores(active_requests);
        let ghost before = owner.execution_state();
        let (mut state, gate) = owner.apart();
        let n = state.submit_offload(
            most as usize,
            if enough == u32::MAX {
                usize::MAX
            } else {
                enough as usize
            },
        );
        proof {
            reveal(copies_went);
            state.lemma_clients_kept(&before);
            lemma_copies_twice(a, before, *state);
        }
        (CheckedExecution::again(state, gate, Ghost(before)), n)
    }
}

} // verus!
