//! **Records of prompts that leave no state, where the states follow rounds**
//! (`EngineHandle::record_without_states`). A block that is written in rounds goes on from the
//! round before it. The steps of its prompt fill the pages and leave no state, so their record
//! names no unit, and the request's last round stays as it is.
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::for_session::{undelivered_output_at, batched_request_feeds};
#[cfg(verus_keep_ghost)]
use crate::session::readouts::collect::feed_matches_request;
use crate::session::readouts::collect::ReadyFeed;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::request_cells::states::units_stand;

verus! {

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// Whether the steps of an answer are rounds of a block, each with the round before it to go
    /// on from.
    pub fn request_slots_follow_rounds(&self) -> (b: bool)
        ensures
            b == self.pages().follows_rounds(),
    {
        self.pages.follows_rounds_now()
    }

    /// Whether the model keeps states and they follow rounds.
    pub fn states_follow_rounds(&self) -> (b: bool)
        requires
            self.inv(),
        ensures
            b ==> self.pages().follows_rounds(),
    {
        self.pages.follows_rounds_now() && self.pages.keeps_states()
    }

    /// **Looks up the batched requests of a record whose plan leaves no state**, in their request
    /// slots, as `resolve_batched_requests_in_slots` does. Refused where the states follow the
    /// pages: the next record would go on from a state that lacks these steps.
    pub fn resolve_without_states(
        &self,
        requests: &[InvocationPart],
        back: &[Option<ReadyFeed<'_>>],
        request_slots: &[u16],
    ) -> (r: Result<ResolvedBatchedRequests, CallRefusal>)
        requires
            self.inv(),
            forall|i: int|
                0 <= i < back@.len() ==> ((#[trigger] back@[i]) matches Some(f)
                    ==> feed_matches_request(*self, f)),
            forall|i: int, j: int|
                0 <= i < j < request_slots@.len() ==> (#[trigger] request_slots@[i]) != (
                #[trigger] request_slots@[j]),
        ensures
            r matches Ok(x) ==> ready(*self, requests@, x) && x.request_slots.without_state
                && x.request_slots.intermediate_states is None,
            r is Ok ==> forall|i: int|
                0 <= i < requests@.len() ==> batched_request_feeds(
                    *self,
                    (#[trigger] requests@[i]).link,
                    undelivered_output_at(back@, i),
                ),
            r is Ok ==> reads_input_chains(self.steps().schema()) && table_order(requests@),
            r matches Err(why) ==> !(why is Faulted),
    {
        if !self.pages.follows_rounds_now() {
            return Err(CallRefusal::Unsupported);
        }
        let mut x = self.resolve_batched_requests_in_slots(requests, back, request_slots)?;
        x.request_slots.without_state = true;
        x.request_slots.per_step_states = None;
        Ok(x)
    }

    /// **Submits a record whose batched requests leave no state**
    /// (`record_batched_requests_in_slots` for others). It cannot refuse.
    pub(super) fn record_without_states(
        &mut self,
        requests: &[InvocationPart],
        x: &ResolvedBatchedRequests,
        k: u64,
        there: &mut StatesStoreHalf,
    ) -> (o: Ragged<StepHandle>)
        requires
            old(there).name() == old(self).states_name(),
            old(self).inv() && requests@.len() > 0 && old(self).pages().follows_rounds(),
            links_next(old(self).steps(), requests@, x.requests@),
            batched_requests_in_request_slots(
                old(self).pages(),
                old(self).steps(),
                requests@,
                x.requests@,
                x.request_slots.slots_and_last_steps@,
                x.request_slots.counts@,
            ),
            k > old(self).pages().stores().last_invocations().0,
        ensures
            final(self).inv(),
            final(self).same_except_records(*old(self)),
            final(self).taken() == padded(
                old(self).taken(),
                k - 1,
                cells_of(old(self).chain_stores()),
            ).push(taken_at(old(self).pages(), x.requests@, x.request_slots.slots_and_last_steps@)),
            final(self).taken().len() == k,
            final(self).steps().step_graph().steps.len() == old(
                self,
            ).steps().step_graph().steps.len() + steps_before_request(
                x.requests@,
                old(self).steps().step_graph().steps.len() as int,
                x.requests@.len() as int,
            ),
            linked_in_turn(old(self).steps(), links_of(requests@), final(self).steps(), o),
            o@.len() == requests@.len(),
            forall|i: int|
                0 <= i < requests@.len() ==> (#[trigger] o@[i]).len() >= 1 && steps_are(
                    final(self).steps(),
                    o@[i].last(),
                    x.requests@[i].steps,
                ),
            units_stand(
                old(self).pages().stores().units(),
                final(self).pages().stores().units(),
                -1,
            ),
            final(there).name() == old(there).name() && final(there).seen() == units_of(
                final(self).pages(),
            ),
    {
        let (xs, on, counts) = (
            x.requests.as_slice(),
            x.request_slots.slots_and_last_steps.as_slice(),
            x.request_slots.counts.as_slice(),
        );
        let ghost (was, rs) = (*self, batched_requests_by_slot(xs@, on@));
        proof {
            self.lemma_pages();
            self.lemma_going(requests@, xs@, on@, counts@);
        }
        self.pages.launch_without_states(k, on, counts, Ghost(rs));
        self.recurrent_states.publish_units(there, Ghost(units_of(self.pages)));
        let o = self.link_batched_requests_in_slots(
            requests,
            xs,
            k,
            Ghost(was),
            Ghost(on@),
            Ghost(counts@),
        );
        proof {
            reveal(RequestSlotPages::launched_from);
            reveal(RequestSlotPages::request_slots_updated);
            was.lemma_batched_requests_have_request_slots(requests@, xs@, on@, counts@);
        }
        self.ends_ahead(on, counts);
        o
    }
}

} // verus!
