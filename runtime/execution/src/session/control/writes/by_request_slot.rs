//! **Looks up the batched requests of a record in their request slots**
//! ([`EngineHandle::resolve_batched_requests_in_slots`]). [`EngineHandle::resolve_apart`] checks
//! whether each link may be made and computes the numbers that its steps get. It asks nothing of
//! the pages.
use super::super::apart::check_last_input_tokens;
#[cfg(verus_keep_ghost)]
use super::super::apart_rows::{
    lemma_links_ready, lemma_no_batched_request_ways, links_next, no_intermediate_states,
};
use super::super::batched_requests::in_table_order;
#[cfg(verus_keep_ghost)]
use super::super::batched_requests::table_order;
#[cfg(verus_keep_ghost)]
use super::super::reads_input_chains;
use super::super::CallRefusal;
use super::*;
#[cfg(verus_keep_ghost)]
use crate::session::readouts::collect::feed_matches_request;
use crate::session::readouts::collect::ReadyLink;

verus! {

/// The first `xs.len()` batched requests have their numbers, one request after another.
#[verifier::opaque]
spec fn numbered_so_far(
    d: Lineage,
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
) -> bool {
    &&& in_turn(xs, d.step_graph().steps.len() as int)
    &&& forall|j: int|
        0 <= j < xs.len() ==> next_are(
            d,
            requests[j].link,
            (#[trigger] xs[j]).steps.first as int,
            xs[j].steps,
        ) && xs[j].steps.first + xs[j].steps.count <= usize::MAX && xs[j].batch_index
            == requests[j].batch_index
}

/// No batched request has its numbers yet.
proof fn lemma_none_numbered(d: Lineage, requests: Seq<InvocationPart>)
    ensures
        numbered_so_far(d, requests, Seq::empty()),
{
    reveal(numbered_so_far);
}

/// One more batched request has its numbers.
proof fn lemma_one_numbered(
    d: Lineage,
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    x: BatchedRequestNumbers,
)
    requires
        numbered_so_far(d, requests, xs),
        next_are(
            d,
            requests[xs.len() as int].link,
            next_number(xs, d.step_graph().steps.len() as int),
            x.steps,
        ),
        x.steps.first + x.steps.count <= usize::MAX && x.batch_index
            == requests[xs.len() as int].batch_index,
    ensures
        numbered_so_far(d, requests, xs.push(x)),
{
    reveal(numbered_so_far);
    let n0 = d.step_graph().steps.len() as int;
    super::super::rows::lemma_next_first(
        d,
        requests[xs.len() as int].link,
        next_number(xs, n0),
        x.steps,
    );
    let new = xs.push(x);
    assert forall|j: int| 0 < j < new.len() implies (#[trigger] new[j]).steps.first == new[j
        - 1].steps.first + new[j - 1].steps.count by {
        if j < xs.len() {
            assert(new[j] == xs[j] && new[j - 1] == xs[j - 1]);
        }
    }
}

/// Batched requests that were tested and have their numbers may be linked.
proof fn lemma_numbered_all<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    requests: Seq<InvocationPart>,
    back: Back<'_, '_>,
    xs: Seq<BatchedRequestNumbers>,
)
    requires
        xs.len() == requests.len() && last_input_tokens_once(h.steps(), requests),
        allowed(h, requests, back, requests.len() as int),
        numbered_so_far(h.steps(), requests, xs),
    ensures
        links_next(h.steps(), requests, xs) && xs.len() == requests.len(),
        forall|i: int|
            0 <= i < requests.len() ==> (#[trigger] xs[i]).batch_index == requests[i].batch_index,
{
    reveal(numbered_so_far);
    reveal(links_next);
    lemma_allowed_all(h, requests, back);
}

/// Batched request `i` was looked up in the request slot `request_slots[i]`.
#[verifier::opaque]
pub open spec fn at_each_request_slot(x: ResolvedBatchedRequests, request_slots: Seq<u16>) -> bool {
    x.request_slots.slots_and_last_steps@.len() == request_slots.len() && forall|i: int|
        0 <= i < request_slots.len() ==> (#[trigger] x.request_slots.slots_and_last_steps@[i]).0
            == request_slots[i]
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// Looks up every batched request of a record: whether its link may be made, with the output in
    /// `back` that it may feed, and the numbers that its steps would get, one request after
    /// another. Changes nothing. Refused: a graph with a store that is not read along the input
    /// chain (`Unsupported`), batched requests that are not in the order of the block table
    /// (`BadBinding`), step numbers that do not fit (`Full`), a link that may not be made, and two
    /// batched requests that take in the last input token of one request.
    pub fn resolve_apart(&self, requests: &[InvocationPart], back: &[Option<ReadyFeed<'_>>]) -> (r:
        Result<Vec<BatchedRequestNumbers>, CallRefusal>)
        requires
            self.inv(),
            forall|i: int|
                0 <= i < back@.len() ==> ((#[trigger] back@[i]) matches Some(x)
                    ==> feed_matches_request(*self, x)),
        ensures
            r matches Ok(xs) ==> links_next(self.steps(), requests@, xs@) && xs@.len()
                == requests@.len() && forall|i: int|
                0 <= i < requests@.len() ==> (#[trigger] xs@[i]).batch_index
                    == requests@[i].batch_index,
            r matches Ok(xs) ==> no_intermediate_states(xs@),
            r is Ok ==> forall|i: int|
                0 <= i < requests@.len() ==> batched_request_feeds(
                    *self,
                    (#[trigger] requests@[i]).link,
                    undelivered_output_at(back@, i),
                ),
            r is Ok ==> reads_input_chains(self.steps().schema()) && table_order(requests@),
            r matches Err(why) ==> !(why is Faulted),
    {
        self.resolve_numbers(requests, Some(back))
    }

    /// The same, also before the tokens arrive: with `None` for `back` it checks no token.
    fn resolve_numbers(&self, requests: &[InvocationPart], back: Back<'_, '_>) -> (r: Result<
        Vec<BatchedRequestNumbers>,
        CallRefusal,
    >)
        requires
            self.inv(),
            back matches Some(b) ==> forall|i: int|
                0 <= i < b@.len() ==> ((#[trigger] b@[i]) matches Some(x) ==> feed_matches_request(
                    *self,
                    x,
                )),
        ensures
            r matches Ok(xs) ==> links_next(self.steps(), requests@, xs@) && xs@.len()
                == requests@.len() && forall|i: int|
                0 <= i < requests@.len() ==> (#[trigger] xs@[i]).batch_index
                    == requests@[i].batch_index,
            r matches Ok(xs) ==> no_intermediate_states(xs@),
            r is Ok ==> (back matches Some(b) ==> forall|i: int|
                0 <= i < requests@.len() ==> batched_request_feeds(
                    *self,
                    (#[trigger] requests@[i]).link,
                    undelivered_output_at(b@, i),
                )),
            r is Ok ==> reads_input_chains(self.steps().schema()) && table_order(requests@),
            r matches Err(why) ==> !(why is Faulted),
    {
        if !self.whole {
            return Err(CallRefusal::Unsupported);
        }
        if !in_table_order(requests) {
            return Err(CallRefusal::BadBinding);
        }
        let Some(first) = self.steps_made() else {
            return Err(CallRefusal::Full);
        };
        let mut next = first;
        let mut xs: Vec<BatchedRequestNumbers> = Vec::with_capacity(requests.len());
        let mut i: usize = 0;
        proof {
            lemma_allowed_none(*self, requests@, back);
            lemma_none_numbered(self.steps(), requests@);
            assert(xs@ =~= Seq::empty());
            reveal(no_intermediate_states);
        }
        while i < requests.len()
            invariant
                self.inv(),
                i <= requests@.len() && xs@.len() == i,
                next == next_number(xs@, self.steps().step_graph().steps.len() as int),
                back matches Some(b) ==> forall|j: int|
                    0 <= j < b@.len() ==> ((#[trigger] b@[j]) matches Some(x)
                        ==> feed_matches_request(*self, x)),
                allowed(*self, requests@, back, i as int),
                numbered_so_far(self.steps(), requests@, xs@) && no_intermediate_states(xs@),
            decreases requests@.len() - i,
        {
            match back {
                Some(b) => {
                    let feed = if i < b.len() {
                        b[i].as_ref()
                    } else {
                        None
                    };
                    self.check_link_from(&requests[i].link, feed)?;
                },
                None => self.steps.check_link(&requests[i].link)?,
            }
            let ghost first_of_row = next;
            let steps = super::super::rows::numbers_next(self, &requests[i].link, next)?;
            next =
            match next.checked_add(steps.count as usize) {
                Some(n) => n,
                None => return Err(CallRefusal::Full),
            };
            let x = BatchedRequestNumbers {
                steps,
                batch_index: requests[i].batch_index,
                steps_before_state: None,
            };
            proof {
                super::super::rows::lemma_next_first(
                    self.steps(),
                    requests@[i as int].link,
                    first_of_row as int,
                    steps,
                );
                lemma_allowed_next(*self, requests@, back, i as int);
                lemma_one_numbered(self.steps(), requests@, xs@, x);
                lemma_no_batched_request_ways(xs@, x);
            }
            xs.push(x);
            i += 1;
        }
        proof {
            lemma_allowed_all(*self, requests@, back);
        }
        check_last_input_tokens(self, requests)?;
        proof {
            lemma_numbered_all(*self, requests@, back, xs@);
        }
        Ok(xs)
    }

    /// **Looks up the batched requests of a record in their request slots.** `request_slots`: the
    /// request slot of each batched request, no two the same. Refused with `NotStored`, in addition
    /// to what `resolve_apart` refuses: a request slot that is free or that continues from another
    /// step, and one whose pages have no room for the new steps.
    pub fn resolve_batched_requests_in_slots(
        &self,
        requests: &[InvocationPart],
        back: &[Option<ReadyFeed<'_>>],
        request_slots: &[u16],
    ) -> (r: Result<ResolvedBatchedRequests, CallRefusal>)
        requires
            self.inv(),
            forall|i: int|
                0 <= i < back@.len() ==> ((#[trigger] back@[i]) matches Some(x)
                    ==> feed_matches_request(*self, x)),
            forall|i: int, j: int|
                0 <= i < j < request_slots@.len() ==> (#[trigger] request_slots@[i]) != (
                #[trigger] request_slots@[j]),
        ensures
            r matches Ok(x) ==> ready(*self, requests@, x)
                && x.request_slots.intermediate_states is None && !x.request_slots.without_state,
            r is Ok ==> forall|i: int|
                0 <= i < requests@.len() ==> batched_request_feeds(
                    *self,
                    (#[trigger] requests@[i]).link,
                    undelivered_output_at(back@, i),
                ),
            r is Ok ==> reads_input_chains(self.steps().schema()) && table_order(requests@),
            r matches Err(why) ==> !(why is Faulted),
    {
        let xs = self.resolve_apart(requests, back)?;
        self.resolve_places(requests, xs, request_slots)
    }

    /// **Looks up the batched requests of a record in their request slots, before the tokens that
    /// they continue from arrive.** It checks no token: `check_fed` does that once they have
    /// arrived. Batched request `i` is in the request slot `request_slots[i]`. Two request slots
    /// whose token sequences begin alike do not stand for each other.
    pub fn resolve_batched_requests_in_slots_late(
        &self,
        requests: &[InvocationPart],
        request_slots: &[u16],
    ) -> (r: Result<ResolvedBatchedRequests, CallRefusal>)
        requires
            self.inv(),
            forall|i: int, j: int|
                0 <= i < j < request_slots@.len() ==> (#[trigger] request_slots@[i]) != (
                #[trigger] request_slots@[j]),
        ensures
            r matches Ok(x) ==> ready(*self, requests@, x) && at_each_request_slot(
                x,
                request_slots@,
            ),
            r is Ok ==> reads_input_chains(self.steps().schema()) && table_order(requests@),
            r matches Err(why) ==> !(why is Faulted),
    {
        let xs = self.resolve_numbers(requests, None)?;
        self.resolve_places(requests, xs, request_slots)
    }

    /// The batched requests with the numbers `xs`, in their request slots.
    fn resolve_places(
        &self,
        requests: &[InvocationPart],
        xs: Vec<BatchedRequestNumbers>,
        request_slots: &[u16],
    ) -> (r: Result<ResolvedBatchedRequests, CallRefusal>)
        requires
            self.inv(),
            links_next(self.steps(), requests@, xs@) && xs@.len() == requests@.len() && forall|
                i: int,
            |
                0 <= i < requests@.len() ==> (#[trigger] xs@[i]).batch_index
                    == requests@[i].batch_index,
            no_intermediate_states(xs@),
            forall|i: int, j: int|
                0 <= i < j < request_slots@.len() ==> (#[trigger] request_slots@[i]) != (
                #[trigger] request_slots@[j]),
        ensures
            r matches Ok(x) ==> ready(*self, requests@, x) && at_each_request_slot(
                x,
                request_slots@,
            ) && x.request_slots.intermediate_states is None && !x.request_slots.without_state,
            r matches Err(why) ==> !(why is Faulted),
    {
        proof {
            self.lemma_pages();
        }
        let mut at = BatchedRequestSlots {
            slots_and_last_steps: Vec::with_capacity(requests.len()),
            counts: Vec::with_capacity(requests.len()),
            per_step_states: None,
            intermediate_states: None,
            without_state: false,
            unplaced: 0,
        };
        if !self.check_batched_requests_in_request_slots(
            requests,
            xs.as_slice(),
            request_slots,
            &mut at.slots_and_last_steps,
            &mut at.counts,
        ) {
            return Err(CallRefusal::NotStored);
        }
        proof {
            reveal(at_each_request_slot);
            lemma_links_ready(self.steps(), requests@, xs@);
            assert(at.slots_and_last_steps@.len() == requests@.len()) by {
                reveal(super::super::apart_rows::batched_requests_in_request_slots);
            }
        }
        Ok(ResolvedBatchedRequests { requests: xs, request_slots: at })
    }
}

} // verus!
