//! **Records whose batched requests have steps that may not count, in their request slots**
//! (`EngineHandle::record_steps`). In a model that keeps recurrent states, each step leaves a state
//! of its own, so the verdict can say after which step the request continues. A batched request
//! with more steps than the plan has places for is a piece of a prompt: all its steps count, and it
//! leaves one state, after the last. The request slots' pages do this
//! (`RequestSlotPages::launch_provisional_steps`). This file decides whether the batched requests
//! may be submitted this way, and submits the record.
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::for_session::{undelivered_output_at, batched_request_feeds};
#[cfg(verus_keep_ghost)]
use crate::session::readouts::collect::feed_matches_request;
use crate::session::readouts::collect::ReadyFeed;
use coral_runtime_table_checks::request_cells::StateReadUnit;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::request_cells::{
    states::{states_came, step_states_came, units_stand, units_went, RecurrentStatePool},
    covered, leave_states, step_count_of_first as steps_of, steps_went,
};

verus! {

/// The batched requests of a record as the units take them: the request slot of each, and the
/// numbers of its steps that leave a state.
pub struct PerStepStates {
    /// The request slots.
    pub request_slots: Vec<usize>,
    /// The steps that leave a state, batched request by batched request.
    pub steps_with_state: Ragged<u64>,
    /// Whether the batched request is a piece of a prompt: it has more steps than places, or
    /// continues from no state. Then it leaves one state, after all its steps.
    pub is_prompt_piece: Vec<bool>,
    /// How many states the plan has places for in one batched request.
    pub max_states_per_request: usize,
}

/// How many states a batched request of `n` steps leaves: one after each step, or, as a piece of a
/// prompt, one after them all.
// verus-lint: allow(no-new-open-spec): one of two numbers
pub open spec fn states_left(piece: bool, n: int) -> int {
    if piece {
        1
    } else {
        n
    }
}

/// The step, counted from the batched request's first, after which state `j` is.
// verus-lint: allow(no-new-open-spec): one of two places
pub open spec fn state_behind(piece: bool, n: int, j: int) -> int {
    if piece {
        n - 1
    } else {
        j
    }
}

/// `s` says rightly whether batched request `i` is a piece of a prompt
/// (`state_records::request_is_piece`), by its number of steps and whether its request slot has run
/// any.
// verus-lint: allow(no-new-open-spec): two comparisons
pub open spec fn piece_said(
    x: RequestSlotPages,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    s: PerStepStates,
    i: int,
) -> bool {
    s.is_prompt_piece@[i] == (xs[i].steps.count > s.max_states_per_request || x.chain(
        on[i].0 as int,
    ).len() == 0)
}

/// Entry `i` of `s` is batched request `i`: its request slot, and the numbers of its steps that
/// leave a state.
#[verifier::opaque]
pub open spec fn steps_listed(
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    s: PerStepStates,
    i: int,
) -> bool {
    &&& s.request_slots@[i] == on[i].0 && s.steps_with_state@[i].len() == states_left(
        s.is_prompt_piece@[i],
        xs[i].steps.count as int,
    ) && (xs[i].steps.count > s.max_states_per_request ==> s.is_prompt_piece@[i])
    &&& forall|j: int|
        0 <= j < s.steps_with_state@[i].len() ==> (#[trigger] s.steps_with_state@[i][j])
            == xs[i].steps.first + state_behind(s.is_prompt_piece@[i], xs[i].steps.count as int, j)
}

/// **What a record did to the request slots' units**, if the model keeps states. Each batched
/// request of `x` left its last state in the unit that its request slot names, or one state after
/// each of its steps (`PerStepStates`), or a mid-prompt state in addition to its last one
/// (`IntermediateStates`). No other state was added.
#[verifier::opaque]
pub open spec fn units_moved(
    was: RecurrentStatePool,
    now: RecurrentStatePool,
    x: BatchedRequestSlots,
    k: u64,
) -> bool {
    if x.without_state {
        units_stand(Some(was), Some(now), -1)
    } else {
        match (x.per_step_states, x.intermediate_states) {
            (Some(s), _) => exists|reads: Seq<StateReadUnit>|
                reads.len() == s.request_slots@.len() && (#[trigger] steps_went(
                    was,
                    now,
                    s.request_slots@,
                    s.steps_with_state,
                    reads,
                    k,
                )) && step_states_came(was, now, s.request_slots@, s.request_slots@.len() as int),
            (None, Some(w)) => intermediate_states_stored(
                was,
                now,
                x.slots_and_last_steps@,
                w.entries@,
                k,
            ),
            (None, None) => exists|words: Seq<UnitWords>| #[trigger]
                units_went(
                    was,
                    now,
                    x.slots_and_last_steps@,
                    x.slots_and_last_steps@.len() as int,
                    words,
                    k,
                ) && states_came(was, now, x.slots_and_last_steps@, words),
        }
    }
}

/// **The batched requests may be submitted this way**: every step before them is judged, and if the
/// model keeps states, there are enough free units for the states that they leave.
#[verifier::opaque]
pub open spec fn steps_may_go(
    x: RequestSlotPages,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    s: PerStepStates,
) -> bool {
    &&& xs.len() == on.len() && s.request_slots@.len() == on.len() && s.steps_with_state@.len()
        == on.len() && s.is_prompt_piece@.len() == on.len()
    &&& forall|i: int|
        0 <= i < on.len() ==> #[trigger] steps_listed(xs, on, s, i) && piece_said(x, xs, on, s, i)
            && x.judged_to(on[i].0 as int) == x.chain(
            on[i].0 as int,
        ).len()
    // A round counts always, and goes by `RequestSlotPages::launch`.
    &&& !x.follows_rounds()
    &&& x.stores().units() matches Some(u) ==> steps_of(s.steps_with_state, on.len() as int)
        <= u.free_unit_count() && forall|i: int|
        0 <= i < on.len() ==> (#[trigger] s.steps_with_state@[i]).len() <= u.most()
}

/// **They still may after a wait**: every step before them is still judged, and no unit was taken
/// in the meantime.
pub(in crate::session::control) proof fn lemma_steps_waited(
    x: RequestSlotPages,
    y: RequestSlotPages,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    s: PerStepStates,
)
    requires
        y.same_but_completed(x) && steps_may_go(x, xs, on, s) && forall|i: int|
            0 <= i < on.len() ==> (#[trigger] on[i]).0 < x.stores().request_slot_holders().len(),
    ensures
        steps_may_go(y, xs, on, s),
{
    reveal(steps_may_go);
    reveal(RequestSlotPages::same_but_completed);
    assert forall|i: int| 0 <= i < on.len() implies #[trigger] steps_listed(xs, on, s, i)
        && piece_said(y, xs, on, s, i) && y.judged_to(on[i].0 as int) == y.chain(
        on[i].0 as int,
    ).len() by {
        assert(on[i].0 < x.stores().request_slot_holders().len());
        assert(steps_listed(xs, on, s, i));
        assert(piece_said(x, xs, on, s, i));
        assert(y.judged_to(on[i].0 as int) == x.judged_to(on[i].0 as int) && y.chain(on[i].0 as int)
            == x.chain(on[i].0 as int));
    }
}

/// The sum over the first `n` entries does not depend on the later ones.
proof fn lemma_steps_of(a: Ragged<u64>, b: Ragged<u64>, n: int)
    requires
        0 <= n <= a@.len() && n <= b@.len() && forall|i: int|
            0 <= i < n ==> (#[trigger] a@[i]).len() == b@[i].len(),
    ensures
        steps_of(a, n) == steps_of(b, n),
    decreases n,
{
    if n > 0 {
        lemma_steps_of(a, b, n - 1);
        assert(a@[n - 1].len() == b@[n - 1].len());
    }
}

/// Appends one batched request to `ends`: the numbers of `n` steps from `first` on.
fn list_batched_request(ends: &mut Ragged<u64>, first: u64, n: usize)
    requires
        first + n <= u64::MAX,
    ensures
        final(ends)@.len() == old(ends)@.len() + 1 && final(ends)@.last().len() == n,
        forall|i: int| 0 <= i < old(ends)@.len() ==> #[trigger] final(ends)@[i] == old(ends)@[i],
        forall|j: int| 0 <= j < n ==> (#[trigger] final(ends)@.last()[j]) == first + j,
{
    let ghost was = ends@;
    ends.open_row();
    let mut j: usize = 0;
    while j < n
        invariant
            j <= n && first + n <= u64::MAX && ends@.len() == was.len() + 1 && ends@.last().len()
                == j,
            forall|i: int| 0 <= i < was.len() ==> #[trigger] ends@[i] == was[i],
            forall|x: int| 0 <= x < j ==> (#[trigger] ends@.last()[x]) == first + x,
        decreases n - j,
    {
        ends.push_item(first + j as u64);
        j += 1;
    }
}

/// Whether a batched request that leaves `n` states may be submitted in request slot `q`: every
/// step before it is judged, `room.0` units are free for it, and a batched request may leave at
/// most `room.1` states.
fn batched_request_goes(x: &RequestSlotPages, q: usize, n: usize, room: (usize, usize)) -> (b: bool)
    requires
        x.inv() && q < x.stores().request_slot_holders().len(),
    ensures
        b ==> n <= room.0 && n <= room.1 && x.judged_to(q as int) == x.chain(q as int).len(),
{
    n <= room.0 && n <= room.1 && x.all_judged(q)
}

/// The first `n` batched requests are listed and may be submitted: every step before them is
/// judged, and none leaves more than `most` states.
#[verifier::opaque]
spec fn listed_requests_may_run(
    x: RequestSlotPages,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    s: PerStepStates,
    n: int,
    most: int,
) -> bool {
    forall|k: int|
        0 <= k < n ==> #[trigger] steps_listed(xs, on, s, k) && piece_said(x, xs, on, s, k)
            && x.judged_to(on[k].0 as int) == x.chain(on[k].0 as int).len()
            && s.steps_with_state@[k].len() <= most
}

/// `listed_requests_may_run` for one batched request more: `s` has the batched requests of `was`,
/// followed by batched request `n`.
proof fn lemma_batched_request_goes_too(
    x: RequestSlotPages,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    was: PerStepStates,
    s: PerStepStates,
    n: int,
    most: int,
)
    requires
        listed_requests_may_run(x, xs, on, was, n, most) && was.request_slots@.len() == n
            && was.is_prompt_piece@.len() == n && was.steps_with_state@.len() == n
            && s.max_states_per_request == was.max_states_per_request,
        s.request_slots@ == was.request_slots@.push(on[n].0) && s.is_prompt_piece@.len() == n + 1
            && s.is_prompt_piece@.drop_last() == was.is_prompt_piece@ && s.steps_with_state@.len()
            == n + 1,
        forall|k: int| 0 <= k < n ==> #[trigger] s.steps_with_state@[k] == was.steps_with_state@[k],
        piece_said(x, xs, on, s, n) && s.steps_with_state@[n].len() == states_left(
            s.is_prompt_piece@[n],
            xs[n].steps.count as int,
        ) && s.steps_with_state@[n].len() <= most,
        forall|j: int|
            0 <= j < s.steps_with_state@[n].len() ==> (#[trigger] s.steps_with_state@[n][j])
                == xs[n].steps.first + state_behind(
                s.is_prompt_piece@[n],
                xs[n].steps.count as int,
                j,
            ),
        x.judged_to(on[n].0 as int) == x.chain(on[n].0 as int).len(),
    ensures
        listed_requests_may_run(x, xs, on, s, n + 1, most),
{
    reveal(listed_requests_may_run);
    reveal(steps_listed);
    assert forall|k: int| 0 <= k < n + 1 implies #[trigger] steps_listed(xs, on, s, k)
        && piece_said(x, xs, on, s, k) && x.judged_to(on[k].0 as int) == x.chain(
        on[k].0 as int,
    ).len() && s.steps_with_state@[k].len() <= most by {
        if k < n {
            assert(steps_listed(xs, on, was, k));
            assert(s.steps_with_state@[k] == was.steps_with_state@[k] && s.is_prompt_piece@[k]
                == s.is_prompt_piece@.drop_last()[k] && s.request_slots@[k]
                == was.request_slots@[k]);
        }
    }
}

/// If all batched requests are listed and the free units are enough for them, they may be
/// submitted.
proof fn lemma_listed_may_go(
    x: RequestSlotPages,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    s: PerStepStates,
    most: int,
)
    requires
        listed_requests_may_run(x, xs, on, s, on.len() as int, most) && !x.follows_rounds(),
        xs.len() == on.len() && s.request_slots@.len() == on.len() && s.steps_with_state@.len()
            == on.len() && s.is_prompt_piece@.len() == on.len(),
        x.stores().units() matches Some(u) ==> steps_of(s.steps_with_state, on.len() as int)
            <= u.free_unit_count() && most == u.most(),
    ensures
        steps_may_go(x, xs, on, s),
{
    reveal(steps_may_go);
    reveal(listed_requests_may_run);
    assert forall|i: int| 0 <= i < on.len() implies #[trigger] steps_listed(xs, on, s, i)
        && piece_said(x, xs, on, s, i) && x.judged_to(on[i].0 as int) == x.chain(
        on[i].0 as int,
    ).len() by {
        // On its own, so that the solver considers this entry before it looks at the other two
        // facts.
        assert(steps_listed(xs, on, s, i));
    }
    if let Some(u) = x.stores().units() {
        assert forall|i: int| 0 <= i < on.len() implies (#[trigger] s.steps_with_state@[i]).len()
            <= u.most() by {
            assert(steps_listed(xs, on, s, i));
        }
    }
}

/// A batched request in its request slot runs at least one step, and the numbers of its steps fit a
/// `usize`.
proof fn lemma_batched_request_runs(
    x: RequestSlotPages,
    d: Lineage,
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    counts: Seq<usize>,
    i: int,
)
    requires
        links_next(d, requests, xs) && batched_requests_in_request_slots(
            x,
            d,
            requests,
            xs,
            on,
            counts,
        ) && 0 <= i < requests.len(),
    ensures
        on[i].0 < x.stores().request_slot_holders().len() && 1 <= xs[i].steps.count
            && xs[i].steps.first + xs[i].steps.count <= usize::MAX,
{
    reveal(batched_requests_in_request_slots);
    reveal(links_next);
    assert(batched_request_in_request_slot(x, d, requests[i], xs[i], on[i], counts[i])
        && link_ready(d, requests[i].link));
}

impl PerStepStates {
    /// Appends a batched request of `n` steps from number `first` on, in request slot `q`.
    fn list(&mut self, q: usize, first: u64, n: usize, piece: bool)
        requires
            1 <= n && first + n <= u64::MAX,
        ensures
            final(self).max_states_per_request == old(self).max_states_per_request
                && final(self).request_slots@ == old(self).request_slots@.push(q)
                && final(self).is_prompt_piece@ == old(self).is_prompt_piece@.push(piece),
            final(self).steps_with_state@.len() == old(self).steps_with_state@.len() + 1
                && final(self).steps_with_state@.last().len() == states_left(piece, n as int),
            forall|i: int|
                0 <= i < old(self).steps_with_state@.len()
                    ==> #[trigger] final(self).steps_with_state@[i] == old(
                    self,
                ).steps_with_state@[i],
            forall|j: int|
                0 <= j < final(self).steps_with_state@.last().len() ==> (
                #[trigger] final(self).steps_with_state@.last()[j]) == first + state_behind(
                    piece,
                    n as int,
                    j,
                ),
    {
        self.request_slots.push(q);
        self.is_prompt_piece.push(piece);
        if piece {
            list_batched_request(&mut self.steps_with_state, first + (n - 1) as u64, 1);
        } else {
            list_batched_request(&mut self.steps_with_state, first, n);
        }
    }
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// **Whether the batched requests, which fit their request slots, may be submitted with a state
    /// for each step, or one for a batched request of more than `keeps` steps.** `None`: a step
    /// before one of them still waits for its verdict, a batched request leaves more states than
    /// the request slots were opened for, or too few units are free, which can change when records
    /// are over. Then the same tokens may be submitted one by one in a record of another plan.
    pub fn steps_at(
        &self,
        requests: &[InvocationPart],
        xs: &[BatchedRequestNumbers],
        on: &[(usize, u64)],
        keeps: usize,
        Ghost(counts): Ghost<Seq<usize>>,
    ) -> (s: Option<PerStepStates>)
        requires
            self.inv() && links_next(self.steps(), requests@, xs@)
                && batched_requests_in_request_slots(
                self.pages(),
                self.steps(),
                requests@,
                xs@,
                on@,
                counts,
            ),
        ensures
            s matches Some(s) ==> steps_may_go(self.pages(), xs@, on@, s)
                && s.max_states_per_request == keeps,
    {
        let x = &self.pages;
        proof {
            reveal(pages_right);
            assert(batched_requests_in_request_slots(*x, self.steps(), requests@, xs@, on@, counts)
                && xs@.len() == on@.len() && requests@.len() == on@.len()) by {
                reveal(batched_requests_in_request_slots);
            }
        }
        if x.follows_rounds_now() {
            return None;
        }
        let (room, most) = x.room_for_steps();
        let mut s = PerStepStates {
            request_slots: Vec::with_capacity(on.len()),
            steps_with_state: Ragged::with_capacity(on.len(), on.len()),
            is_prompt_piece: Vec::with_capacity(on.len()),
            max_states_per_request: keeps,
        };
        let mut all: usize = 0;
        let mut i: usize = 0;
        proof {
            reveal(listed_requests_may_run);
        }
        while i < on.len()
            invariant
                self.pages == *x && x.inv() && !x.follows_rounds() && links_next(
                    self.steps(),
                    requests@,
                    xs@,
                ) && batched_requests_in_request_slots(
                    *x,
                    self.steps(),
                    requests@,
                    xs@,
                    on@,
                    counts,
                ),
                xs@.len() == on@.len() && requests@.len() == on@.len() && i <= on@.len()
                    && s.request_slots@.len() == i && s.steps_with_state@.len() == i
                    && s.is_prompt_piece@.len() == i && s.max_states_per_request == keeps,
                all == steps_of(s.steps_with_state, i as int) && all <= room,
                x.stores().units() matches Some(u) ==> room == u.free_unit_count() && most
                    == u.most(),
                listed_requests_may_run(*x, xs@, on@, s, i as int, most as int),
            decreases on@.len() - i,
        {
            proof {
                lemma_batched_request_runs(*x, self.steps(), requests@, xs@, on@, counts, i as int);
            }
            let (q, n) = (on[i].0, xs[i].steps.count as usize);
            // A batched request with more steps than places, or with no state before it, is a piece
            // of a prompt and leaves one state, after its last step.
            let piece = n > keeps || x.steps_of(q) == 0;
            let left = if piece {
                1
            } else {
                n
            };
            if !batched_request_goes(x, q, left, (room - all, most)) {
                return None;
            }
            let ghost was = s;
            s.list(q, xs[i].steps.first as u64, n, piece);
            all += left;
            proof {
                lemma_steps_of(was.steps_with_state, s.steps_with_state, i as int);
                assert(s.steps_with_state@.last() == s.steps_with_state@[i as int]
                    && s.is_prompt_piece@.drop_last() == was.is_prompt_piece@);
                lemma_batched_request_goes_too(*x, xs@, on@, was, s, i as int, most as int);
            }
            i += 1;
        }
        proof {
            assert(i as int == on@.len() && *x == self.pages());
            lemma_listed_may_go(*x, xs@, on@, s, most as int);
        }
        Some(s)
    }

    /// **Resolves the batched requests of a record whose plan keeps a state after each step**
    /// (`resolve_batched_requests_in_slots` for any other plan). It refuses what that function
    /// refuses, and also if there is no place for so many states (`StatesUnkept`, see
    /// `EngineHandle::steps_at`). `keeps`: how many states the plan has places for in one batched
    /// request.
    pub fn resolve_steps(
        &self,
        requests: &[InvocationPart],
        back: &[Option<ReadyFeed<'_>>],
        request_slots: &[u16],
        keeps: usize,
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
                && x.request_slots.per_step_states is Some,
            r is Ok ==> forall|i: int|
                0 <= i < requests@.len() ==> batched_request_feeds(
                    *self,
                    (#[trigger] requests@[i]).link,
                    undelivered_output_at(back@, i),
                ),
            r is Ok ==> reads_input_chains(self.steps().schema()) && table_order(requests@),
            r matches Err(why) ==> !(why is Faulted),
    {
        let mut x = self.resolve_batched_requests_in_slots(requests, back, request_slots)?;
        proof {
            lemma_links_next(self.steps(), requests@, x.requests@);
        }
        let Some(steps) = self.steps_at(
            requests,
            x.requests.as_slice(),
            x.request_slots.slots_and_last_steps.as_slice(),
            keeps,
            Ghost(x.request_slots.counts@),
        ) else {
            return Err(CallRefusal::StatesUnkept);
        };
        x.request_slots.per_step_states = Some(steps);
        Ok(x)
    }

    /// **Submits a record whose steps may not all count** (`record_batched_requests_in_slots` for
    /// others). Each step leaves a state of its own, or a piece of a prompt leaves one, in the unit
    /// that `RequestSlotPages::stores` names, and `reads` gets the state that each batched request
    /// continues from. It cannot refuse.
    pub fn record_steps(
        &mut self,
        requests: &[InvocationPart],
        x: &ResolvedBatchedRequests,
        s: &PerStepStates,
        reads: &mut Vec<StateReadUnit>,
        k: u64,
        there: &mut StatesStoreHalf,
    ) -> (o: Ragged<StepHandle>)
        requires
            old(there).name() == old(self).states_name(),
            old(self).inv() && requests@.len() > 0,
            links_next(old(self).steps(), requests@, x.requests@),
            batched_requests_in_request_slots(
                old(self).pages(),
                old(self).steps(),
                requests@,
                x.requests@,
                x.request_slots.slots_and_last_steps@,
                x.request_slots.counts@,
            ),
            steps_may_go(old(self).pages(), x.requests@, x.request_slots.slots_and_last_steps@, *s),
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
            final(self).pages().stores().last_invocations() == (
                k as nat,
                old(self).pages().stores().last_invocations().1,
            ),
            // The units: each listed step has its own, and the state before them stays.
            (old(self).pages().stores().units(), final(self).pages().stores().units()) matches (
                Some(a),
                Some(b),
            ) ==> final(reads)@.len() == s.request_slots@.len() && steps_went(
                a,
                b,
                s.request_slots@,
                s.steps_with_state,
                final(reads)@,
                k,
            ) && step_states_came(a, b, s.request_slots@, s.request_slots@.len() as int),
            final(self).pages().stores().units() is Some == old(
                self,
            ).pages().stores().units() is Some,
            final(there).name() == old(there).name() && final(there).seen() == units_of(
                final(self).pages(),
            ),
    {
        let ghost (was, rs) = (
            *self,
            batched_requests_by_slot(x.requests@, x.request_slots.slots_and_last_steps@),
        );
        proof {
            self.lemma_going(
                requests@,
                x.requests@,
                x.request_slots.slots_and_last_steps@,
                x.request_slots.counts@,
            );
            self.lemma_pages();
            self.lemma_going_steps(requests@, *x, *s);
        }
        self.pages.launch_provisional_steps(
            k,
            s.request_slots.as_slice(),
            x.request_slots.counts.as_slice(),
            &s.steps_with_state,
            reads,
            Ghost(rs),
        );

        self.recurrent_states.publish_units(there, Ghost(units_of(self.pages)));
        let o = self.link_batched_requests_in_slots(
            requests,
            x.requests.as_slice(),
            k,
            Ghost(was),
            Ghost(x.request_slots.slots_and_last_steps@),
            Ghost(x.request_slots.counts@),
        );
        proof {
            broadcast use crate::session::control::pass_positions::group_names;
            // A launch leaves every request in its request slot.

            reveal(RequestSlotPages::launched_from);
            reveal(RequestSlotPages::request_slots_updated);
            was.lemma_batched_requests_have_request_slots(
                requests@,
                x.requests@,
                x.request_slots.slots_and_last_steps@,
                x.request_slots.counts@,
            );
        }
        self.ends_ahead(
            x.request_slots.slots_and_last_steps.as_slice(),
            x.request_slots.counts.as_slice(),
        );
        o
    }

    /// The batched requests meet what `RequestSlotPages::launch_provisional_steps` requires, in
    /// addition to what `lemma_going` says.
    proof fn lemma_going_steps(
        &self,
        requests: Seq<InvocationPart>,
        x: ResolvedBatchedRequests,
        s: PerStepStates,
    )
        requires
            batched_requests_in_request_slots(
                self.pages,
                self.steps(),
                requests,
                x.requests@,
                x.request_slots.slots_and_last_steps@,
                x.request_slots.counts@,
            ) && steps_may_go(self.pages, x.requests@, x.request_slots.slots_and_last_steps@, s),
            links_next(self.steps(), requests, x.requests@),
        ensures
            ({
                let (p, rs) = (
                    self.pages,
                    batched_requests_by_slot(x.requests@, x.request_slots.slots_and_last_steps@),
                );
                &&& !p.follows_rounds()
                &&& s.request_slots@.len() == rs.len() && s.steps_with_state@.len() == rs.len()
                    && x.request_slots.counts@.len() == rs.len()
                &&& forall|i: int|
                    0 <= i < rs.len() ==> #[trigger] x.request_slots.counts@[i] == rs[i].new.len()
                &&& forall|i: int|
                    0 <= i < rs.len() ==> (#[trigger] rs[i]).request_slot == s.request_slots@[i]
                        && leave_states(rs[i].new, s.steps_with_state@[i])
                        && s.steps_with_state@[i].len() > 0 && p.judged_to(rs[i].request_slot)
                        == p.chain(rs[i].request_slot).len()
                &&& p.stores().units() matches Some(u) ==> steps_of(
                    s.steps_with_state,
                    rs.len() as int,
                ) <= u.free_unit_count() && forall|i: int|
                    0 <= i < s.steps_with_state@.len() ==> (#[trigger] s.steps_with_state@[i]).len()
                        <= u.most()
            }),
    {
        reveal(steps_listed);
        reveal(batched_requests_in_request_slots);
        reveal(steps_may_go);
        self.lemma_going(
            requests,
            x.requests@,
            x.request_slots.slots_and_last_steps@,
            x.request_slots.counts@,
        );
        let (rs, on) = (
            batched_requests_by_slot(x.requests@, x.request_slots.slots_and_last_steps@),
            x.request_slots.slots_and_last_steps@,
        );
        assert forall|i: int| 0 <= i < rs.len() implies (#[trigger] rs[i]).request_slot
            == s.request_slots@[i] && leave_states(rs[i].new, s.steps_with_state@[i])
            && s.steps_with_state@[i].len() > 0 && self.pages.judged_to(rs[i].request_slot)
            == self.pages.chain(rs[i].request_slot).len() by {
            assert(steps_listed(x.requests@, on, s, i));
            assert(rs[i].request_slot == on[i].0 && x.request_slots.counts@[i] == rs[i].new.len()
                && x.request_slots.counts@[i] > 0);
            reveal(leave_states);
            let (n, m) = (rs[i].new.len() as int, s.steps_with_state@[i].len() as int);
            assert forall|j: int| 0 <= j < m implies rs[i].new[covered(m, n, j)].0
                == #[trigger] s.steps_with_state@[i][j] by {
                assert(covered(m, n, j) == state_behind(s.is_prompt_piece@[i], n, j));
                assert(rs[i].new[covered(m, n, j)] == StepId(
                    (x.requests@[i].steps.first + covered(m, n, j)) as nat,
                ));
            }
        }
    }
}

} // verus!
