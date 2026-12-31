//! **Records whose batched requests leave a mid-prompt state, in their request slots**
//! (`EngineHandle::record_with_intermediate_states`). Under a plan with such states, each batched
//! request leaves its last state in the unit that its request slot names, as in any record of the
//! request slots. In addition it may leave the state after the last whole page of its piece, in one
//! of the free units. Every step of such a batched request counts.
//!
//! **Which batched requests leave one** (`EngineHandle::ways_at`): the request should leave one
//! ([`Leaving`]), the batched request's first step begins a page, the last whole page of the prompt
//! that another step follows ends after some step of the batched request, and a step of it follows
//! that page. Also, a unit must be free beside those that empty request slots and other records
//! need. Any other batched request leaves none, and that refuses nothing: the state would only have
//! been kept for other requests.
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
use super::*;
use super::super::{StepsToLink, LinkInputs};
#[cfg(verus_keep_ghost)]
use super::super::for_session::{undelivered_output_at, batched_request_feeds};
#[cfg(verus_keep_ghost)]
use super::super::writes::{by_request_slot::at_each_request_slot, lemma_in_turn_beside_way};
#[cfg(verus_keep_ghost)]
use crate::session::readouts::collect::feed_matches_request;
use crate::session::readouts::collect::ReadyFeed;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::request_cells::{
    left::{lemma_whole_batched_requests, states_after_leaving, all_steps_count},
    states::{states_came, units_went, RecurrentStatePool},
};

verus! {

/// **Which requests should leave a mid-prompt state, as the server's loop says**, by request slot,
/// and how many found no free unit. This is only advice: a batched request without such a state is
/// just as right. A slot that was never set leaves none.
pub struct Leaving {
    may: Vec<bool>,
    unplaced: u64,
}

impl Leaving {
    pub(super) fn nobody() -> Leaving {
        Leaving { may: Vec::new(), unplaced: 0 }
    }

    /// Sets whether the request in slot `q` leaves a mid-prompt state.
    fn say(&mut self, q: usize, may: bool) {
        while self.may.len() <= q
            decreases q + 1 - self.may@.len(),
        {
            self.may.push(false);
        }
        self.may.set(q, may);
    }

    fn may(&self, q: usize) -> (b: bool) {
        q < self.may.len() && self.may[q]
    }

    /// Notes that `n` batched requests of a submitted record found no free unit.
    fn count_unplaced(&mut self, n: usize) {
        self.unplaced = self.unplaced.saturating_add(n as u64);
    }
}

/// The mid-prompt states of a record's batched requests, in the order in which they take units.
pub struct IntermediateStates {
    /// For each state, the request slot of its batched request, and the number of the step that it
    /// follows.
    pub entries: Vec<(usize, u64)>,
    /// For each batched request, the index of its state in `ways`. For one without a state it means
    /// nothing.
    pub entry_of_request: Ghost<Seq<int>>,
    /// For each state, the index of its batched request.
    pub request_of_entry: Ghost<Seq<int>>,
}

impl IntermediateStates {
    /// The states are in the order of their batched requests: the index of a state is the number of
    /// states before it.
    #[verifier::opaque]
    pub open spec fn in_order(self, xs: Seq<BatchedRequestNumbers>) -> bool {
        forall|i: int|
            0 <= i < xs.len() && steps_before_state(#[trigger] xs[i]) > 0
                ==> self.entry_of_request@[i] == intermediate_state_count(xs, i)
    }
}

/// How many of the first `n` batched requests leave a mid-prompt state.
// verus-lint: allow(no-new-open-spec): a count along a list
pub open spec fn intermediate_state_count(xs: Seq<BatchedRequestNumbers>, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        intermediate_state_count(xs, n - 1) + if steps_before_state(xs[n - 1]) > 0 {
            1int
        } else {
            0
        }
    }
}

/// `intermediate_state_count` depends only on the first `n` batched requests.
proof fn lemma_leavers(a: Seq<BatchedRequestNumbers>, b: Seq<BatchedRequestNumbers>, n: int)
    requires
        n <= a.len() && n <= b.len() && forall|i: int| 0 <= i < n ==> #[trigger] a[i] == b[i],
    ensures
        intermediate_state_count(a, n) == intermediate_state_count(b, n),
    decreases n,
{
    if n > 0 {
        lemma_leavers(a, b, n - 1);
        assert(a[n - 1] == b[n - 1]);
    }
}

/// How many steps of batched request `x` precede its mid-prompt state, or 0 if it leaves none.
// verus-lint: allow(no-new-open-spec): one field, or 0
pub open spec fn steps_before_state(x: BatchedRequestNumbers) -> int {
    match x.steps_before_state {
        Some(w) => w as int,
        None => 0,
    }
}

/// No batched request has an entry for a mid-prompt state.
#[verifier::opaque]
pub open spec fn no_intermediate_states(xs: Seq<BatchedRequestNumbers>) -> bool {
    forall|i: int| 0 <= i < xs.len() ==> (#[trigger] xs[i]).steps_before_state is None
}

/// Appending a batched request without such an entry keeps this true.
pub(in crate::session::control) proof fn lemma_no_batched_request_ways(
    xs: Seq<BatchedRequestNumbers>,
    x: BatchedRequestNumbers,
)
    requires
        no_intermediate_states(xs) && x.steps_before_state is None,
    ensures
        no_intermediate_states(xs.push(x)),
{
    reveal(no_intermediate_states);
}

/// Batched request `x` leaves its mid-prompt state after whole pages, and begins a page if it
/// leaves one. So the state is after whole pages of its request too.
// verus-lint: allow(no-new-open-spec): the term that `whole_pages` is matched on
pub open spec fn state_after_whole_pages(x: BatchedRequestNumbers, page_steps: int) -> bool {
    steps_before_state(x) % page_steps == 0 && (steps_before_state(x) > 0
        ==> x.steps.previous_step_count as int % page_steps == 0)
}

/// **A mid-prompt state is after whole pages** of each store, counted in the batched request and in
/// its request.
#[verifier::opaque]
pub open spec fn whole_pages(p: RequestSlotPages, xs: Seq<BatchedRequestNumbers>) -> bool {
    forall|e: int, i: int|
        0 <= e < p.sizes().len() && 0 < p.sizes()[e] && 0 <= i < xs.len()
            ==> #[trigger] state_after_whole_pages(xs[i], p.sizes()[e] as int)
}

/// The pages of every store have `page_steps` steps. 0: nothing is known of the page sizes, and no
/// batched request leaves a mid-prompt state.
#[verifier::opaque]
pub open spec fn one_size(p: RequestSlotPages, page_steps: usize) -> bool {
    page_steps > 0 ==> forall|e: int|
        0 <= e < p.sizes().len() ==> #[trigger] p.sizes()[e] == page_steps
}

/// `whole_pages` holds if each batched request leaves no mid-prompt state, or one after whole pages
/// of the common size.
proof fn lemma_whole_pages(p: RequestSlotPages, xs: Seq<BatchedRequestNumbers>, page_steps: usize)
    requires
        one_size(p, page_steps) && forall|k: int|
            0 <= k < xs.len() ==> steps_before_state(#[trigger] xs[k]) == 0 || (page_steps > 0
                && state_after_whole_pages(xs[k], page_steps as int)),
    ensures
        whole_pages(p, xs),
{
    reveal(one_size);
    assert forall|e: int, i: int|
        0 <= e < p.sizes().len() && 0 < p.sizes()[e] && 0 <= i
            < xs.len() implies #[trigger] state_after_whole_pages(xs[i], p.sizes()[e] as int) by {
        if steps_before_state(xs[i]) == 0 {
            vstd::arithmetic::div_mod::lemma_small_mod(0nat, p.sizes()[e] as nat);
        }
    }
    reveal(whole_pages);
}

/// Batched request `i` belongs to a plan with mid-prompt states. If it leaves one, the state is in
/// the list, with its request slot and its step.
// verus-lint: allow(no-new-open-spec): what a list says of one row
pub open spec fn intermediate_state_listed(
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    w: IntermediateStates,
    i: int,
) -> bool {
    let (n, k) = (steps_before_state(xs[i]), w.entry_of_request@[i]);
    &&& xs[i].steps_before_state is Some && n < xs[i].steps.count
    &&& n > 0 ==> 0 <= k < w.entries@.len() && w.request_of_entry@[k] == i && w.entries@[k].0
        == on[i].0 && w.entries@[k].1 == xs[i].steps.first + n - 1
}

/// Entry `k` of the list is the state of a batched request.
// verus-lint: allow(no-new-open-spec): what a list says of one entry
pub open spec fn intermediate_state_has_request(
    xs: Seq<BatchedRequestNumbers>,
    w: IntermediateStates,
    k: int,
) -> bool {
    let i = w.request_of_entry@[k];
    0 <= i < xs.len() && steps_before_state(xs[i]) > 0 && w.entry_of_request@[i] == k
}

/// **The batched requests may leave these states**: the list is of these batched requests, and
/// there is a free unit for each entry.
#[verifier::opaque]
pub open spec fn intermediate_states_fit(
    x: RequestSlotPages,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    w: IntermediateStates,
) -> bool {
    &&& xs.len() == on.len() && w.entry_of_request@.len() == on.len() && w.request_of_entry@.len()
        == w.entries@.len() && w.in_order(xs)
    &&& forall|i: int| 0 <= i < on.len() ==> #[trigger] intermediate_state_listed(xs, on, w, i)
    &&& forall|k: int|
        0 <= k < w.entries@.len() ==> #[trigger] intermediate_state_has_request(xs, w, k)
    &&& x.stores().units() matches Some(u) && w.entries@.len()
        <= u.free_unit_count()
    // No request begins after a step of another one where the states follow rounds.
    &&& !x.follows_rounds()
    &&& whole_pages(x, xs)
}

/// The list covers the first `i` batched requests.
#[verifier::opaque]
spec fn ways_till(
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    w: IntermediateStates,
    i: int,
) -> bool {
    &&& w.entry_of_request@.len() == i && w.request_of_entry@.len() == w.entries@.len()
        && w.entries@.len() == intermediate_state_count(xs, i)
    &&& forall|k: int| 0 <= k < i ==> #[trigger] intermediate_state_listed(xs, on, w, k)
    &&& forall|k: int|
        0 <= k < i && steps_before_state(#[trigger] xs[k]) > 0 ==> w.entry_of_request@[k]
            == intermediate_state_count(xs, k)
    &&& forall|k: int|
        0 <= k < w.entries@.len() ==> #[trigger] intermediate_state_has_request(xs.take(i), w, k)
}

/// `ways_till` for one more: batched request `i` leaves its state after `n` of its steps, or none
/// if `n` is 0.
proof fn lemma_way_more(
    was: Seq<BatchedRequestNumbers>,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    had: IntermediateStates,
    now: IntermediateStates,
    i: int,
    n: usize,
)
    requires
        ways_till(was, on, had, i) && 0 <= i < was.len() && n < was[i].steps.count,
        xs == was.update(i, BatchedRequestNumbers { steps_before_state: Some(n), ..was[i] }),
        n == 0 ==> now.entries@ == had.entries@ && now.request_of_entry@ == had.request_of_entry@,
        n > 0 ==> now.request_of_entry@ == had.request_of_entry@.push(i) && now.entries@.len()
            == had.entries@.len() + 1 && now.entries@.last().0 == on[i].0 && now.entries@.last().1
            == was[i].steps.first + n - 1,
        forall|k: int|
            0 <= k < had.entries@.len() ==> #[trigger] now.entries@[k] == had.entries@[k],
        now.entry_of_request@ == had.entry_of_request@.push(now.entries@.len() - 1),
    ensures
        ways_till(xs, on, now, i + 1),
{
    reveal(ways_till);
    assert forall|k: int| 0 <= k <= i implies #[trigger] intermediate_state_count(xs, k)
        == intermediate_state_count(was, k) by {
        lemma_leavers(xs, was, k);
    }
    assert(intermediate_state_count(xs, i + 1) == intermediate_state_count(xs, i) + if n > 0 {
        1int
    } else {
        0
    });
    assert forall|k: int|
        0 <= k < i + 1 && steps_before_state(#[trigger] xs[k]) > 0 implies now.entry_of_request@[k]
        == intermediate_state_count(xs, k) by {
        if k < i {
            assert(xs[k] == was[k] && intermediate_state_count(xs, k) == intermediate_state_count(
                was,
                k,
            ));
        }
    }
    assert forall|k: int| 0 <= k < i + 1 implies #[trigger] intermediate_state_listed(
        xs,
        on,
        now,
        k,
    ) by {
        if k < i {
            assert(intermediate_state_listed(was, on, had, k) && xs[k] == was[k]);
        }
    }
    assert forall|k: int|
        0 <= k < now.entries@.len() implies #[trigger] intermediate_state_has_request(
        xs.take(i + 1),
        now,
        k,
    ) by {
        if k < had.entries@.len() {
            assert(intermediate_state_has_request(was.take(i), had, k));
            assert(xs.take(i + 1)[had.request_of_entry@[k]] == was.take(
                i,
            )[had.request_of_entry@[k]]);
        }
    }
}

/// They still may after a wait: no unit was taken in the meantime.
pub(in crate::session::control) proof fn lemma_ways_waited(
    x: RequestSlotPages,
    y: RequestSlotPages,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    w: IntermediateStates,
)
    requires
        y.same_but_completed(x) && intermediate_states_fit(x, xs, on, w),
    ensures
        intermediate_states_fit(y, xs, on, w),
{
    reveal(intermediate_states_fit);
    reveal(whole_pages);
    reveal(RequestSlotPages::same_but_completed);
}

/// How many of the `n` steps that follow `old` earlier ones precede the mid-prompt state of a
/// prompt of `all` steps, with pages of `page_steps` steps. 0: none is left. The state is after the
/// prompt's last whole page that another step follows. A batched request leaves it if it begins a
/// page and that last whole page ends before its last step. So a prompt in several pieces leaves at
/// most one state, and none if a piece ends exactly there.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
fn intermediate_state_offset(old: usize, n: usize, all: usize, page_steps: usize) -> (w: usize)
    ensures
        n > 0 ==> w < n,
        w > 0 ==> page_steps > 0 && w as int % page_steps as int == 0 && old as int
            % page_steps as int == 0,
{
    if page_steps == 0 || n == 0 || all == 0 || old % page_steps != 0 {
        return 0;
    }
    let pages = (all - 1) / page_steps;
    proof {
        coral_math::index::lemma_whole_parts_within(all - 1, page_steps as int);
    }
    let end = pages * page_steps;
    proof {
        coral_math::index::lemma_between_multiples(old as int, pages as int, page_steps as int);
    }
    if end <= old || end - old >= n {
        0
    } else {
        end - old
    }
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// How many steps the prompt has of which link `l` takes a piece, or 0 if it takes no input. No
    /// proof depends on it: which states are kept is the engine's own choice.
    fn prompt_steps(&self, l: &StepsToLink<'_>) -> (n: usize)
        requires
            self.inv(),
    {
        let LinkInputs::Input { root, .. } = &l.take else { return 0 };
        proof {
            self.lemma_steps();
        }
        let width = self.steps.step_input_bytes();
        match self.steps.input_token_ids(root) {
            Some(token_ids) if width > 0 => token_ids.len() / width,
            _ => 0,
        }
    }

    /// **Chooses the mid-prompt states of a record's batched requests, which fit their request
    /// slots.** `xs` gets for each how many of its steps precede its state, with pages of
    /// `page_steps` steps. Also returns how many found no free unit. `None`: the model keeps no
    /// states.
    #[allow(clippy::ptr_arg, reason = "the rows are a Vec, whose view the statements speak of")]
    pub fn ways_at(
        &self,
        requests: &[InvocationPart],
        xs: &mut Vec<BatchedRequestNumbers>,
        on: &[(usize, u64)],
        page_steps: usize,
        Ghost(counts): Ghost<Seq<usize>>,
    ) -> (r: Option<(IntermediateStates, usize)>)
        requires
            one_size(self.pages(), page_steps),
            self.inv() && links_next(self.steps(), requests@, old(xs)@)
                && batched_requests_in_request_slots(
                self.pages(),
                self.steps(),
                requests@,
                old(xs)@,
                on@,
                counts,
            ),
        ensures
            final(xs)@.len() == old(xs)@.len() && forall|i: int|
                0 <= i < old(xs)@.len() ==> (#[trigger] final(xs)@[i]).same_but_way(old(xs)@[i]),
            r matches Some((w, _)) ==> intermediate_states_fit(self.pages(), final(xs)@, on@, w),
    {
        let x = &self.pages;
        proof {
            reveal(pages_right);
            assert(on@.len() == xs@.len() && requests@.len() == xs@.len()) by {
                reveal(batched_requests_in_request_slots);
            }
        }
        if !x.keeps_states() || x.follows_rounds_now() {
            return None;
        }
        let ghost first = xs@;
        let room = x.places_for_ways();
        let mut ways: Vec<(usize, u64)> = Vec::new();
        let mut unplaced: usize = 0;
        let ghost (mut at, mut who) = (Seq::<int>::empty(), Seq::<int>::empty());
        proof {
            reveal(ways_till);
        }
        let mut i: usize = 0;
        while i < on.len()
            invariant
                self.inv() && self.pages == *x && x.inv() && !x.follows_rounds() && links_next(
                    self.steps(),
                    requests@,
                    first,
                ) && batched_requests_in_request_slots(
                    *x,
                    self.steps(),
                    requests@,
                    first,
                    on@,
                    counts,
                ),
                xs@.len() == on@.len() == first.len() == requests@.len() && i <= on@.len(),
                x.stores().units() matches Some(u) && room <= u.free_unit_count() && ways@.len()
                    <= room,
                forall|k: int| 0 <= k < xs@.len() ==> (#[trigger] xs@[k]).same_but_way(first[k]),
                ways_till(
                    xs@,
                    on@,
                    IntermediateStates {
                        entries: ways,
                        entry_of_request: Ghost(at),
                        request_of_entry: Ghost(who),
                    },
                    i as int,
                ),
                forall|k: int|
                    0 <= k < i ==> steps_before_state(#[trigger] xs@[k]) == 0 || (page_steps > 0
                        && state_after_whole_pages(xs@[k], page_steps as int)),
                unplaced <= i,
            decreases on@.len() - i,
        {
            let (q, n) = (on[i].0, xs[i].steps.count as usize);
            proof {
                reveal(batched_requests_in_request_slots);
                assert(first[i as int].steps == xs@[i as int].steps);
                assert(batched_request_in_request_slot(
                    *x,
                    self.steps(),
                    requests@[i as int],
                    first[i as int],
                    on@[i as int],
                    counts[i as int],
                ));
                let r = first[i as int].steps;
                assert(r.count >= 1 && r.first + r.count <= usize::MAX) by {
                    reveal(links_next);
                    lemma_next_first(self.steps(), requests@[i as int].link, r.first as int, r);
                }
            }
            let all = if i < requests.len() && self.leaving.may(q) {
                self.prompt_steps(&requests[i].link)
            } else {
                0
            };
            let mut w = intermediate_state_offset(
                xs[i].steps.previous_step_count as usize,
                n,
                all,
                page_steps,
            );
            if w > 0 && ways.len() >= room {
                w = 0;
                unplaced += 1;
            }
            let ghost (before, had) = (
                xs@,
                IntermediateStates {
                    entries: ways,
                    entry_of_request: Ghost(at),
                    request_of_entry: Ghost(who),
                },
            );
            xs[i].steps_before_state = Some(w);
            if w > 0 {
                ways.push((q, xs[i].steps.first as u64 + w as u64 - 1));
                proof {
                    who = who.push(i as int);
                }
            }
            proof {
                at = at.push(ways@.len() - 1);
                assert(xs@ =~= before.update(
                    i as int,
                    BatchedRequestNumbers { steps_before_state: Some(w), ..before[i as int] },
                ));
                lemma_way_more(
                    before,
                    xs@,
                    on@,
                    had,
                    IntermediateStates {
                        entries: ways,
                        entry_of_request: Ghost(at),
                        request_of_entry: Ghost(who),
                    },
                    i as int,
                    w,
                );
            }
            i += 1;
        }
        let w = IntermediateStates {
            entries: ways,
            entry_of_request: Ghost(at),
            request_of_entry: Ghost(who),
        };
        proof {
            assert(xs@.take(on@.len() as int) =~= xs@);
            reveal(ways_till);
            reveal(IntermediateStates::in_order);
            reveal(intermediate_states_fit);
            lemma_whole_pages(*x, xs@, page_steps);
        }
        Some((w, unplaced))
    }

    /// Sets whether the request in slot `q` leaves a mid-prompt state from here on. It must be set
    /// again for the next request in the slot.
    pub fn leaves_mid_prompt_state(&mut self, q: usize, may: bool)
        requires
            old(self).inv(),
        ensures
            final(self).only_pages(*old(self)),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

        }
        self.leaving.say(q, may);
    }

    /// How many batched requests of submitted records should have left a mid-prompt state and found
    /// no free unit.
    pub fn intermediate_states_without_unit(&self) -> u64 {
        self.leaving.unplaced
    }

    /// **Resolves the batched requests of a record whose plan has mid-prompt states**
    /// (`resolve_batched_requests_in_slots` for any other plan).
    pub fn resolve_with_intermediate_states(
        &self,
        requests: &[InvocationPart],
        back: &[Option<ReadyFeed<'_>>],
        request_slots: &[u16],
        page_steps: usize,
    ) -> (r: Result<ResolvedBatchedRequests, CallRefusal>)
        requires
            self.inv() && one_size(self.pages(), page_steps),
            forall|i: int|
                0 <= i < back@.len() ==> ((#[trigger] back@[i]) matches Some(x)
                    ==> feed_matches_request(*self, x)),
            forall|i: int, j: int|
                0 <= i < j < request_slots@.len() ==> (#[trigger] request_slots@[i]) != (
                #[trigger] request_slots@[j]),
        ensures
            r matches Ok(x) ==> ready(*self, requests@, x)
                && x.request_slots.intermediate_states is Some,
            r is Ok ==> forall|i: int|
                0 <= i < requests@.len() ==> batched_request_feeds(
                    *self,
                    (#[trigger] requests@[i]).link,
                    undelivered_output_at(back@, i),
                ),
            r is Ok ==> reads_input_chains(self.steps().schema()) && table_order(requests@),
            r matches Err(why) ==> !(why is Faulted),
    {
        let x = self.resolve_batched_requests_in_slots(requests, back, request_slots)?;
        self.with_ways(requests, x, page_steps)
    }

    /// The same before the tokens that the batched requests continue from have arrived
    /// (`resolve_batched_requests_in_slots_late` for a record of any other plan).
    pub fn resolve_ways_late(
        &self,
        requests: &[InvocationPart],
        request_slots: &[u16],
        page_steps: usize,
    ) -> (r: Result<ResolvedBatchedRequests, CallRefusal>)
        requires
            self.inv() && one_size(self.pages(), page_steps),
            forall|i: int, j: int|
                0 <= i < j < request_slots@.len() ==> (#[trigger] request_slots@[i]) != (
                #[trigger] request_slots@[j]),
        ensures
            r matches Ok(x) ==> ready(*self, requests@, x) && at_each_request_slot(
                x,
                request_slots@,
            ) && x.request_slots.intermediate_states is Some,
            r is Ok ==> reads_input_chains(self.steps().schema()) && table_order(requests@),
            r matches Err(why) ==> !(why is Faulted),
    {
        let x = self.resolve_batched_requests_in_slots_late(requests, request_slots)?;
        let y = self.with_ways(requests, x, page_steps)?;
        proof {
            reveal(at_each_request_slot);
        }
        Ok(y)
    }

    /// Adds to the resolved batched requests `x` the mid-prompt states that they leave.
    fn with_ways(
        &self,
        requests: &[InvocationPart],
        x: ResolvedBatchedRequests,
        page_steps: usize,
    ) -> (r: Result<ResolvedBatchedRequests, CallRefusal>)
        requires
            self.inv() && ready(*self, requests@, x) && one_size(self.pages(), page_steps),
        ensures
            r matches Ok(y) ==> ready(*self, requests@, y)
                && y.request_slots.intermediate_states is Some
                && y.request_slots.slots_and_last_steps == x.request_slots.slots_and_last_steps,
            r matches Err(why) ==> !(why is Faulted),
    {
        let mut x = x;
        let ghost was = x;
        proof {
            lemma_links_next(self.steps(), requests@, x.requests@);
        }
        let Some((ways, unplaced)) = self.ways_at(
            requests,
            &mut x.requests,
            x.request_slots.slots_and_last_steps.as_slice(),
            page_steps,
            Ghost(x.request_slots.counts@),
        ) else {
            return Err(CallRefusal::Unsupported);
        };
        x.request_slots.intermediate_states = Some(ways);
        x.request_slots.unplaced = unplaced;
        x.request_slots.per_step_states = None;
        x.request_slots.without_state = false;
        proof {
            lemma_ready_beside_way(*self, requests@, was, x);
        }
        Ok(x)
    }

    /// **Submits a record whose batched requests leave mid-prompt states**
    /// (`record_batched_requests_in_slots` for others). Each batched request leaves its last state
    /// in the unit that its request slot names (`words`), and each entry of the list one more, in
    /// the next free units. It cannot refuse.
    pub fn record_with_intermediate_states(
        &mut self,
        requests: &[InvocationPart],
        x: &ResolvedBatchedRequests,
        w: &IntermediateStates,
        words: &mut Vec<UnitWords>,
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
            intermediate_states_fit(
                old(self).pages(),
                x.requests@,
                x.request_slots.slots_and_last_steps@,
                *w,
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
            final(self).pages().stores().last_invocations() == (
                k as nat,
                old(self).pages().stores().last_invocations().1,
            ),
            final(self).pages().stores().units() is Some && old(
                self,
            ).pages().stores().units() is Some,
            intermediate_states_stored(
                old(self).pages().stores().units()->0,
                final(self).pages().stores().units()->0,
                x.request_slots.slots_and_last_steps@,
                w.entries@,
                k,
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
            reveal(intermediate_states_fit);
            self.lemma_pages();
            self.lemma_going(requests@, xs@, on@, counts@);
        }
        let p = &mut self.pages;
        p.launch(k, on, counts, words, Ghost(rs));
        let ghost mid = *p;
        proof {
            let (a, b) = (was.pages.stores().units()->0, mid.stores().units()->0);
            assert(b.free_unit_count() == a.free_unit_count()) by {
                reveal(coral_runtime_table_checks::request_cells::states::units_went);
                b.lemma_same_stock(a);
            }
            assert(mid.stores().last_invocations() == (
                k as nat,
                was.pages.stores().last_invocations().1,
            ) && mid.log().taken.len() == k && mid.stores().request_slot_holders()
                == was.pages.stores().request_slot_holders()) by {
                reveal(RequestSlotPages::launched_from);
                reveal(RequestSlotPages::request_slots_updated);
            }
            was.pages.lemma_records_below();
            was.lemma_batched_requests_have_request_slots(requests@, xs@, on@, counts@);
            assert forall|j: int| 0 <= j < w.entries@.len() implies (#[trigger] w.entries@[j]).0
                < mid.stores().request_slot_holders().len()
                && mid.stores().request_slot_holders()[w.entries@[j].0 as int] is Some
                && all_steps_count(mid.stores().units()->0, w.entries@[j]) by {
                assert(intermediate_state_has_request(xs@, *w, j));
                let i = w.request_of_entry@[j];
                assert(intermediate_state_listed(xs@, on@, *w, i));
                assert(rs[i].request_slot == on@[i].0);
                was.pages.lemma_running_request_has_request_slot(rs, i);
                lemma_whole_batched_requests(
                    was.pages.stores().units()->0,
                    mid.stores().units()->0,
                    on@,
                    words@,
                    k,
                    i,
                    w.entries@[j],
                );
            }
        }
        p.record_intermediate_states(w.entries.as_slice(), k);
        proof {
            p.lemma_went_beside(mid, was.pages, rs, k);
            p.lemma_left_twice(mid, was.pages);
            let u = (was.pages.stores().units()->0, mid.stores().units()->0, p.stores().units()->0);
            assert(intermediate_states_stored(u.0, u.2, on@, w.entries@, k)) by {
                reveal(intermediate_states_stored);
                assert(intermediate_states_stored_via(u.0, u.1, u.2, on@, w.entries@, words@, k));
            }
        }
        // The session's store of recurrent states sees what the units hold after the record.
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
        self.leaving.count_unplaced(x.request_slots.unplaced);
        o
    }
}

/// What such a record did to the units. `mid`: the units after the launch, before the mid-prompt
/// states.
// verus-lint: allow(no-new-open-spec): two moves, one after the other
pub open spec fn intermediate_states_stored_via(
    was: RecurrentStatePool,
    mid: RecurrentStatePool,
    now: RecurrentStatePool,
    on: Seq<(usize, u64)>,
    ways: Seq<(usize, u64)>,
    words: Seq<UnitWords>,
    k: u64,
) -> bool {
    units_went(was, mid, on, on.len() as int, words, k) && states_came(was, mid, on, words)
        && states_after_leaving(mid, now, ways, ways.len() as int, k)
}

/// **What such a record did to the units**: each batched request left its last state in the unit
/// that its request slot named, and each entry of `ways` left one in a free unit.
#[verifier::opaque]
pub open spec fn intermediate_states_stored(
    was: RecurrentStatePool,
    now: RecurrentStatePool,
    on: Seq<(usize, u64)>,
    ways: Seq<(usize, u64)>,
    k: u64,
) -> bool {
    exists|mid: RecurrentStatePool, words: Seq<UnitWords>| #[trigger]
        intermediate_states_stored_via(was, mid, now, on, ways, words, k)
}

/// Batched requests that are ready stay so when their mid-prompt states are set: nothing else reads
/// those.
proof fn lemma_ready_beside_way<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    requests: Seq<InvocationPart>,
    a: ResolvedBatchedRequests,
    b: ResolvedBatchedRequests,
)
    requires
        ready(h, requests, a),
        b.requests@.len() == a.requests@.len() && forall|i: int|
            0 <= i < a.requests@.len() ==> (#[trigger] b.requests@[i]).same_but_way(a.requests@[i]),
        b.request_slots.slots_and_last_steps == a.request_slots.slots_and_last_steps
            && b.request_slots.counts == a.request_slots.counts
            && b.request_slots.per_step_states is None && !b.request_slots.without_state,
        b.request_slots.intermediate_states matches Some(w) && intermediate_states_fit(
            h.pages(),
            b.requests@,
            b.request_slots.slots_and_last_steps@,
            w,
        ),
    ensures
        ready(h, requests, b),
{
    let n = h.steps().step_graph().steps.len() as int;
    assert forall|i: int| 0 <= i < requests.len() implies link_ready(
        h.steps(),
        (#[trigger] requests[i]).link,
    ) && next_are(
        h.steps(),
        requests[i].link,
        b.requests@[i].steps.first as int,
        b.requests@[i].steps,
    ) && b.requests@[i].steps.first + b.requests@[i].steps.count <= usize::MAX by {
        assert(b.requests@[i].same_but_way(a.requests@[i]));
    }
    lemma_in_turn_beside_way(a.requests@, b.requests@, n);
    assert(batched_requests_in_request_slots(
        h.pages(),
        h.steps(),
        requests,
        b.requests@,
        b.request_slots.slots_and_last_steps@,
        b.request_slots.counts@,
    )) by {
        reveal(batched_requests_in_request_slots);
        assert forall|i: int| 0 <= i < requests.len() implies batched_request_in_request_slot(
            h.pages(),
            h.steps(),
            requests[i],
            #[trigger] b.requests@[i],
            b.request_slots.slots_and_last_steps@[i],
            b.request_slots.counts@[i],
        ) by {
            assert(b.requests@[i].same_but_way(a.requests@[i]));
            assert(batched_request_in_request_slot(
                h.pages(),
                h.steps(),
                requests[i],
                a.requests@[i],
                a.request_slots.slots_and_last_steps@[i],
                a.request_slots.counts@[i],
            ));
        }
    }
}

} // verus!
