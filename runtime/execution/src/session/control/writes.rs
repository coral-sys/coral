//! What a record adds to the run: the new steps of its batched requests, linked one request after
//! another (`EngineHandle::link_batched_requests`). Also what makes a record ready to be added
//! (`ready`).
use super::apart_rows::BatchedRequestSlots;
use super::rows::{InvocationPart, BatchedRequestNumbers};
#[cfg(verus_keep_ghost)]
use super::rows::{link_ready, next_are, steps_are};
#[cfg(verus_keep_ghost)]
use super::apart::last_input_tokens_once;
#[cfg(verus_keep_ghost)]
use super::apart_rows::{
    lemma_batched_requests_in_request_slots_waited,
    lemma_batched_requests_in_request_slots_with_tokens, lemma_steps_waited, lemma_ways_waited,
    pages_waited, batched_request_in_request_slot, batched_requests_in_request_slots,
};
#[cfg(verus_keep_ghost)]
use super::Lineage;
use super::{EngineHandle, OpList, StepRule, StepHandle};
#[cfg(verus_keep_ghost)]
use super::for_session::{undelivered_output_at, batched_request_feeds};
use crate::session::readouts::collect::ReadyFeed;
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::parent;
#[cfg(verus_keep_ghost)]
use super::StepsToLink;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    lemma_linked_more, lemma_linked_none, linked_in_turn, same_place,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::RequestSlotPages;
use vstd::prelude::*;

pub mod by_request_slot;

verus! {

/// The steps of the batched requests `requests` are numbered one request after another, from `n0`
/// on.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn in_turn(requests: Seq<BatchedRequestNumbers>, n0: int) -> bool {
    &&& requests.len() > 0 ==> requests[0].steps.first == n0
    &&& forall|i: int|
        0 < i < requests.len() ==> (#[trigger] requests[i]).steps.first == requests[i
            - 1].steps.first + requests[i - 1].steps.count
    &&& forall|i: int| 0 <= i < requests.len() ==> (#[trigger] requests[i]).steps.count >= 1
}

/// `in_turn` says nothing of the states that batched requests leave on the way.
pub(in crate::session::control) proof fn lemma_in_turn_beside_way(
    a: Seq<BatchedRequestNumbers>,
    b: Seq<BatchedRequestNumbers>,
    n0: int,
)
    requires
        in_turn(a, n0) && b.len() == a.len() && forall|i: int|
            0 <= i < a.len() ==> (#[trigger] b[i]).same_but_way(a[i]),
    ensures
        in_turn(b, n0),
{
    assert forall|i: int| 0 < i < b.len() implies (#[trigger] b[i]).steps.first == b[i
        - 1].steps.first + b[i - 1].steps.count by {
        assert(b[i].same_but_way(a[i]) && b[i - 1].same_but_way(a[i - 1]));
    }
    assert forall|i: int| 0 <= i < b.len() implies (#[trigger] b[i]).steps.count >= 1 by {
        assert(b[i].same_but_way(a[i]));
    }
    if b.len() > 0 {
        assert(b[0].same_but_way(a[0]));
    }
}

/// Batched requests that are numbered one after another share no step.
proof fn lemma_in_turn(requests: Seq<BatchedRequestNumbers>, n0: int, i: int, j: int)
    requires
        in_turn(requests, n0),
        0 <= i < j < requests.len(),
    ensures
        n0 <= requests[i].steps.first,
        requests[i].steps.first + requests[i].steps.count <= requests[j].steps.first,
    decreases j,
{
    lemma_from(requests, n0, i);
    if i < j - 1 {
        lemma_in_turn(requests, n0, i, j - 1);
    }
    assert(requests[j].steps.first == requests[j - 1].steps.first + requests[j - 1].steps.count);
}

/// Their step numbers start at `n0`.
proof fn lemma_from(requests: Seq<BatchedRequestNumbers>, n0: int, i: int)
    requires
        in_turn(requests, n0),
        0 <= i < requests.len(),
    ensures
        n0 <= requests[i].steps.first,
    decreases i,
{
    if i > 0 {
        lemma_from(requests, n0, i - 1);
        assert(requests[i].steps.first == requests[i - 1].steps.first + requests[i
            - 1].steps.count);
    }
}

/// A record's batched requests, looked up.
pub struct ResolvedBatchedRequests {
    /// The steps of each batched request.
    pub requests: Vec<BatchedRequestNumbers>,
    /// The request slots of the batched requests.
    pub request_slots: BatchedRequestSlots,
}

/// **A record is ready**: the links of its batched requests may be made, and what its steps read is
/// there, in the pages of their request slots.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn ready<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    requests: Seq<InvocationPart>,
    x: ResolvedBatchedRequests,
) -> bool {
    &&& last_input_tokens_once(h.steps(), requests) && x.requests@.len() == requests.len()
        && in_turn(
        x.requests@,
        h.steps().step_graph().steps.len() as int,
    )
    // The links may be made, and the steps will get the numbers computed for them
    // (`apart_rows::links_next`).
    &&& forall|i: int|
        0 <= i < requests.len() ==> {
            &&& link_ready(h.steps(), (#[trigger] requests[i]).link)
            &&& next_are(
                h.steps(),
                requests[i].link,
                x.requests@[i].steps.first as int,
                x.requests@[i].steps,
            )
            &&& x.requests@[i].steps.first + x.requests@[i].steps.count <= usize::MAX
        }
        // Each batched request is in its request slot, whose pages have room for the new steps.
    &&& super::apart_rows::batched_requests_in_request_slots(
        h.pages(),
        h.steps(),
        requests,
        x.requests@,
        x.request_slots.slots_and_last_steps@,
        x.request_slots.counts@,
    ) && (x.request_slots.per_step_states matches Some(s) ==> super::apart_rows::steps_may_go(
        h.pages(),
        x.requests@,
        x.request_slots.slots_and_last_steps@,
        s,
    )) && (x.request_slots.intermediate_states matches Some(w)
        ==> x.request_slots.per_step_states is None && super::apart_rows::intermediate_states_fit(
        h.pages(),
        x.requests@,
        x.request_slots.slots_and_last_steps@,
        w,
    ))
    // A record leaves no state only where the states follow rounds.
    &&& x.request_slots.without_state ==> h.pages().follows_rounds()
        && x.request_slots.per_step_states is None
        && x.request_slots.intermediate_states is None
    // Without a list of ways, no batched request leaves a state on the way.
    &&& x.request_slots.intermediate_states is None ==> super::apart_rows::no_intermediate_states(
        x.requests@,
    )
}

/// **A record that is ready stays ready while others finish** (`EngineHandle::note_collected`),
/// with the same numbers and the same request slots. So a record can be looked up while the one
/// before it still runs, and submitted once that one is over.
pub proof fn lemma_ready_stays<O: OpList, R: StepRule<O>>(
    a: EngineHandle<O, R>,
    b: EngineHandle<O, R>,
    requests: Seq<InvocationPart>,
    x: ResolvedBatchedRequests,
)
    requires
        ready(a, requests, x),
        b.steps() == a.steps() && b.chain_stores() == a.chain_stores() && pages_waited(
            a.pages(),
            b.pages(),
        ),
    ensures
        ready(b, requests, x),
{
    let (p, q) = (a.pages(), b.pages());
    lemma_batched_requests_in_request_slots_waited(
        p,
        q,
        a.steps(),
        requests,
        x.requests@,
        x.request_slots.slots_and_last_steps@,
        x.request_slots.counts@,
    );
    assert(q.follows_rounds() == p.follows_rounds()) by {
        reveal(RequestSlotPages::same_but_completed);
    }
    if let Some(s) = x.request_slots.per_step_states {
        assert forall|i: int| 0 <= i < x.request_slots.slots_and_last_steps@.len() implies (
        #[trigger] x.request_slots.slots_and_last_steps@[i]).0
            < p.stores().request_slot_holders().len() by {
            reveal(batched_requests_in_request_slots);
            assert(batched_request_in_request_slot(
                p,
                a.steps(),
                requests[i],
                x.requests@[i],
                x.request_slots.slots_and_last_steps@[i],
                x.request_slots.counts@[i],
            ));
        }
        lemma_steps_waited(p, q, x.requests@, x.request_slots.slots_and_last_steps@, s);
    }
    if let Some(w) = x.request_slots.intermediate_states {
        lemma_ways_waited(p, q, x.requests@, x.request_slots.slots_and_last_steps@, w);
    }
}

/// **A record that is ready stays ready when its tokens arrive.** `b` has the batched requests of
/// `a`, each in the same place (`same_place`): one that waited has its token, and a part of a
/// prompt is the same part.
pub proof fn lemma_ready_with_tokens<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    a: Seq<InvocationPart>,
    b: Seq<InvocationPart>,
    x: ResolvedBatchedRequests,
)
    requires
        h.steps().inv(),
        ready(h, a, x),
        b.len() == a.len() && forall|i: int|
            0 <= i < a.len() ==> (#[trigger] b[i]).batch_index == a[i].batch_index && same_place(
                h.steps().schema(),
                a[i].link,
                b[i].link,
            ),
    ensures
        ready(h, b, x),
{
    let d = h.steps();
    assert forall|i: int| 0 <= i < b.len() implies link_ready(d, (#[trigger] b[i]).link)
        && next_are(d, b[i].link, x.requests@[i].steps.first as int, x.requests@[i].steps)
        && b[i].link.parent(d.input_parent_index(b[i].link)) == a[i].link.parent(
        d.input_parent_index(a[i].link),
    ) && d.completed_input_request(b[i].link) == d.completed_input_request(a[i].link)
        && b[i].batch_index == a[i].batch_index by {
        assert(link_ready(d, a[i].link));
        super::rows::lemma_link_with_tokens(d, a[i].link, b[i].link, x.requests@[i].steps);
    }
    assert(last_input_tokens_once(d, b)) by {
        reveal(last_input_tokens_once);
        assert forall|i: int, j: int|
            0 <= i < j < b.len() && d.completed_input_request(
                (#[trigger] b[i]).link,
            ) is Some implies d.completed_input_request(b[i].link) != d.completed_input_request(
            (#[trigger] b[j]).link,
        ) by {
            assert(d.completed_input_request(b[i].link) == d.completed_input_request(a[i].link)
                && d.completed_input_request(b[j].link) == d.completed_input_request(a[j].link));
        }
    }
    let p = h.pages();
    lemma_batched_requests_in_request_slots_with_tokens(
        p,
        d,
        (a, b),
        x.requests@,
        x.request_slots.slots_and_last_steps@,
        x.request_slots.counts@,
    );
}

/// **A record takes the same after a wait as before it.**
pub proof fn lemma_taken_wait<O: OpList, R: StepRule<O>>(
    a: EngineHandle<O, R>,
    b: EngineHandle<O, R>,
    requests: Seq<InvocationPart>,
    x: ResolvedBatchedRequests,
)
    requires
        ready(a, requests, x),
        b.steps() == a.steps() && b.chain_stores() == a.chain_stores() && pages_waited(
            a.pages(),
            b.pages(),
        ),
    ensures
        super::apart_rows::taken_by(b, requests, x) == super::apart_rows::taken_by(a, requests, x),
{
    let (p, q) = (a.pages(), b.pages());
    let g = super::apart_rows::batched_requests_by_slot(
        x.requests@,
        x.request_slots.slots_and_last_steps@,
    );
    assert forall|i: int| 0 <= i < g.len() implies (#[trigger] g[i]).request_slot
        < p.stores().request_slot_holders().len() by {
        reveal(batched_requests_in_request_slots);
        assert(batched_request_in_request_slot(
            p,
            a.steps(),
            requests[i],
            x.requests@[i],
            x.request_slots.slots_and_last_steps@[i],
            x.request_slots.counts@[i],
        ));
    }
    q.lemma_requests_waited(p, g);
}

/// Of the batched requests of a record that is ready, no two take in the last input token of one
/// request. For a proof outside this module.
pub proof fn lemma_last_rows<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    i: int,
    j: int,
)
    requires
        last_input_tokens_once(h.steps(), requests) && 0 <= i < j < requests.len(),
        h.steps().completed_input_request(requests[i].link) is Some,
    ensures
        h.steps().completed_input_request(requests[i].link) != h.steps().completed_input_request(
            requests[j].link,
        ),
{
    reveal(last_input_tokens_once);
}

/// The batched requests from `i` on may be linked, with the numbers computed for them.
#[verifier::opaque]
spec fn left(
    d: Lineage,
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    i: int,
) -> bool {
    forall|j: int|
        i <= j < requests.len() ==> link_ready(d, (#[trigger] requests[j]).link) && next_are(
            d,
            requests[j].link,
            xs[j].steps.first as int,
            xs[j].steps,
        )
}

/// Of the batched requests from `i` on, no two take in the last input token of one request.
#[verifier::opaque]
spec fn once_from(d: Lineage, requests: Seq<InvocationPart>, i: int) -> bool {
    forall|j: int, k: int|
        i <= j < k < requests.len() && d.completed_input_request(
            (#[trigger] requests[j]).link,
        ) is Some ==> d.completed_input_request(requests[j].link) != d.completed_input_request(
            (#[trigger] requests[k]).link,
        )
}

/// After batched request `i` is linked, those after it still take in the last input tokens of
/// different requests, and none of these tokens has been taken in.
proof fn lemma_once_kept(
    old: Lineage,
    new: Lineage,
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    i: int,
    t: Seq<StepHandle>,
)
    requires
        old.inv(),
        0 <= i < requests.len(),
        left(old, requests, xs, i),
        once_from(old, requests, i),
        new.linked(old, requests[i].link, t),
    ensures
        once_from(new, requests, i + 1),
        forall|j: int|
            i < j < requests.len() ==> (old.completed_input_request(
                (#[trigger] requests[j]).link,
            ) matches Some(q) ==> new.requests().reqs[q].last is None),
{
    reveal(left);
    reveal(once_from);
    let l = requests[i].link;
    assert forall|j: int| i < j < requests.len() implies (old.completed_input_request(
        (#[trigger] requests[j]).link,
    ) matches Some(q) ==> new.requests().reqs[q].last is None) && new.completed_input_request(
        requests[j].link,
    ) == old.completed_input_request(requests[j].link) by {
        let l2 = requests[j].link;
        assert(link_ready(old, l2) && link_ready(old, l));
        Lineage::lemma_takes_last_kept(old, new, l, t, l2);
        old.lemma_last_open(l2);
        if let Some(q) = old.completed_input_request(l2) {
            assert(old.completed_input_request(requests[i].link) != old.completed_input_request(
                requests[j].link,
            ));
            Lineage::lemma_last_kept(old, new, l, t, q);
        }
    }
}

/// The first `o.len()` batched requests are linked, and `o` names the steps of each.
#[verifier::opaque]
spec fn made(d: Lineage, xs: Seq<BatchedRequestNumbers>, o: Ragged<StepHandle>) -> bool {
    forall|j: int|
        0 <= j < o@.len() ==> (#[trigger] o@[j]).len() >= 1 && steps_are(
            d,
            o@[j].last(),
            xs[j].steps,
        )
}

/// Batched request `i` may be linked, with the numbers computed for it.
proof fn lemma_left(
    d: Lineage,
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    i: int,
)
    requires
        left(d, requests, xs, i),
        0 <= i < requests.len(),
    ensures
        link_ready(d, requests[i].link),
        next_are(d, requests[i].link, xs[i].steps.first as int, xs[i].steps),
{
    reveal(left);
}

/// After one more batched request is linked, those after it may still be linked, and those before
/// it keep their numbers.
proof fn lemma_batched_request_linked(
    old: Lineage,
    new: Lineage,
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    o: Ragged<StepHandle>,
    t: Seq<StepHandle>,
    p: Ragged<StepHandle>,
)
    requires
        old.inv(),
        o@.len() < requests.len() == xs.len(),
        p@ == o@.push(t),
        left(old, requests, xs, o@.len() as int),
        once_from(old, requests, o@.len() as int),
        made(old, xs, o),
        new.linked(old, requests[o@.len() as int].link, t),
        xs[o@.len() as int].steps.first == old.step_graph().steps.len(),
    ensures
        left(new, requests, xs, o@.len() as int + 1),
        once_from(new, requests, o@.len() as int + 1),
        made(new, xs, p),
{
    lemma_once_kept(old, new, requests, xs, o@.len() as int, t);
    reveal(left);
    reveal(made);
    let i = o@.len() as int;
    let l = requests[i].link;
    super::rows::lemma_linked_numbers(old, new, l, t, xs[i].steps);
    assert forall|j: int| i + 1 <= j < requests.len() implies link_ready(
        new,
        (#[trigger] requests[j]).link,
    ) && next_are(new, requests[j].link, xs[j].steps.first as int, xs[j].steps) by {
        super::rows::lemma_ready_kept(old, new, l, t, requests[j].link, xs[j].steps);
    }
    assert forall|j: int| 0 <= j < p@.len() implies (#[trigger] p@[j]).len() >= 1 && steps_are(
        new,
        p@[j].last(),
        xs[j].steps,
    ) by {
        if j < i {
            assert(p@[j] == o@[j]);
            super::rows::lemma_steps_kept(old, new, l, t, o@[j].last(), xs[j].steps);
        }
    }
}

/// The undelivered outputs that the batched requests of a record feed. `None`: their tokens arrive
/// later, and nothing has been checked of them.
type Back<'a, 'b> = Option<&'a [Option<ReadyFeed<'b>>]>;

/// What the tests of the first `n` batched requests showed: each link may be made, and if `back` is
/// given, the link may take in its token, also one from an output in `back`.
#[verifier::opaque]
spec fn allowed<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    requests: Seq<InvocationPart>,
    back: Back<'_, '_>,
    n: int,
) -> bool {
    forall|j: int|
        0 <= j < n ==> link_ready(h.steps(), (#[trigger] requests[j]).link) && (back matches Some(b)
            ==> batched_request_feeds(h, requests[j].link, undelivered_output_at(b@, j)))
}

/// `allowed` holds before any batched request is tested.
proof fn lemma_allowed_none<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    requests: Seq<InvocationPart>,
    back: Back<'_, '_>,
)
    ensures
        allowed(h, requests, back, 0),
{
    reveal(allowed);
}

/// One more batched request's link was tested.
proof fn lemma_allowed_next<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    requests: Seq<InvocationPart>,
    back: Back<'_, '_>,
    n: int,
)
    requires
        allowed(h, requests, back, n),
        h.available(requests[n].link) && h.steps().inputs_continue_request(requests[n].link),
        back matches Some(b) ==> batched_request_feeds(
            h,
            requests[n].link,
            undelivered_output_at(b@, n),
        ),
    ensures
        allowed(h, requests, back, n + 1),
{
    reveal(allowed);
}

/// What the test of each batched request showed.
proof fn lemma_allowed_all<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    requests: Seq<InvocationPart>,
    back: Back<'_, '_>,
)
    requires
        allowed(h, requests, back, requests.len() as int),
    ensures
        forall|j: int|
            0 <= j < requests.len() ==> link_ready(h.steps(), (#[trigger] requests[j]).link),
        back matches Some(b) ==> forall|j: int|
            0 <= j < requests.len() ==> batched_request_feeds(
                h,
                (#[trigger] requests[j]).link,
                undelivered_output_at(b@, j),
            ),
{
    reveal(allowed);
}

/// The number of the step after those of the batched requests `xs`.
spec fn next_number(xs: Seq<BatchedRequestNumbers>, n0: int) -> int {
    if xs.len() == 0 {
        n0
    } else {
        xs.last().steps.first + xs.last().steps.count
    }
}

/// The links of the batched requests.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn links_of<'t>(requests: Seq<InvocationPart<'t>>) -> Seq<StepsToLink<'t>> {
    requests.map_values(|r: InvocationPart<'t>| r.link)
}

/// How many steps the first `i` batched requests have, if they are numbered from `n0` on.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn steps_before_request(xs: Seq<BatchedRequestNumbers>, n0: int, i: int) -> int {
    if i <= 0 {
        0
    } else {
        xs[i - 1].steps.first + xs[i - 1].steps.count - n0
    }
}

/// If the first `k` of `l` are those of `all`, then these `k` followed by the next `n - k` of `all`
/// are the first `n` of `all`.
proof fn lemma_joined<A>(l: Seq<A>, all: Seq<A>, next: Seq<A>, k: int, n: int)
    requires
        0 <= k <= n <= all.len() && k <= l.len(),
        next == all.skip(k).subrange(0, n - k),
        forall|i: int| 0 <= i < k ==> #[trigger] l[i] == all[i],
    ensures
        l.take(k) + next == all.take(n),
{
    assert(l.take(k) + next =~= all.take(n));
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// Links the steps of the batched requests, one request after another. Changes nothing in the
    /// handle but the run.
    pub(super) fn link_batched_requests(
        &mut self,
        requests: &[InvocationPart],
        xs: &[BatchedRequestNumbers],
    ) -> (o: Ragged<StepHandle>)
        requires
            old(self).steps.inv(),
            xs@.len() == requests@.len(),
            in_turn(xs@, old(self).steps.step_graph().steps.len() as int),
            forall|j: int|
                0 <= j < requests@.len() ==> link_ready(
                    old(self).steps,
                    (#[trigger] requests@[j]).link,
                ) && next_are(
                    old(self).steps,
                    requests@[j].link,
                    xs@[j].steps.first as int,
                    xs@[j].steps,
                ),
            last_input_tokens_once(old(self).steps, requests@),
        ensures
            final(self).steps.inv(),
            final(self).steps.schema() == old(self).steps.schema() && final(self).steps.name()
                == old(self).steps.name(),
            final(self).steps.number() == old(self).steps.number(),
            final(self).steps.next_req() == old(self).steps.next_req(),
            final(self).steps.learned() == old(self).steps.learned(),
            final(self).outs == old(self).outs && final(self).stores == old(self).stores
                && final(self).owned == old(self).owned && final(self).whole == old(self).whole
                && final(self).rule == old(self).rule && final(self).broken == old(self).broken
                && final(self).shapes == old(self).shapes && final(self).pages == old(self).pages
                && final(self).recurrent_states == old(self).recurrent_states && final(self).seen
                == old(self).seen && final(self).full == old(self).full,
            forall|first: Lineage|
                old(self).steps.is_later_lineage_of(first)
                    ==> #[trigger] final(self).steps.is_later_lineage_of(first),
            old(self).steps.step_graph().steps.is_prefix_of(final(self).steps.step_graph().steps)
                && final(self).steps.no_old_step_unclaimed(old(self).steps),
            o@.len() == requests@.len(),
            linked_in_turn(old(self).steps, links_of(requests@), final(self).steps, o),
            final(self).steps.step_graph().steps.len() == old(self).steps.step_graph().steps.len()
                + steps_before_request(
                xs@,
                old(self).steps.step_graph().steps.len() as int,
                xs@.len() as int,
            ),
            forall|j: int|
                0 <= j < requests@.len() ==> (#[trigger] o@[j]).len() >= 1 && steps_are(
                    final(self).steps,
                    o@[j].last(),
                    xs@[j].steps,
                ),
    {
        let ghost d0 = self.steps;
        let ghost n0 = d0.step_graph().steps.len() as int;
        // One token for each batched request, that of its last step. The marks of a link add more.
        let mut o: Ragged<StepHandle> = Ragged::with_capacity(requests.len(), requests.len());
        proof {
            reveal(left);
            reveal(once_from);
            reveal(last_input_tokens_once);
            reveal(made);
            lemma_linked_none(d0, links_of(requests@), o);
            d0.lemma_freed_itself();
        }
        let mut i: usize = 0;
        while i < requests.len()
            invariant
                self.steps.inv(),
                self.steps.schema() == d0.schema() && self.steps.name() == d0.name()
                    && self.steps.next_req() == d0.next_req(),
                self.steps.number() == d0.number() && self.steps.learned() == d0.learned(),
                self.outs == old(self).outs && self.stores == old(self).stores && self.owned == old(
                    self,
                ).owned && self.whole == old(self).whole && self.rule == old(self).rule,
                self.broken == old(self).broken && self.shapes == old(self).shapes && self.pages
                    == old(self).pages && self.recurrent_states == old(self).recurrent_states
                    && self.seen == old(self).seen && self.full == old(self).full,
                forall|first: Lineage|
                    d0.is_later_lineage_of(first) ==> #[trigger] self.steps.is_later_lineage_of(
                        first,
                    ),
                i <= requests@.len() == xs@.len(),
                in_turn(xs@, n0),
                d0.step_graph().steps.is_prefix_of(self.steps.step_graph().steps)
                    && self.steps.no_old_step_unclaimed(d0),
                self.steps.step_graph().steps.len() == if i == 0 {
                    n0
                } else {
                    xs@[i - 1].steps.first + xs@[i - 1].steps.count
                },
                left(self.steps, requests@, xs@, i as int),
                once_from(self.steps, requests@, i as int),
                made(self.steps, xs@, o),
                o@.len() == i,
                linked_in_turn(d0, links_of(requests@).take(i as int), self.steps, o),
            decreases requests@.len() - i,
        {
            let ghost d1 = self.steps;
            proof {
                lemma_left(d1, requests@, xs@, i as int);
            }
            let ghost before = o;
            self.steps.link_into(&requests[i].link, &mut o);
            let ghost new = o@.last();
            proof {
                let l = requests@[i as int].link;
                Lineage::lemma_linked_grows(d1, self.steps, l, new);
                Lineage::lemma_linked_frees_none(d1, self.steps, l, new);
                Lineage::lemma_freed_twice(d0, d1, self.steps);
                assert forall|first: Lineage|
                    d0.is_later_lineage_of(first) implies #[trigger] self.steps.is_later_lineage_of(
                    first,
                ) by {
                    assert(d1.is_later_lineage_of(first));
                    Lineage::lemma_went_on_linked(first, d1, self.steps, l, new);
                }
                Lineage::lemma_linked_len(d1, self.steps, l, new);
                super::rows::lemma_next_first(
                    d1,
                    l,
                    xs@[i as int].steps.first as int,
                    xs@[i as int].steps,
                );
                lemma_batched_request_linked(d1, self.steps, requests@, xs@, before, new, o);
                lemma_linked_more(d0, links_of(requests@), d1, self.steps, before, new, o);
            }
            i += 1;
        }
        proof {
            reveal(made);
            assert(links_of(requests@).take(i as int) =~= links_of(requests@));
        }
        o
    }
}

} // verus!
