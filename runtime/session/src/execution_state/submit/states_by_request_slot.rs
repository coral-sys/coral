//! **What a record does in the states' store, where its batched requests have request slots**
//! ([`ExecutionState::own_stores_for_request_slots`]). The units of the request slots say what each
//! batched request reads and writes, and the store is told that. The store finds nothing itself, so
//! all of it is shown here, before anything goes: each entry of the record's batch is the request
//! slot's own steps and the new ones after them ([`lemma_batch_in_request_slots`]), and the unit of
//! the request slot has the state after the last of the older ones. After the launch the store
//! holds what the units hold ([`lemma_states_went`]).
pub(in crate::execution_state) mod proposed_steps;
pub(in crate::execution_state) mod untouched;
mod ways;

use super::super::*;
#[cfg(verus_keep_ghost)]
use proposed_steps::{
    from_request_slots, from_steps, lemma_numbers_under, lemma_record_states_went,
    lemma_request_slots_of_steps, numbers_under, batched_requests_with_steps, steps_from,
};
#[cfg(verus_keep_ghost)]
use ways::{from_ways, ways_from};
use proposed_steps::batched_requests_of_steps;
#[cfg(verus_keep_ghost)]
use untouched::lemma_none_units_followed;
use ways::batched_requests_of_ways;
#[cfg(verus_keep_ghost)]
use super::block::batch_as;
#[cfg(verus_keep_ghost)]
use super::super::steps::told_rows::{
    asked_ahead, lemma_asked_row, lemma_asked_rows, lemma_two_edges, one_step_at_most,
    touches_no_store,
};
use super::super::steps::told_rows::follows_rounds;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    control::{rows::says_step_before, writes::links_of},
    names::previous_steps::carries_chain,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    frame_names::{batch_steps, first_token_index, lemma_batch_steps},
    frame_names::told::same_rows,
};
#[cfg(verus_keep_ghost)]
use super::owned::{lemma_request_slots_apart, state_words_match_batch};
use super::parts::BatchedRequestEnds;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{
    apart_rows::{
        lemma_link_next, lemma_links_next, links_next, new_steps_of, no_intermediate_states,
        one_size, batched_request_in_request_slot, batched_requests_in_request_slots, units_moved,
        BatchedRequestSlots,
    },
    rows::{lemma_next_lines, lemma_next_parent, round_said, StepBefore},
    table_order,
    writes::{ready, steps_before_request},
    EngineHandle, Lineage,
};
use coral_runtime_execution::session::{
    control::{
        rows::{BatchedRequestNumbers, InvocationPart},
        writes::ResolvedBatchedRequests,
        OpList, CallRefusal,
    },
    readouts::collect::ReadoutCalls,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    batch::intermediate_offset_nat,
    frame_names::step_numbered,
    request_cells::{
        states::{
            at_units, lemma_single_state_writes_go, lemma_single_state_writes_went,
            lemma_states_stay, units_stand, state_write_asked, request_runs_to,
            single_state_writes_asked, request_words_said, state_cells, states_below,
            written_unit_at, SingleStateWrites,
        },
        UnitWords,
    },
    staged_facts::record_states::SpecUnitWords,
    request_cells::ways_given::{cuts_whole, lemma_ones_owned, lemma_ways_owned},
    store_driver::{
        all_keep, words_match_request_slots, batch_named, lemma_taken_after_wait, own_units_apart,
        stores_waited,
    },
};
use coral_runtime_table_checks::{
    batch::Batch,
    frame_names::BatchedRequest,
    request_cells::RequestSlotPages,
    staged_facts::record_states::RequestStateRead,
    store_driver::{StoresWithHistories, RequestStores, RequestStateWords, StoreDrivers},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::request_cells::states::{states_came, units_went, RecurrentStatePool};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::CellContents;
#[cfg(verus_keep_ghost)]
use coral_collections::row_major::lemma_row_inside;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::schema_ok;
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use super::super::{clauses::own_followed, steps::observe::waited};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    request_cells::{
        states_seen::{stamps_rise, units_of, units_since, StatesStoreHalf},
        states_stamped::{
            lemma_record_stamped, lemma_single_state_writes_stamped, lemma_stamped_sent,
            lemma_words_empty_or_equal, record_stamped, recorded_words_stamped,
            words_empty_or_equal,
        },
    },
    store_driver::skipped,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::request_cells::{
    copy_conflicts::{
        lemma_single_state_writes_conflict_free, lemma_state_steps_conflict_free,
        lemma_way_state_writes_conflict_free, lemma_requests_conflict_free,
        lemma_requests_conflict_free_no_states, requests_conflict_free,
    },
    way_rows::WayStateWrites,
};

verus! {

// ---------------------------------------------------------------- The rows of the batch
/// **Each batch entry runs the new steps of its request slot**: its chain is the request slot's
/// steps and then the new ones, and the number beside the request slot is its last step's.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn batch_in_request_slots(
    p: RequestSlotPages,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    b: Seq<BatchedRequest>,
) -> bool {
    &&& b.len() == on.len() && xs.len() == on.len()
    &&& forall|i: int|
        0 <= i < on.len() ==> {
            let (r, old) = (#[trigger] b[i], p.chain(on[i].0 as int));
            &&& r.chain == old + new_steps_of(xs[i].steps) && r.first == xs[i].steps.first
                && r.count == xs[i].steps.count && r.count >= 1
            &&& on[i].1 == r.first + r.count - 1 && r.way == intermediate_offset_nat(
                xs[i].steps_before_state,
            )
            // The state that it goes on from is the one that its request slot has.
            &&& p.stores().units() is Some ==> goes_on_in_slot(
                p,
                on[i].0 as int,
                xs[i].steps.step_before,
            )
        }
}

/// A batched request in request slot `q` goes on from the step whose state the request slot has:
/// its last round, or the last step of its pages.
pub(in crate::execution_state) open spec fn goes_on_in_slot(
    p: RequestSlotPages,
    q: int,
    b: StepBefore,
) -> bool {
    match b {
        StepBefore::Shared => !p.follows_rounds(),
        _ => p.follows_rounds() && round_said(b) == p.last_round(q),
    }
}

/// `batch_in_request_slots` holds of the batch of a record that is ready.
pub(in crate::execution_state) proof fn lemma_batch_in_request_slots<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    parts: Seq<InvocationPart>,
    x: ResolvedBatchedRequests,
    ends: Seq<BatchedRequestEnds>,
    b: Batch,
)
    requires
        h.inv() && parts.len() > 0 && ready(h, parts, x),
        batch_as(h.steps(), parts, x.requests@, ends, b),
    ensures
        batch_in_request_slots(
            h.pages(),
            x.requests@,
            x.request_slots.slots_and_last_steps@,
            b.den(),
        ),
{
    let (p, d, xs, on) = (h.pages(), h.steps(), x.requests@, x.request_slots.slots_and_last_steps@);
    lemma_links_next(d, parts, xs);
    h.lemma_pages();
    reveal(batched_requests_in_request_slots);
    reveal(batch_as);
    reveal(batch_in_request_slots);
    b.lemma_batch();
    assert(batched_request_in_request_slot(
        p,
        d,
        parts[parts.len() - 1],
        xs[parts.len() - 1],
        on[parts.len() - 1],
        x.request_slots.counts@[parts.len() - 1],
    ));
    assert forall|i: int| 0 <= i < on.len() implies {
        let (r, old) = (#[trigger] b.den()[i], p.chain(on[i].0 as int));
        &&& r.chain == old + new_steps_of(xs[i].steps) && r.first == xs[i].steps.first && r.count
            == xs[i].steps.count && r.count >= 1
        &&& on[i].1 == r.first + r.count - 1 && r.way == intermediate_offset_nat(
            xs[i].steps_before_state,
        )
        &&& p.stores().units() is Some ==> goes_on_in_slot(
            p,
            on[i].0 as int,
            xs[i].steps.step_before,
        )
    } by {
        assert(batched_request_in_request_slot(
            p,
            d,
            parts[i],
            xs[i],
            on[i],
            x.request_slots.counts@[i],
        ) && parts[i].batch_index == i);
        lemma_link_next(d, parts, xs, i);
        lemma_next_lines(d, parts[i].link, xs[i].steps.first as int, xs[i].steps);
        b.requests@[i].lemma_den();
        lemma_next_parent(d, parts[i].link, xs[i].steps);
        assert(new_steps_of(xs[i].steps) =~= Seq::new(
            xs[i].steps.count as nat,
            |j: int| StepId((xs[i].steps.first + j) as nat),
        ));
    }
}

/// What the units' own lemma asks of a batched request: it runs some steps, the last one has the
/// number beside the request slot, and the step before them is the request slot's last one, if it
/// has any.
proof fn lemma_batch_row(
    p: RequestSlotPages,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    b: Seq<BatchedRequest>,
    i: int,
)
    requires
        batch_in_request_slots(p, xs, on, b) && 0 <= i < on.len(),
    ensures
        ({
            let (r, old) = (b[i], p.chain(on[i].0 as int));
            &&& r.way == intermediate_offset_nat(xs[i].steps_before_state) && 0 < r.count
                <= r.chain.len() && r.chain.last() == StepId(on[i].1 as nat) && r.count
                == xs[i].steps.count
            &&& r.before() == if old.len() > 0 {
                Some(old.last())
            } else {
                None
            }
            &&& p.stores().units() is Some && p.follows_rounds() ==> round_said(
                xs[i].steps.step_before,
            ) == p.last_round(on[i].0 as int)
        }),
{
    reveal(batch_in_request_slots);
    let new = new_steps_of(xs[i].steps);
    assert(b[i].chain == p.chain(on[i].0 as int) + new);
    assert(new.len() == xs[i].steps.count && new.last() == StepId(on[i].1 as nat));
}

/// **What the store is told of the batched request in request slot `on[i].0`**: it runs the steps
/// that its numbers say, and goes on from the step whose state the request slot has.
pub(in crate::execution_state) open spec fn row_told_by_slot(
    p: RequestSlotPages,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    r: BatchedRequest,
    i: int,
) -> bool {
    let (q, old) = (on[i].0 as int, p.chain(on[i].0 as int));
    &&& r.way == intermediate_offset_nat(xs[i].steps_before_state) && 0 < r.count <= r.chain.len()
        && r.chain.last() == StepId(on[i].1 as nat) && r.count == xs[i].steps.count
    &&& r.before() == if p.follows_rounds() {
        step_numbered(p.last_round(q))
    } else if old.len() > 0 {
        Some(old.last())
    } else {
        None
    }
}

/// `row_told_by_slot` of each batched request of the batch `a`.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn told_by_slots(
    p: RequestSlotPages,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    a: Seq<BatchedRequest>,
) -> bool {
    &&& a.len() == on.len() && xs.len() == on.len()
    &&& forall|i: int| 0 <= i < on.len() ==> row_told_by_slot(p, xs, on, #[trigger] a[i], i)
}

/// **Where the request slots follow rounds the rule has an edge of its own for them**: a record
/// that is ready names the last round of each of its request slots there.
proof fn lemma_rounds_have_an_edge<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    parts: Seq<InvocationPart>,
    x: ResolvedBatchedRequests,
    ends: Seq<BatchedRequestEnds>,
    b: Batch,
)
    requires
        h.inv() && parts.len() > 0 && ready(h, parts, x) && h.pages().stores().units() is Some,
        batch_as(h.steps(), parts, x.requests@, ends, b),
    ensures
        h.pages().follows_rounds() == !carries_chain(h.steps().schema()),
{
    let (d, xs) = (h.steps(), x.requests@);
    lemma_batch_in_request_slots(h, parts, x, ends, b);
    h.lemma_steps();
    d.lemma_schema();
    lemma_two_edges(d.schema());
    assert(says_step_before(d, parts[0].link, xs[0].steps.step_before)) by {
        lemma_next_parent(d, parts[0].link, xs[0].steps);
    }
    reveal(batch_in_request_slots);
    assert(b.den()[0].count >= 1);
}

/// The record's step `t` is the `t`-th after the run's.
proof fn lemma_steps_follow(
    d: Lineage,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
    b: Batch,
    t: int,
)
    requires
        batch_as(d, parts, xs, ends, b),
        0 <= t < batch_steps(b.den(), b.den().len() as int).len(),
    ensures
        b.wf(),
        batch_steps(b.den(), b.den().len() as int)[t] == StepId(
            (d.step_graph().steps.len() + t) as nat,
        ),
{
    reveal(batch_as);
    b.lemma_batch();
}

/// One batched request, as the store is told of it. `on`: the request slots, each with its last
/// step.
proof fn lemma_row_told(
    p: RequestSlotPages,
    d: Lineage,
    parts: Seq<InvocationPart>,
    x: (Seq<BatchedRequestNumbers>, Seq<(usize, u64)>),
    ends: Seq<BatchedRequestEnds>,
    b: Batch,
    i: int,
)
    requires
        links_next(d, parts, x.0) && schema_ok(d.schema()) && !carries_chain(d.schema()),
        batch_as(d, parts, x.0, ends, b) && batch_in_request_slots(p, x.0, x.1, b.den()),
        p.follows_rounds() && p.stores().units() is Some,
        0 <= i < b.den().len() == parts.len() && x.0[i].steps.count == 1,
    ensures
        row_told_by_slot(p, x.0, x.1, asked_ahead(d, links_of(parts), b.den())[i], i),
{
    let ((xs, on), rows) = (x, b.den());
    let (n, t) = (rows.len() as int, first_token_index(rows, i));
    assert(rows.len() == on.len()) by {
        reveal(batch_in_request_slots);
    }
    lemma_batch_row(p, xs, on, rows, i);
    lemma_batch_steps(rows, n, i, 0);
    lemma_steps_follow(d, parts, xs, ends, b, t);
    assert(rows[i].first == xs[i].steps.first) by {
        reveal(batch_in_request_slots);
    }
    assert(rows[i].wf()) by {
        b.lemma_batch();
    }
    lemma_asked_row(d, parts, xs, rows, i);
    let r = asked_ahead(d, links_of(parts), rows)[i];
    assert(r.count <= r.chain.len()) by {
        reveal(BatchedRequest::wf);
    }
}

/// The batch as the stores are told of it is told by the request slots.
proof fn lemma_told_by_slots<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    parts: Seq<InvocationPart>,
    x: ResolvedBatchedRequests,
    ends: Seq<BatchedRequestEnds>,
    b: Batch,
)
    requires
        h.inv() && parts.len() > 0 && ready(h, parts, x) && h.pages().stores().units() is Some,
        batch_as(h.steps(), parts, x.requests@, ends, b),
        h.pages().follows_rounds() ==> one_step_each(x.requests@),
    ensures
        h.pages().follows_rounds() == !carries_chain(h.steps().schema()),
        forall|keeps: Seq<Option<u32>>| #[trigger]
            all_keep(keeps, 1) ==> one_step_at_most(h.steps(), b.den(), keeps),
        told_by_slots(
            h.pages(),
            x.requests@,
            x.request_slots.slots_and_last_steps@,
            asked_ahead(h.steps(), links_of(parts), b.den()),
        ),
{
    let (p, d, xs, on) = (h.pages(), h.steps(), x.requests@, x.request_slots.slots_and_last_steps@);
    let (rows, a) = (b.den(), asked_ahead(h.steps(), links_of(parts), b.den()));
    lemma_batch_in_request_slots(h, parts, x, ends, b);
    lemma_rounds_have_an_edge(h, parts, x, ends, b);
    lemma_links_next(d, parts, xs);
    h.lemma_steps();
    d.lemma_schema();
    lemma_asked_rows(d, links_of(parts), rows);
    reveal(same_rows);
    assert(rows.len() == on.len() && xs.len() == on.len()) by {
        reveal(batch_in_request_slots);
    }
    assert forall|i: int| 0 <= i < on.len() implies row_told_by_slot(
        p,
        xs,
        on,
        #[trigger] a[i],
        i,
    ) by {
        if p.follows_rounds() {
            assert(xs[i].steps.count == 1);
            lemma_row_told(p, d, parts, (xs, on), ends, b, i);
        } else {
            lemma_batch_row(p, xs, on, rows, i);
        }
    }
    reveal(told_by_slots);
    assert forall|i: int| 0 <= i < rows.len() && p.follows_rounds() implies (
    #[trigger] rows[i]).count <= 1 by {
        lemma_batch_row(p, xs, on, rows, i);
        assert(xs[i].steps.count == 1);
    }
    reveal(one_step_at_most);
}

/// The request slots of a ready record: each is taken, none of its steps waits for a verdict, and
/// the batched request's steps are new.
proof fn lemma_ready_request_slots<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    parts: Seq<InvocationPart>,
    x: ResolvedBatchedRequests,
)
    requires
        ready(h, parts, x),
    ensures
        ({
            let (s, on) = (h.pages().stores(), x.request_slots.slots_and_last_steps@);
            &&& x.requests@.len() == on.len() && x.request_slots.counts@.len() == on.len()
            &&& forall|i: int|
                0 <= i < on.len() ==> (#[trigger] on[i]).0 < s.request_slot_holders().len()
                    && s.request_slot_holders()[on[i].0 as int] is Some && s.unjudged(
                    on[i].0 as int,
                ) == 0 && !h.pages().moved(on[i].0 as int) && h.steps().step_graph().steps.len()
                    <= on[i].1
            &&& forall|i: int|
                0 <= i < on.len() ==> #[trigger] x.request_slots.counts@[i]
                    == x.requests@[i].steps.count
        }),
{
    let (p, d, xs, on) = (h.pages(), h.steps(), x.requests@, x.request_slots.slots_and_last_steps@);
    lemma_links_next(d, parts, xs);
    reveal(batched_requests_in_request_slots);
    assert forall|i: int| 0 <= i < on.len() implies (#[trigger] on[i]).0
        < p.stores().request_slot_holders().len()
        && p.stores().request_slot_holders()[on[i].0 as int] is Some && p.stores().unjudged(
        on[i].0 as int,
    ) == 0 && !p.moved(on[i].0 as int) && d.step_graph().steps.len() <= on[i].1 by {
        assert(batched_request_in_request_slot(
            p,
            d,
            parts[i],
            xs[i],
            on[i],
            x.request_slots.counts@[i],
        ));
        reveal(RequestSlotPages::has_room);
        lemma_link_next(d, parts, xs, i);
        lemma_next_lines(d, parts[i].link, xs[i].steps.first as int, xs[i].steps);
        lemma_first_new(d, parts, xs, i);
    }
    assert forall|i: int| 0 <= i < on.len() implies #[trigger] x.request_slots.counts@[i]
        == xs[i].steps.count by {
        assert(batched_request_in_request_slot(
            p,
            d,
            parts[i],
            xs[i],
            on[i],
            x.request_slots.counts@[i],
        ));
    }
}

/// The first step of every batched request has a number from the end of the run on.
proof fn lemma_first_new(
    d: Lineage,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    i: int,
)
    requires
        links_next(d, parts, xs) && 0 <= i < parts.len(),
    ensures
        d.step_graph().steps.len() <= xs[i].steps.first,
    decreases i,
{
    reveal(links_next);
    if i > 0 {
        lemma_first_new(d, parts, xs, i - 1);
    }
}

// ---------------------------------------------------------------- What the units say
/// **What ties the request slots' units to the steps of the run**, a part of the session's
/// invariant: every state in them is that of a step with a number under `n`. The request slots'
/// pages say themselves that the unit of a request slot has the state after its last step
/// (`RequestSlotPages::lemma_state_step`).
pub(in crate::execution_state) open spec fn states_of_older_steps(
    p: RequestSlotPages,
    n: nat,
) -> bool {
    p.stores().units() matches Some(u) ==> states_below(u, n)
}

/// Each batched request runs one step.
// verus-lint: allow(no-new-open-spec): one number of each row
pub(in crate::execution_state) open spec fn one_step_each(xs: Seq<BatchedRequestNumbers>) -> bool {
    forall|i: int| 0 <= i < xs.len() ==> (#[trigger] xs[i]).steps.count == 1
}

/// `one_step_each`, computed. A state goes on from its request's last round, and so does each step
/// of a batched request there: only one of them can be the next round.
fn runs_one_step_each(xs: &[BatchedRequestNumbers]) -> (b: bool)
    ensures
        b == one_step_each(xs@),
{
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs@.len() && forall|k: int| 0 <= k < i ==> (#[trigger] xs@[k]).steps.count == 1,
        decreases xs@.len() - i,
    {
        if xs[i].steps.count != 1 {
            return false;
        }
        i += 1;
    }
    true
}

/// The batched requests in the request slots `on`, each with the words of its request slot's unit.
pub(in crate::execution_state) open spec fn batched_requests_of_units(
    u: RecurrentStatePool,
    on: Seq<(usize, u64)>,
    keeps: int,
) -> SingleStateWrites {
    SingleStateWrites {
        requests: on,
        words: Seq::new(on.len(), |i: int| u.next_unit_words(on[i].0 as int)),
        keeps,
    }
}

/// **The batched requests may go on from what the units hold**, under a plan that writes one unit
/// for each.
proof fn lemma_request_slots_ask(
    p: RequestSlotPages,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    a: Seq<BatchedRequest>,
    n: nat,
    keeps: int,
)
    requires
        p.inv() && p.stores().units() is Some && states_of_older_steps(p, n) && told_by_slots(
            p,
            xs,
            on,
            a,
        ) && keeps == 1,
        forall|i: int|
            0 <= i < on.len() ==> (#[trigger] on[i]).0 < p.stores().request_slot_holders().len()
                && p.stores().request_slot_holders()[on[i].0 as int] is Some && p.stores().unjudged(
                on[i].0 as int,
            ) == 0 && !p.moved(on[i].0 as int) && n <= on[i].1,
        forall|i: int| 0 <= i < on.len() ==> (#[trigger] xs[i]).steps_before_state is None,
    ensures
        single_state_writes_asked(
            p.stores().units()->0,
            batched_requests_of_units(p.stores().units()->0, on, keeps),
            a,
            n,
        ),
{
    let u = p.stores().units()->0;
    let g = batched_requests_of_units(u, on, keeps);
    p.lemma_parts();
    p.stores().lemma_records();
    reveal(single_state_writes_asked);
    reveal(request_runs_to);
    reveal(told_by_slots);
    assert forall|i: int| 0 <= i < on.len() implies state_write_asked(
        u,
        g,
        #[trigger] a[i],
        i,
        n,
    ) by {
        assert(on[i].0 < p.stores().request_slot_holders().len());
        assert(xs[i].steps.count == a[i].count);
        if p.follows_rounds() {
            p.lemma_state_of_round(on[i].0 as int);
        } else {
            p.lemma_state_step(on[i].0 as int);
            assert(u.prior_step(on[i].0 as int) is Some == (p.chain(on[i].0 as int).len() > 0));
        }
    }
}

/// What the kernels are told, made of the units' words: what each batched request reads, and as its
/// first word the unit that it writes. The words after that one are 0.
fn words_of_request_slots(p: &RequestSlotPages, on: &[(usize, u64)], keeps: usize) -> (w:
    RequestStateWords)
    requires
        p.inv() && p.stores().units() is Some && keeps > 0,
        forall|i: int|
            0 <= i < on@.len() ==> (#[trigger] on@[i]).0 < p.stores().request_slot_holders().len()
                && p.stores().request_slot_holders()[on@[i].0 as int] is Some,
    ensures
        request_words_said(
            w.said(),
            batched_requests_of_units(p.stores().units()->0, on@, keeps as int),
        ) && w.said().cuts.len() == 0,
{
    let mut reads: Vec<RequestStateRead> = Vec::with_capacity(on.len());
    let mut writes: Vec<usize> = Vec::with_capacity(on.len());
    let ghost all = batched_requests_of_units(p.stores().units()->0, on@, keeps as int).words;
    let mut i: usize = 0;
    while i < on.len()
        invariant
            i <= on@.len() == all.len() && all == batched_requests_of_units(
                p.stores().units()->0,
                on@,
                keeps as int,
            ).words && p.inv() && p.stores().units() is Some && keeps > 0,
            reads@.len() == i && writes@.len() == i * keeps,
            forall|j: int|
                0 <= j < on@.len() ==> (#[trigger] on@[j]).0
                    < p.stores().request_slot_holders().len()
                    && p.stores().request_slot_holders()[on@[j].0 as int] is Some,
            forall|b: int|
                0 <= b < i ==> #[trigger] reads@[b] == (RequestStateRead {
                    from: all[b].read_unit,
                    cell: 0,
                    has: all[b].has_prior_state,
                }),
            forall|b: int, j: int|
                0 <= b < i && 0 <= j < keeps ==> #[trigger] written_unit_at(
                    SpecUnitWords { reads: reads@, writes: writes@, cuts: Seq::empty() },
                    keeps as int,
                    b,
                    j,
                ) == if j == 0 {
                    all[b].write_unit
                } else {
                    0
                },
        decreases on@.len() - i,
    {
        let q = on[i].0;
        assert(on@[i as int].0 == q);
        let w = p.read_next_unit_words(q);
        assert(all[i as int].write_unit == w.write_unit && all[i as int].read_unit == w.read_unit
            && all[i as int].has_prior_state == w.has_prior_state);
        let ghost (before, seen) = (writes@, reads@);
        reads.push(RequestStateRead { from: w.read_unit, cell: 0, has: w.has_prior_state });
        writes.push(w.write_unit);
        let mut j: usize = 1;
        while j < keeps
            invariant
                1 <= j <= keeps && before.len() == i * keeps && writes@.len() == i * keeps + j,
                before.is_prefix_of(writes@) && writes@[i * keeps] == w.write_unit,
                forall|x: int| i * keeps < x < writes@.len() ==> #[trigger] writes@[x] == 0,
            decreases keeps - j,
        {
            writes.push(0);
            j += 1;
        }
        proof {
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(
                keeps as int,
                i as int,
                1,
            );
            let said = SpecUnitWords { reads: reads@, writes: writes@, cuts: Seq::empty() };
            assert forall|b: int, j: int|
                0 <= b < i + 1 && 0 <= j < keeps implies #[trigger] written_unit_at(
                said,
                keeps as int,
                b,
                j,
            ) == if j == 0 {
                all[b].write_unit
            } else {
                0
            } by {
                if b < i {
                    lemma_row_inside(b, i as int, keeps as int);
                    assert(writes@[b * keeps + j] == before[b * keeps + j]);
                    assert(written_unit_at(
                        SpecUnitWords { reads: seen, writes: before, cuts: Seq::empty() },
                        keeps as int,
                        b,
                        j,
                    ) == before[b * keeps + j]);
                } else {
                    assert(b == i && written_unit_at(said, keeps as int, b, j) == writes@[i * keeps
                        + j]);
                    if j > 0 {
                        assert(writes@[i * keeps + j] == 0);
                    }
                }
            }
        }
        i += 1;
    }
    let w = RequestStateWords { reads, writes, cuts: Vec::new() };
    proof {
        reveal(request_words_said);
        assert(w.said().reads =~= Seq::new(
            all.len(),
            |b: int|
                RequestStateRead { from: all[b].read_unit, cell: 0, has: all[b].has_prior_state },
        ));
    }
    w
}

// ---------------------------------------------------------------- The record
/// **The store's actions `actions` go on from what the units `u` hold, for the request slots
/// `on`**: what a record in request slots is noted with until it goes. `n`: the number of the next
/// step.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn from_units<S: RequestStores>(
    own: StoresWithHistories<S>,
    actions: S::Actions,
    u: RecurrentStatePool,
    on: Seq<(usize, u64)>,
    b: Seq<BatchedRequest>,
    n: nat,
) -> bool {
    exists|w: (SpecUnitWords, int)| #[trigger] said_from(own, actions, u, on, b, n, w)
}

/// `from_units` with the words `w.0`, `w.1` for each batched request.
pub(in crate::execution_state) open spec fn said_from<S: RequestStores>(
    own: StoresWithHistories<S>,
    actions: S::Actions,
    u: RecurrentStatePool,
    on: Seq<(usize, u64)>,
    b: Seq<BatchedRequest>,
    n: nat,
    w: (SpecUnitWords, int),
) -> bool {
    let (said, keeps) = w;
    &&& single_state_writes_asked(u, batched_requests_of_units(u, on, keeps), b, n)
        && request_words_said(said, batched_requests_of_units(u, on, keeps))
        && words_empty_or_equal::<S>(actions, said)
    &&& own.made_from_request_slots(actions, state_cells(u), at_units(u, said, b, keeps).after)
}

/// **Actions made from the units still go on from them after a wait**: every request slot has the
/// unit that it had, with the state that was in it.
proof fn lemma_from_units_wait<S: RequestStores>(
    stores: (StoresWithHistories<S>, StoresWithHistories<S>),
    actions: S::Actions,
    units: (RecurrentStatePool, RecurrentStatePool),
    on: Seq<(usize, u64)>,
    b: Seq<BatchedRequest>,
    n: nat,
)
    requires
        from_units(stores.0, actions, units.0, on, b, n) && stores_waited(stores.0, stores.1),
        units.1.inv() && units.1.unchanged_except(units.0, -1) && units.1.same_unit_states(units.0),
    ensures
        from_units(stores.1, actions, units.1, on, b, n),
{
    reveal(from_units);
    reveal(stores_waited);
    reveal(RecurrentStatePool::unchanged_except);
    reveal(RecurrentStatePool::same_unit_states);
    let (u, v) = units;
    let w = choose|w: (SpecUnitWords, int)| #[trigger] said_from(stores.0, actions, u, on, b, n, w);
    let (said, keeps) = w;
    let (g, h) = (batched_requests_of_units(u, on, keeps), batched_requests_of_units(v, on, keeps));
    assert(state_cells(v) =~= state_cells(u));
    assert(single_state_writes_asked(v, h, b, n) && h == g) by {
        reveal(single_state_writes_asked);
        reveal(states_below);
        assert forall|i: int| 0 <= i < on.len() implies v.slot_unchanged(
            u,
            #[trigger] on[i].0 as int,
        ) by {
            assert(state_write_asked(u, g, b[i], i, n));
        }
        assert(h.words =~= g.words);
        assert forall|i: int| 0 <= i < h.requests.len() implies state_write_asked(
            v,
            h,
            #[trigger] b[i],
            i,
            n,
        ) by {
            assert(state_write_asked(u, g, b[i], i, n) && v.slot_unchanged(u, on[i].0 as int));
        }
    }
    assert(said_from(stores.1, actions, v, on, b, n, w));
}

/// **After the launch the store holds what the units hold**, once it took the actions `actions`.
/// `stores`: the store before and after the record; `units`: the units before and after it.
/// `bounds`: the number of the next step before and after.
pub(in crate::execution_state) proof fn lemma_states_went<S: RequestStores>(
    stores: (StoresWithHistories<S>, StoresWithHistories<S>),
    actions: S::Actions,
    units: (RecurrentStatePool, RecurrentStatePool),
    on: Seq<(usize, u64)>,
    b: Seq<BatchedRequest>,
    bounds: (nat, nat),
    sent: (u64, Seq<UnitWords>),
)
    requires
        from_units(stores.0, actions, units.0, on, b, bounds.0) && bounds.0 <= bounds.1,
        forall|x: CellContents, y: CellContents| #[trigger]
            stores.0.made_from_request_slots(actions, x, y) ==> stores.1.follows(y),
        units_went(units.0, units.1, on, on.len() as int, sent.1, sent.0) && states_came(
            units.0,
            units.1,
            on,
            sent.1,
        ),
        forall|i: int| 0 <= i < on.len() ==> (#[trigger] on[i]).1 < bounds.1,
    ensures
        stores.1.follows(state_cells(units.1)) && states_below(units.1, bounds.1),
        record_stamped::<S>(Some(actions), units.1, sent.0 as nat) && stamps_rise(units.0, units.1)
            && units.1.units() == units.0.units(),
{
    let ((own, after), (was, now), (record, words)) = (stores, units, sent);
    reveal(from_units);
    let w = choose|w: (SpecUnitWords, int)| #[trigger]
        said_from(own, actions, was, on, b, bounds.0, w);
    let (said, keeps) = w;
    let g = batched_requests_of_units(was, on, keeps);
    assert(words =~= g.words) by {
        reveal(units_went);
    }
    lemma_single_state_writes_went((was, now), g, said, b, bounds, record);
    assert(g.keeps > 0) by {
        reveal(single_state_writes_asked);
    }
    lemma_single_state_writes_stamped((was, now), g, said, record);
    lemma_record_stamped::<S>(actions, said, now, record as nat);
    after.lemma_follows(at_units(was, said, b, keeps).after, state_cells(now));
}

/// Whether a record's batched requests may write their states where they start from: only where the
/// plan keeps one state for each (`keeps`), and not in a record of one request without a batch
/// (`one`), whose kernels leave no state.
fn writes_in_place(one: bool, keeps: u32) -> (r: bool)
    ensures
        r ==> !one && keeps == 1,
{
    !one && keeps == 1
}

/// **The store's actions of a record whose batched requests each leave one state, in the unit of
/// their request slot**, for a plan that writes one unit for each. `None`: the plan does not have
/// the store.
fn rows_in_place<S: RequestStores, O: OpList, R: StepRule<O>>(
    own: &StoresWithHistories<S>,
    p: &RequestSlotPages,
    plan: usize,
    keeps: u32,
    x: &ResolvedBatchedRequests,
    Ghost(of): Ghost<(EngineHandle<O, R>, Seq<InvocationPart<'_>>, Batch)>,
    Ghost(asked): Ghost<Seq<BatchedRequest>>,
) -> (r: Option<S::Actions>)
    requires
        keeps == 1 && of.1.len() > 0 && own.right() && of.0.pages() == *p && p.inv() && ready(
            of.0,
            of.1,
            *x,
        ) && x.request_slots.per_step_states is None && x.request_slots.intermediate_states is None,
        told_by_slots(*p, x.requests@, x.request_slots.slots_and_last_steps@, asked) && same_rows(
            asked,
            of.2.den(),
        ) && of.2.wf(),
        p.stores().units() is Some && own.follows(state_cells(p.stores().units()->0))
            && states_of_older_steps(*p, of.0.steps().step_graph().steps.len()),
    ensures
        r matches Some(k) ==> own.drivers().takes(k) && batch_named::<S>(
            k,
            asked,
            own.keeps(plan as int),
            own.drivers().units(),
        ),
        r matches Some(k) ==> from_units(
            *own,
            k,
            p.stores().units()->0,
            x.request_slots.slots_and_last_steps@,
            asked,
            of.0.steps().step_graph().steps.len(),
        ),
        r is Some ==> all_keep(own.keeps(plan as int), 1),
        r matches Some(k) ==> state_words_match_batch::<S>(
            k,
            own.keeps(plan as int),
            of.2,
            p.stores().units()->0.units() as int,
        ),
{
    let ghost (h, parts, b) = (of.0, of.1, asked);
    let ghost (u, on, n) = (
        p.stores().units()->0,
        x.request_slots.slots_and_last_steps@,
        h.steps().step_graph().steps.len(),
    );
    let ghost g = batched_requests_of_units(u, on, 1);
    proof {
        reveal(same_rows);
        lemma_ready_request_slots(h, parts, *x);
        assert forall|i: int| 0 <= i < on.len() implies (
        #[trigger] x.requests@[i]).steps_before_state is None by {
            reveal(no_intermediate_states);
        }
        lemma_request_slots_ask(*p, x.requests@, on, b, n, 1);
    }
    let words = words_of_request_slots(p, x.request_slots.slots_and_last_steps.as_slice(), 1);
    let ghost said = words.said();
    proof {
        lemma_single_state_writes_go(u, g, said, b, n);
    }
    let r = own.actions_for_request_slots(words, plan, keeps, Ghost(at_units(u, said, b, 1)));
    proof {
        if r is Some {
            assert(from_units(*own, r->0, u, on, b, n)) by {
                reveal(from_units);
                lemma_words_empty_or_equal::<S>(
                    r->0,
                    b,
                    own.keeps(plan as int),
                    own.drivers().units(),
                    words,
                );
                assert(said_from(*own, r->0, u, on, b, n, (said, 1int)));
            }
            assert(state_words_match_batch::<S>(
                r->0,
                own.keeps(plan as int),
                of.2,
                u.units() as int,
            )) by {
                lemma_request_slots_apart(h, parts, *x);
                lemma_ones_owned(said, of.2, b, u, g, n);
                reveal(words_match_request_slots);
                reveal(state_words_match_batch);
            }
        }
    }
    r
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
    /// How many batched requests the class of plan `plan` has, where they leave mid-prompt states;
    /// 0: they leave none. No proof relies on it: the block's writer takes no table of another
    /// length.
    pub(in crate::execution_state) fn way_rows(&self, plan: usize) -> (n: usize)
        requires
            self.holds(),
    {
        proof {
            self.lemma_plans();
            reveal(coral_runtime_execution::session::startup::step_facts::StepFacts::right);
        }
        if plan >= self.path.startup_ref().step_facts().plan_count() {
            return 0;
        }
        let recurrent_states = &self.path.startup_ref().plans().plan(
            plan,
        ).table_places().recurrent_states;
        let mut g: usize = 0;
        while g < recurrent_states.len()
            decreases recurrent_states@.len() - g,
        {
            if let Some(t) = &recurrent_states[g] {
                if t.inbox.cut.is_some() {
                    return t.inbox.requests as usize;
                }
            }
            g += 1;
        }
        0
    }

    /// How many steps a page has, where a batched request of plan `plan` leaves a mid-prompt state
    /// after a whole page. `None`: the plan leaves none, or the request slots keep no states. 0:
    /// nothing is known of the page sizes, and no batched request leaves such a state.
    pub(in crate::execution_state) fn way_page(&self, plan: usize) -> (page: Option<usize>)
        requires
            self.holds(),
        ensures
            page matches Some(n) ==> one_size(self.handle.pages(), n),
    {
        proof {
            self.lemma_engine_inv();
        }
        if self.handle.pages_ref().keeps_states() && self.way_rows(plan) > 0 {
            match self.handle.cells_per_cache_page() {
                Some(n) => Some(n),
                None => {
                    proof {
                        reveal(one_size);
                    }
                    Some(0)
                },
            }
        } else {
            None
        }
    }

    /// Whether plan `q` can take the last piece of a prompt into a record that goes past the
    /// prompt's last whole page of `page` steps, and leaves no state there: a batched request of it
    /// may have several steps, more than a page.
    fn passes_a_page(&self, q: usize, page: usize) -> (b: bool)
        requires
            self.holds(),
    {
        proof {
            self.lemma_plans();
            reveal(coral_runtime_execution::session::startup::step_facts::StepFacts::right);
        }
        if q >= self.path.startup_ref().step_facts().plan_count() {
            return false;
        }
        let places = self.path.startup_ref().plans().plan(q).table_places();
        let mut several = false;
        let mut g: usize = 0;
        while g < places.recurrent_states.len()
            decreases places.recurrent_states@.len() - g,
        {
            if let Some(t) = &places.recurrent_states[g] {
                several = several || t.starts.is_some() && t.inbox.cut.is_none();
            }
            g += 1;
        }
        let mut wide = false;
        let mut e: usize = 0;
        while e < places.cells.len()
            decreases places.cells@.len() - e,
        {
            wide = wide || places.cells[e].at.tokens as usize > page;
            e += 1;
        }
        several && wide
    }

    /// **Whether every prompt can leave a mid-prompt state after its last whole page**
    /// (`way_page`): some plan does, and no plan that could take a prompt past such a page leaves
    /// none. Asked once, as the server starts.
    pub(in crate::execution_state) fn keeps_mid_prompt_state(&self) -> (b: bool)
        requires
            self.holds(),
    {
        proof {
            self.lemma_engine_inv();
        }
        let plans = self.path.startup_ref().step_facts().plan_count();
        let page = self.handle.cells_per_cache_page().unwrap_or(0);
        let mut some = false;
        let mut q: usize = 0;
        while q < plans
            invariant
                self.holds(),
            decreases plans - q,
        {
            if self.way_page(q).is_some() {
                some = true;
            } else if self.passes_a_page(q, page) {
                return false;
            }
            q += 1;
        }
        some && page > 0
    }

    /// How many batched requests of the records sent were to leave a mid-prompt state and found no
    /// free unit.
    pub(in crate::execution_state) fn ways_unplaced(&self) -> u64 {
        self.handle.intermediate_states_without_unit()
    }

    /// **What a record of these batched requests does in the states' store, by what the units of
    /// their request slots say at this moment.** It does not ask about the records in flight: the
    /// units moved when those were launched. `None`: a record whose plan writes no states, a record
    /// of one request without a batch (`one`), and one that was not looked up for a state after
    /// each step under a plan that leaves them. The kernels of the first two would leave the state
    /// of the request slot where it was, and the units would say that it went on.
    fn batched_requests_now(
        &self,
        p: &RequestSlotPages,
        plan: usize,
        one: bool,
        x: &ResolvedBatchedRequests,
        given: &Batch,
        Ghost(of): Ghost<(Seq<InvocationPart<'_>>, Seq<BatchedRequestEnds>, Batch)>,
    ) -> (r: Option<<DriverListOf<L> as StoreDrivers>::Actions>)
        requires
            *given == of.2 && self.holds() && of.0.len() > 0 && self.handle.pages() == *p && p.inv()
                && ready(self.handle, of.0, *x) && batch_as(
                self.handle.steps(),
                of.0,
                x.requests@,
                of.1,
                of.2,
            ),
            p.stores().units() is Some && self.own.follows(state_cells(p.stores().units()->0))
                && states_of_older_steps(*p, self.handle.steps().step_graph().steps.len()),
            !x.request_slots.without_state && (p.follows_rounds() ==> one_step_each(x.requests@)
                && x.request_slots.per_step_states is None
                && x.request_slots.intermediate_states is None),
        ensures
            r is Some && !carries_chain(self.handle.steps().schema()) ==> p.follows_rounds(),
            r is Some ==> one_step_at_most(
                self.handle.steps(),
                of.2.den(),
                self.own.keeps(plan as int),
            ),
            r matches Some(k) ==> self.own.drivers().takes(k) && batch_named::<DriverListOf<L>>(
                k,
                asked_ahead(self.handle.steps(), links_of(of.0), of.2.den()),
                self.own.keeps(plan as int),
                self.own.drivers().units(),
            ),
            // A batched request writes the unit that it starts from only under a plan that writes
            // one unit for each.
            r is Some && x.request_slots.per_step_states is None
                && x.request_slots.intermediate_states is None ==> all_keep(
                self.own.keeps(plan as int),
                1,
            ),
            r matches Some(k) ==> x.request_slots.per_step_states is None
                ==> state_words_match_batch::<DriverListOf<L>>(
                k,
                self.own.keeps(plan as int),
                of.2,
                p.stores().units()->0.units() as int,
            ),
            r matches Some(k) ==> !one && from_request_slots(
                self.own,
                k,
                p.stores().units()->0,
                x.request_slots,
                asked_ahead(self.handle.steps(), links_of(of.0), of.2.den()),
                self.handle.steps().step_graph().steps.len(),
            ),
    {
        let ghost (parts, ends, batch) = of;
        proof {
            reveal(one_step_at_most);
            self.lemma_engine_inv();
            assert(self.own.right()) by {
                reveal(ExecutionState::state_holds);
            }
            lemma_batch_in_request_slots(self.handle, parts, *x, ends, batch);
            lemma_told_by_slots(self.handle, parts, *x, ends, batch);
            lemma_asked_rows(self.handle.steps(), links_of(parts), batch.den());
            reveal(same_rows);
            assert(batch.wf()) by {
                reveal(batch_as);
            }
        }
        match (
            self.own.states_a_request(plan),
            &x.request_slots.per_step_states,
            &x.request_slots.intermediate_states,
        ) {
            (Some(keeps), Some(s), _) if !one => batched_requests_of_steps::<
                DriverListOf<L>,
                L::Ops,
                R,
            >(&self.own, p, plan, keeps, x, s, Ghost((self.handle, parts, batch.den()))),
            // The arm for `writes_in_place` below writes into the unit that the batched
            // request starts from. The kernels of a plan that keeps several states for each allow
            // that to none.
            (Some(keeps), None, Some(w)) if !one => batched_requests_of_ways::<
                DriverListOf<L>,
                L::Ops,
                R,
            >(
                &self.own,
                p,
                (plan, keeps, self.way_rows(plan)),
                x,
                w,
                given,
                Ghost((self.handle, parts, batch)),
            ),
            (Some(keeps), None, None) if writes_in_place(one, keeps) => rows_in_place::<
                DriverListOf<L>,
                L::Ops,
                R,
            >(
                &self.own,
                p,
                plan,
                keeps,
                x,
                Ghost((self.handle, parts, batch)),
                Ghost(asked_ahead(self.handle.steps(), links_of(parts), batch.den())),
            ),
            _ => None,
        }
    }

    /// **What the record will do in the library's own stores stands**: they take the actions
    /// `own`, and these are the actions for the batch `b`, which goes on from what the request
    /// slots `at` have. Nothing is asked again over a wait
    /// ([`ExecutionState::lemma_own_waits`]).
    #[verifier::opaque]
    pub(in crate::execution_state) open(in crate::execution_state) spec fn own_stands(
        &self,
        own: <DriverListOf<L> as StoreDrivers>::Actions,
        plan: usize,
        at: BatchedRequestSlots,
        b: Seq<BatchedRequest>,
    ) -> bool {
        &&& self.own.drivers().takes(own)
        &&& batch_named::<DriverListOf<L>>(
            own,
            b,
            self.own.keeps(plan as int),
            self.own.drivers().units(),
        ) && self.states_from(
            own,
            at,
            b,
        )
        // Each batched request leaves one state.
        &&& at.per_step_states is None
            && at.intermediate_states is None
        // The stores are told of the batch as it is.
        &&& !at.without_state && carries_chain(self.handle.steps().schema())
    }

    /// **What a record of these batched requests does in the library's own stores, before its
    /// tokens are there.** `None`: the stores cannot say it before the wait, or are told of rounds,
    /// which take in no token. The first is so in two cases: a batched request leaves a state after
    /// each step, or a mid-prompt state, in units out of the stock, to which a wait may give others
    /// back; or a store takes no record at this moment.
    pub(super) fn own_ahead(
        &self,
        plan: usize,
        parts: &[InvocationPart<'_>],
        x: &ResolvedBatchedRequests,
        batch: &Batch,
        Ghost(ends): Ghost<Seq<BatchedRequestEnds>>,
    ) -> (r: Option<<DriverListOf<L> as StoreDrivers>::Actions>)
        requires
            self.holds() && parts@.len() > 0 && ready(self.handle, parts@, *x) && table_order(
                parts@,
            ) && batch_as(self.handle.steps(), parts@, x.requests@, ends, *batch),
        ensures
            r matches Some(k) ==> self.own_stands(k, plan, x.request_slots, batch.den()),
            r matches Some(k) ==> (self.handle.pages().stores().units() matches Some(u)
                ==> state_words_match_batch::<DriverListOf<L>>(
                k,
                self.own.keeps(plan as int),
                *batch,
                u.units() as int,
            )),
            r matches Some(k) ==> self.handle.pages().stores().units() is None
                ==> own_units_apart::<DriverListOf<L>>(
                k,
                self.own.keeps(plan as int),
                *batch,
                self.own.drivers().units(),
            ),
    {
        if x.request_slots.per_step_states.is_some()
            || x.request_slots.intermediate_states.is_some() || x.request_slots.without_state {
            return None;
        }
        proof {
            self.lemma_engine_inv();
            self.lemma_followed();
        }
        if follows_rounds(&self.handle) {
            return None;
        }
        proof {
            lemma_asked_rows(self.handle.steps(), links_of(parts@), batch.den());
            reveal(same_rows);
        }
        let p = self.handle.pages_ref();
        let r = if p.keeps_states() {
            self.handle.states_agree(&self.recurrent_states);
            proof {
                self.handle.lemma_pages();
                self.lemma_states_now();
            }
            self.own_stores_for_request_slots(
                p,
                plan,
                false,
                x,
                batch,
                Ghost((parts@, ends, *batch)),
            )
        } else {
            proof {
                lemma_links_next(self.handle.steps(), parts@, x.requests@);
            }
            self.own_rows(plan, batch, false, parts, x.requests.as_slice(), Ghost(ends))
        };
        proof {
            reveal(ExecutionState::own_stands);
        }
        r.ok()
    }

    /// **What the stores said stands over a wait**: `self` is the session after it.
    pub(super) proof fn lemma_own_waits(
        &self,
        old: Self,
        own: <DriverListOf<L> as StoreDrivers>::Actions,
        plan: usize,
        at: BatchedRequestSlots,
        b: Seq<BatchedRequest>,
    )
        requires
            old.holds() && self.holds() && waited(old, *self) && old.own_stands(own, plan, at, b),
        ensures
            self.own_stands(own, plan, at, b),
    {
        reveal(ExecutionState::own_stands);
        reveal(stores_waited);
        reveal(RequestSlotPages::same_but_completed);
        if let (Some(u), Some(v)) = (units_of(old.handle.pages()), units_of(self.handle.pages())) {
            let n = self.handle.steps().step_graph().steps.len();
            self.lemma_engine_inv();
            self.handle.lemma_pages();
            let p = self.handle.pages();
            p.lemma_parts();
            p.stores().lemma_records();
            if !at.without_state {
                assert(from_units(old.own, own, u, at.slots_and_last_steps@, b, n));
                lemma_from_units_wait(
                    (old.own, self.own),
                    own,
                    (u, v),
                    at.slots_and_last_steps@,
                    b,
                    n,
                );
            }
            assert(from_request_slots(self.own, own, v, at, b, n));
        }
        lemma_taken_after_wait(old.own, self.own, own);
        assert(batch_named::<DriverListOf<L>>(
            own,
            b,
            self.own.keeps(plan as int),
            self.own.drivers().units(),
        ));
        assert(self.states_from(own, at, b));
    }

    /// **`own_rows` where the request slots keep the states**: what the record does in the states'
    /// store is what the units of its request slots say (`batched_requests_now`). Refused where
    /// they say nothing: as `NotCompleted` while a record is in flight, otherwise as `Unsupported`.
    /// Refused as `RoundOfSeveralSteps` where the states follow rounds and a batched request runs
    /// more than one step.
    #[allow(clippy::type_complexity, reason = "the rows are the library's, and their number")]
    pub(super) fn own_stores_for_request_slots(
        &self,
        p: &RequestSlotPages,
        plan: usize,
        one: bool,
        x: &ResolvedBatchedRequests,
        given: &Batch,
        Ghost(of): Ghost<(Seq<InvocationPart<'_>>, Seq<BatchedRequestEnds>, Batch)>,
    ) -> (r: Result<<DriverListOf<L> as StoreDrivers>::Actions, CallRefusal>)
        requires
            *given == of.2 && self.holds() && of.0.len() > 0 && self.handle.pages() == *p && p.inv()
                && ready(self.handle, of.0, *x) && batch_as(
                self.handle.steps(),
                of.0,
                x.requests@,
                of.1,
                of.2,
            ),
            p.stores().units() is Some && self.own.follows(state_cells(p.stores().units()->0))
                && states_of_older_steps(*p, self.handle.steps().step_graph().steps.len()),
            !x.request_slots.without_state,
        ensures
            r matches Ok(k) ==> self.own.drivers().takes(k) && batch_named::<DriverListOf<L>>(
                k,
                asked_ahead(self.handle.steps(), links_of(of.0), of.2.den()),
                self.own.keeps(plan as int),
                self.own.drivers().units(),
            ),
            // A batched request writes the unit that it starts from only under a plan that writes
            // one unit for each.
            r is Ok && x.request_slots.per_step_states is None
                && x.request_slots.intermediate_states is None ==> all_keep(
                self.own.keeps(plan as int),
                1,
            ),
            r matches Ok(k) ==> x.request_slots.per_step_states is None
                ==> state_words_match_batch::<DriverListOf<L>>(
                k,
                self.own.keeps(plan as int),
                of.2,
                p.stores().units()->0.units() as int,
            ),
            r matches Ok(k) ==> !one && from_request_slots(
                self.own,
                k,
                p.stores().units()->0,
                x.request_slots,
                asked_ahead(self.handle.steps(), links_of(of.0), of.2.den()),
                self.handle.steps().step_graph().steps.len(),
            ),
            r is Ok ==> one_step_at_most(
                self.handle.steps(),
                of.2.den(),
                self.own.keeps(plan as int),
            ),
            r matches Err(why) ==> !(why is Faulted) && (why is Unsupported
                ==> self.reads.flights().len() == 0),
    {
        proof {
            self.lemma_engine_inv();
        }
        if p.follows_rounds_now() && !(runs_one_step_each(x.requests.as_slice())
            && x.request_slots.per_step_states.is_none()
            && x.request_slots.intermediate_states.is_none()) {
            return Err(CallRefusal::RoundOfSeveralSteps);
        }
        match self.batched_requests_now(p, plan, one, x, given, Ghost(of)) {
            Some(x) => Ok(x),
            None => Err(self.stores_refuse()),
        }
    }
}

/// **What a launch did to the handle and to the session's half**: the half has the units as they
/// are after it, and they hold what the batched requests of the record `at` left. `k`: the record's
/// number and one more.
pub(in crate::execution_state) open spec fn states_linked<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    seen: StatesStoreHalf,
    l: EngineHandle<O, R>,
    there: StatesStoreHalf,
    at: BatchedRequestSlots,
    k: u64,
) -> bool {
    &&& there.name() == l.states_name() && units_since(seen.seen(), units_of(h.pages()))
    &&& there.seen() == units_of(l.pages()) && (units_of(h.pages()) is Some == units_of(
        l.pages(),
    ) is Some)
    &&& units_of(h.pages()) is Some ==> units_moved(
        units_of(h.pages())->0,
        units_of(l.pages())->0,
        at,
        k,
    )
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
    /// **The actions that the store of states was given are those that the units of the request
    /// slots `at` say**: made before the launch, and true until then. It says nothing where the
    /// request slots have no units.
    pub(in crate::execution_state) open(in crate::execution_state) spec fn states_from(
        &self,
        actions: <DriverListOf<L> as StoreDrivers>::Actions,
        at: BatchedRequestSlots,
        b: Seq<BatchedRequest>,
    ) -> bool {
        units_of(self.handle.pages()) matches Some(u) ==> from_request_slots(
            self.own,
            actions,
            u,
            at,
            b,
            self.handle.steps().step_graph().steps.len(),
        )
    }

    /// What the invariant says of the states.
    pub(in crate::execution_state) proof fn lemma_followed(&self)
        requires
            self.holds(),
        ensures
            own_followed(
                self.own,
                self.recurrent_states,
                self.handle.states_name(),
                self.handle.steps().step_graph().steps.len(),
            ),
    {
        reveal(ExecutionState::state_holds);
    }

    /// **The store has what the units hold**, once both halves were compared.
    pub(in crate::execution_state) proof fn lemma_states_now(&self)
        requires
            self.holds() && units_since(
                self.recurrent_states.seen(),
                units_of(self.handle.pages()),
            ),
        ensures
            units_of(self.handle.pages()) matches Some(u) ==> self.own.follows(state_cells(u))
                && states_below(u, self.handle.steps().step_graph().steps.len()),
    {
        self.lemma_followed();
        reveal(units_since);
        if let (Some(a), Some(u)) = (self.recurrent_states.seen(), units_of(self.handle.pages())) {
            lemma_states_stay(a, u, self.handle.steps().step_graph().steps.len());
            self.own.lemma_follows(state_cells(a), state_cells(u));
        }
    }
}

/// What the invariant says of the states holds after either kind of record, by the units alone.
/// `units`: as the store saw them last, before the record and after it; `ends`: the numbers of the
/// next step before the record and after it, and the record's own and one more.
proof fn lemma_units_followed<S: RequestStores>(
    stores: (StoresWithHistories<S>, StoresWithHistories<S>),
    actions: S::Actions,
    units: (RecurrentStatePool, RecurrentStatePool, RecurrentStatePool),
    there: StatesStoreHalf,
    at: BatchedRequestSlots,
    b: Seq<BatchedRequest>,
    ends: (nat, nat, u64),
)
    requires
        there.seen() == Some(units.2) && units_moved(units.1, units.2, at, ends.2),
        from_request_slots(stores.0, actions, units.1, at, b, ends.0) && ends.0 <= ends.1
            && numbers_under(at, ends.1),
        forall|x: CellContents, y: CellContents| #[trigger]
            stores.0.made_from_request_slots(actions, x, y) ==> stores.1.follows(y),
        // What the records said before it, by the units as the store saw them last.
        recorded_words_stamped::<S>(stores.0.recorded_actions(), units.0) && stamps_rise(
            units.0,
            units.1,
        ) && units.1.units() == units.0.units(),
        store_words_extended(stores.0, stores.1, Some(actions), ends.2) && !at.without_state,
    ensures
        own_followed(stores.1, there, there.name(), ends.1),
{
    let bounds = (ends.0, ends.1);
    lemma_record_states_went(stores, actions, (units.1, units.2), at, b, bounds, ends.2);
    lemma_stamped_sent::<S>(
        stores.0.recorded_actions(),
        (ends.2 - 1 - stores.0.recorded_actions().len()) as nat,
        actions,
        units,
        ends.2 as nat,
    );
}

/// **What the records said grew by a submission**: the updates in front of the record touch no
/// store, then it says `said`: its actions, or `None` if it touches no store either. `k`: its
/// number and one more.
pub(in crate::execution_state) open spec fn store_words_extended<S: RequestStores>(
    a: StoresWithHistories<S>,
    b: StoresWithHistories<S>,
    said: Option<S::Actions>,
    k: u64,
) -> bool {
    a.recorded_actions().len() < k && b.recorded_actions() == (a.recorded_actions() + skipped::<S>(
        (k - 1 - a.recorded_actions().len()) as nat,
    )).push(said)
}

/// **What the stores follow after a record** that says `said` (`store_words_extended`): the states
/// that its actions leave, or, if it touches no store, those that they followed.
pub(in crate::execution_state) open spec fn stores_went<S: RequestStores>(
    a: StoresWithHistories<S>,
    b: StoresWithHistories<S>,
    said: Option<S::Actions>,
) -> bool {
    match said {
        Some(x) => forall|c: CellContents, d: CellContents| #[trigger]
            a.made_from_request_slots(x, c, d) ==> b.follows(d),
        None => forall|c: CellContents| #[trigger] a.follows(c) ==> b.follows(c),
    }
}

/// **A record that is ready names no unit that a copy in flight holds**, except one that a copy out
/// reads and the record reads too: its batched requests are in request slots for which no copy is
/// in flight. `b`: its batch.
pub(in crate::execution_state) proof fn lemma_ready_batched_requests_conflict_free<
    O: OpList,
    R: StepRule<O>,
    S: RequestStores,
>(
    h: EngineHandle<O, R>,
    parts: Seq<InvocationPart>,
    x: ResolvedBatchedRequests,
    own: StoresWithHistories<S>,
    actions: S::Actions,
    b: Seq<BatchedRequest>,
)
    requires
        parts.len() > 0 && h.inv() && ready(h, parts, x) && !x.request_slots.without_state,
        units_of(h.pages()) matches Some(u) ==> from_request_slots(
            own,
            actions,
            u,
            x.request_slots,
            b,
            h.steps().step_graph().steps.len(),
        ),
    ensures
        requests_conflict_free::<S>(h.pages(), actions),
{
    let (p, n) = (h.pages(), h.steps().step_graph().steps.len());
    h.lemma_pages();
    lemma_ready_request_slots(h, parts, x);
    match units_of(p) {
        None => lemma_requests_conflict_free_no_states::<S>(p, actions),
        Some(u) => match (x.request_slots.per_step_states, x.request_slots.intermediate_states) {
            (Some(s), _) => {
                reveal(from_steps);
                let w = choose|w: (SpecUnitWords, int)| #[trigger]
                    steps_from(own, actions, u, s, b, n, w);
                lemma_request_slots_of_steps(h, parts, x, s);
                lemma_state_steps_conflict_free(
                    p,
                    u,
                    batched_requests_with_steps(u, s, w.1),
                    w.0,
                    b,
                    (n, u64::MAX as nat),
                );
                lemma_requests_conflict_free::<S>(p, actions, w.0);
            },
            (None, Some(v)) => {
                reveal(from_ways);
                let w = choose|w: (SpecUnitWords, WayStateWrites)| #[trigger]
                    ways_from(
                        own,
                        actions,
                        u,
                        (x.request_slots.slots_and_last_steps@, v.entries@),
                        b,
                        n,
                        w,
                    );
                lemma_way_state_writes_conflict_free(p, u, w.1, w.0, b, n);
                lemma_requests_conflict_free::<S>(p, actions, w.0);
            },
            (None, None) => {
                reveal(from_units);
                let w = choose|w: (SpecUnitWords, int)| #[trigger]
                    said_from(own, actions, u, x.request_slots.slots_and_last_steps@, b, n, w);
                lemma_single_state_writes_conflict_free(
                    p,
                    u,
                    batched_requests_of_units(u, x.request_slots.slots_and_last_steps@, w.1),
                    w.0,
                    b,
                    n,
                );
                lemma_requests_conflict_free::<S>(p, actions, w.0);
            },
        },
    }
}

/// **After a record the invariant's sentence about the states holds again.** `was`: the handle and
/// the session's half before it, `now`: both after the launch; `stores`: the store before it, and
/// as it took the record's actions `actions`.
pub(in crate::execution_state) proof fn lemma_states_sent<
    O: OpList,
    R: StepRule<O>,
    S: RequestStores,
>(
    was: (EngineHandle<O, R>, StatesStoreHalf),
    stores: (StoresWithHistories<S>, StoresWithHistories<S>),
    said: Option<S::Actions>,
    now: (EngineHandle<O, R>, StatesStoreHalf),
    of: (Seq<InvocationPart<'_>>, ResolvedBatchedRequests),
    b: Seq<BatchedRequest>,
    k: u64,
)
    requires
        of.0.len() > 0 && ready(was.0, of.0, of.1),
        said is None == touches_no_store(was.0, of.1.request_slots),
        said matches Some(actions) ==> units_of(was.0.pages()) matches Some(u)
            ==> from_request_slots(
            stores.0,
            actions,
            u,
            of.1.request_slots,
            b,
            was.0.steps().step_graph().steps.len(),
        ),
        states_linked(was.0, was.1, now.0, now.1, of.1.request_slots, k),
        now.0.steps().step_graph().steps.len() == was.0.steps().step_graph().steps.len()
            + steps_before_request(
            of.1.requests@,
            was.0.steps().step_graph().steps.len() as int,
            of.1.requests@.len() as int,
        ),
        stores_went(stores.0, stores.1, said),
        own_followed(stores.0, was.1, was.0.states_name(), was.0.steps().step_graph().steps.len()),
        store_words_extended(stores.0, stores.1, said, k),
    ensures
        own_followed(stores.1, now.1, now.0.states_name(), now.0.steps().step_graph().steps.len()),
{
    let (n, m) = (was.0.steps().step_graph().steps.len(), now.0.steps().step_graph().steps.len());
    match (units_of(was.0.pages()), units_of(now.0.pages())) {
        (Some(a), Some(u)) => {
            lemma_numbers_under(was.0, of.0, of.1);
            reveal(units_since);
            let units = (was.1.seen()->0, a, u);
            match said {
                Some(actions) => lemma_units_followed(
                    stores,
                    actions,
                    units,
                    now.1,
                    of.1.request_slots,
                    b,
                    (n, m, k),
                ),
                None => {
                    lemma_states_stay(units.0, a, n);
                    stores.0.lemma_follows(state_cells(units.0), state_cells(a));
                    assert(units_stand(Some(a), Some(u), -1)) by {
                        reveal(units_moved);
                    }
                    lemma_none_units_followed(stores, units, now.1, (n, m, k));
                },
            }
        },
        _ => {
            reveal(units_since);
        },
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::runs_one_step_each;
    use coral_runtime_execution::session::control::rows::{
        BatchedRequestNumbers, BatchedRequestSteps, StepBefore,
    };
    use coral_spec::serving::request::ReqId;

    /// A batched request of `count` steps from step 3 on, behind the prompt's step 1 and round 2.
    fn behind_round_two(count: u32) -> BatchedRequestNumbers {
        BatchedRequestNumbers {
            steps: BatchedRequestSteps {
                req: ReqId(0),
                first: 3,
                count,
                previous_step_count: 1,
                before: Some(1),
                step_before: StepBefore::Separate(Some(2)),
            },
            batch_index: 0,
            steps_before_state: None,
        }
    }

    /// Steps 3 and 4 both go on from round 2. To say 2, 3, 4 would put 3 before 4, which no edge
    /// does.
    #[test]
    fn two_steps_behind_one_round_are_seen_wherever_they_stand() {
        assert!(runs_one_step_each(&[
            behind_round_two(1),
            behind_round_two(1)
        ]));
        assert!(!runs_one_step_each(&[behind_round_two(2)]));
        assert!(!runs_one_step_each(&[
            behind_round_two(1),
            behind_round_two(2)
        ]));
    }
}
