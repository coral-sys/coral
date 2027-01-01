//! **Records whose batched requests are in their request slots**
//! (`EngineHandle::record_batched_requests_in_slots`): the steps of the batched requests are
//! linked, and the pages of the request slots get the new steps. The pages say what is in their
//! cells (`coral_runtime_table_checks::request_cells`), and their proof gives that the record read
//! what the records before it had left.
use super::owned_sizes;
use super::rows::{chain_stores, round_named, ChainStore, InvocationPart, BatchedRequestNumbers};
#[cfg(verus_keep_ghost)]
use super::rows::{
    lemma_next_chain_at, lemma_next_first, lemma_next_lines, lemma_next_parent, lemma_numbers_at,
    lemma_steps_chain, link_ready, next_are, next_chain, round_said, rounds_apart, steps_are,
    BatchedRequestSteps,
};
#[cfg(verus_keep_ghost)]
use super::taken::cells_of;
use super::writes::ResolvedBatchedRequests;
#[cfg(verus_keep_ghost)]
use super::writes::{in_turn, links_of, ready, steps_before_request};
use super::*;
use coral_collections::ragged::Ragged;
use coral_runtime_table_checks::request_cells::{RequestSlotPages, UnitWords};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::request_cells::{
    numbered, holds_pages,
    states::{states_came, units_went},
    RequestSlotSteps,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cell_log::takes;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    is_chain_to, lemma_chain_low, lemma_chain_prefix, lemma_chain_take, lemma_chain_unique,
    lemma_fact_through, lemma_input_edge, lemma_linked_in_turn, linked_each, linked_in_turn,
    linked_through, shape_ok,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::{padded, InvocationCellUse};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;

mod prompts;
mod steps;
mod ways;
pub use steps::PerStepStates;
pub use ways::{Leaving, IntermediateStates};
#[cfg(verus_keep_ghost)]
pub use steps::{piece_said, state_behind, steps_listed, steps_may_go, units_moved};
#[cfg(verus_keep_ghost)]
pub use ways::{
    intermediate_state_count, no_intermediate_states, one_size, intermediate_state_listed,
    steps_before_state, intermediate_state_has_request, intermediate_states_fit,
    intermediate_states_stored, intermediate_states_stored_via, whole_pages,
    state_after_whole_pages,
};
#[cfg(verus_keep_ghost)]
pub(super) use steps::lemma_steps_waited;
#[cfg(verus_keep_ghost)]
pub(super) use ways::{lemma_no_batched_request_ways, lemma_ways_waited};

verus! {

/// **The links of the batched requests may be made**, and `xs` has the numbers that their steps
/// get, one batched request after another, from the end of the run on. It says nothing about cells.
#[verifier::opaque]
pub open spec fn links_next(
    d: Lineage,
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
) -> bool {
    &&& last_input_tokens_once(d, requests)
    &&& xs.len() == requests.len()
    &&& in_turn(xs, d.step_graph().steps.len() as int)
    &&& forall|i: int|
        0 <= i < requests.len() ==> {
            &&& link_ready(d, (#[trigger] requests[i]).link)
            &&& next_are(d, requests[i].link, xs[i].steps.first as int, xs[i].steps)
            &&& xs[i].steps.first + xs[i].steps.count <= usize::MAX
        }
}

/// `links_next`, from its parts.
pub proof fn lemma_links_next(
    d: Lineage,
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
)
    requires
        last_input_tokens_once(d, requests) && xs.len() == requests.len() && in_turn(
            xs,
            d.step_graph().steps.len() as int,
        ),
        forall|i: int|
            0 <= i < requests.len() ==> {
                &&& link_ready(d, (#[trigger] requests[i]).link)
                &&& next_are(d, requests[i].link, xs[i].steps.first as int, xs[i].steps)
                &&& xs[i].steps.first + xs[i].steps.count <= usize::MAX
            },
    ensures
        links_next(d, requests, xs),
{
    reveal(links_next);
}

/// The parts of `links_next`.
pub proof fn lemma_links_ready(
    d: Lineage,
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
)
    requires
        links_next(d, requests, xs),
    ensures
        last_input_tokens_once(d, requests) && xs.len() == requests.len() && in_turn(
            xs,
            d.step_graph().steps.len() as int,
        ),
        forall|i: int|
            0 <= i < requests.len() ==> {
                &&& link_ready(d, (#[trigger] requests[i]).link)
                &&& next_are(d, requests[i].link, xs[i].steps.first as int, xs[i].steps)
                &&& xs[i].steps.first + xs[i].steps.count <= usize::MAX
            },
{
    reveal(links_next);
}

/// What `links_next` says of batched request `i`.
pub proof fn lemma_link_next(
    d: Lineage,
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    i: int,
)
    requires
        links_next(d, requests, xs),
        0 <= i < requests.len(),
    ensures
        xs.len() == requests.len() && link_ready(d, requests[i].link) && next_are(
            d,
            requests[i].link,
            xs[i].steps.first as int,
            xs[i].steps,
        ),
{
    reveal(links_next);
}

/// **The last step of link `i` ends the chain that was computed for it**, in the lineage `b` with
/// all the links made: the links before and after it change nothing about it.
pub proof fn lemma_batched_request_chain(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    i: int,
    r: BatchedRequestSteps,
)
    requires
        linked_in_turn(a, links, b, o),
        0 <= i < links.len(),
        shape_ok(a.schema(), links[i]),
        a.live_ok(links[i]),
        next_are(a, links[i], r.first as int, r),
        steps_are(b, o@[i].last(), r),
    ensures
        b.fact(o@[i].last()) matches Some(f) && f.step is Some && f.chain == next_chain(
            a,
            links[i],
            r,
        ),
{
    reveal(linked_in_turn);
    reveal(linked_through);
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
    let (l, t) = (links[i], o@[i].last());
    assert(linked_each(ls, links, o)) by {
        reveal(linked_each);
    }
    assert(ls[0].inv());
    assert(ls[i].inv() && ls[i + 1].linked(ls[i], l, o@[i]));
    lemma_next_lines(a, l, r.first as int, r);
    a.lemma_fits(l);
    a.lemma_parent_live(l, a.input_parent_index(l));
    lemma_fact_through(ls, links, o, 0, i, l.parent(a.input_parent_index(l)));
    lemma_schema_same(ls, links, o, i);
    Lineage::lemma_linked_last(ls[i], ls[i + 1], l, o@[i]);
    lemma_fact_through(ls, links, o, i + 1, links.len() as int, t);
    lemma_steps_chain(b, t, r);
    let (c, old) = (b.fact(t)->0.chain, a.fact_of(l.parent(a.input_parent_index(l))).chain);
    assert(c.len() == old.len() + r.count);
    assert forall|j: int| 0 <= j < c.len() implies c[j] == next_chain(a, l, r)[j] by {
        if j >= old.len() {
            lemma_numbers_at(c, r, j - old.len());
        }
    }
    assert(c =~= next_chain(a, l, r));
}

/// The links leave the graph unchanged.
proof fn lemma_schema_same(ls: Seq<Lineage>, links: Seq<StepsToLink>, o: Ragged<StepHandle>, i: int)
    requires
        linked_each(ls, links, o),
        0 <= i <= links.len(),
    ensures
        ls[i].schema() == ls[0].schema(),
    decreases i,
{
    if i > 0 {
        lemma_schema_same(ls, links, o, i - 1);
        assert(ls[i - 1].inv() && ls[i - 1 + 1].linked(ls[i - 1], links[i - 1], o@[i - 1])) by {
            reveal(linked_each);
        }
        Lineage::lemma_linked_grows(ls[i - 1], ls[i], links[i - 1], o@[i - 1]);
    }
}

/// **So the chain computed for link `i` is a chain of the run** with all the links made.
pub proof fn lemma_next_there(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    i: int,
    r: BatchedRequestSteps,
)
    requires
        a.inv() && b.inv() && linked_in_turn(a, links, b, o),
        0 <= i < links.len() && link_ready(a, links[i]),
        next_are(a, links[i], r.first as int, r),
        steps_are(b, o@[i].last(), r),
    ensures
        chain_true(b.step_graph(), b.schema(), next_chain(a, links[i], r)) && next_chain(
            a,
            links[i],
            r,
        ).len() == r.previous_step_count + r.count,
{
    let (t, c) = (o@[i].last(), next_chain(a, links[i], r));
    lemma_next_lines(a, links[i], r.first as int, r);
    lemma_next_chain_at(a, links[i], r, 0);
    lemma_batched_request_chain(a, links, b, o, i, r);
    lemma_linked_in_turn(a, links, b, o);
    b.lemma_fact_chain(t);
    b.lemma_chain_parents(t);
}

/// The steps `c` are a chain of the run `d`: following the schema's input edge back from the last
/// one gives exactly `c`.
// verus-lint: allow(no-new-open-spec): three sentences on one chain
pub open spec fn chain_true(d: StepGraph, g: StepSchema, c: Seq<StepId>) -> bool {
    c.len() > 0 && c.last().0 < d.steps.len() && (input_edge(g) matches Some(e) && is_chain_to(
        d,
        c.last(),
        e,
        c,
    ))
}

/// **The request slots' pages `x` are those of a session whose run is `d`.** Its chain stores are
/// `stores`, `opened` has the units of each store, and every submitted record is in the pages'
/// list. The steps of each request slot are a chain of the run.
#[verifier::opaque]
pub(super) closed spec fn pages_right(
    x: RequestSlotPages,
    stores: Seq<ChainStore>,
    opened: Seq<(nat, nat)>,
    d: StepGraph,
    g: StepSchema,
) -> bool {
    &&& x.inv() && x.stores().last_invocations().0
        == x.log().taken.len()
    // The state follows the last round where the rule has an edge of its own between records.
    &&& x.follows_rounds() == rounds_apart(g)
    &&& x.stores().count() == opened.len() && x.sizes().len() == opened.len()
    &&& forall|s: int| 0 <= s < opened.len() ==> #[trigger] x.sizes()[s] == cells_of(stores)(s)
    &&& forall|s: int|
        0 <= s < opened.len() ==> (#[trigger] x.stores().store(s)).pool().pages()
            == opened[s].0
    // The pages that a store reserved when it was opened stay reserved.
    &&& forall|e: int|
        0 <= e < stores.len() ==> (#[trigger] stores[e]).store.0 < opened.len() && x.stores().store(
            stores[e].store.0 as int,
        ).pool().reserved_pages()
            == stores[e].reserved_pages
    // Old pages are freed only in a store that steps read through a window.
    &&& forall|e: int|
        0 <= e < stores.len() ==> (x.back((#[trigger] stores[e]).store.0 as int) is Some) == (
        stores[e].window is Some)
    &&& forall|q: int|
        0 <= q < x.stores().request_slot_holders().len() && (#[trigger] x.chain(q)).len() > 0
            ==> chain_true(d, g, x.chain(q))
}

/// The steps that a batched request runs, by their numbers.
// verus-lint: allow(no-new-open-spec): the numbers of a row, one after another
pub open spec fn new_steps_of(r: BatchedRequestSteps) -> Seq<StepId> {
    Seq::new(r.count as nat, |j: int| StepId((r.first + j) as nat))
}

/// **The request slots of a record's batched requests**, as
/// `check_batched_requests_in_request_slots` checked them: for each batched request the request
/// slot, the number of its last step, and how many steps it runs.
pub struct BatchedRequestSlots {
    /// For each batched request, the request slot and the number of its last step.
    pub slots_and_last_steps: Vec<(usize, u64)>,
    /// For each batched request, how many steps it runs.
    pub counts: Vec<usize>,
    /// The states that the steps leave, if each step leaves one and the verdict says how many steps
    /// count.
    pub per_step_states: Option<PerStepStates>,
    /// The mid-prompt states that the batched requests leave, if the plan has such states. Then
    /// `steps` is `None`.
    pub intermediate_states: Option<IntermediateStates>,
    /// The record leaves no state, as a prompt's where the states follow rounds. Then both lists of
    /// states are `None`.
    pub without_state: bool,
    /// How many batched requests should have left a mid-prompt state and found no free unit.
    pub unplaced: usize,
}

impl BatchedRequestSlots {
    /// No request slots.
    pub fn none() -> (s: Self)
        ensures
            s.slots_and_last_steps@.len() == 0 && s.counts@.len() == 0,
    {
        BatchedRequestSlots {
            slots_and_last_steps: Vec::new(),
            counts: Vec::new(),
            per_step_states: None,
            intermediate_states: None,
            without_state: false,
            unplaced: 0,
        }
    }
}

/// **What a ready record takes of the cells**: the pages of its request slots.
// verus-lint: allow(no-new-open-spec): a name for what the pages say
pub open spec fn taken_by<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    requests: Seq<InvocationPart>,
    x: ResolvedBatchedRequests,
) -> InvocationCellUse {
    taken_at(h.pages(), x.requests@, x.request_slots.slots_and_last_steps@)
}

/// The batched requests of a record, by their request slots.
// verus-lint: allow(no-new-open-spec): each row in its request slot
pub open spec fn batched_requests_by_slot(
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
) -> Seq<RequestSlotSteps> {
    Seq::new(
        xs.len(),
        |i: int| RequestSlotSteps { request_slot: on[i].0 as int, new: new_steps_of(xs[i].steps) },
    )
}

/// **Batched request `i` of the record fits the request slot `on.0`**: the slot's steps are those
/// that the batched request continues from, its pages have room for the new steps, and `on.1` is
/// the number of the last new step.
// verus-lint: allow(no-new-open-spec): what the look in a request slot finds
pub open spec fn batched_request_in_request_slot(
    x: RequestSlotPages,
    d: Lineage,
    request: InvocationPart,
    n: BatchedRequestNumbers,
    on: (usize, u64),
    count: usize,
) -> bool {
    &&& on.0 < x.stores().request_slot_holders().len() && x.has_room(
        RequestSlotSteps { request_slot: on.0 as int, new: new_steps_of(n.steps) },
    )
    &&& goes_on_there(x, d, request, n, on.0 as int)
    &&& on.1 == n.steps.first + n.steps.count - 1 && count == n.steps.count && x.chain(
        on.0 as int,
    ).len() + count <= usize::MAX
}

/// The steps before the batched request are those of request slot `q`. Where the rule's rounds
/// follow an edge of their own, it names the request slot's last one.
// verus-lint: allow(no-new-open-spec): two lines of `batched_request_in_request_slot`, by edge
pub open spec fn goes_on_there(
    x: RequestSlotPages,
    d: Lineage,
    request: InvocationPart,
    n: BatchedRequestNumbers,
    q: int,
) -> bool {
    &&& x.chain(q) == d.fact_of(request.link.parent(d.input_parent_index(request.link))).chain
    &&& x.goes_on_from_round(q, round_said(n.steps.step_before))
}

/// Every batched request fits its request slot, no two are in one slot, and batched request `i` has
/// batch index `i`.
#[verifier::opaque]
pub open spec fn batched_requests_in_request_slots(
    x: RequestSlotPages,
    d: Lineage,
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    counts: Seq<usize>,
) -> bool {
    &&& xs.len() == requests.len() && on.len() == requests.len() && counts.len() == requests.len()
    &&& forall|i: int|
        0 <= i < requests.len() ==> batched_request_in_request_slot(
            x,
            d,
            #[trigger] requests[i],
            xs[i],
            on[i],
            counts[i],
        ) && requests[i].batch_index == i
    &&& forall|i: int, j: int|
        0 <= i < j < on.len() ==> (#[trigger] on[i]).0 != (#[trigger] on[j]).0
}

/// **The pages after a wait**: only more records are over (`RequestSlotPages::same_but_completed`).
// verus-lint: allow(no-new-open-spec): a name with the pages in the order of time
pub open spec fn pages_waited(a: RequestSlotPages, b: RequestSlotPages) -> bool {
    b.same_but_completed(a)
}

/// `pages_waited` is reflexive.
pub proof fn lemma_pages_same(a: RequestSlotPages)
    ensures
        pages_waited(a, a),
{
    a.lemma_waited_itself();
}

/// `pages_waited` is transitive.
pub proof fn lemma_pages_twice(a: RequestSlotPages, b: RequestSlotPages, c: RequestSlotPages)
    requires
        pages_waited(a, b) && pages_waited(b, c),
    ensures
        pages_waited(a, c),
{
    c.lemma_waited_twice(b, a);
}

/// **After a wait the batched requests still fit their request slots.**
pub(super) proof fn lemma_batched_requests_in_request_slots_waited(
    x: RequestSlotPages,
    y: RequestSlotPages,
    d: Lineage,
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    counts: Seq<usize>,
)
    requires
        y.same_but_completed(x) && batched_requests_in_request_slots(
            x,
            d,
            requests,
            xs,
            on,
            counts,
        ),
    ensures
        batched_requests_in_request_slots(y, d, requests, xs, on, counts),
{
    reveal(batched_requests_in_request_slots);
    assert forall|i: int| 0 <= i < requests.len() implies batched_request_in_request_slot(
        y,
        d,
        #[trigger] requests[i],
        xs[i],
        on[i],
        counts[i],
    ) && requests[i].batch_index == i by {
        assert(batched_request_in_request_slot(x, d, requests[i], xs[i], on[i], counts[i]));
        y.lemma_room_waited(
            x,
            RequestSlotSteps { request_slot: on[i].0 as int, new: new_steps_of(xs[i].steps) },
        );
        reveal(RequestSlotPages::same_but_completed);
        assert(y.chain(on[i].0 as int) == x.chain(on[i].0 as int));
    }
}

/// **They still fit when their tokens arrive**: a request slot depends on the step that the batched
/// request continues from, and on no token.
pub(super) proof fn lemma_batched_requests_in_request_slots_with_tokens(
    x: RequestSlotPages,
    d: Lineage,
    requests: (Seq<InvocationPart>, Seq<InvocationPart>),
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    counts: Seq<usize>,
)
    requires
        batched_requests_in_request_slots(x, d, requests.0, xs, on, counts) && requests.1.len()
            == requests.0.len(),
        forall|i: int|
            0 <= i < requests.0.len() ==> (#[trigger] requests.1[i]).batch_index
                == requests.0[i].batch_index && requests.1[i].link.parent(
                d.input_parent_index(requests.1[i].link),
            ) == requests.0[i].link.parent(d.input_parent_index(requests.0[i].link)),
    ensures
        batched_requests_in_request_slots(x, d, requests.1, xs, on, counts),
{
    reveal(batched_requests_in_request_slots);
    assert forall|i: int| 0 <= i < requests.1.len() implies batched_request_in_request_slot(
        x,
        d,
        #[trigger] requests.1[i],
        xs[i],
        on[i],
        counts[i],
    ) && requests.1[i].batch_index == i by {
        assert(batched_request_in_request_slot(x, d, requests.0[i], xs[i], on[i], counts[i])
            && requests.0[i].batch_index == i);
    }
}

/// If each batched request fits its request slot and the slots differ, all fit.
proof fn lemma_all_in_request_slots(
    x: RequestSlotPages,
    d: Lineage,
    requests: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    request_slots: Seq<u16>,
    on: Seq<(usize, u64)>,
    counts: Seq<usize>,
)
    requires
        xs.len() == requests.len() && on.len() == requests.len() && counts.len() == requests.len()
            && request_slots.len() == requests.len(),
        forall|k: int|
            0 <= k < requests.len() ==> batched_request_in_request_slot(
                x,
                d,
                #[trigger] requests[k],
                xs[k],
                on[k],
                counts[k],
            ) && requests[k].batch_index == k && on[k].0 == request_slots[k],
        forall|i: int, j: int|
            0 <= i < j < request_slots.len() ==> (#[trigger] request_slots[i]) != (
            #[trigger] request_slots[j]),
    ensures
        batched_requests_in_request_slots(x, d, requests, xs, on, counts),
        forall|i: int| 0 <= i < requests.len() ==> (#[trigger] on[i]).0 == request_slots[i],
{
    reveal(batched_requests_in_request_slots);
    assert forall|i: int| 0 <= i < requests.len() implies (#[trigger] on[i]).0
        == request_slots[i] by {
        assert(requests[i].batch_index == i);
    }
    assert forall|i: int, j: int| 0 <= i < j < on.len() implies (#[trigger] on[i]).0 != (
    #[trigger] on[j]).0 by {
        assert(request_slots[i] != request_slots[j]);
    }
}

/// What a record with these batched requests takes: the pages of its request slots.
// verus-lint: allow(no-new-open-spec): what the request slots' pages say of a record
pub open spec fn taken_at(
    x: RequestSlotPages,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
) -> InvocationCellUse {
    takes(x.all_with_pages(batched_requests_by_slot(xs, on)), x.sizes())
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// The handle of a new session, whose request slots have the pages. `None`: a schema that is
    /// not well formed, or a store of an impossible shape.
    ///
    /// No second session has its number. A number cannot be written down:
    ///
    /// ```compile_fail,E0308
    /// use coral_runtime_execution::session::control::{EngineHandle, OpList, StepSchema, StepRule};
    /// fn chosen<O: OpList, R: StepRule<O>>(schema: StepSchema, rule: R) -> Option<EngineHandle<O, R>> {
    ///     EngineHandle::open(schema, &[], rule, 7, (1, 0, None))
    /// }
    /// ```
    ///
    /// And it cannot be used again:
    ///
    /// ```compile_fail,E0382
    /// use coral_runtime_execution::session::control::{EngineHandle, OpList, SessionNumber, StepSchema, StepRule};
    /// type Two<O, R> = [Option<EngineHandle<O, R>>; 2];
    /// fn twice<O: OpList, R: StepRule<O>>(schemas: [StepSchema; 2], rules: [R; 2], number: SessionNumber) -> Two<O, R> {
    ///     let ([g, h], [r, s]) = (schemas, rules);
    ///     [EngineHandle::open(g, &[], r, number, (1, 0, None)), EngineHandle::open(h, &[], s, number, (1, 0, None))]
    /// }
    /// ```
    ///
    /// `room`: the number of request slots, the most pages of one, and, if the model has a
    /// recurrent state, the number of units for it, how many steps of a batched request may wait
    /// for a verdict, and how many such steps the batched requests of one record may have together.
    pub fn open(
        schema: StepSchema,
        stores: &[StoreShape],
        rule: R,
        number: SessionNumber,
        room: (usize, usize, Option<(usize, usize, usize)>),
    ) -> (h: Option<Self>)
        requires
            room.2 matches Some((n, _, _)) ==> n > 0,
        ensures
            h matches Some(h) ==> h.pages().stores().request_slot_holders().len() == room.0 && (
            h.pages().stores().units() is Some == room.2 is Some),
            h matches Some(h) ==> h.name().number == number.value(),
            h matches Some(h) ==> h.inv() && h.steps().schema() == schema && h.rule() == rule
                && h.finished_record_count() == 0 && !h.broken() && units_fit(
                h.chain_stores(),
                stores@,
            ),
            h matches Some(h) ==> h.steps().step_graph().steps == seq![load_step(schema)] && (
            forall|t: StepHandle| #[trigger] h.steps().fact(t) is None),
            h matches Some(h) ==> h.steps().requests().reqs == Map::<ReqId, ReqLine>::empty()
                && h.steps().learned() == Set::<StepId>::empty() && h.steps().next_req() == 0
                && h.steps().step_in_unit() == Map::<(nat, nat), StepId>::empty(),
            // No row of a page is marked by a pass yet (`Stores::pass_that_made_position`).
            h matches Some(h) ==> h.taken().len() == 0 && h.pages().stores().names_none(),
            h matches Some(h) ==> h.outputs().table() == Map::<
                u64,
                Vec<outputs::OpenBranch>,
            >::empty() && h.outputs().said() == Map::<u64, deliver::said::DeliveredTokens>::empty()
                && h.outputs().client_by_later_run() == Map::<u64, u64>::empty(),
    {
        if !Lineage::check_schema(&schema) {
            return None;
        }
        let (chains, whole) = chain_stores(&schema, stores)?;
        // A store with more reserved pages than pages is refused.
        let mut s: usize = 0;
        while s < stores.len()
            invariant
                s <= stores@.len() && forall|i: int|
                    0 <= i < s ==> (#[trigger] stores@[i]).reserved_pages <= stores@[i].units,
            decreases stores@.len() - s,
        {
            if stores[s].reserved_pages > stores[s].units {
                return None;
            }
            s += 1;
        }
        proof {
            lemma_input_edge(schema);
        }
        let pages = pages_for(
            stores,
            chains.as_slice(),
            room,
            schema.edges[schema.rule.across].id != schema.edges[schema.input].id,
        );
        proof {
            super::rows::lemma_store_shapes(chains@, schema, asked_shapes(stores@));
            reveal(units_fit);
        }
        let steps = Lineage::open(schema, number.get());
        let seen = super::seen::SeenHere::new(Ghost(steps), Ghost(pages));
        let full = super::full::WaitingPages::new(Ghost(pages));
        let recurrent_states = StatesOwnerHalf::new(Ghost(pages.stores().units()));
        let h = EngineHandle {
            steps,
            seen,
            full,
            outs: Outputs::new(),
            owned: owned_sizes::sizes_of(chains.as_slice()),
            stores: chains,
            whole,
            rule,
            broken: false,
            shapes: Ghost(asked_shapes(stores@)),
            pages,
            recurrent_states,
            leaving: Leaving::nobody(),
            _ops: core::marker::PhantomData,
        };
        proof {
            assert(pages_right(pages, h.stores@, h.shapes@, h.steps.step_graph(), h.steps.schema()))
                by {
                reveal(pages_right);
            }
            pages.lemma_parts();
            pages.stores().lemma_records();
        }
        Some(h)
    }

    /// **What the invariant says of the pages.**
    pub proof fn lemma_pages(&self)
        requires
            self.inv(),
        ensures
            self.pages().inv() && self.pages().stores().last_invocations().0 == self.taken().len()
                && self.pages().stores().count() == self.pages().sizes().len(),
            self.pages().follows_rounds() == rounds_apart(self.steps().schema()),
            forall|e: int|
                0 <= e < self.chain_stores().len() ==> {
                    let g = (#[trigger] self.chain_stores()[e]).store.0 as int;
                    g < self.pages().stores().count() && self.pages().sizes()[g]
                        == self.chain_stores()[e].size && self.pages().stores().store(
                        g,
                    ).pool().pages() == self.chain_stores()[e].units && self.pages().stores().store(
                        g,
                    ).pool().reserved_pages() == self.chain_stores()[e].reserved_pages
                },
    {
        reveal(pages_right);
        rows::lemma_store_shapes(self.stores@, self.steps.schema(), self.shapes@);
        {
            let x = self.pages;
            assert forall|e: int| 0 <= e < self.stores@.len() implies {
                let g = (#[trigger] self.stores@[e]).store.0 as int;
                g < x.stores().count() && x.sizes()[g] == self.stores@[e].size && x.stores().store(
                    g,
                ).pool().pages() == self.stores@[e].units && x.stores().store(
                    g,
                ).pool().reserved_pages() == self.stores@[e].reserved_pages
            } by {
                super::taken::lemma_store_place(self.stores@, e);
                assert(x.sizes()[self.stores@[e].store.0 as int] == cells_of(self.stores@)(
                    self.stores@[e].store.0 as int,
                ));
            }
        }
    }

    /// **A store whose pages have cells is a chain store**: no step reads any other store across
    /// steps.
    pub(super) proof fn lemma_store_with_cells(&self, g: int)
        requires
            self.inv() && 0 <= g < self.pages().stores().count() && 0 < self.pages().sizes()[g],
        ensures
            exists|e: int|
                0 <= e < self.chain_stores().len() && (#[trigger] self.chain_stores()[e]).store.0
                    == g && self.pages().stores().store(g).pool().pages()
                    == self.chain_stores()[e].units,
    {
        reveal(pages_right);
        self.lemma_pages();
        assert(self.pages().sizes()[g] == cells_of(self.stores@)(g));
        let e = choose|j: int|
            0 <= j < self.stores@.len() && (#[trigger] self.stores@[j]).store.0 == g;
        assert(self.chain_stores()[e].store.0 == g);
    }

    /// Old pages are freed in a store that steps read through a window, and in no other.
    pub(super) proof fn lemma_old_pages(&self)
        requires
            self.inv(),
        ensures
            forall|e: int|
                0 <= e < self.chain_stores().len() ==> (self.pages().back(
                    (#[trigger] self.chain_stores()[e]).store.0 as int,
                ) is Some) == (self.chain_stores()[e].window is Some),
    {
        reveal(pages_right);
    }

    /// The steps of a request slot are a chain of the run.
    pub(super) proof fn lemma_request_slot_chain(&self, q: int)
        requires
            self.inv(),
            0 <= q < self.pages().stores().request_slot_holders().len() && self.pages().chain(
                q,
            ).len() > 0,
        ensures
            chain_true(self.steps().step_graph(), self.steps().schema(), self.pages().chain(q)),
    {
        reveal(pages_right);
    }

    /// The cell counts that the pools recorded are those of the session's stores.
    pub(super) proof fn lemma_cells_same(&self, t: InvocationCellUse)
        requires
            self.inv() && t.cells == (|g: int|
                if 0 <= g < self.pages.sizes().len() {
                    self.pages.sizes()[g] as int
                } else {
                    0
                }),
        ensures
            t.cells == cells_of(self.stores@),
    {
        reveal(pages_right);
        let x = self.pages;
        rows::lemma_store_shapes(self.stores@, self.steps.schema(), self.shapes@);
        assert forall|g: int| #[trigger] (t.cells)(g) == cells_of(self.stores@)(g) by {
            if 0 <= g < x.sizes().len() {
                assert(x.sizes()[g] == cells_of(self.stores@)(g));
            } else if super::taken::reads_store(self.stores@, g) {
                let e = choose|e: int|
                    0 <= e < self.stores@.len() && (#[trigger] self.stores@[e]).store.0 == g;
                assert(self.stores@[e].store.0 < self.shapes@.len());
            }
        }
        assert(t.cells =~= cells_of(self.stores@));
    }

    /// The pages stay right when a record adds steps of the run to request slots: each chain is a
    /// chain of the run, and each store has its pages.
    pub(super) proof fn lemma_pages_came(&self, now: Self)
        requires
            self.inv() && now == (EngineHandle {
                pages: now.pages,
                recurrent_states: now.recurrent_states,
                ..*self
            }) && now.pages.inv() && now.pages.same_sizes(self.pages),
            now.pages.stores().last_invocations().0 == now.pages.log().taken.len()
                && now.pages.stores().request_slot_holders()
                == self.pages.stores().request_slot_holders(),
            forall|q: int|
                0 <= q < self.pages.stores().request_slot_holders().len()
                    ==> #[trigger] now.pages.chain(q) == self.pages.chain(q) || chain_true(
                    self.steps.step_graph(),
                    self.steps.schema(),
                    now.pages.chain(q),
                ),
        ensures
            now.pages_stand(),
    {
        reveal(RequestSlotPages::same_pages);
        reveal(pages_right);
        now.pages.lemma_same_backs(self.pages);
        let (x, y) = (self.pages, now.pages);
        assert forall|s: int| 0 <= s < now.shapes@.len() implies (#[trigger] y.stores().store(
            s,
        )).pool().pages() == now.shapes@[s].0 by {
            assert(x.stores().store(s).pool().pages() == now.shapes@[s].0);
        }
        assert forall|q: int|
            0 <= q < y.stores().request_slot_holders().len() && (#[trigger] y.chain(q)).len()
                > 0 implies chain_true(now.steps.step_graph(), now.steps.schema(), y.chain(q)) by {
            assert(y.chain(q) == x.chain(q) || chain_true(
                self.steps.step_graph(),
                self.steps.schema(),
                y.chain(q),
            ));
        }
        assert(y.inv() && y.stores().last_invocations().0 == y.log().taken.len());
        assert(y.stores().count() == now.shapes@.len() && y.sizes().len() == now.shapes@.len());
        assert forall|s: int| 0 <= s < now.shapes@.len() implies #[trigger] y.sizes()[s]
            == cells_of(now.stores@)(s) by {
            assert(x.sizes()[s] == cells_of(self.stores@)(s));
        }
    }

    /// The pages stay right when request slot `q` continues from a chain that other requests ran,
    /// on pages of the prefix cache.
    pub(super) proof fn lemma_pages_began(&self, now: Self, q: int)
        requires
            self.inv() && now == (EngineHandle { pages: now.pages, ..*self }),
            ({
                let (x, y) = (self.pages, now.pages);
                &&& y.inv() && y.same_sizes(x) && y.log() == x.log()
                    && y.stores().last_invocations() == x.stores().last_invocations()
                    && y.adds_no_state(x)
                &&& forall|p: int|
                    0 <= p < x.stores().request_slot_holders().len() ==> (#[trigger] y.chain(p))
                        == x.chain(p) || (p == q && chain_true(
                        self.steps.step_graph(),
                        self.steps.schema(),
                        y.chain(p),
                    ))
            }),
        ensures
            now.pages_stand() && now.recurrent_states.since(units_of(now.pages)),
    {
        reveal(RequestSlotPages::same_pages);
        reveal(pages_right);
        now.pages.lemma_same_backs(self.pages);
        let (x, y) = (self.pages, now.pages);
        assert forall|s: int| 0 <= s < now.shapes@.len() implies (#[trigger] y.stores().store(
            s,
        )).pool().pages() == now.shapes@[s].0 by {
            assert(x.stores().store(s).pool().pages() == now.shapes@[s].0);
        }
        now.recurrent_states.lemma_stay(self.pages, now.pages);
    }

    /// The handle's pages are right for its run.
    // verus-lint: allow(no-new-open-spec): a line of the handle's invariant, which its other parts say again
    pub(super) open spec fn pages_stand(&self) -> bool {
        pages_right(
            self.pages,
            self.stores@,
            self.shapes@,
            self.steps.step_graph(),
            self.steps.schema(),
        )
    }

    /// The pages stay right when records are over and when request slots are emptied: a request
    /// slot keeps its steps or has none.
    pub(super) proof fn lemma_pages_waited(&self, now: Self)
        requires
            self.inv() && now.steps == self.steps && now.stores == self.stores && now.shapes
                == self.shapes,
            ({
                let (x, y) = (self.pages, now.pages);
                y == x || {
                    &&& y.inv() && y.same_form(x) && y.log().taken == x.log().taken
                        && y.stores().last_invocations().0 == x.stores().last_invocations().0
                    &&& forall|q: int|
                        0 <= q < x.stores().request_slot_holders().len() ==> (#[trigger] y.chain(q))
                            == x.chain(q) || y.chain(q).len() == 0
                }
            }),
        ensures
            pages_right(
                now.pages,
                now.stores@,
                now.shapes@,
                now.steps.step_graph(),
                now.steps.schema(),
            ),
    {
        reveal(RequestSlotPages::same_pages);
        reveal(pages_right);
        now.pages.lemma_same_backs(self.pages);
    }

    /// The pages stay right after a verdict that leaves the request slot `at` only its first steps.
    pub(super) proof fn lemma_pages_cut(&self, now: Self, at: int, kept: int)
        requires
            self.inv() && now.steps == self.steps && now.stores == self.stores && now.shapes
                == self.shapes,
            ({
                let (x, y) = (self.pages, now.pages);
                &&& y.inv() && y.same_sizes(x) && y.log().taken == x.log().taken
                    && y.stores().last_invocations().0 == x.stores().last_invocations().0
                &&& 0 <= at < x.stores().request_slot_holders().len() && 0 < kept <= x.chain(
                    at,
                ).len() && y.chain(at) == x.chain(at).take(kept)
                &&& forall|q: int|
                    0 <= q < x.stores().request_slot_holders().len() && q != at ==> (
                    #[trigger] y.chain(q)) == x.chain(q)
            }),
        ensures
            pages_right(
                now.pages,
                now.stores@,
                now.shapes@,
                now.steps.step_graph(),
                now.steps.schema(),
            ),
    {
        reveal(RequestSlotPages::same_pages);
        reveal(pages_right);
        now.pages.lemma_same_backs(self.pages);
        let (c, d) = (self.pages.chain(at), self.steps.step_graph());
        assert(chain_true(d, self.steps.schema(), c));
        let e = input_edge(self.steps.schema())->0;
        lemma_chain_take(d, c.last(), e, c, kept - 1);
        assert(c.take(kept).last() == c[kept - 1]);
        lemma_chain_low(d, c.last(), e, c, kept - 1);
    }

    /// The request slots' pages, to read.
    pub fn pages_ref(&self) -> (x: &RequestSlotPages)
        ensures
            *x == self.pages(),
    {
        &self.pages
    }

    /// **What a record with its batched requests in their request slots takes**: the steps of each,
    /// and for each page of a chain store the page of the request slot.
    pub proof fn lemma_taken_at(&self, requests: Seq<InvocationPart>, x: ResolvedBatchedRequests)
        requires
            self.inv() && requests.len() > 0 && ready(*self, requests, x),
        ensures
            ({
                let t = taken_by(*self, requests, x);
                &&& t.cells == cells_of(self.chain_stores()) && t.requests.len()
                    == super::taken::batch_len(requests) && t.requests.len() == requests.len()
                &&& forall|i: int|
                    0 <= i < requests.len() ==> (#[trigger] requests[i]).batch_index == i
                        && t.requests[i] == super::taken::linked_batched_request(
                        *self,
                        requests,
                        x.requests@,
                        i,
                    )
            }),
    {
        reveal(batched_requests_in_request_slots);
        let (p, xs, on) = (self.pages, x.requests@, x.request_slots.slots_and_last_steps@);
        let t = taken_at(p, xs, on);
        self.lemma_cells_at(xs, on);
        assert(requests.last().batch_index == requests.len() - 1);
        assert forall|i: int| 0 <= i < requests.len() implies (#[trigger] requests[i]).batch_index
            == i && t.requests[i] == super::taken::linked_batched_request(
            *self,
            requests,
            xs,
            i,
        ) by {
            assert(batched_request_in_request_slot(
                p,
                self.steps(),
                requests[i],
                xs[i],
                on[i],
                x.request_slots.counts@[i],
            ));
            lemma_next_lines(self.steps(), requests[i].link, xs[i].steps.first as int, xs[i].steps);
            lemma_next_parent(self.steps(), requests[i].link, xs[i].steps);
            assert(t.requests[i].chain =~= next_chain(self.steps(), requests[i].link, xs[i].steps));
        }
    }

    /// The cell counts in what a record takes are those of the session's chain stores.
    proof fn lemma_cells_at(&self, xs: Seq<BatchedRequestNumbers>, on: Seq<(usize, u64)>)
        requires
            self.inv(),
        ensures
            taken_at(self.pages(), xs, on).cells == cells_of(self.chain_stores()),
    {
        reveal(pages_right);
        let (x, t) = (self.pages, taken_at(self.pages, xs, on));
        rows::lemma_store_shapes(self.stores@, self.steps.schema(), self.shapes@);
        assert forall|g: int| #[trigger] (t.cells)(g) == cells_of(self.stores@)(g) by {
            if 0 <= g < x.sizes().len() {
                assert(x.sizes()[g] == cells_of(self.stores@)(g));
            } else if super::taken::reads_store(self.stores@, g) {
                let e = choose|e: int|
                    0 <= e < self.stores@.len() && (#[trigger] self.stores@[e]).store.0 == g;
                assert(self.stores@[e].store.0 < self.shapes@.len());
            }
        }
        assert(t.cells =~= cells_of(self.stores@));
    }

    /// The request slots of batched requests that are ready exist, and no two batched requests have
    /// the same one.
    pub proof fn lemma_request_slots_exist(
        &self,
        requests: Seq<InvocationPart>,
        x: ResolvedBatchedRequests,
    )
        requires
            ready(*self, requests, x),
        ensures
            forall|i: int|
                0 <= i < x.request_slots.slots_and_last_steps@.len() ==> (
                #[trigger] x.request_slots.slots_and_last_steps@[i]).0
                    < self.pages().stores().request_slot_holders().len(),
            forall|i: int, j: int|
                0 <= i < j < x.request_slots.slots_and_last_steps@.len() ==> (
                #[trigger] x.request_slots.slots_and_last_steps@[i]).0 != (
                #[trigger] x.request_slots.slots_and_last_steps@[j]).0,
    {
        reveal(batched_requests_in_request_slots);
        assert forall|i: int| 0 <= i < x.request_slots.slots_and_last_steps@.len() implies (
        #[trigger] x.request_slots.slots_and_last_steps@[i]).0
            < self.pages().stores().request_slot_holders().len() by {
            assert(batched_request_in_request_slot(
                self.pages(),
                self.steps(),
                requests[i],
                x.requests@[i],
                x.request_slots.slots_and_last_steps@[i],
                x.request_slots.counts@[i],
            ));
        }
    }

    /// **What a record with ready batched requests takes is disjoint from what the copies in flight
    /// hold** (`RequestSlotPages::apart_from`): no copy is in flight for any of their request
    /// slots.
    pub proof fn lemma_ready_apart(&self, requests: Seq<InvocationPart>, x: ResolvedBatchedRequests)
        requires
            self.inv() && ready(*self, requests, x),
        ensures
            self.pages().apart_from(taken_by(*self, requests, x)),
    {
        lemma_links_next(self.steps(), requests, x.requests@);
        self.lemma_pages();
        self.lemma_going(
            requests,
            x.requests@,
            x.request_slots.slots_and_last_steps@,
            x.request_slots.counts@,
        );
        self.pages.lemma_requests_apart(
            batched_requests_by_slot(x.requests@, x.request_slots.slots_and_last_steps@),
        );
    }

    /// There are as many request slots as batched requests.
    pub proof fn lemma_request_slot_per_batched_request(
        &self,
        requests: Seq<InvocationPart>,
        x: ResolvedBatchedRequests,
    )
        requires
            ready(*self, requests, x),
        ensures
            x.request_slots.slots_and_last_steps@.len() == requests.len(),
    {
        reveal(batched_requests_in_request_slots);
    }

    /// Batched request `i` has its request slot, and the slot has room in chain store `e` for all
    /// its steps.
    pub proof fn lemma_request_slot_page(
        &self,
        requests: Seq<InvocationPart>,
        x: ResolvedBatchedRequests,
        e: int,
        i: int,
    )
        requires
            self.inv() && ready(*self, requests, x) && 0 <= i < requests.len() && 0 <= e
                < self.chain_stores().len(),
        ensures
            requests[i].batch_index == i && i < x.request_slots.slots_and_last_steps@.len()
                && x.request_slots.slots_and_last_steps@[i].0
                < self.pages().stores().request_slot_holders().len(),
            ({
                let (p, g, q, size) = (
                    self.pages(),
                    self.chain_stores()[e].store.0 as int,
                    x.request_slots.slots_and_last_steps@[i].0 as int,
                    self.chain_stores()[e].size,
                );
                &&& x.requests@[i].steps.previous_step_count + x.requests@[i].steps.count <= (
                p.first(g, q) + p.stores().store(g).list(q).len()) * size
                &&& p.first(g, q) * size <= x.requests@[i].steps.previous_step_count
            }),
    {
        reveal(RequestSlotPages::has_room);
        reveal(batched_requests_in_request_slots);
        self.lemma_pages();
        self.lemma_stores();
        let (p, on, g) = (
            self.pages,
            x.request_slots.slots_and_last_steps@,
            self.chain_stores()[e].store.0 as int,
        );
        assert(batched_request_in_request_slot(
            p,
            self.steps(),
            requests[i],
            x.requests@[i],
            on[i],
            x.request_slots.counts@[i],
        ));
        lemma_next_parent(self.steps(), requests[i].link, x.requests@[i].steps);
        assert(p.sizes()[g] == self.chain_stores()[e].size && self.chain_stores()[e].size > 0);
        assert(p.has_room(
            RequestSlotSteps {
                request_slot: on[i].0 as int,
                new: new_steps_of(x.requests@[i].steps),
            },
        ));
        assert(p.stores().store(g) == p.stores().store(g));
        p.lemma_request_slot_cells(g, on[i].0 as int);
    }

    /// Page `q` of batched request `i` in chain store `e`, if one of its steps lies there, is a
    /// page of the store and is what the record takes there. The record does not take the pages
    /// that are already outside the store's window.
    pub proof fn lemma_request_slot_page_at(
        &self,
        requests: Seq<InvocationPart>,
        x: ResolvedBatchedRequests,
        e: int,
        i: int,
        q: int,
    )
        requires
            self.inv() && ready(*self, requests, x) && 0 <= i < requests.len() && 0 <= e
                < self.chain_stores().len(),
            0 <= q && q * self.chain_stores()[e].size < x.requests@[i].steps.previous_step_count
                + x.requests@[i].steps.count,
        ensures
            ({
                let (g, list) = (
                    self.chain_stores()[e].store.0 as int,
                    self.pages().stores().store(self.chain_stores()[e].store.0 as int).list(
                        x.request_slots.slots_and_last_steps@[i].0 as int,
                    ),
                );
                let first = self.pages().first(
                    g,
                    x.request_slots.slots_and_last_steps@[i].0 as int,
                );
                if q < first {
                    (taken_by(*self, requests, x).unit)(g, i, q) < 0
                } else {
                    q - first < list.len() && list[q - first] < self.chain_stores()[e].units && (
                    taken_by(*self, requests, x).unit)(g, i, q) == list[q - first]
                }
            }),
    {
        self.lemma_request_slot_page(requests, x, e, i);
        self.lemma_pages();
        reveal(batched_requests_in_request_slots);
        let (p, on, size) = (
            self.pages,
            x.request_slots.slots_and_last_steps@,
            self.chain_stores()[e].size as int,
        );
        let g = self.chain_stores()[e].store.0 as int;
        let list = p.stores().store(g).list(on[i].0 as int);
        let first = p.first(g, on[i].0 as int) as int;
        vstd::arithmetic::mul::lemma_mul_strict_inequality_converse(q, first + list.len(), size);
        assert(batched_request_in_request_slot(
            p,
            self.steps(),
            requests[i],
            x.requests@[i],
            on[i],
            x.request_slots.counts@[i],
        ));
        p.lemma_parts();
        p.stores().lemma_request_slot(g, on[i].0 as int);
        reveal(holds_pages);
    }

    /// **Whether the batched requests fit the request slots `request_slots`**, batched request `i`
    /// in `request_slots[i]`. It compares two numbers of each request slot, and its room in each
    /// store. `on` and `counts` get what `record_batched_requests_in_slots` asks for. They are
    /// emptied first.
    pub fn check_batched_requests_in_request_slots(
        &self,
        requests: &[InvocationPart],
        xs: &[BatchedRequestNumbers],
        request_slots: &[u16],
        on: &mut Vec<(usize, u64)>,
        counts: &mut Vec<usize>,
    ) -> (ok: bool)
        requires
            self.inv() && links_next(self.steps(), requests@, xs@),
            forall|i: int, j: int|
                0 <= i < j < request_slots@.len() ==> (#[trigger] request_slots@[i]) != (
                #[trigger] request_slots@[j]),
        ensures
            ok ==> batched_requests_in_request_slots(
                self.pages(),
                self.steps(),
                requests@,
                xs@,
                final(on)@,
                final(counts)@,
            ),
            ok ==> request_slots@.len() == requests@.len() && forall|i: int|
                0 <= i < requests@.len() ==> (#[trigger] final(on)@[i]).0 == request_slots@[i],
    {
        on.clear();
        counts.clear();
        let x = &self.pages;
        proof {
            reveal(pages_right);
            reveal(links_next);
        }
        if request_slots.len() != requests.len() {
            return false;
        }
        let mut i: usize = 0;
        while i < requests.len()
            invariant
                self.inv() && self.pages == *x && x.inv() && links_next(
                    self.steps(),
                    requests@,
                    xs@,
                ),
                xs@.len() == requests@.len() && request_slots@.len() == requests@.len() && i
                    <= requests@.len() && on@.len() == i && counts@.len() == i,
                forall|k: int|
                    0 <= k < i ==> batched_request_in_request_slot(
                        *x,
                        self.steps(),
                        #[trigger] requests@[k],
                        xs@[k],
                        on@[k],
                        counts@[k],
                    ) && requests@[k].batch_index == k && on@[k].0 == request_slots@[k],
            decreases requests@.len() - i,
        {
            let (q, n) = (request_slots[i] as usize, &xs[i].steps);
            if requests[i].batch_index as usize != i || q >= x.request_slot_count() {
                return false;
            }
            if !x.check_can_launch(q, n.before, round_named(n.step_before), n.count as usize) {
                return false;
            }
            proof {
                reveal(RequestSlotPages::has_room);
                self.lemma_request_slot_has_batched_request_chain(
                    requests@,
                    xs@,
                    i as int,
                    q as int,
                );
            }
            on.push((q, n.first as u64 + (n.count as u64 - 1)));
            counts.push(n.count as usize);
            i += 1;
        }
        proof {
            lemma_all_in_request_slots(
                *x,
                self.steps(),
                requests@,
                xs@,
                request_slots@,
                on@,
                counts@,
            );
        }
        true
    }

    /// If the last step of a request slot is the one that the batched request continues from, the
    /// slot has the batched request's chain, since a step has only one.
    proof fn lemma_request_slot_has_batched_request_chain(
        &self,
        requests: Seq<InvocationPart>,
        xs: Seq<BatchedRequestNumbers>,
        i: int,
        q: int,
    )
        requires
            self.inv() && links_next(self.steps(), requests, xs) && 0 <= i < requests.len(),
            0 <= q < self.pages.stores().request_slot_holders().len() && match xs[i].steps.before {
                Some(n) => self.pages.chain(q).len() > 0 && self.pages.chain(q).last().0 == n,
                None => self.pages.chain(q).len() == 0,
            },
        ensures
            self.pages.chain(q) == self.steps().fact_of(
                requests[i].link.parent(self.steps().input_parent_index(requests[i].link)),
            ).chain,
            xs[i].steps.count >= 1 && xs[i].steps.first + xs[i].steps.count <= usize::MAX,
    {
        reveal(pages_right);
        reveal(links_next);
        let (d, l, r, c) = (self.steps(), requests[i].link, xs[i].steps, self.pages.chain(q));
        lemma_next_first(d, l, r.first as int, r);
        self.lemma_steps();
        d.lemma_fits(l);
        d.lemma_parent_live(l, d.input_parent_index(l));
        let t = l.parent(d.input_parent_index(l));
        lemma_next_parent(d, l, r);
        if r.before is Some {
            d.lemma_fact_chain(t);
            d.lemma_chain_parents(t);
            lemma_input_edge(d.schema());
            lemma_chain_unique(
                d.step_graph(),
                c.last(),
                input_edge(d.schema())->0,
                c,
                d.fact_of(t).chain,
            );
        } else {
            d.lemma_root_chain(t);
            assert(c =~= d.fact_of(t).chain);
        }
    }

    /// **Submits the record with its batched requests in their request slots.** The request slots'
    /// pages get the new steps, the steps are linked, one batched request after another, and entry
    /// `k - 1` of the list of what each record took is what these batched requests take. It cannot
    /// refuse. `k`: the record's number plus one, as in `record_batched_requests`.
    pub fn record_batched_requests_in_slots(
        &mut self,
        requests: &[InvocationPart],
        x: &ResolvedBatchedRequests,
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
            // The units: each batched request left its last state in the unit that its request slot
            // named.
            (old(self).pages().stores().units(), final(self).pages().stores().units()) matches (
                Some(a),
                Some(b),
            ) ==> units_went(
                a,
                b,
                x.request_slots.slots_and_last_steps@,
                x.request_slots.slots_and_last_steps@.len() as int,
                final(words)@,
                k,
            ) && states_came(a, b, x.request_slots.slots_and_last_steps@, final(words)@),
            final(self).pages().stores().units() is Some == old(
                self,
            ).pages().stores().units() is Some,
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
        self.pages.launch(k, on, counts, words, Ghost(rs));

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
        o
    }

    /// The request slot of each batched request exists.
    proof fn lemma_batched_requests_have_request_slots(
        &self,
        requests: Seq<InvocationPart>,
        xs: Seq<BatchedRequestNumbers>,
        on: Seq<(usize, u64)>,
        counts: Seq<usize>,
    )
        requires
            batched_requests_in_request_slots(self.pages(), self.steps(), requests, xs, on, counts),
        ensures
            counts.len() == on.len() && forall|i: int|
                0 <= i < on.len() ==> (#[trigger] on[i]).0
                    < self.pages().stores().request_slot_holders().len(),
    {
        reveal(batched_requests_in_request_slots);
        assert forall|i: int| 0 <= i < on.len() implies (#[trigger] on[i]).0
            < self.pages().stores().request_slot_holders().len() by {
            assert(batched_request_in_request_slot(
                self.pages(),
                self.steps(),
                requests[i],
                xs[i],
                on[i],
                counts[i],
            ));
        }
    }

    /// **Notes the pages that the submitted record fills**: the numbers of the steps at their ends,
    /// for the verdict (`EndsAhead`), if the session has a prefix cache. `on`: the request slots of
    /// the batched requests. `counts`: how many steps each ran.
    pub(super) fn ends_ahead(&mut self, on: &[(usize, u64)], counts: &[usize])
        requires
            old(self).inv() && counts@.len() == on@.len(),
            forall|i: int|
                0 <= i < on@.len() ==> (#[trigger] on@[i]).0 < old(
                    self,
                ).pages().stores().request_slot_holders().len(),
        ensures
            final(self).inv() && *final(self) == (EngineHandle {
                full: final(self).full,
                ..*old(self)
            }),
    {
        if !self.seen.is_cache_half_given() {
            return;
        }
        proof {
            self.lemma_pages();
        }
        let x = &self.pages;
        let mut i: usize = 0;
        while i < on.len()
            invariant
                i <= on@.len() == counts@.len() && x.inv() && self.full.right(*x) && self.pages
                    == *x && *self == (EngineHandle { full: self.full, ..*old(self) }),
                forall|i: int|
                    0 <= i < on@.len() ==> (#[trigger] on@[i]).0
                        < x.stores().request_slot_holders().len(),
            decreases on@.len() - i,
        {
            self.full.note_page_ends(x, on[i].0, counts[i]);
            i += 1;
        }
    }

    /// Links the record's steps, which the request slots' pages already have
    /// (`RequestSlotPages::launched_from`). `was`: the handle before the launch.
    fn link_batched_requests_in_slots(
        &mut self,
        requests: &[InvocationPart],
        xs: &[BatchedRequestNumbers],
        k: u64,
        Ghost(was): Ghost<Self>,
        Ghost(on): Ghost<Seq<(usize, u64)>>,
        Ghost(counts): Ghost<Seq<usize>>,
    ) -> (o: Ragged<StepHandle>)
        requires
            was.inv() && requests@.len() > 0,
            links_next(was.steps(), requests@, xs@) && batched_requests_in_request_slots(
                was.pages,
                was.steps(),
                requests@,
                xs@,
                on,
                counts,
            ),
            k > was.pages.stores().last_invocations().0,
            *old(self) == (EngineHandle {
                pages: old(self).pages,
                recurrent_states: old(self).recurrent_states,
                ..was
            }),
            old(self).recurrent_states.since(units_of(old(self).pages)) && old(
                self,
            ).recurrent_states.name() == was.recurrent_states.name(),
            old(self).pages.inv() && old(self).pages.launched_from(
                was.pages,
                batched_requests_by_slot(xs@, on),
                k,
            ) && old(self).pages.keeps_cache(was.pages),
        ensures
            final(self).inv(),
            final(self).same_except_records(was),
            final(self).taken() == padded(was.taken(), k - 1, cells_of(was.chain_stores())).push(
                taken_at(was.pages(), xs@, on),
            ),
            final(self).taken().len() == k,
            final(self).steps().step_graph().steps.len() == was.steps().step_graph().steps.len()
                + steps_before_request(
                xs@,
                was.steps().step_graph().steps.len() as int,
                xs@.len() as int,
            ),
            linked_in_turn(was.steps(), links_of(requests@), final(self).steps(), o),
            o@.len() == requests@.len(),
            forall|i: int|
                0 <= i < requests@.len() ==> (#[trigger] o@[i]).len() >= 1 && steps_are(
                    final(self).steps(),
                    o@[i].last(),
                    xs@[i].steps,
                ),
            final(self).pages() == old(self).pages
                && final(self).pages().stores().last_invocations() == (
                k as nat,
                was.pages().stores().last_invocations().1,
            ),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

        }
        let ghost (rs, x0, d0) = (batched_requests_by_slot(xs@, on), was.pages, was.steps);
        let ghost t = taken_at(x0, xs@, on);
        proof {
            reveal(links_next);
            reveal(pages_right);
            reveal(batched_requests_in_request_slots);
            reveal(RequestSlotPages::launched_from);
            reveal(RequestSlotPages::request_slots_updated);
            was.lemma_going(requests@, xs@, on, counts);
            was.lemma_cells_at(xs@, on);
            self.pages.lemma_parts();
        }
        let o = self.link_batched_requests(requests, xs);
        proof {
            let (a, b) = (was.taken(), self.taken());
            assert forall|n: int| 0 <= n < b.len() implies (#[trigger] b[n]).cells == cells_of(
                self.stores@,
            ) by {
                if n < a.len() {
                    assert(b[n] == a[n]);
                }
            }
            assert(self.pages.same_read_windows(was.pages)) by {
                reveal(RequestSlotPages::keeps_cache);
            }
            was.lemma_request_slots_after_batch(*self, requests@, xs@, on, counts, o);
            self.seen.lemma_run_later(d0, self.steps, was.pages);
            self.seen.lemma_pages_kept(self.steps, was.pages, self.pages);
            lemma_judged_stay(x0, self.pages, rs, k);
            self.full.lemma_stays(was.pages, self.pages);
        }
        o
    }

    /// **Records batched requests that are ready** (`record_batched_requests_in_slots`,
    /// `record_steps` if some of their steps may not count, or `record_with_intermediate_states` if
    /// they leave mid-prompt states). It cannot refuse.
    pub fn record_ready(
        &mut self,
        requests: &[InvocationPart],
        x: &ResolvedBatchedRequests,
        k: u64,
        there: &mut StatesStoreHalf,
    ) -> (o: Ragged<StepHandle>)
        requires
            old(there).name() == old(self).states_name(),
            old(self).inv() && requests@.len() > 0 && table_order(requests@) && ready(
                *old(self),
                requests@,
                *x,
            ),
            k > old(self).taken().len(),
        ensures
            final(self).inv() && final(self).same_except_records(*old(self)),
            final(self).taken() == padded(
                old(self).taken(),
                k - 1,
                cells_of(old(self).chain_stores()),
            ).push(taken_by(*old(self), requests@, *x)),
            final(self).taken().len() == k,
            final(self).chain_stores() == old(self).chain_stores(),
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
            final(self).pages().stores().units() is Some == old(
                self,
            ).pages().stores().units() is Some,
            // The session's half: its store sees the new states.
            final(there).name() == old(there).name() && final(there).seen() == units_of(
                final(self).pages(),
            ),
            old(self).pages().stores().units() is Some ==> units_moved(
                old(self).pages().stores().units()->0,
                final(self).pages().stores().units()->0,
                x.request_slots,
                k,
            ),
    {
        proof {
            lemma_links_next(self.steps(), requests@, x.requests@);
            self.lemma_pages();
        }
        if x.request_slots.without_state {
            let o = self.record_without_states(requests, x, k, there);
            proof {
                reveal(units_moved);
            }
            return o;
        }
        if let Some(steps) = &x.request_slots.per_step_states {
            let mut reads = Vec::new();
            let o = self.record_steps(requests, x, steps, &mut reads, k, there);
            proof {
                reveal(units_moved);
            }
            return o;
        }
        let mut words: Vec<UnitWords> = Vec::new();
        let o = if let Some(ways) = &x.request_slots.intermediate_states {
            self.record_with_intermediate_states(requests, x, ways, &mut words, k, there)
        } else {
            self.record_batched_requests_in_slots(requests, x, &mut words, k, there)
        };
        proof {
            reveal(units_moved);
        }
        o
    }

    /// The batched requests meet what `RequestSlotPages::launch` requires.
    proof fn lemma_going(
        &self,
        requests: Seq<InvocationPart>,
        xs: Seq<BatchedRequestNumbers>,
        on: Seq<(usize, u64)>,
        counts: Seq<usize>,
    )
        requires
            batched_requests_in_request_slots(self.pages, self.steps(), requests, xs, on, counts),
            links_next(self.steps(), requests, xs),
        ensures
            ({
                let (x, rs) = (self.pages, batched_requests_by_slot(xs, on));
                &&& rs.len() == requests.len() && RequestSlotPages::distinct_request_slots(rs)
                    && on.len() == rs.len() && counts.len() == rs.len()
                &&& forall|s: int| 0 <= s < rs.len() ==> x.has_room(#[trigger] rs[s])
                &&& forall|i: int|
                    0 <= i < rs.len() ==> rs[i].request_slot == (#[trigger] on[i]).0 && counts[i]
                        == rs[i].new.len() && counts[i] > 0 && rs[i].new.last().0 == on[i].1
                &&& forall|i: int|
                    0 <= i < rs.len() ==> x.chain((#[trigger] rs[i]).request_slot).len()
                        + rs[i].new.len() <= usize::MAX && numbered(rs[i].new)
            }),
    {
        reveal(RequestSlotPages::has_room);
        reveal(RequestSlotPages::distinct_request_slots);
        reveal(numbered);
        reveal(batched_requests_in_request_slots);
        let (x, rs) = (self.pages, batched_requests_by_slot(xs, on));
        assert forall|i: int| 0 <= i < rs.len() implies x.has_room(#[trigger] rs[i])
            && rs[i].request_slot == on[i].0 && counts[i] == rs[i].new.len() && counts[i] > 0
            && rs[i].new.last().0 == on[i].1 && x.chain(rs[i].request_slot).len() + rs[i].new.len()
            <= usize::MAX by {
            assert(batched_request_in_request_slot(
                x,
                self.steps(),
                requests[i],
                xs[i],
                on[i],
                counts[i],
            ));
            lemma_link_next(self.steps(), requests, xs, i);
            lemma_next_first(self.steps(), requests[i].link, xs[i].steps.first as int, xs[i].steps);
        }
        assert forall|a: int, b: int|
            0 <= a < b < rs.len() && (#[trigger] rs[a]).request_slot >= 0 implies rs[a].request_slot
            != (#[trigger] rs[b]).request_slot by {
            assert(on[a].0 != on[b].0);
        }
        assert forall|i: int| 0 <= i < rs.len() implies rs[i].request_slot == (#[trigger] on[i]).0
            && counts[i] == rs[i].new.len() && counts[i] > 0 && rs[i].new.last().0 == on[i].1 by {
            assert(x.has_room(rs[i]));
        }
    }

    /// After the record the request slots' pages are right: the slot of a batched request has the
    /// chain that was computed for it, and the others have theirs in the longer run.
    proof fn lemma_request_slots_after_batch(
        &self,
        now: Self,
        requests: Seq<InvocationPart>,
        xs: Seq<BatchedRequestNumbers>,
        on: Seq<(usize, u64)>,
        counts: Seq<usize>,
        o: Ragged<StepHandle>,
    )
        requires
            self.inv() && now.steps.inv() && now.pages.inv(),
            links_next(self.steps(), requests, xs) && batched_requests_in_request_slots(
                self.pages,
                self.steps(),
                requests,
                xs,
                on,
                counts,
            ),
            linked_in_turn(self.steps, links_of(requests), now.steps, o) && o@.len()
                == requests.len(),
            forall|i: int|
                0 <= i < requests.len() ==> (#[trigger] o@[i]).len() >= 1 && steps_are(
                    now.steps,
                    o@[i].last(),
                    xs[i].steps,
                ),
            self.steps.step_graph().steps.is_prefix_of(now.steps.step_graph().steps)
                && now.steps.schema() == self.steps.schema(),
            now.stores == self.stores && now.shapes == self.shapes,
            now.pages.sizes() == self.pages.sizes() && now.pages.same_read_windows(self.pages)
                && now.pages.follows_rounds() == self.pages.follows_rounds()
                && now.pages.stores().last_invocations().0 == now.taken().len(),
            now.pages.stores().count() == self.pages.stores().count()
                && now.pages.stores().request_slot_holders()
                == self.pages.stores().request_slot_holders(),
            forall|e: int|
                0 <= e < self.pages.stores().count() ==> (#[trigger] now.pages.stores().store(
                    e,
                )).pool().pages() == self.pages.stores().store(e).pool().pages()
                    && now.pages.stores().store(e).pool().reserved_pages()
                    == self.pages.stores().store(e).pool().reserved_pages(),
            forall|s: int|
                0 <= s < requests.len() ==> now.pages.chain(
                    (#[trigger] batched_requests_by_slot(xs, on)[s]).request_slot,
                ) == self.pages.chain(batched_requests_by_slot(xs, on)[s].request_slot)
                    + batched_requests_by_slot(xs, on)[s].new,
            forall|q: int|
                0 <= q < self.pages.stores().request_slot_holders().len() && (forall|s: int|
                    0 <= s < batched_requests_by_slot(xs, on).len() ==> (
                    #[trigger] batched_requests_by_slot(xs, on)[s]).request_slot != q)
                    ==> #[trigger] now.pages.chain(q) == self.pages.chain(q),
        ensures
            pages_right(
                now.pages,
                now.stores@,
                now.shapes@,
                now.steps.step_graph(),
                now.steps.schema(),
            ),
    {
        reveal(pages_right);
        now.pages.lemma_same_backs(self.pages);
        let (x0, x1, rs, links) = (
            self.pages,
            now.pages,
            batched_requests_by_slot(xs, on),
            links_of(requests),
        );
        assert(xs.len() == requests.len() && on.len() == requests.len() && rs.len()
            == requests.len()) by {
            reveal(batched_requests_in_request_slots);
        }
        assert forall|q: int|
            0 <= q < x1.stores().request_slot_holders().len() && (#[trigger] x1.chain(q)).len()
                > 0 implies chain_true(now.steps.step_graph(), now.steps.schema(), x1.chain(q)) by {
            if exists|s: int| 0 <= s < rs.len() && (#[trigger] rs[s]).request_slot == q {
                let s = choose|s: int| 0 <= s < rs.len() && (#[trigger] rs[s]).request_slot == q;
                lemma_link_next(self.steps(), requests, xs, s);
                assert(links[s] == requests[s].link);
                lemma_next_there(self.steps, links, now.steps, o, s, xs[s].steps);
                lemma_next_lines(self.steps, links[s], xs[s].steps.first as int, xs[s].steps);
                assert(batched_request_in_request_slot(
                    x0,
                    self.steps(),
                    requests[s],
                    xs[s],
                    on[s],
                    counts[s],
                )) by {
                    reveal(batched_requests_in_request_slots);
                }
                assert(x1.chain(q) =~= next_chain(self.steps, links[s], xs[s].steps));
            } else {
                assert(x1.chain(q) == x0.chain(q));
                let c = x0.chain(q);
                lemma_chain_prefix(
                    self.steps.step_graph(),
                    now.steps.step_graph(),
                    c.last(),
                    input_edge(self.steps.schema())->0,
                    c,
                );
            }
        }
    }
}

/// **A record removes no judged step**: the steps of each request slot begin as they did.
proof fn lemma_judged_stay(
    was: RequestSlotPages,
    now: RequestSlotPages,
    requests: Seq<RequestSlotSteps>,
    k: u64,
)
    requires
        was.inv() && now.inv() && now.launched_from(was, requests, k),
    ensures
        super::full::steps_stay(was, now),
{
    reveal(RequestSlotPages::launched_from);
    reveal(RequestSlotPages::request_slots_updated);
    reveal(super::full::steps_stay);
    assert forall|q: int|
        0 <= q < was.stores().request_slot_holders().len() implies #[trigger] was.judged_to(q)
        <= now.judged_to(q) <= now.chain(q).len() && was.chain(q).is_prefix_of(now.chain(q)) by {
        now.lemma_judged(q);
        assert(now.judged_to(q) == was.judged_to(q));
        if exists|s: int| 0 <= s < requests.len() && (#[trigger] requests[s]).request_slot == q {
            let s = choose|s: int|
                0 <= s < requests.len() && (#[trigger] requests[s]).request_slot == q;
            assert(now.chain(requests[s].request_slot) == was.chain(requests[s].request_slot)
                + requests[s].new);
        } else {
            assert(now.chain(q) == was.chain(q));
        }
        assert(was.chain(q) =~= now.chain(q).subrange(0, was.chain(q).len() as int));
    }
}

/// The request slots' pages of a new session: a pool for each store, with as many cells per page as
/// its chain store says, or 0 for a store that no step reads across steps.
fn pages_for(
    stores: &[StoreShape],
    chains: &[ChainStore],
    room: (usize, usize, Option<(usize, usize, usize)>),
    apart: bool,
) -> (x: RequestSlotPages)
    requires
        rows::stores_once(chains@) && (room.2 matches Some((n, _, _)) ==> n > 0),
        forall|s: int|
            0 <= s < stores@.len() ==> (#[trigger] stores@[s]).reserved_pages <= stores@[s].units,
    ensures
        forall|s: int|
            0 <= s < stores@.len() ==> (#[trigger] x.stores().store(s)).pool().reserved_pages()
                == stores@[s].reserved_pages,
        x.nothing_cached() && x.stores().names_none() && x.stores().marks().len() == 0,
        x.inv() && x.log().taken.len() == 0 && x.stores().last_invocations().0 == 0
            && x.stores().count() == stores@.len() && x.sizes().len() == stores@.len()
            && x.stores().request_slot_holders().len() == room.0,
        forall|s: int| 0 <= s < stores@.len() ==> #[trigger] x.sizes()[s] == cells_of(chains@)(s),
        forall|s: int|
            0 <= s < stores@.len() ==> (#[trigger] x.stores().store(s)).pool().pages()
                == stores@[s].units,
        forall|q: int| 0 <= q < room.0 ==> (#[trigger] x.chain(q)).len() == 0,
        forall|d: int|
            0 <= d < chains@.len() && (#[trigger] chains@[d]).store.0 < stores@.len() ==> x.back(
                chains@[d].store.0 as int,
            ) is Some == chains@[d].window is Some,
        no_state_in(x.stores().units()) && (x.stores().units() is Some == room.2 is Some),
        x.follows_rounds() == apart,
{
    let mut pages: Vec<u32> = Vec::with_capacity(stores.len());
    let mut reserved_pages_by_store: Vec<u32> = Vec::with_capacity(stores.len());
    let mut parts: Vec<u32> = Vec::with_capacity(stores.len());
    let mut backs: Vec<Option<u32>> = Vec::with_capacity(stores.len());
    let mut cells: Vec<usize> = Vec::with_capacity(stores.len());
    let mut s: usize = 0;
    while s < stores.len()
        invariant
            s <= stores@.len() && pages@.len() == s && cells@.len() == s && backs@.len() == s
                && rows::stores_once(chains@),
            forall|i: int| 0 <= i < s ==> #[trigger] pages@[i] == stores@[i].units,
            reserved_pages_by_store@.len() == s && forall|i: int|
                0 <= i < s ==> #[trigger] reserved_pages_by_store@[i] == stores@[i].reserved_pages,
            forall|i: int| 0 <= i < s ==> #[trigger] cells@[i] == cells_of(chains@)(i),
            forall|d: int|
                0 <= d < chains@.len() && (#[trigger] chains@[d]).store.0 < s
                    ==> backs@[chains@[d].store.0 as int] == chains@[d].window,
        decreases stores@.len() - s,
    {
        let mut e: usize = 0;
        while e < chains.len() && chains[e].store.0 as usize != s
            invariant
                e <= chains@.len() && forall|i: int|
                    0 <= i < e ==> (#[trigger] chains@[i]).store.0 != s,
            decreases chains@.len() - e,
        {
            e += 1;
        }
        let (size, back) = if e < chains.len() {
            proof {
                super::taken::lemma_store_place(chains@, e as int);
            }
            (chains[e].size as usize, chains[e].window)
        } else {
            (0, None)
        };
        pages.push(stores[s].units);
        reserved_pages_by_store.push(stores[s].reserved_pages);
        parts.push(stores[s].parts);
        cells.push(size);
        backs.push(back);
        proof {
            assert forall|d: int|
                0 <= d < chains@.len() && (#[trigger] chains@[d]).store.0
                    <= s implies backs@[chains@[d].store.0 as int] == chains@[d].window by {
                if chains@[d].store.0 == s {
                    rows::lemma_stores_once(chains@, d, e as int);
                }
            }
        }
        s += 1;
    }
    assert forall|e: int|
        0 <= e < pages@.len() implies coral_memory_pools::request_slots::reserved_pages_of(
        reserved_pages_by_store@,
        e,
    ) <= #[trigger] pages@[e] by {
        assert(stores@[e].reserved_pages <= stores@[e].units && reserved_pages_by_store@[e]
            == stores@[e].reserved_pages);
    }
    let mut x = RequestSlotPages::with_reserved_pages(
        (pages.as_slice(), reserved_pages_by_store.as_slice(), parts.as_slice()),
        room.0,
        room.1,
        room.2,
        cells,
        backs,
    );
    if apart {
        x.follow_rounds();
    }
    proof {
        reveal(no_state_in);
    }
    x
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// The pages stay right when the run gets more steps: the steps of each request slot are a
    /// chain of the longer run too.
    pub(super) proof fn lemma_pages_grown(self, now: Self)
        requires
            self.inv() && now.pages == self.pages && now.stores == self.stores && now.shapes
                == self.shapes,
            now.steps.schema() == self.steps.schema() && self.steps.step_graph().steps.is_prefix_of(
                now.steps.step_graph().steps,
            ),
        ensures
            now.pages_stand(),
    {
        reveal(pages_right);
        let (x, d, g) = (self.pages, self.steps.step_graph(), self.steps.schema());
        assert forall|q: int|
            0 <= q < x.stores().request_slot_holders().len() && (#[trigger] x.chain(q)).len()
                > 0 implies chain_true(now.steps.step_graph(), g, x.chain(q)) by {
            let c = x.chain(q);
            assert(chain_true(d, g, c));
            lemma_chain_prefix(d, now.steps.step_graph(), c.last(), input_edge(g)->0, c);
        }
    }
}

} // verus!
