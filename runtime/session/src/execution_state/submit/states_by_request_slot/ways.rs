//! **A record whose batched requests leave a mid-prompt state** ([`batched_requests_of_ways`]) as
//! well as the one after their last step: the store is told of both. Before the launch the units
//! show that the batched requests may go ([`lemma_ways_ask`]), and after it the store holds what
//! they hold ([`lemma_ways_states_went`]).
use super::*;
#[cfg(verus_keep_ghost)]
use super::proposed_steps::lemma_firsts_new;
use coral_runtime_execution::session::control::{
    apart_rows::IntermediateStates, rows::BatchedRequestNumbers, EngineHandle, OpList,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::apart_rows::{
    intermediate_state_count, intermediate_state_listed, steps_before_state,
    intermediate_state_has_request, intermediate_states_fit, intermediate_states_stored,
    intermediate_states_stored_via,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::way_rows::{
    cuts_said, lemma_ways_go, lemma_ways_went, way_owned, way_state_write_asked, way_request_is,
    ways_ask, ways_before, ways_said, WayStateWrites,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::BatchedRequest;
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::states_stamped::lemma_ways_stamped;
use coral_runtime_request_state::request_cells::way_rows::cuts_of;

verus! {

/// The batched requests in the request slots `on`, each with the words of its request slot's unit,
/// and their mid-prompt states.
pub(in crate::execution_state) open spec fn batched_requests_with_ways(
    u: RecurrentStatePool,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    w: IntermediateStates,
) -> WayStateWrites {
    WayStateWrites {
        requests: on,
        words: Seq::new(on.len(), |i: int| u.next_unit_words(on[i].0 as int)),
        way: Seq::new(on.len(), |i: int| steps_before_state(xs[i]) as nat),
        ways: w.entries@,
        at: w.entry_of_request@,
        who: w.request_of_entry@,
    }
}

/// **The batched requests may go on from what the units hold**: `n` is the number of the next step.
proof fn lemma_ways_ask(
    p: RequestSlotPages,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    w: IntermediateStates,
    b: Seq<BatchedRequest>,
    n: nat,
)
    requires
        p.inv() && p.units() is Some && states_of_older_steps(p, n) && batch_in_request_slots(
            p,
            xs,
            on,
            b,
        ) && intermediate_states_fit(p, xs, on, w),
        forall|i: int|
            0 <= i < on.len() ==> (#[trigger] on[i]).0 < p.stores().request_slot_holders().len()
                && p.stores().request_slot_holders()[on[i].0 as int] is Some
                && p.state_units().unjudged(on[i].0 as int) == 0 && !p.moved(on[i].0 as int) && n
                <= on[i].1,
        forall|i: int| 0 <= i < xs.len() ==> n <= (#[trigger] xs[i]).steps.first,
    ensures
        ways_ask(p.units()->0, batched_requests_with_ways(p.units()->0, xs, on, w), b, n),
{
    let u = p.units()->0;
    let g = batched_requests_with_ways(u, xs, on, w);
    p.lemma_parts();
    p.lemma_units_ready();
    reveal(ways_ask);
    reveal(intermediate_states_fit);
    reveal(way_request_is);
    assert(b.len() == on.len()) by {
        reveal(batch_in_request_slots);
    }
    assert forall|i: int| 0 <= i < on.len() implies way_state_write_asked(
        u,
        g,
        #[trigger] b[i],
        i,
        n,
    ) by {
        lemma_batch_row(p, xs, on, b, i);
        assert(intermediate_state_listed(xs, on, w, i));
        assert(on[i].0 < p.stores().request_slot_holders().len());
        assert(n <= xs[i].steps.first);
        p.lemma_state_step(on[i].0 as int);
        assert(u.prior_step(on[i].0 as int) is Some == (p.chain(on[i].0 as int).len() > 0));
        let (r, k) = (b[i], steps_before_state(xs[i]));
        if k > 0 {
            reveal(batch_in_request_slots);
            let new = new_steps_of(xs[i].steps);
            assert(r.chain == p.chain(on[i].0 as int) + new);
            assert(r.chain[r.chain.len() - r.count + k - 1] == new[k - 1]);
        }
    }
    assert forall|k: int| 0 <= k < g.ways.len() implies #[trigger] way_owned(g, k) by {
        assert(intermediate_state_has_request(xs, w, k));
    }
}

/// **The store's actions `actions` go on from what the units `u` hold, with the mid-prompt states
/// `ways`**: `from_units` for such a record.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn from_ways<S: RequestStores>(
    own: StoresWithHistories<S>,
    actions: S::Actions,
    u: RecurrentStatePool,
    on: Seq<(usize, u64)>,
    ways: Seq<(usize, u64)>,
    b: Seq<BatchedRequest>,
    n: nat,
) -> bool {
    exists|w: (SpecUnitWords, WayStateWrites)| #[trigger]
        ways_from(own, actions, u, (on, ways), b, n, w)
}

/// `from_ways` with the words and writes `w`. `of`: the request slots of the batched requests, and
/// those of the mid-prompt states.
pub(in crate::execution_state) open spec fn ways_from<S: RequestStores>(
    own: StoresWithHistories<S>,
    actions: S::Actions,
    u: RecurrentStatePool,
    of: (Seq<(usize, u64)>, Seq<(usize, u64)>),
    b: Seq<BatchedRequest>,
    n: nat,
    w: (SpecUnitWords, WayStateWrites),
) -> bool {
    let (said, g) = w;
    &&& g.requests == of.0 && g.ways == of.1 && g.words == Seq::new(
        of.0.len(),
        |i: int| u.next_unit_words(of.0[i].0 as int),
    )
    &&& ways_ask(u, g, b, n) && ways_said(said, u, g) && words_empty_or_equal::<S>(actions, said)
    &&& own.made_from_request_slots(actions, state_cells(u), at_units(u, said, b, 2).after)
}

/// **After the launch the store holds what the units hold**, once it took the rows
/// (`lemma_states_went` for such a record).
pub(in crate::execution_state) proof fn lemma_ways_states_went<S: RequestStores>(
    stores: (StoresWithHistories<S>, StoresWithHistories<S>),
    actions: S::Actions,
    units: (RecurrentStatePool, RecurrentStatePool),
    of: (Seq<(usize, u64)>, Seq<(usize, u64)>),
    b: Seq<BatchedRequest>,
    bounds: (nat, nat),
    record: u64,
)
    requires
        from_ways(stores.0, actions, units.0, of.0, of.1, b, bounds.0) && bounds.0 <= bounds.1,
        forall|x: CellContents, y: CellContents| #[trigger]
            stores.0.made_from_request_slots(actions, x, y) ==> stores.1.follows(y),
        intermediate_states_stored(units.0, units.1, of.0, of.1, record),
        forall|i: int| 0 <= i < of.0.len() ==> (#[trigger] of.0[i]).1 < bounds.1,
        forall|i: int| 0 <= i < of.1.len() ==> (#[trigger] of.1[i]).1 < bounds.1,
    ensures
        stores.1.follows(state_cells(units.1)) && states_below(units.1, bounds.1),
        record_stamped::<S>(Some(actions), units.1, record as nat) && stamps_rise(units.0, units.1)
            && units.1.units() == units.0.units(),
{
    let ((own, after), (was, now), (on, ways)) = (stores, units, of);
    reveal(from_ways);
    let w = choose|w: (SpecUnitWords, WayStateWrites)| #[trigger]
        ways_from(own, actions, was, (on, ways), b, bounds.0, w);
    let (said, g) = w;
    reveal(intermediate_states_stored);
    let (mid, words) = choose|mid: RecurrentStatePool, words: Seq<UnitWords>| #[trigger]
        intermediate_states_stored_via(was, mid, now, on, ways, words, record);
    assert(words =~= g.words) by {
        reveal(units_went);
    }
    lemma_ways_went((was, mid, now), g, said, b, bounds, record);
    lemma_ways_stamped((was, mid, now), g, said, b, bounds.0, record);
    lemma_record_stamped::<S>(actions, said, now, record as nat);
    after.lemma_follows(at_units(was, said, b, 2).after, state_cells(now));
}

/// The two ways to count the batched requests that leave a mid-prompt state agree.
proof fn lemma_leavers_before(xs: Seq<BatchedRequestNumbers>, way: Seq<nat>, n: int)
    requires
        n <= xs.len() == way.len() && forall|i: int|
            0 <= i < way.len() ==> #[trigger] way[i] == steps_before_state(xs[i]),
    ensures
        ways_before(way, n) == intermediate_state_count(xs, n),
    decreases n,
{
    if n > 0 {
        lemma_leavers_before(xs, way, n - 1);
        assert(way[n - 1] == steps_before_state(xs[n - 1]));
    }
}

/// The place of a batched request in the list of mid-prompt states is how many before it leave one.
proof fn lemma_way_places(
    p: RequestSlotPages,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    w: IntermediateStates,
    g: WayStateWrites,
)
    requires
        intermediate_states_fit(p, xs, on, w) && xs.len() == on.len() && g.way == Seq::new(
            on.len(),
            |i: int| steps_before_state(xs[i]) as nat,
        ) && g.at == w.entry_of_request@,
    ensures
        forall|b: int|
            0 <= b < on.len() && #[trigger] g.way[b] > 0 ==> g.at[b] == ways_before(g.way, b),
{
    reveal(intermediate_states_fit);
    reveal(IntermediateStates::in_order);
    assert forall|b: int| 0 <= b < on.len() && #[trigger] g.way[b] > 0 implies g.at[b]
        == ways_before(g.way, b) by {
        lemma_leavers_before(xs, g.way, b);
        assert(steps_before_state(xs[b]) > 0);
    }
}

/// **What the units say of a record that is ready, with mid-prompt states**: its batched requests
/// may go on, each request slot is taken, and the place of a batched request in the list is how
/// many before it leave such a state.
proof fn lemma_ways_ready<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    parts: Seq<InvocationPart>,
    x: ResolvedBatchedRequests,
    w: IntermediateStates,
    b: Seq<BatchedRequest>,
)
    requires
        parts.len() > 0 && h.pages().inv() && h.pages().units() is Some && states_of_older_steps(
            h.pages(),
            h.steps().step_graph().steps.len(),
        ),
        ready(h, parts, x) && x.request_slots.intermediate_states == Some(w)
            && batch_in_request_slots(
            h.pages(),
            x.requests@,
            x.request_slots.slots_and_last_steps@,
            b,
        ),
    ensures
        ({
            let (s, on) = (h.pages().stores(), x.request_slots.slots_and_last_steps@);
            let g = batched_requests_with_ways(h.pages().units()->0, x.requests@, on, w);
            &&& ways_ask(h.pages().units()->0, g, b, h.steps().step_graph().steps.len())
                && x.requests@.len() == on.len() && g.at.len() == on.len()
            &&& forall|i: int|
                0 <= i < on.len() ==> (#[trigger] on[i]).0 < s.request_slot_holders().len()
                    && s.request_slot_holders()[on[i].0 as int] is Some
            &&& forall|i: int|
                0 <= i < on.len() && #[trigger] g.way[i] > 0 ==> g.at[i] == ways_before(g.way, i)
        }),
{
    let (p, on, n) = (
        h.pages(),
        x.request_slots.slots_and_last_steps@,
        h.steps().step_graph().steps.len(),
    );
    let g = batched_requests_with_ways(p.units()->0, x.requests@, on, w);
    lemma_ready_request_slots(h, parts, x);
    lemma_firsts_new(h, parts, x);
    assert(intermediate_states_fit(p, x.requests@, on, w));
    lemma_ways_ask(p, x.requests@, on, w, b, n);
    lemma_way_places(p, x.requests@, on, w, g);
    reveal(ways_ask);
}

/// What the proof about a record's batched requests reads: the handle before it, its parts and its
/// batch.
type WaysOf<'a, O, R> = (EngineHandle<O, R>, Seq<InvocationPart<'a>>, Batch);

/// **The store's actions of a record with mid-prompt states**, for a plan whose class has
/// `requests` batched requests. `None`: the plan does not write two units for each batched request,
/// no unit is free for one of the states, or the plan does not have the store.
pub(super) fn batched_requests_of_ways<S: RequestStores, O: OpList, R: StepRule<O>>(
    own: &StoresWithHistories<S>,
    p: &RequestSlotPages,
    of_plan: (usize, u32, usize),
    x: &ResolvedBatchedRequests,
    w: &IntermediateStates,
    batch: &Batch,
    Ghost(of): Ghost<WaysOf<'_, O, R>>,
) -> (r: Option<S::Actions>)
    requires
        of.1.len() > 0 && own.right() && of.0.pages() == *p && p.inv() && ready(of.0, of.1, *x)
            && x.request_slots.intermediate_states == Some(*w) && batch_in_request_slots(
            *p,
            x.requests@,
            x.request_slots.slots_and_last_steps@,
            batch.den(),
        ) && batch.wf(),
        p.units() is Some && own.follows(state_cells(p.units()->0)) && states_of_older_steps(
            *p,
            of.0.steps().step_graph().steps.len(),
        ),
    ensures
        r matches Some(k) ==> own.drivers().takes(k) && batch_named::<S>(
            k,
            batch.den(),
            own.keeps(of_plan.0 as int),
            own.drivers().units(),
        ),
        r matches Some(k) ==> from_ways(
            *own,
            k,
            p.units()->0,
            x.request_slots.slots_and_last_steps@,
            w.entries@,
            batch.den(),
            of.0.steps().step_graph().steps.len(),
        ),
        r matches Some(k) ==> state_words_match_batch::<S>(
            k,
            own.keeps(of_plan.0 as int),
            *batch,
            p.units()->0.units() as int,
        ),
{
    hide(ready);
    let (plan, keeps, requests) = of_plan;
    if keeps != 2 {
        return None;
    }
    let ghost (h, parts, b) = (of.0, of.1, batch.den());
    let ghost (u, on, n) = (
        p.units()->0,
        x.request_slots.slots_and_last_steps@,
        h.steps().step_graph().steps.len(),
    );
    let ghost g = batched_requests_with_ways(u, x.requests@, on, *w);
    proof {
        lemma_ways_ready(h, parts, *x, *w, b);
    }
    let cuts = cuts_of(batch, requests)?;
    let ways = way_counts(x.requests.as_slice());
    let words = p.intermediate_state_words(
        x.request_slots.slots_and_last_steps.as_slice(),
        ways.as_slice(),
        cuts,
        Ghost(g),
    )?;
    let ghost said = words.said();
    proof {
        assert(cuts_said(said, b)) by {
            reveal(cuts_said);
        }
        lemma_ways_go(u, g, said, b, n);
    }
    let r = own.actions_for_request_slots(words, plan, keeps, Ghost(at_units(u, said, b, 2)));
    proof {
        if r is Some {
            reveal(from_ways);
            lemma_words_empty_or_equal::<S>(
                r->0,
                b,
                own.keeps(plan as int),
                own.drivers().units(),
                words,
            );
            assert(ways_from(*own, r->0, u, (on, w.entries@), b, n, (said, g)));
            lemma_request_slots_apart(h, parts, *x);
            assert(cuts_whole(said, *batch)) by {
                reveal(cuts_whole);
                batch.lemma_batch();
            }
            lemma_ways_owned(said, *batch, u, g, n);
            reveal(words_match_request_slots);
            reveal(state_words_match_batch);
        }
    }
    r
}

/// How many steps of each batched request come before its mid-prompt state; 0: it leaves none.
fn way_counts(xs: &[BatchedRequestNumbers]) -> (c: Vec<usize>)
    ensures
        c@.len() == xs@.len() && forall|i: int|
            0 <= i < xs@.len() ==> #[trigger] c@[i] == steps_before_state(xs@[i]),
{
    let mut c: Vec<usize> = Vec::with_capacity(xs.len());
    while c.len() < xs.len()
        invariant
            c@.len() <= xs@.len() && forall|i: int|
                0 <= i < c@.len() ==> #[trigger] c@[i] == steps_before_state(xs@[i]),
        decreases xs@.len() - c@.len(),
    {
        #[allow(clippy::manual_unwrap_or, clippy::manual_unwrap_or_default, reason = "the match is the form Verus reads")]
        let w = match xs[c.len()].steps_before_state {
            Some(w) => w,
            None => 0,
        };
        c.push(w);
    }
    c
}

} // verus!
