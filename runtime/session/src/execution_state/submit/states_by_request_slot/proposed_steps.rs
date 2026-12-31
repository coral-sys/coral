//! **A record whose batched requests leave a state after each step, since not every step may
//! count** ([`batched_requests_of_steps`]). The store is told of a unit for each step, or of one
//! for a piece of a prompt, out of the units' stock. Nothing is said of the ones that a verdict
//! takes back later. Before the launch the units show that the batched requests may go
//! ([`lemma_steps_ask`]), and after it the store holds what they hold
//! ([`lemma_steps_states_went`]).
use super::*;
use coral_runtime_execution::session::control::{
    apart_rows::PerStepStates, EngineHandle, OpList, LinkInputs,
};
use coral_runtime_table_checks::frame_names::BatchedRequest;
#[cfg(verus_keep_ghost)]
use super::ways::{from_ways, lemma_ways_states_went};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{
    apart_rows::{
        piece_said, state_behind, steps_listed, steps_may_go, units_moved,
        intermediate_state_listed, intermediate_state_has_request, intermediate_states_fit,
        BatchedRequestSlots,
    },
    rows::link_ready,
    writes::{in_turn, steps_before_request},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::request_cells::{
    states::{
        ends_between, lemma_pieces_leave_one, lemma_steps_came, lemma_steps_go, step_states_came,
        steps_are, multi_state_writes_asked, request_steps_asked, steps_said, MultiStateWrites,
        StateReadUnit,
    },
    states_stamped::lemma_steps_stamped,
    step_words::{lemma_units_read_by_request_slots, units_read_by_request_slots},
    step_count_of_first as steps_of, steps_went,
};

verus! {

/// The batched requests of `s`, each with what its request slot reads next.
pub(in crate::execution_state) open spec fn batched_requests_with_steps(
    u: RecurrentStatePool,
    s: PerStepStates,
    keeps: int,
) -> MultiStateWrites {
    MultiStateWrites {
        request_slots: s.request_slots@,
        ends: s.steps_with_state,
        pieces: s.is_prompt_piece@,
        reads: units_read_by_request_slots(u, s.request_slots@),
        keeps,
    }
}

/// The new steps of the batched requests have numbers from the end of the run on.
pub(super) proof fn lemma_firsts_new<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    parts: Seq<InvocationPart>,
    x: ResolvedBatchedRequests,
)
    requires
        ready(h, parts, x),
    ensures
        forall|i: int|
            0 <= i < x.requests@.len() ==> h.steps().step_graph().steps.len() <= (
            #[trigger] x.requests@[i]).steps.first,
{
    lemma_links_next(h.steps(), parts, x.requests@);
    reveal(batched_requests_in_request_slots);
    assert forall|i: int| 0 <= i < x.requests@.len() implies h.steps().step_graph().steps.len() <= (
    #[trigger] x.requests@[i]).steps.first by {
        lemma_first_new(h.steps(), parts, x.requests@, i);
    }
}

/// The request slots of a ready record with a state after each step are those of its batched
/// requests: no copy is in flight for one.
pub(super) proof fn lemma_request_slots_of_steps<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    parts: Seq<InvocationPart>,
    x: ResolvedBatchedRequests,
    s: PerStepStates,
)
    requires
        ready(h, parts, x) && x.request_slots.per_step_states == Some(s),
    ensures
        forall|i: int|
            0 <= i < s.request_slots@.len() ==> !h.pages().moved(
                #[trigger] s.request_slots@[i] as int,
            ),
{
    reveal(steps_listed);
    reveal(batched_requests_in_request_slots);
    reveal(steps_may_go);
    lemma_ready_request_slots(h, parts, x);
    assert forall|i: int| 0 <= i < s.request_slots@.len() implies !h.pages().moved(
        #[trigger] s.request_slots@[i] as int,
    ) by {
        assert(steps_listed(x.requests@, x.request_slots.slots_and_last_steps@, s, i));
        assert(!h.pages().moved(x.request_slots.slots_and_last_steps@[i].0 as int));
    }
}

/// **The batched requests may go on from what the units hold**, each with a state of its own for
/// every step. `bounds`: the number of the next step, and one that all of theirs are under.
proof fn lemma_steps_ask(
    p: RequestSlotPages,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    s: PerStepStates,
    b: Seq<BatchedRequest>,
    bounds: (nat, nat),
    keeps: int,
)
    requires
        p.inv() && p.stores().units() is Some && states_of_older_steps(p, bounds.0)
            && batch_in_request_slots(p, xs, on, b) && steps_may_go(p, xs, on, s),
        keeps > 1 && s.max_states_per_request == keeps && bounds.0 <= bounds.1 <= u64::MAX,
        forall|i: int|
            0 <= i < on.len() ==> (#[trigger] on[i]).0 < p.stores().request_slot_holders().len()
                && p.stores().request_slot_holders()[on[i].0 as int] is Some && p.stores().unjudged(
                on[i].0 as int,
            ) == 0 && !p.moved(on[i].0 as int),
        forall|i: int|
            0 <= i < xs.len() ==> bounds.0 <= (#[trigger] xs[i]).steps.first
                && xs[i].steps_before_state is None,
        forall|i: int, j: int|
            0 <= i < s.steps_with_state@.len() && 0 <= j < s.steps_with_state@[i].len()
                ==> #[trigger] s.steps_with_state@[i][j] < bounds.1,
    ensures
        multi_state_writes_asked(
            p.stores().units()->0,
            batched_requests_with_steps(p.stores().units()->0, s, keeps),
            b,
            bounds.0,
            bounds.1,
        ),
{
    reveal(steps_listed);
    let u = p.stores().units()->0;
    let g = batched_requests_with_steps(u, s, keeps);
    p.lemma_parts();
    p.stores().lemma_records();
    reveal(multi_state_writes_asked);
    reveal(steps_may_go);
    reveal(batch_in_request_slots);
    assert forall|i: int| 0 <= i < on.len() implies request_steps_asked(
        u,
        g,
        #[trigger] b[i],
        i,
    ) by {
        let (q, new, ends) = (on[i].0 as int, new_steps_of(xs[i].steps), s.steps_with_state@[i]);
        assert(steps_listed(xs, on, s, i));
        assert(piece_said(p, xs, on, s, i));
        assert(on[i].0 < p.stores().request_slot_holders().len());
        p.lemma_state_step(on[i].0 as int);
        assert(u.prior_step(q) is Some == (p.chain(q).len() > 0));
        assert(steps_are(b[i], u.prior_step(q), ends, keeps)) by {
            reveal(steps_are);
            lemma_batch_row(p, xs, on, b, i);
            assert(b[i].chain == p.chain(q) + new);
            let n = xs[i].steps.count as int;
            assert(new.len() == n && b[i].count == n);
            assert forall|j: int| 0 <= j < ends.len() implies b[i].chain[b[i].chain.len()
                - b[i].count + if s.is_prompt_piece@[i] {
                b[i].count - 1
            } else {
                j
            }] == StepId(#[trigger] ends[j] as nat) by {
                let at = state_behind(s.is_prompt_piece@[i], n, j);
                assert(b[i].chain[p.chain(q).len() + at] == new[at]);
            }
        }
    }
    assert(ends_between(g, bounds.0, bounds.1)) by {
        reveal(ends_between);
        assert forall|i: int, j: int|
            0 <= i < g.request_slots.len() && 0 <= j < g.ends@[i].len() implies bounds.0
            <= #[trigger] g.ends@[i][j] < bounds.1 by {
            assert(steps_listed(xs, on, s, i));
            // It runs a step, so the last one, after which a piece leaves its state, is no earlier
            // than the first.
            lemma_batch_row(p, xs, on, b, i);
            assert(bounds.0 <= xs[i].steps.first && 0 < xs[i].steps.count);
        }
    }
}

/// **The store's actions `actions` go on from what the units `u` hold, with a state for each step
/// of `s`**: `from_units` for such a record.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn from_steps<S: RequestStores>(
    own: StoresWithHistories<S>,
    actions: S::Actions,
    u: RecurrentStatePool,
    s: PerStepStates,
    b: Seq<BatchedRequest>,
    n: nat,
) -> bool {
    exists|w: (SpecUnitWords, int)| #[trigger] steps_from(own, actions, u, s, b, n, w)
}

/// `from_steps` with the words `w.0`, `w.1` for each batched request.
pub(in crate::execution_state) open spec fn steps_from<S: RequestStores>(
    own: StoresWithHistories<S>,
    actions: S::Actions,
    u: RecurrentStatePool,
    s: PerStepStates,
    b: Seq<BatchedRequest>,
    n: nat,
    w: (SpecUnitWords, int),
) -> bool {
    let (said, keeps) = w;
    &&& multi_state_writes_asked(u, batched_requests_with_steps(u, s, keeps), b, n, u64::MAX as nat)
        && steps_said(said, u, batched_requests_with_steps(u, s, keeps)) && words_empty_or_equal::<
        S,
    >(actions, said)
    &&& own.made_from_request_slots(actions, state_cells(u), at_units(u, said, b, keeps).after)
}

/// **After the launch the store holds what the units hold**, once it took the rows
/// (`lemma_states_went` for such a record).
pub(in crate::execution_state) proof fn lemma_steps_states_went<S: RequestStores>(
    stores: (StoresWithHistories<S>, StoresWithHistories<S>),
    actions: S::Actions,
    units: (RecurrentStatePool, RecurrentStatePool),
    s: PerStepStates,
    b: Seq<BatchedRequest>,
    bounds: (nat, nat),
    sent: (u64, Seq<StateReadUnit>),
)
    requires
        from_steps(stores.0, actions, units.0, s, b, bounds.0) && bounds.0 <= bounds.1,
        forall|x: CellContents, y: CellContents| #[trigger]
            stores.0.made_from_request_slots(actions, x, y) ==> stores.1.follows(y),
        sent.1.len() == s.request_slots@.len() && steps_went(
            units.0,
            units.1,
            s.request_slots@,
            s.steps_with_state,
            sent.1,
            sent.0,
        ) && step_states_came(units.0, units.1, s.request_slots@, s.request_slots@.len() as int),
        forall|i: int, j: int|
            0 <= i < s.steps_with_state@.len() && 0 <= j < s.steps_with_state@[i].len()
                ==> #[trigger] s.steps_with_state@[i][j] < bounds.1,
    ensures
        stores.1.follows(state_cells(units.1)) && states_below(units.1, bounds.1),
        record_stamped::<S>(Some(actions), units.1, sent.0 as nat) && stamps_rise(units.0, units.1)
            && units.1.units() == units.0.units(),
{
    let ((own, after), (was, now), (record, reads)) = (stores, units, sent);
    reveal(from_steps);
    let w = choose|w: (SpecUnitWords, int)| #[trigger]
        steps_from(own, actions, was, s, b, bounds.0, w);
    let (said, keeps) = w;
    let g = batched_requests_with_steps(was, s, keeps);
    // The numbers of steps end where the kernels' words do.
    let m = if bounds.1 <= u64::MAX {
        bounds.1
    } else {
        u64::MAX as nat
    };
    assert(multi_state_writes_asked(was, g, b, bounds.0, m) && was.inv()) by {
        reveal(multi_state_writes_asked);
        reveal(ends_between);
    }
    assert(reads == g.reads) by {
        assert forall|i: int| 0 <= i < s.request_slots@.len() implies was.is_allocated(
            (#[trigger] s.request_slots@[i]) as int,
        ) by {
            reveal(multi_state_writes_asked);
            assert(request_steps_asked(was, g, b[i], i));
        }
        lemma_units_read_by_request_slots(
            was,
            now,
            s.request_slots@,
            s.steps_with_state,
            reads,
            record,
        );
    }
    lemma_steps_came((was, now), g, said, b, (bounds.0, m), record);
    assert(g.keeps > 0) by {
        reveal(multi_state_writes_asked);
    }
    lemma_pieces_leave_one(was, g, b, (bounds.0, m));
    lemma_steps_stamped((was, now), g, said, reads, record);
    lemma_record_stamped::<S>(actions, said, now, record as nat);
    assert(states_below(now, bounds.1)) by {
        reveal(states_below);
    }
    after.lemma_follows(at_units(was, said, b, keeps).after, state_cells(now));
}

/// What the units' words ask of the batched requests of `s`: each request slot is taken, each step
/// has its place, and the stock has a unit for each.
proof fn lemma_rows_there(
    p: RequestSlotPages,
    xs: Seq<BatchedRequestNumbers>,
    on: Seq<(usize, u64)>,
    s: PerStepStates,
    keeps: int,
)
    requires
        steps_may_go(p, xs, on, s) && p.stores().units() is Some && s.max_states_per_request
            == keeps && keeps > 0,
        forall|i: int|
            0 <= i < on.len() ==> (#[trigger] on[i]).0 < p.stores().request_slot_holders().len()
                && p.stores().request_slot_holders()[on[i].0 as int] is Some,
    ensures
        s.steps_with_state@.len() == s.request_slots@.len() && s.is_prompt_piece@.len()
            == s.request_slots@.len() && steps_of(s.steps_with_state, s.request_slots@.len() as int)
            <= p.stores().units()->0.free_unit_count(),
        forall|i: int|
            0 <= i < s.request_slots@.len() ==> (#[trigger] s.request_slots@[i])
                < p.stores().request_slot_holders().len()
                && p.stores().request_slot_holders()[s.request_slots@[i] as int] is Some,
        forall|i: int|
            0 <= i < s.request_slots@.len() ==> (#[trigger] s.steps_with_state@[i]).len() <= keeps,
        forall|i: int|
            0 <= i < s.request_slots@.len() && #[trigger] s.is_prompt_piece@[i]
                ==> s.steps_with_state@[i].len() == 1,
{
    reveal(steps_listed);
    reveal(steps_may_go);
    assert forall|i: int| 0 <= i < s.request_slots@.len() implies (#[trigger] s.request_slots@[i])
        < p.stores().request_slot_holders().len()
        && p.stores().request_slot_holders()[s.request_slots@[i] as int] is Some by {
        assert(steps_listed(xs, on, s, i));
        assert(on[i].0 < p.stores().request_slot_holders().len());
    }
    assert forall|i: int| 0 <= i < s.request_slots@.len() implies (
    #[trigger] s.steps_with_state@[i]).len() <= keeps by {
        assert(steps_listed(xs, on, s, i));
    }
    assert forall|i: int|
        0 <= i < s.request_slots@.len()
            && #[trigger] s.is_prompt_piece@[i] implies s.steps_with_state@[i].len() == 1 by {
        assert(steps_listed(xs, on, s, i));
    }
}

/// **Whether each step of the record's batched requests leaves a state of its own**: the request
/// slots' units have the states, and the plan writes several for each batched request (`keeps`).
/// This includes a batched request of which every step counts: the kernels of such a plan let none
/// write where one of the record starts from, its own state included, so every one gets a unit out
/// of the stock for each step.
pub(in crate::execution_state) fn keeps_state_per_step<O: OpList, R: StepRule<O>>(
    h: &EngineHandle<O, R>,
    keeps: Option<u32>,
) -> bool {
    match keeps {
        Some(k) => k > 1 && h.pages_ref().keeps_states(),
        None => false,
    }
}

/// Whether some batched request feeds tokens of which not every one may count.
pub(in crate::execution_state) fn has_proposed_tokens(parts: &[InvocationPart<'_>]) -> bool {
    let mut i: usize = 0;
    while i < parts.len()
        invariant
            i <= parts@.len(),
        decreases parts@.len() - i,
    {
        if let LinkInputs::Fed { token_count: tokens, .. } = &parts[i].link.take {
            if *tokens > 1 {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// What the proof about a record's batched requests reads: the handle before it, its parts and its
/// batch.
type StepsOf<'a, O, R> = (EngineHandle<O, R>, Seq<InvocationPart<'a>>, Seq<BatchedRequest>);

/// Whether the plan keeps a state for each step, at least two of them, and the units of `s` were
/// listed for just as many places a request.
fn keeps_each_step(keeps: u32, s: &PerStepStates) -> (b: bool)
    ensures
        b == (keeps >= 2 && s.max_states_per_request == keeps),
{
    keeps >= 2 && s.max_states_per_request == keeps as usize
}

/// **The store's actions of a record with a state for each step**, for a plan that writes `keeps`
/// units for each batched request. A piece of a prompt, which may have more steps than that, gets
/// one. If the plan takes no pieces, the check of the record's block refuses it (`batch_stated`).
/// `None`: the plan keeps the state after the last step alone, the batched requests were looked up
/// for another number of units, or the plan does not have the store.
pub(super) fn batched_requests_of_steps<S: RequestStores, O: OpList, R: StepRule<O>>(
    own: &StoresWithHistories<S>,
    p: &RequestSlotPages,
    plan: usize,
    keeps: u32,
    x: &ResolvedBatchedRequests,
    s: &PerStepStates,
    Ghost(of): Ghost<StepsOf<'_, O, R>>,
) -> (r: Option<S::Actions>)
    requires
        of.1.len() > 0 && own.right() && of.0.pages() == *p && p.inv() && ready(of.0, of.1, *x)
            && x.request_slots.per_step_states == Some(*s) && batch_in_request_slots(
            *p,
            x.requests@,
            x.request_slots.slots_and_last_steps@,
            of.2,
        ),
        p.stores().units() is Some && own.follows(state_cells(p.stores().units()->0))
            && states_of_older_steps(*p, of.0.steps().step_graph().steps.len()),
    ensures
        r matches Some(k) ==> own.drivers().takes(k) && batch_named::<S>(
            k,
            of.2,
            own.keeps(plan as int),
            own.drivers().units(),
        ),
        r matches Some(k) ==> from_steps(
            *own,
            k,
            p.stores().units()->0,
            *s,
            of.2,
            of.0.steps().step_graph().steps.len(),
        ),
{
    let ghost (h, parts, b) = of;
    if !keeps_each_step(keeps, s) {
        return None;
    }
    let ghost (u, on, n) = (
        p.stores().units()->0,
        x.request_slots.slots_and_last_steps@,
        h.steps().step_graph().steps.len(),
    );
    proof {
        lemma_ready_request_slots(h, parts, *x);
        lemma_firsts_new(h, parts, *x);
        lemma_ends_number(h, parts, *x, *s);
        assert forall|i: int| 0 <= i < x.requests@.len() implies n <= (
        #[trigger] x.requests@[i]).steps.first && x.requests@[i].steps_before_state is None by {
            reveal(no_intermediate_states);
        }
        lemma_steps_ask(*p, x.requests@, on, *s, b, (n, u64::MAX as nat), keeps as int);
        lemma_rows_there(*p, x.requests@, on, *s, keeps as int);
    }
    let words = p.step_words(
        s.request_slots.as_slice(),
        (&s.steps_with_state, s.is_prompt_piece.as_slice()),
        keeps as usize,
    );
    let ghost said = words.said();
    proof {
        lemma_steps_go(
            u,
            batched_requests_with_steps(u, *s, keeps as int),
            said,
            b,
            (n, u64::MAX as nat),
        );
    }
    let r = own.actions_for_request_slots(
        words,
        plan,
        keeps,
        Ghost(at_units(u, said, b, keeps as int)),
    );
    proof {
        if r is Some {
            reveal(from_steps);
            lemma_words_empty_or_equal::<S>(
                r->0,
                b,
                own.keeps(plan as int),
                own.drivers().units(),
                words,
            );
            assert(steps_from(*own, r->0, u, *s, b, n, (said, keeps as int)));
        }
    }
    r
}

/// The steps of `s` have numbers that a word of the kernels takes, with one to spare, and the run
/// has fewer steps than there are.
proof fn lemma_ends_number<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    parts: Seq<InvocationPart>,
    x: ResolvedBatchedRequests,
    s: PerStepStates,
)
    requires
        parts.len() > 0 && ready(h, parts, x) && x.request_slots.per_step_states == Some(s),
    ensures
        forall|i: int, j: int|
            0 <= i < s.steps_with_state@.len() && 0 <= j < s.steps_with_state@[i].len()
                ==> #[trigger] s.steps_with_state@[i][j] < u64::MAX,
        h.steps().step_graph().steps.len() <= u64::MAX,
{
    reveal(steps_listed);
    let (p, d, xs, on) = (h.pages(), h.steps(), x.requests@, x.request_slots.slots_and_last_steps@);
    lemma_links_next(d, parts, xs);
    reveal(links_next);
    reveal(batched_requests_in_request_slots);
    reveal(steps_may_go);
    lemma_first_new(d, parts, xs, 0);
    assert(xs[0].steps.first + xs[0].steps.count <= usize::MAX && link_ready(d, parts[0].link));
    assert forall|i: int, j: int|
        0 <= i < s.steps_with_state@.len() && 0 <= j
            < s.steps_with_state@[i].len() implies #[trigger] s.steps_with_state@[i][j]
        < u64::MAX by {
        assert(link_ready(d, parts[i].link));
        assert(steps_listed(xs, on, s, i));
        assert(batched_request_in_request_slot(
            p,
            d,
            parts[i],
            xs[i],
            on[i],
            x.request_slots.counts@[i],
        ));
        lemma_link_next(d, parts, xs, i);
        lemma_next_lines(d, parts[i].link, xs[i].steps.first as int, xs[i].steps);
    }
}

// ---------------------------------------------------------------- Each kind of rows
/// **The store's actions go on from what the units hold, as the record `at` says**: with each
/// batched request's last state alone, or one for each step, or the last one and a mid-prompt
/// state.
pub(in crate::execution_state) open spec fn from_request_slots<S: RequestStores>(
    own: StoresWithHistories<S>,
    actions: S::Actions,
    u: RecurrentStatePool,
    at: BatchedRequestSlots,
    b: Seq<BatchedRequest>,
    n: nat,
) -> bool {
    // A record without a state touches no store, so nothing is asked of its actions.
    at.without_state || {
        match (at.per_step_states, at.intermediate_states) {
            (Some(s), _) => from_steps(own, actions, u, s, b, n),
            (None, Some(w)) => from_ways(
                own,
                actions,
                u,
                at.slots_and_last_steps@,
                w.entries@,
                b,
                n,
            ),
            (None, None) => from_units(own, actions, u, at.slots_and_last_steps@, b, n),
        }
    }
}

/// The steps of the record have numbers under `m`.
pub(in crate::execution_state) open spec fn numbers_under(at: BatchedRequestSlots, m: nat) -> bool {
    &&& forall|i: int|
        0 <= i < at.slots_and_last_steps@.len() ==> (#[trigger] at.slots_and_last_steps@[i]).1 < m
    &&& at.per_step_states matches Some(s) ==> forall|i: int, j: int|
        0 <= i < s.steps_with_state@.len() && 0 <= j < s.steps_with_state@[i].len()
            ==> #[trigger] s.steps_with_state@[i][j] < m
    &&& at.intermediate_states matches Some(w) ==> forall|i: int|
        0 <= i < w.entries@.len() ==> (#[trigger] w.entries@[i]).1 < m
}

/// Batched request `i` ends no later than `k`, which is the same one or comes after it.
proof fn lemma_ends_in_turn(xs: Seq<BatchedRequestNumbers>, n0: int, i: int, k: int)
    requires
        in_turn(xs, n0) && 0 <= i <= k < xs.len(),
    ensures
        xs[i].steps.first + xs[i].steps.count <= xs[k].steps.first + xs[k].steps.count,
    decreases k - i,
{
    if i < k {
        lemma_ends_in_turn(xs, n0, i, k - 1);
        assert(xs[k].steps.first == xs[k - 1].steps.first + xs[k - 1].steps.count);
    }
}

/// The steps of a record that is ready have numbers under that of the next step after the record.
pub(in crate::execution_state) proof fn lemma_numbers_under<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    parts: Seq<InvocationPart>,
    x: ResolvedBatchedRequests,
)
    requires
        parts.len() > 0 && ready(h, parts, x),
    ensures
        steps_before_request(
            x.requests@,
            h.steps().step_graph().steps.len() as int,
            x.requests@.len() as int,
        ) >= 0,
        numbers_under(
            x.request_slots,
            (h.steps().step_graph().steps.len() + steps_before_request(
                x.requests@,
                h.steps().step_graph().steps.len() as int,
                x.requests@.len() as int,
            )) as nat,
        ),
{
    reveal(steps_listed);
    let (p, d, xs, on) = (h.pages(), h.steps(), x.requests@, x.request_slots.slots_and_last_steps@);
    let (n, k) = (d.step_graph().steps.len() as int, xs.len() - 1);
    lemma_links_next(d, parts, xs);
    reveal(links_next);
    reveal(batched_requests_in_request_slots);
    reveal(steps_may_go);
    let m = xs[k].steps.first + xs[k].steps.count;
    lemma_ends_in_turn(xs, n, 0, k);
    assert forall|i: int| 0 <= i < on.len() implies (#[trigger] on[i]).1 < m by {
        assert(batched_request_in_request_slot(
            p,
            d,
            parts[i],
            xs[i],
            on[i],
            x.request_slots.counts@[i],
        ));
        lemma_ends_in_turn(xs, n, i, k);
    }
    if let Some(s) = x.request_slots.per_step_states {
        assert forall|i: int, j: int|
            0 <= i < s.steps_with_state@.len() && 0 <= j
                < s.steps_with_state@[i].len() implies #[trigger] s.steps_with_state@[i][j] < m by {
            assert(steps_listed(xs, on, s, i));
            lemma_ends_in_turn(xs, n, i, k);
        }
    }
    if let Some(w) = x.request_slots.intermediate_states {
        reveal(intermediate_states_fit);
        assert forall|j: int| 0 <= j < w.entries@.len() implies (#[trigger] w.entries@[j]).1
            < m by {
            assert(intermediate_state_has_request(xs, w, j));
            let i = w.request_of_entry@[j];
            assert(intermediate_state_listed(xs, on, w, i));
            lemma_ends_in_turn(xs, n, i, k);
        }
    }
}

/// **After the launch the store holds what the units hold**, for either kind of record, by what the
/// handle says of the units (`units_moved`).
pub(in crate::execution_state) proof fn lemma_record_states_went<S: RequestStores>(
    stores: (StoresWithHistories<S>, StoresWithHistories<S>),
    actions: S::Actions,
    units: (RecurrentStatePool, RecurrentStatePool),
    at: BatchedRequestSlots,
    b: Seq<BatchedRequest>,
    bounds: (nat, nat),
    record: u64,
)
    requires
        from_request_slots(stores.0, actions, units.0, at, b, bounds.0) && bounds.0 <= bounds.1
            && numbers_under(at, bounds.1) && !at.without_state,
        forall|x: CellContents, y: CellContents| #[trigger]
            stores.0.made_from_request_slots(actions, x, y) ==> stores.1.follows(y),
        units_moved(units.0, units.1, at, record),
    ensures
        stores.1.follows(state_cells(units.1)) && states_below(units.1, bounds.1),
        record_stamped::<S>(Some(actions), units.1, record as nat) && stamps_rise(units.0, units.1)
            && units.1.units() == units.0.units(),
{
    reveal(units_moved);
    let (was, now) = units;
    match (at.per_step_states, at.intermediate_states) {
        (Some(s), _) => {
            let reads = choose|reads: Seq<StateReadUnit>|
                reads.len() == s.request_slots@.len() && (#[trigger] steps_went(
                    was,
                    now,
                    s.request_slots@,
                    s.steps_with_state,
                    reads,
                    record,
                )) && step_states_came(was, now, s.request_slots@, s.request_slots@.len() as int);
            lemma_steps_states_went(stores, actions, units, s, b, bounds, (record, reads));
        },
        (None, Some(w)) => lemma_ways_states_went(
            stores,
            actions,
            units,
            (at.slots_and_last_steps@, w.entries@),
            b,
            bounds,
            record,
        ),
        (None, None) => {
            let words = choose|words: Seq<UnitWords>| #[trigger]
                units_went(
                    was,
                    now,
                    at.slots_and_last_steps@,
                    at.slots_and_last_steps@.len() as int,
                    words,
                    record,
                ) && states_came(was, now, at.slots_and_last_steps@, words);
            lemma_states_went(
                stores,
                actions,
                units,
                at.slots_and_last_steps@,
                b,
                bounds,
                (record, words),
            );
        },
    }
}

} // verus!
