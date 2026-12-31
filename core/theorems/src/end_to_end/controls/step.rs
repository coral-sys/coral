//! Controls of what the claim asks of the trace's own steps (`outputs_owned`, `steps_in_graph`,
//! `table_asked` of the whole table): the wrong servers that each refuses, and an honest one where
//! no request has an output yet.
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::is_pad;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{entry_asked, later_run, table_asked};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{at_output_stage, outputs_owned, stages_apart, steps_in_graph};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
use coral_spec::execution::session::SessionTrace;
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqSpec, RequestMap};
use vstd::prelude::*;

verus! {

/// Control: **the server drops request `q` from the table after its first output step `s`**, before
/// its client is given a word. `m` is the honest table.
proof fn control_request_dropped(t: SessionTrace, m: RequestMap, k: int, q: ReqId, s: StepId)
    requires
        t.table == m.remove(q),
        forall|p: ReqId| #[trigger] m.contains_key(p) && m[p].own.contains(s) ==> p == q,
        t.opened.rules.contains_key(k) && s.0 < t.step_graph.steps.len() && at_output_stage(
            t,
            t.opened.rules[k].links,
            s,
        ),
    ensures
        !outputs_owned(t) && !release_claim(t),
{
    reveal(release_claim);
    reveal(outputs_owned);
    if outputs_owned(t) {
        let p = choose|p: ReqId| #[trigger] t.table.contains_key(p) && t.table[p].own.contains(s);
        assert(m.contains_key(p) && m[p].own.contains(s));
    }
}

/// Control: **request `q` stays in the table, and its later step `s` is not entered as its own**:
/// the table as it was before the step.
proof fn control_step_not_entered(t: SessionTrace, k: int, q: ReqId, s: StepId)
    requires
        t.table.contains_key(q) && t.table[q].own.contains(StepId(t.table[q].first_out)),
        forall|p: ReqId| #[trigger] t.table.contains_key(p) ==> !t.table[p].own.contains(s),
        t.opened.rules.contains_key(k) && s.0 < t.step_graph.steps.len() && at_output_stage(
            t,
            t.opened.rules[k].links,
            s,
        ),
    ensures
        !outputs_owned(t) && !release_claim(t),
{
    reveal(release_claim);
    reveal(outputs_owned);
}

/// Control: **a rule whose input stage is one of its output stages** is refused, whatever the table
/// holds.
proof fn control_one_stage(t: SessionTrace, k: int)
    requires
        t.opened.rules.contains_key(k) && !stages_apart(t.opened.rules[k].links),
    ensures
        !outputs_owned(t) && !release_claim(t),
{
    reveal(release_claim);
    reveal(outputs_owned);
}

/// The honest server where nobody has an output step yet: the load and input steps alone, and an
/// empty table.
proof fn lemma_none_begun_owned(t: SessionTrace)
    requires
        t.table == Map::<ReqId, ReqSpec>::empty(),
        forall|k: int| #[trigger]
            t.opened.rules.contains_key(k) ==> {
                let l = t.opened.rules[k].links;
                &&& stages_apart(l) && l.load_stage != l.first_stage && l.load_stage != l.stage
                &&& forall|i: int|
                    0 <= i < t.step_graph.steps.len() ==> (#[trigger] t.step_graph.steps[i]).stage
                        == l.load_stage || t.step_graph.steps[i].stage == l.input_stage
            },
    ensures
        outputs_owned(t),
{
    reveal(outputs_owned);
}

/// Control: **the graph is one step short**: invocation `k` lists step `s`, and the graph that the
/// server shows ends before it.
proof fn control_graph_short(t: SessionTrace, k: int, s: StepId)
    requires
        0 <= k < t.submitted_invocations.len() && t.submitted_invocations[k].steps.contains(s)
            && s.0 == t.step_graph.steps.len(),
    ensures
        !steps_in_graph(t) && !release_claim(t),
{
    reveal(release_claim);
    reveal(steps_in_graph);
}

/// Control: **the graph has a step that no invocation lists**.
proof fn control_step_without_invocation(t: SessionTrace, s: StepId)
    requires
        s.0 < t.step_graph.steps.len() && !is_pad(optimized_graph(t.opened.d), t.step_graph, s),
        forall|k: int|
            0 <= k < t.submitted_invocations.len()
                ==> !#[trigger] t.submitted_invocations[k].steps.contains(s),
    ensures
        !steps_in_graph(t) && !release_claim(t),
{
    reveal(release_claim);
    reveal(steps_in_graph);
}

/// Control: **a made-up request answers for every output step**: nobody asked it, it is no later
/// run of one that somebody asked, and it begins after the last collected invocation, where no
/// other line of the claim looks. The claim asks of the whole table who asked it.
proof fn control_made_up_request(t: SessionTrace, q: ReqId)
    requires
        t.table.contains_key(q) && !t.asked.contains_key(q) && forall|a: ReqId, k: int|
            !#[trigger] later_run(t, a, k, q),
        t.table[q].first_out >= t.step_graph.steps.len() && t.table[q].own == ISet::<
            StepId,
        >::full(),
    ensures
        !release_claim(t),
{
    reveal(release_claim);
    reveal(table_asked);
    reveal(entry_asked);
}

/// Control: **a request that was asked, and began after step `s`, answers for `s`**: each request
/// that has `s` as its own began later.
proof fn control_owner_began_later(t: SessionTrace, k: int, s: StepId)
    requires
        t.opened.rules.contains_key(k) && s.0 < t.step_graph.steps.len() && at_output_stage(
            t,
            t.opened.rules[k].links,
            s,
        ),
        forall|p: ReqId| #[trigger]
            t.table.contains_key(p) && t.table[p].own.contains(s) ==> t.table[p].first_out > s.0,
    ensures
        !outputs_owned(t) && !release_claim(t),
{
    reveal(release_claim);
    reveal(outputs_owned);
}

/// Control: **two invocations list one step**.
proof fn control_step_in_two_invocations(t: SessionTrace, k: int, k2: int, s: StepId)
    requires
        0 <= k < k2 < t.submitted_invocations.len() && t.submitted_invocations[k].steps.contains(s)
            && t.submitted_invocations[k2].steps.contains(s),
    ensures
        !steps_in_graph(t) && !release_claim(t),
{
    reveal(release_claim);
    reveal(steps_in_graph);
}

} // verus!
