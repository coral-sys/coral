//! **What the release claim gives a reader who has nothing else**: any trace `t` with
//! `release_claim(t)`, by the core's public text alone. Whose each step is, for a step of the graph
//! and for one that a record lists; that by the graph no request reads another's values; that two
//! clients' words come from different steps; and that a word which a client was told has its value
//! in one valuation of the graph.
#[cfg(verus_keep_ghost)]
use coral_theorems::serving::segments::{lemma_given_at, lemma_segment_at};
#[cfg(verus_keep_ghost)]
use coral_theorems::serving::client_output_values::{
    lemma_release_client_output_values_ok, client_output_valued,
};
use coral_spec::model::eval::Env;
use coral_spec::model::graph::{GraphNodeId, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::aux_input_step;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::is_pad;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{
    emitted_once, at_output_stage, outputs_owned, owned_once, run_of, steps_in_graph,
    execution_assumptions,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    entry_asked, later_run, resumption_ids_unique_and_fresh, reads_own, rule_run,
    request_id_of_attempt, runs_after, segment_ok, segments_ok, table_asked,
    client_output_valid_in_trace, client_output_valid, output_tokens_in_order,
};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{release_claim, run_serves};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::{giving_steps, segment_of};
use coral_spec::serving::session::Segment;
use coral_spec::execution::session::SessionTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    chain_of, load_step, local_ok, q_value, read_path, request_dependencies_and_leaves_valid,
    served_step_context,
};
use coral_spec::serving::request::{ReqId, Served};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::kernel_assumption;
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// **Each step of a claimed trace that gave an output has an owner who asked**, by the claim alone:
/// `s` is a step of the graph at an output stage of rule `k`, and its owner is a request that some
/// client asked, or a later run of one, and that began no later.
pub proof fn output_has_owner(t: SessionTrace, k: int, s: StepId) -> (q: ReqId)
    requires
        release_claim(t),
        t.opened.rules.contains_key(k) && s.0 < t.step_graph.steps.len() && at_output_stage(
            t,
            t.opened.rules[k].links,
            s,
        ),
    ensures
        t.table.contains_key(q) && t.table[q].own.contains(s) && t.table[q].first_out <= s.0,
        entry_asked(t, t.table, q),
{
    reveal(release_claim);
    reveal(outputs_owned);
    reveal(table_asked);
    choose|q: ReqId| #[trigger]
        t.table.contains_key(q) && t.table[q].first_out <= s.0 && t.table[q].own.contains(s)
}

/// **A made-up request in the table is refused**, by the claim alone: `q` is one that no client
/// asked and no later run of one, entered as the owner of every step and as one that began after
/// them all, so that no line about the collected records sees it.
pub proof fn made_up_request_refused(t: SessionTrace, q: ReqId)
    requires
        t.table.contains_key(q) && !t.asked.contains_key(q) && forall|a: ReqId, k: int|
            !#[trigger] later_run(t, a, k, q),
        t.table[q].first_out == t.step_graph.steps.len() && t.table[q].own == ISet::<
            StepId,
        >::full(),
    ensures
        !release_claim(t),
{
    reveal(release_claim);
    reveal(table_asked);
    reveal(entry_asked);
}

/// **Each step that a record lists has an owner, if it is at an output stage**: the graph has it,
/// so the claim speaks of it.
pub proof fn listed_has_owner(t: SessionTrace, k: int, n: int, s: StepId) -> (q: ReqId)
    requires
        release_claim(t),
        0 <= n < t.submitted_invocations.len() && t.submitted_invocations[n].steps.contains(s),
        t.opened.rules.contains_key(k) && at_output_stage(t, t.opened.rules[k].links, s),
    ensures
        t.table.contains_key(q) && t.table[q].own.contains(s) && entry_asked(t, t.table, q),
{
    assert(s.0 < t.step_graph.steps.len()) by {
        reveal(release_claim);
        reveal(steps_in_graph);
    }
    output_has_owner(t, k, s)
}

/// Client `q` was told the words of the outputs `x.1` of its segments `x.0`, by the rule that it
/// named: what the claim says of it.
pub open spec fn client_output_from(
    t: SessionTrace,
    w: Served,
    q: ReqId,
    x: (Seq<Segment>, Seq<TensorDataV>),
) -> bool {
    let k = t.asked[q].rule.0 as int;
    &&& t.asked.contains_key(q) && t.opened.rules.contains_key(k)
    &&& segments_ok(rule_run(t, w, k), t.opened.rules[k], q, runs_after(t, q), x.0, x.1)
        && output_tokens_in_order(t.client_outputs[q], x.1)
}

/// **Two clients' words come from different steps**, by the claim alone and on no condition: `q1`
/// and `q2` each got a chunk, and the steps that gave their words have none in common. And no
/// output is there twice (`emitted_once`): so a server that has the claim cannot give many clients
/// the words of one step.
pub proof fn clients_share_no_step(t: SessionTrace, w: Served, q1: ReqId, q2: ReqId) -> (x: (
    (Seq<Segment>, Seq<TensorDataV>),
    (Seq<Segment>, Seq<TensorDataV>),
))
    requires
        release_claim(t) && run_of(t, w) && q1 != q2,
        t.client_outputs.contains_key(q1) && t.client_outputs[q1].chunks.len() > 0
            && t.client_outputs.contains_key(q2) && t.client_outputs[q2].chunks.len() > 0,
    ensures
        client_output_from(t, w, q1, x.0) && client_output_from(t, w, q2, x.1),
        forall|s: StepId| #[trigger]
            giving_steps(x.0.0).contains(s) ==> !giving_steps(x.1.0).contains(s),
        emitted_once(t.emitted),
{
    let (a, b) = (client_output_segments(t, w, q1), client_output_segments(t, w, q2));
    assert forall|s: StepId| #[trigger] giving_steps(a.0).contains(s) implies !giving_steps(
        b.0,
    ).contains(s) by {
        if giving_steps(b.0).contains(s) {
            let (r1, r2) = (lemma_owner(t, w, q1, a, s), lemma_owner(t, w, q2, b, s));
            reveal(release_claim);
            assert(t.table[r1.0].own.contains(s) && t.table[r2.0].own.contains(s));
            assert(r1.0 == r2.0) by {
                reveal(owned_once);
            }
            // One number of the table is a run of one request.
            assert(q1 == q2) by {
                reveal(resumption_ids_unique_and_fresh);
                if r1.1 > 0 {
                    assert(later_run(t, q1, r1.1 - 1, r1.0));
                }
                if r2.1 > 0 {
                    assert(later_run(t, q2, r2.1 - 1, r2.0));
                }
            }
        }
    }
    reveal(release_claim);
    (a, b)
}

/// The segments that client `q`'s words come from.
proof fn client_output_segments(t: SessionTrace, w: Served, q: ReqId) -> (x: (
    Seq<Segment>,
    Seq<TensorDataV>,
))
    requires
        release_claim(t) && run_of(t, w) && t.client_outputs.contains_key(q)
            && t.client_outputs[q].chunks.len() > 0,
    ensures
        client_output_from(t, w, q, x),
{
    reveal(release_claim);
    assert(run_serves(t, w));
    reveal(run_serves);
    assert(client_output_valid_in_trace(t, w, q));
    reveal(client_output_valid);
    let k = t.asked[q].rule.0 as int;
    let (c, rule) = (rule_run(t, w, k), t.opened.rules[k]);
    choose|segs: Seq<Segment>, outs: Seq<TensorDataV>| #[trigger]
        segments_ok(c, rule, q, runs_after(t, q), segs, outs) && output_tokens_in_order(
            t.client_outputs[q],
            outs,
        ) && (rule.cut)(c.m[q].input, t.client_outputs[q], outs)
}

/// The step `s` gave one of client `q`'s outputs: it is the own step of the run `r.1` of its text,
/// which stands in the table under the number `r.0`.
proof fn lemma_owner(
    t: SessionTrace,
    w: Served,
    q: ReqId,
    x: (Seq<Segment>, Seq<TensorDataV>),
    s: StepId,
) -> (r: (ReqId, nat))
    requires
        run_of(t, w) && client_output_from(t, w, q, x) && giving_steps(x.0).contains(s),
    ensures
        t.table.contains_key(r.0) && t.table[r.0].own.contains(s),
        r.0 == request_id_of_attempt(q, runs_after(t, q), r.1) && r.1 <= runs_after(t, q).len(),
{
    let k = t.asked[q].rule.0 as int;
    let (c, rule, again) = (rule_run(t, w, k), t.opened.rules[k], runs_after(t, q));
    assert(w.m == t.table) by {
        reveal(run_of);
    }
    let i = choose|i: int| 0 <= i < giving_steps(x.0).len() && giving_steps(x.0)[i] == s;
    assert(giving_steps(x.0).len() == x.1.len()) by {
        reveal(segments_ok);
    }
    let at = lemma_segment_at(c, rule, q, again, x.0, x.1, i as nat);
    let p = lemma_given_at(c, rule, q, again, x.0, x.1, i as nat);
    assert(x.0[at].run <= again.len()) by {
        reveal(segment_ok);
    }
    (p, x.0[at].run)
}

/// **Every clean word of a client's output has its value in one valuation of the graph**, under the
/// claim's two conditions: the output of `q` is `t.client_outputs[q]`.
pub proof fn client_output_has_value(t: SessionTrace, w: Served, q: ReqId) -> (env: Env)
    requires
        release_claim(t) && run_of(t, w) && t.client_outputs.contains_key(q),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r),
    ensures
        ({
            let k = t.asked[q].rule.0 as int;
            t.asked.contains_key(q) && t.opened.rules.contains_key(k) && client_output_valued(
                rule_run(t, w, k),
                t.opened.rules[k],
                env,
                runs_after(t, q),
                q,
                t.client_outputs[q],
            )
        }),
{
    lemma_release_client_output_values_ok(t, w)
}

/// `p` is a path of reads in the graph, in the run up to the last collected record, that starts at
/// an own step of request `q` of rule `k`.
pub open spec fn read_path_from_request(
    t: SessionTrace,
    w: Served,
    k: int,
    q: ReqId,
    p: Seq<ValueId>,
) -> bool {
    let c = rule_run(t, w, k);
    t.opened.rules.contains_key(k) && c.m.contains_key(q) && read_path(
        optimized_graph(c.d),
        c.r.step_graph,
        p,
    ) && p.len() > 0 && c.m[q].own.contains(p[0].step)
}

/// **What a request reads is its own**, by the claim alone and with nothing said of a device: value
/// `m` of the path is one that `q_value` allows request `q`.
pub proof fn reads_what_it_may(
    t: SessionTrace,
    w: Served,
    k: int,
    q: ReqId,
    p: Seq<ValueId>,
    m: int,
) -> (local: ISet<GraphNodeId>)
    requires
        release_claim(t) && run_of(t, w) && read_path_from_request(t, w, k, q, p) && 0 <= m
            < p.len(),
    ensures
        local_ok(optimized_graph(t.opened.d), t.opened.rules[k].links, local),
        q_value(rule_run(t, w, k), t.opened.rules[k].links, local, rule_run(t, w, k).m[q], p[m]),
{
    let (c, x) = (rule_run(t, w, k), t.opened.rules[k]);
    assert(c.d == t.opened.d) by {
        reveal(run_of);
    }
    assert(reads_own(t, w, k)) by {
        reveal(release_claim);
        reveal(run_serves);
    }
    reveal(request_dependencies_and_leaves_valid);
    choose|local: ISet<GraphNodeId>| #[trigger]
        local_ok(optimized_graph(c.d), x.links, local) && forall|
            q2: ReqId,
            p2: Seq<ValueId>,
            m2: int,
        |
            #![trigger q_value(c, x.links, local, c.m[q2], p2[m2])]
            c.m.contains_key(q2) && read_path(optimized_graph(c.d), c.r.step_graph, p2)
                && c.m[q2].own.contains(p2[0].step) && 0 <= m2 < p2.len() ==> q_value(
                c,
                x.links,
                local,
                c.m[q2],
                p2[m2],
            )
}

/// **A server whose graph lets a request read another's value is refused**: value `m` of the path
/// is of a step that is not `q`'s own, not on its input chain, no padding, no load and not one that
/// holds what `q` itself brought in.
pub proof fn anothers_value_refused(
    t: SessionTrace,
    w: Served,
    k: int,
    q: ReqId,
    p: Seq<ValueId>,
    m: int,
)
    requires
        run_of(t, w) && read_path_from_request(t, w, k, q, p) && 0 <= m < p.len(),
        ({
            let (c, l) = (rule_run(t, w, k), t.opened.rules[k].links);
            &&& !c.m[q].own.contains(p[m].step) && !chain_of(c.r, l, c.m[q]).contains(p[m].step)
            &&& !is_pad(optimized_graph(c.d), c.r.step_graph, p[m].step) && !load_step(
                c,
                l,
                p[m].step,
            )
            &&& !aux_input_step(served_step_context(c), l, c.m[q].input, p[m].step)
        }),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        let _ = reads_what_it_may(t, w, k, q, p, m);
    }
}

} // verus!
