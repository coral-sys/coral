//! **What the steps of one later run read**: nothing from outside their chain, and nothing that was
//! put out at the place of a delivered token.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
use coral_spec::serving::links::LinksV;
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{keeps_values, local_leaves_stay};
#[cfg(verus_keep_ghost)]
use super::super::reach::kept::{
    all_alone, closed_among, goes_on_among, lemma_chain_alone, lemma_pads_alone,
};
#[cfg(verus_keep_ghost)]
use super::super::reach::{lemma_aux_input_ends, lemma_last_input_in_chain, lemma_member};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{
    device_feed_ok, lemma_fed_one_edge, load_input_ok, names_edge, on_feed, reads_back, stages_ok,
    weights_loaded,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{holds_group, input_ids, looks_back, pad_stage_ok, step_pads_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::is_cur;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::{reads_feed, reads_parent};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{token_came_from_host, goes_on, load_alone, put_out_unread};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{keeps_parents, read_path, reads};

verus! {

// ---------------------------------------------------------------- The chain
/// A run `p` of a request's text in the run `w`, with the steps `s` that gave the outputs `outs`.
ghost struct OneRun {
    w: Served,
    l: LinksV,
    a: ResumedRuns,
    p: ReqId,
    s: Seq<StepId>,
    outs: Seq<TensorDataV>,
}

/// `s` is a chain of `p`'s own steps from its first output step, each of which goes on from the one
/// before it on its output.
spec fn one_run(r: OneRun) -> bool {
    let OneRun { w, l, a, p, s, outs } = r;
    &&& resumption_premises(w, l, a) && w.m.contains_key(p) && s.len() == outs.len() && (s.len() > 0
        ==> s[0] == StepId(w.m[p].first_out))
    &&& forall|i: int|
        0 <= i < s.len() ==> w.m[p].own.contains(
            #[trigger] s[i],
        )
    // Not at `s[i]`: each step would name the one before it, back to the first.
    &&& forall|i: int| 0 < i < s.len() ==> #[trigger] goes_on(w, l, s[i], s[i - 1], outs[i - 1])
}

/// Each step of the chain has a higher number than the ones before it.
proof fn lemma_rises(r: OneRun, i: int, j: int)
    requires
        one_run(r) && 0 <= i <= j < r.s.len(),
    ensures
        i < j ==> r.s[i].0 < r.s[j].0,
    decreases j - i,
{
    let OneRun { w, l, a, p, s, outs } = r;
    if i < j {
        lemma_rises(r, i, j - 1);
        assert(goes_on(w, l, s[j], s[j - 1], outs[j - 1]));
    }
}

/// On an edge that the rule keeps, each step of the chain has the same parent as the first one.
proof fn lemma_keeps_first(r: OneRun, i: int, e: EdgeId)
    requires
        one_run(r) && 0 <= i < r.s.len() && r.l.kept.contains(e),
    ensures
        parent(r.w.r.step_graph, r.s[i], e) == parent(r.w.r.step_graph, r.s[0], e),
    decreases i,
{
    let OneRun { w, l, a, p, s, outs } = r;
    if i > 0 {
        lemma_keeps_first(r, i - 1, e);
        assert(goes_on(w, l, s[i], s[i - 1], outs[i - 1]));
        reveal(keeps_parents);
        let k = choose|k: int| 0 <= k < l.kept.len() && l.kept[k] == e;
        assert(parent(w.r.step_graph, s[i], l.kept[k]) == parent(
            w.r.step_graph,
            s[i - 1],
            l.kept[k],
        ));
    }
}

/// The first step of the chain is the last of the request's input chain.
proof fn lemma_first_in_chain(r: OneRun)
    requires
        one_run(r) && r.s.len() > 0,
    ensures
        chain_of(r.w.r, r.l, r.w.m[r.p]).contains(r.s[0]),
{
    let OneRun { w, l, a, p, s, outs } = r;
    lemma_last_input_in_chain(w, l, p);
}

/// On each edge that the rule names, except the load edge, a step after the first has as its parent
/// the step before it, or one that holds an auxiliary input of the request.
proof fn lemma_step_among(r: OneRun, i: int)
    requires
        one_run(r) && 0 < i < r.s.len(),
    ensures
        goes_on_among(r.w, r.l, r.p, ISet::new(|t: StepId| r.s.contains(t)), r.s[i]),
{
    let OneRun { w, l, a, p, s, outs } = r;
    let (d, ks) = (w.r.step_graph, ISet::new(|t: StepId| s.contains(t)));
    assert(goes_on(w, l, s[i], s[i - 1], outs[i - 1]));
    assert(ks.contains(s[i - 1]));
    lemma_fed_one_edge(optimized_graph(w.d), l);
    lemma_first_in_chain(r);
    assert forall|e: EdgeId| #[trigger] names_edge(l, e) && e != l.load_edge implies (parent(
        d,
        s[i],
        e,
    ) matches Some(t) ==> ks.contains(t) || aux_input_edge(l, e) && holds_aux_input(
        w,
        l,
        w.m[p].input,
        t,
    )) by {
        if l.kept.contains(e) {
            lemma_keeps_first(r, i, e);
            reveal(links_ok);
            reveal(keeps_values);
            let k = choose|k: int| 0 <= k < l.kept.len() && l.kept[k] == e;
            assert(aux_input_edge(l, l.kept[k]));
            lemma_chain_value(w, l, p, s[0], e);
        }
    }
    reveal(goes_on_among);
}

/// **A chain of one run's own steps from its first output step reads nothing from outside it.**
pub proof fn lemma_chain_of_one_run_alone(
    w: Served,
    l: LinksV,
    a: ResumedRuns,
    p: ReqId,
    s: Seq<StepId>,
    outs: Seq<TensorDataV>,
)
    requires
        resumption_premises(w, l, a) && w.m.contains_key(p) && s.len() == outs.len() && (s.len() > 0
            ==> s[0] == StepId(w.m[p].first_out)),
        forall|i: int| 0 <= i < s.len() ==> w.m[p].own.contains(#[trigger] s[i]),
        forall|i: int|
            0 < i < s.len() ==> coral_spec::serving::session::goes_on(
                w,
                l,
                #[trigger] s[i],
                s[i - 1],
                outs[i - 1],
            ),
    ensures
        output_chain_reads_own_only(w, l, p, s),
{
    let r = OneRun { w, l, a, p, s, outs };
    assert(one_run(r));
    let ks = ISet::new(|t: StepId| s.contains(t));
    assert(closed_among(w, l, p, ks)) by {
        reveal(closed_among);
        assert forall|t: StepId| #[trigger]
            ks.contains(t) && !chain_of(w.r, l, w.m[p]).contains(t) implies goes_on_among(
            w,
            l,
            p,
            ks,
            t,
        ) by {
            let i = choose|i: int| 0 <= i < s.len() && s[i] == t;
            if i == 0 {
                lemma_first_in_chain(r);
            }
            lemma_step_among(r, i);
        }
    }
    assert(all_alone(w.r.step_graph, s)) by {
        reveal(all_alone);
        reveal(request_map_ok);
        reveal(groups_stay);
        assert forall|t: StepId| #[trigger] s.contains(t) implies group_of_one(
            w.r.step_graph,
            t,
        ) by {
            let i = choose|i: int| 0 <= i < s.len() && s[i] == t;
            lemma_rises(r, 0, i);
            assert(w.m[p].own.contains(s[i]));
        }
    }
    lemma_pads_alone(optimized_graph(w.d), w.r.step_graph);
    lemma_chain_alone(w, l, p, s);
}

// ---------------------------------------------------------------- What reads an output
/// No step of the chain is padding: a padding stage emits nothing.
proof fn lemma_no_padding(r: OneRun, i: int)
    requires
        one_run(r) && 0 <= i < r.s.len(),
    ensures
        !is_pad(optimized_graph(r.w.d), r.w.r.step_graph, r.s[i]),
        i > 0 ==> r.w.r.step_graph.steps[r.s[i].0 as int].stage == r.l.stage,
        i == 0 ==> r.w.r.step_graph.steps[r.s[i].0 as int].stage == r.l.first_stage,
{
    let OneRun { w, l, a, p, s, outs } = r;
    if i > 0 {
        assert(goes_on(w, l, s[i], s[i - 1], outs[i - 1]));
    } else {
        reveal(request_map_ok);
        reveal(request_ok);
        assert(request_ok(w, l, w.m[p]));
    }
    reveal(links_ok);
    reveal(stages_ok);
    assert(pad_stage_ok(optimized_graph(w.d), w.r.step_graph.steps[s[i].0 as int].stage));
}

/// A step of the input chain is of a stage that reads no output back, and took its row in from the
/// host.
proof fn lemma_row_reads_none(w: Served, l: LinksV, a: ResumedRuns, p: ReqId, t: StepId)
    requires
        resumption_premises(w, l, a) && w.m.contains_key(p) && chain_of(w.r, l, w.m[p]).contains(t),
    ensures
        !reads_back(optimized_graph(w.d), l, w.r.step_graph.steps[t.0 as int].stage),
        feed_parent(w.r.step_graph, l, t) is None,
{
    let c = chain_of(w.r, l, w.m[p]);
    let i = choose|i: int| 0 <= i < c.len() && c[i] == t;
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(input_token_step);
    reveal(took_input_tokens);
    reveal(links_ok);
    reveal(stages_ok);
    assert(request_ok(w, l, w.m[p]));
    assert(input_token_step(w, l, c[i]) && takes_input_token(w.r, l, c[i]));
}

/// The step whose value is read over the edge of a chain or the feed edge, one step back, by a
/// value of a path that starts at the chain: a step of the chain from place `m` on, or padding.
proof fn lemma_read_from(r: OneRun, m: int, v: ValueId, i: int)
    requires
        one_run(r) && 0 < m < r.s.len(),
        forall|j: int| 0 < j <= m ==> token_came_from_host(r.w, r.l, #[trigger] r.s[j]),
        instantiated(optimized_graph(r.w.d), r.w.r.step_graph, v) && 0 <= i < optimized_graph(
            r.w.d,
        ).nodes[v.node].inputs.len(),
        ({
            let x = optimized_graph(r.w.d).nodes[v.node].inputs[i];
            reads_parent(x, r.l) || reads_feed(x, r.l)
        }),
        r.s.contains(v.step) || chain_of(r.w.r, r.l, r.w.m[r.p]).contains(v.step) || is_pad(
            optimized_graph(r.w.d),
            r.w.r.step_graph,
            v.step,
        ) || load_alone(r.w, r.l, v.node) || holds_aux_input(r.w, r.l, r.w.m[r.p].input, v.step),
    ensures
        parent(
            r.w.r.step_graph,
            v.step,
            optimized_graph(r.w.d).nodes[v.node].inputs[i].window.edge,
        ) matches Some(y) ==> is_pad(optimized_graph(r.w.d), r.w.r.step_graph, y) || exists|z: int|
            m <= z < r.s.len() && #[trigger] r.s[z] == y,
{
    let OneRun { w, l, a, p, s, outs } = r;
    let (g, d, x) = (
        optimized_graph(w.d),
        w.r.step_graph,
        optimized_graph(w.d).nodes[v.node].inputs[i],
    );
    let e = x.window.edge;
    let st = d.steps[v.step.0 as int].stage;
    assert(looks_back(x) && !(is_cur(x.window)));
    assert(!g.stages[l.load_stage].contains(v.node) && e != l.load_edge) by {
        reveal(links_ok);
        reveal(weights_loaded);
        reveal(device_feed_ok);
        assert(load_input_ok(
            x,
            l,
            g.stages[l.load_stage].contains(v.node),
            g.stages[l.load_stage].contains(x.source),
        ));
    }
    if parent(d, v.step, e) is Some {
        let y = parent(d, v.step, e)->0;
        if is_pad(g, d, v.step) {
            assert(step_pads_ok(g, d, v.step, e));
        } else if holds_aux_input(w, l, w.m[p].input, v.step) {
            lemma_aux_input_ends(w, l, w.m[p].input, v.step, e);
        } else {
            if reads_parent(x, l) {
                assert(reads_back(g, l, st)) by {
                    reveal(reads_back);
                }
                if chain_of(w.r, l, w.m[p]).contains(v.step) {
                    lemma_row_reads_none(w, l, a, p, v.step);
                } else {
                    let z = choose|z: int| 0 <= z < s.len() && s[z] == v.step;
                    lemma_no_padding(r, z);
                    reveal(links_ok);
                    reveal(stages_ok);
                }
                assert(false);
            }
            assert(feed_parent(d, l, v.step) == Some(y));
            if chain_of(w.r, l, w.m[p]).contains(v.step) {
                lemma_row_reads_none(w, l, a, p, v.step);
            } else {
                let z = choose|z: int| 0 <= z < s.len() && s[z] == v.step;
                if z == 0 {
                    lemma_first_in_chain(r);
                }
                assert(goes_on(w, l, s[z], s[z - 1], outs[z - 1]));
                if z <= m {
                    assert(token_came_from_host(w, l, s[z]));
                }
                assert(m <= z - 1 && s[z - 1] == y);
            }
        }
    }
}

/// The nodes `t` hold the output and all that a step computes from one of them in the same step,
/// and a later step reads of them the output alone.
spec fn holds_output(g: OperatorGraph, l: LinksV, t: ISet<GraphNodeId>) -> bool {
    no_lookback_reads(g, l, t) && t.contains(l.output) && closed_over_request_local(g, l, t)
}

/// **On a path of reads that starts after the places of the delivered tokens, a value at a node of
/// `t` is of a step after them too**, or of padding.
proof fn lemma_path_stays_behind(r: OneRun, m: int, t: ISet<GraphNodeId>, p: Seq<ValueId>, k: int)
    requires
        one_run(r) && 0 < m < r.s.len() && output_chain_reads_own_only(r.w, r.l, r.p, r.s),
        forall|j: int| 0 < j <= m ==> token_came_from_host(r.w, r.l, #[trigger] r.s[j]),
        holds_output(optimized_graph(r.w.d), r.l, t),
        read_path(optimized_graph(r.w.d), r.w.r.step_graph, p) && 0 <= k < p.len() && t.contains(
            p[k].node,
        ),
        exists|z: int| m <= z < r.s.len() && #[trigger] r.s[z] == p[0].step,
    ensures
        is_pad(optimized_graph(r.w.d), r.w.r.step_graph, p[k].step) || exists|z: int|
            m <= z < r.s.len() && #[trigger] r.s[z] == p[k].step,
    decreases k,
{
    let OneRun { w, l, a, p: q, s, outs } = r;
    let (g, d) = (optimized_graph(w.d), w.r.step_graph);
    if k > 0 {
        let v = p[k - 1];
        reveal(read_path);
        reveal(reads);
        assert(reads(g, d, p[k - 1], p[(k - 1) + 1]));
        let (i, j) = choose|i: int, j: int|
            0 <= i < input_ids(g, d, v).len() && 0 <= j < input_ids(g, d, v)[i].len()
                && #[trigger] input_ids(g, d, v)[i][j] == p[k];
        let x = g.nodes[v.node].inputs[i];
        let ws = window_steps(d, v.step, x.window);
        assert(input_ids(g, d, v)[i][j] == ValueId { step: ws[j], node: x.source });
        let n = lemma_member(d, v.step, x.window, j);
        reveal_with_fuel(ancestor, 2);
        if looks_back(x) {
            assert(reads_parent(x, l) || reads_feed(x, l)) by {
                reveal(no_lookback_reads);
            }
            assert(!holds_group(d, x.window) && n == 1);
            assert(parent(d, v.step, x.window.edge) == Some(p[k].step));
            assert(s.contains(p[0].step));
            assert(s.contains(v.step) || chain_of(w.r, l, w.m[q]).contains(v.step) || is_pad(
                g,
                d,
                v.step,
            ) || load_alone(w, l, v.node) || holds_aux_input(w, l, w.m[q].input, v.step)) by {
                reveal(output_chain_reads_own_only);
                assert(p[k - 1] == v);
            }
            lemma_read_from(r, m, v, i);
        } else {
            assert(!holds_group(d, x.window) && n == 0 && x.window.lo == 0);
            assert(p[k].step == v.step);
            assert(t.contains(v.node)) by {
                reveal(closed_over_request_local);
            }
            lemma_path_stays_behind(r, m, t, p, k - 1);
        }
    }
}

/// **Nothing that a run gave was computed from what it put out at the place of a delivered token.**
pub proof fn lemma_delivered_places_unread(
    w: Served,
    l: LinksV,
    a: ResumedRuns,
    p: ReqId,
    s: Seq<StepId>,
    outs: Seq<TensorDataV>,
    m: nat,
)
    requires
        resumption_premises(w, l, a) && w.m.contains_key(p) && 0 < m < s.len() == outs.len() && s[0]
            == StepId(w.m[p].first_out),
        forall|i: int| 0 <= i < s.len() ==> w.m[p].own.contains(#[trigger] s[i]),
        forall|i: int|
            0 < i < s.len() ==> coral_spec::serving::session::goes_on(
                w,
                l,
                #[trigger] s[i],
                s[i - 1],
                outs[i - 1],
            ),
        forall|i: int|
            0 < i <= m ==> coral_spec::serving::session::token_came_from_host(
                w,
                l,
                #[trigger] s[i],
            ),
    ensures
        coral_spec::serving::session::put_out_unread(w, l, s, m),
{
    let (g, d) = (optimized_graph(w.d), w.r.step_graph);
    let r = OneRun { w, l, a, p, s, outs };
    assert(one_run(r));
    lemma_chain_of_one_run_alone(w, l, a, p, s, outs);
    let t = choose|t: ISet<GraphNodeId>| #[trigger] holds_output(g, l, t);
    assert(holds_output(g, l, t)) by {
        reveal(links_ok);
        reveal(local_leaves_stay);
        let u = choose|u: ISet<GraphNodeId>| #[trigger]
            closed_over_request_local(g, l, u) && no_lookback_reads(g, l, u) && u.contains(
                l.output,
            );
        assert(holds_output(g, l, u));
    }
    assert forall|x: Seq<ValueId>, k: int, i: int, j: int|
        #![trigger read_path(g, d, x), x[k], s[i], s[j]]
        read_path(g, d, x) && 0 <= k < x.len() && 0 <= j < m <= i < s.len() && x[0] == (ValueId {
            step: s[i],
            node: l.output,
        }) implies x[k] != (ValueId { step: s[j], node: l.output }) by {
        if x[k] == (ValueId { step: s[j], node: l.output }) {
            assert(s[i] == x[0].step);
            lemma_path_stays_behind(r, m as int, t, x, k);
            lemma_no_padding(r, j);
            let z = choose|z: int| m <= z < s.len() && #[trigger] s[z] == x[k].step;
            lemma_rises(r, j, z);
        }
    }
    reveal(put_out_unread);
}

} // verus!
