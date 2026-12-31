//! `request_dependencies_and_leaves_valid`: every leaf that a request's output reads is a weight, a
//! padding zero, or that request's own value at that place, or a token that the engine fed back at
//! one of the request's own steps.
//!
//! The claim is about which values are read (the graph and the step graph), not about what a value
//! would have been: it does not say that the output stays the same when another request changes.
//! With the valuation that explains the run, it says that every leaf in the explanation of a
//! request's step is one of the cases of `leaf_case`.
//!
//! `q_value` names the values request `q` may read: any value of an own step; at a step of `q`'s
//! input chain that is not its own (a shared prefix), a node outside the set `t` that the request's
//! settings reach (`local_ok`; one set, fixed for the whole claim, from `lemma_local_set`); and any
//! value of a padding step or of the load step. `lemma_inputs_of_request` shows that every input of
//! such a value is again one (closure). `lemma_leaf_of_request` says what such a value is when it
//! is a leaf. `lemma_request_dependencies_and_leaves_valid_on_path` puts the two together along any
//! path of reads (`read_path`) that starts at an own step.
//!
//! Two things are said elsewhere. That the table holds what the client sent is `table_admitted`
//! (admission). Of a token that the engine fed `leaf_case` says only that it did: which token it
//! was, the release claim says of each step that an emitted token comes from (`goes_on`), and here
//! `committed_fed_ok` of each step that a rule kept.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::step_rule::Deliveries;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    Depth, ReqInput, chain_of, feed_parent, input_value, last_input, leaf_case, load_step,
    local_ok, q_value, read_path, reads, request_dependencies_and_leaves_valid, takes_input_token,
};
use coral_spec::serving::request::{ReqId, ReqSpec, Served};
#[cfg(verus_keep_ghost)]
use super::super::step_rule::emitted_at;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
use coral_spec::serving::links::{LeafDependence, LinksV};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{
    is_client_leaf, leaves_covered, links_ok, load_stage_ok, local_leaves_stay, on_feed,
    reads_back, stages_ok, weights_loaded,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::{no_lookback_reads, closed_over_request_local, reads_parent};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{
    aux_input_kinds_ok, aux_input_leaf, aux_input_step, takes_in, aux_input_edge, aux_input_node,
    value_leaf_ok, value_stage_ok, step_holds_aux_input,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::stage_looks_back;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::served_step_context;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{load_input_ok, reads_load};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{
    ancestor, step_graph_pads_ok, depth, group_end, holds_group, input_ids, instantiated, is_pad,
    kind_of, looks_back, parent, chain_steps, step_pads_ok, window_steps,
};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::Pick;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::lemma_group_member;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::graph::lemma_end_at;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OperatorGraph;
use coral_spec::model::graph::{
    DepWindow, EdgeId, GraphNodeId, OpKind, StageId, StepGraph, StepId, ValueId,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::emissions_explained::window::lemma_ancestor_depth;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{input_node, leaf_env, Run};
use vstd::prelude::*;

mod controls;
pub mod kept;

verus! {

// ---------------------------------------------------------------- Which values a request may read
/// The set the claim fixes, once, from the rule's links.
pub proof fn lemma_local_set(g: OperatorGraph, l: LinksV) -> (t: ISet<GraphNodeId>)
    requires
        links_ok(g, l),
    ensures
        local_ok(g, l, t),
{
    reveal(links_ok);
    reveal(local_leaves_stay);
    choose|t: ISet<GraphNodeId>| #[trigger]
        closed_over_request_local(g, l, t) && no_lookback_reads(g, l, t)
}

// ---------------------------------------------------------------- Walking back
/// Member `j` of a window is the step `k` steps before the reader, `k` at least the window's start
/// and below its end; or, where the window holds the reader's group, `k` steps before the last step
/// of it.
pub proof fn lemma_member(d: StepGraph, s: StepId, win: DepWindow, j: int) -> (k: nat)
    requires
        0 <= j < window_steps(d, s, win).len(),
    ensures
        ancestor(
            d,
            if holds_group(d, win) {
                group_end(d, s)
            } else {
                s
            },
            win.edge,
            k,
        ) == Some(window_steps(d, s, win)[j]),
        !holds_group(d, win) ==> win.lo <= k && (win.hi matches Some(h) ==> k < h),
{
    let u = window_steps(d, s, win)[j];
    if holds_group(d, win) {
        lemma_group_member(d, s, win, j);
        let (z, chain) = (group_end(d, s), chain_steps(d, group_end(d, s), win.edge));
        let i = choose|i: int| 0 <= i < chain.len() && chain[i] == u;
        let k = (depth(d, z, win.edge) - i) as nat;
        lemma_ancestor_depth(d, z, win.edge, k);
        k
    } else if let Pick::Ends(b) = win.pick {
        let k = lemma_end_at(d, s, win, b, j);
        lemma_ancestor_depth(d, s, win.edge, k);
        k
    } else {
        let reach: nat = depth(d, s, win.edge) + 1;
        let top: nat = match win.hi {
            Some(h) => if h < reach {
                h
            } else {
                reach
            },
            None => reach,
        };
        let k = (top - 1 - j) as nat;
        lemma_ancestor_depth(d, s, win.edge, k);
        k
    }
}

/// Walking back from a padding step reaches only padding steps.
proof fn lemma_pad_back(g: OperatorGraph, d: StepGraph, s: StepId, e: EdgeId, k: nat)
    requires
        step_graph_pads_ok(g, d),
        is_pad(g, d, s),
    ensures
        ancestor(d, s, e, k) matches Some(p) ==> is_pad(g, d, p),
    decreases k,
{
    reveal_with_fuel(ancestor, 1);
    if k > 0 {
        lemma_pad_back(g, d, s, e, (k - 1) as nat);
        if let Some(t) = ancestor(d, s, e, (k - 1) as nat) {
            assert(step_pads_ok(g, d, t, e));
        }
    }
}

/// A parent, on any edge, of an own step or a chain step of `q` is an own step, a chain step,
/// padding, a load step on the load edge, or, on the edge of a kind of auxiliary input, a step that
/// holds an auxiliary input of `q` (`parents_stay`).
proof fn lemma_parent_stays(w: Served, l: LinksV, qid: ReqId, t: StepId, e: EdgeId)
    requires
        request_map_ok(w, l),
        w.m.contains_key(qid),
        w.m[qid].own.contains(t) || chain_of(w.r, l, w.m[qid]).contains(t),
    ensures
        parent(w.r.step_graph, t, e) matches Some(p) ==> w.m[qid].own.contains(p) || chain_of(
            w.r,
            l,
            w.m[qid],
        ).contains(p) || is_pad(optimized_graph(w.d), w.r.step_graph, p) || e == l.load_edge
            && load_step(w, l, p) || aux_input_edge(l, e) && holds_aux_input(
            w,
            l,
            w.m[qid].input,
            p,
        ),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(parents_stay);
    reveal(parents_in);
    let q = w.m[qid];
    let c = chain_of(w.r, l, q);
    assert(request_ok(w, l, q));
    if q.own.contains(t) {
        assert(parents_in(w, l, q.input, t, |p: StepId| q.own.contains(p) || c.contains(p)));
    } else {
        let i = choose|i: int| 0 <= i < c.len() && c[i] == t;
        assert(parents_in(w, l, q.input, c[i], |p: StepId| c.contains(p)));
    }
}

/// A step that holds an auxiliary input has no parent but the load step.
pub(super) proof fn lemma_aux_input_ends(w: Served, l: LinksV, q: ReqInput, s: StepId, e: EdgeId)
    requires
        holds_aux_input(w, l, q, s),
        e != l.load_edge,
    ensures
        parent(w.r.step_graph, s, e) is None,
{
    reveal(aux_input_step);
    reveal(step_holds_aux_input);
}

/// The kind of the auxiliary input that the step holds: the step is of that kind's stage, and is no
/// padding.
proof fn lemma_aux_input_kind(w: Served, l: LinksV, q: ReqInput, s: StepId) -> (k: int)
    requires
        holds_aux_input(w, l, q, s),
    ensures
        0 <= k < l.aux_input_kinds.len() && s.0 < w.r.step_graph.steps.len()
            && w.r.step_graph.steps[s.0 as int].stage == l.aux_input_kinds[k].stage && !is_pad(
            optimized_graph(w.d),
            w.r.step_graph,
            s,
        ),
        exists|j: int|
            0 < j < q.inputs.len() && (#[trigger] q.inputs[j]).name == l.aux_input_kinds[k].name
                && step_holds_aux_input(
                served_step_context(w),
                l,
                l.aux_input_kinds[k],
                s,
                q.inputs[j].data,
            ),
{
    reveal(aux_input_step);
    reveal(step_holds_aux_input);
    let (k, j) = choose|k: int, j: int|
        0 <= k < l.aux_input_kinds.len() && 0 < j < q.inputs.len() && (#[trigger] q.inputs[j]).name
            == (#[trigger] l.aux_input_kinds[k]).name && step_holds_aux_input(
            served_step_context(w),
            l,
            l.aux_input_kinds[k],
            s,
            q.inputs[j].data,
        );
    k
}

/// **What a node of a step that holds an auxiliary input reads is of the step itself, or of the
/// load step, one step back.**
pub(super) proof fn lemma_aux_input_leaf(w: Served, l: LinksV, q: ReqInput, v: ValueId, i: int)
    requires
        links_ok(optimized_graph(w.d), l),
        holds_aux_input(w, l, q, v.step),
        instantiated(optimized_graph(w.d), w.r.step_graph, v) && optimized_graph(
            w.d,
        ).nodes.contains_key(v.node),
        0 <= i < optimized_graph(w.d).nodes[v.node].inputs.len(),
    ensures
        ({
            let x = optimized_graph(w.d).nodes[v.node].inputs[i];
            looks_back(x) ==> reads_load(x, l) && optimized_graph(
                w.d,
            ).stages[l.load_stage].contains(x.source)
        }),
{
    let (g, x) = (optimized_graph(w.d), optimized_graph(w.d).nodes[v.node].inputs[i]);
    let k = lemma_aux_input_kind(w, l, q, v.step);
    let b = l.aux_input_kinds[k];
    reveal(links_ok);
    reveal(weights_loaded);
    assert(value_stage_ok(g, l, b)) by {
        reveal(aux_input_kinds_ok);
    }
    if looks_back(x) {
        assert(stage_looks_back(g, b.stage, x.window.edge));
        assert(load_input_ok(
            x,
            l,
            g.stages[l.load_stage].contains(v.node),
            g.stages[l.load_stage].contains(x.source),
        ));
    }
}

/// Walking back on an edge other than the load edge from an own step or a chain step of `q` reaches
/// only own steps, chain steps, padding and steps that hold the auxiliary inputs of `q`.
proof fn lemma_back(w: Served, l: LinksV, qid: ReqId, s: StepId, e: EdgeId, k: nat)
    requires
        request_map_ok(w, l),
        step_graph_pads_ok(optimized_graph(w.d), w.r.step_graph),
        w.m.contains_key(qid),
        w.m[qid].own.contains(s) || chain_of(w.r, l, w.m[qid]).contains(s),
        e != l.load_edge,
    ensures
        ancestor(w.r.step_graph, s, e, k) matches Some(p) ==> w.m[qid].own.contains(p) || chain_of(
            w.r,
            l,
            w.m[qid],
        ).contains(p) || is_pad(optimized_graph(w.d), w.r.step_graph, p) || holds_aux_input(
            w,
            l,
            w.m[qid].input,
            p,
        ),
    decreases k,
{
    reveal_with_fuel(ancestor, 1);
    if k > 0 {
        let k1 = (k - 1) as nat;
        lemma_back(w, l, qid, s, e, k1);
        if let Some(t) = ancestor(w.r.step_graph, s, e, k1) {
            if is_pad(optimized_graph(w.d), w.r.step_graph, t) {
                assert(step_pads_ok(optimized_graph(w.d), w.r.step_graph, t, e));
            } else if holds_aux_input(w, l, w.m[qid].input, t) {
                lemma_aux_input_ends(w, l, w.m[qid].input, t, e);
            } else {
                lemma_parent_stays(w, l, qid, t, e);
            }
        }
    }
}

// ---------------------------------------------------------------- What the links allow a window to
// read
/// A node of the load stage reads only its own step, and a window on the load edge reads at
/// distance 1 at most (`weights_loaded`).
proof fn lemma_load_window(g: OperatorGraph, l: LinksV, n: GraphNodeId, i: int, k: nat)
    requires
        links_ok(g, l),
        g.nodes.contains_key(n),
        0 <= i < g.nodes[n].inputs.len(),
        k >= g.nodes[n].inputs[i].window.lo,
        g.nodes[n].inputs[i].window.hi matches Some(h) ==> k < h,
    ensures
        g.stages[l.load_stage].contains(n) ==> k == 0,
        g.nodes[n].inputs[i].window.edge == l.load_edge ==> k <= 1,
{
    reveal(links_ok);
    reveal(weights_loaded);
}

/// A window on an earlier step that reads a member of `t` is the read of the output of the step
/// before: on `across` or `within`, and then the reading node's stage reads back, or on the feed
/// edge.
proof fn lemma_local_read(
    g: OperatorGraph,
    l: LinksV,
    t: ISet<GraphNodeId>,
    st: StageId,
    n: GraphNodeId,
    i: int,
    k: nat,
)
    requires
        local_ok(g, l, t),
        g.nodes.contains_key(n),
        g.stages[st].contains(n),
        0 <= i < g.nodes[n].inputs.len(),
        k >= 1,
        g.nodes[n].inputs[i].window.hi matches Some(h) ==> k < h,
        t.contains(g.nodes[n].inputs[i].source),
    ensures
        k == 1,
        on_feed(l, g.nodes[n].inputs[i].window.edge) || reads_back(g, l, st) && (
        g.nodes[n].inputs[i].window.edge == l.across || g.nodes[n].inputs[i].window.edge
            == l.within),
{
    reveal(no_lookback_reads);
    assert(looks_back(g.nodes[n].inputs[i]));
    if !on_feed(l, g.nodes[n].inputs[i].window.edge) {
        assert(reads_parent(g.nodes[n].inputs[i], l));
        reveal(reads_back);
        assert(g.stages[st].contains(n) && g.nodes.contains_key(n) && 0 <= i
            < g.nodes[n].inputs.len() && reads_parent(g.nodes[n].inputs[i], l));
    }
}

/// At a step's own time, a node outside `t` reads no member of it (`closed_over_request_local`).
proof fn lemma_local_now(g: OperatorGraph, l: LinksV, t: ISet<GraphNodeId>, n: GraphNodeId, i: int)
    requires
        local_ok(g, l, t),
        g.nodes.contains_key(n),
        0 <= i < g.nodes[n].inputs.len(),
        g.nodes[n].inputs[i].window.lo == 0,
        !t.contains(n),
    ensures
        !t.contains(g.nodes[n].inputs[i].source),
{
    reveal(closed_over_request_local);
}

/// A stage that takes in a row reads no output back (`stages_ok`): the input stage, the
/// first-output stage when it takes the last row, and the going-on stage when it takes its token as
/// input.
proof fn lemma_row_stage_quiet(g: OperatorGraph, l: LinksV, st: StageId)
    requires
        links_ok(g, l),
        input_token_stage(l, st),
    ensures
        !reads_back(g, l, st),
{
    reveal(links_ok);
    reveal(stages_ok);
}

/// What an input that picks whole groups cannot be: in a node of the load stage, over the load
/// edge, or of a member of `t`. Each of these reads one step.
proof fn lemma_group_input(
    g: OperatorGraph,
    l: LinksV,
    t: ISet<GraphNodeId>,
    n: GraphNodeId,
    i: int,
)
    requires
        links_ok(g, l),
        local_ok(g, l, t),
        g.nodes.contains_key(n),
        0 <= i < g.nodes[n].inputs.len(),
        g.nodes[n].inputs[i].window.pick is Group,
    ensures
        !g.stages[l.load_stage].contains(n),
        g.nodes[n].inputs[i].window.edge != l.load_edge,
        !t.contains(g.nodes[n].inputs[i].source),
{
    reveal(links_ok);
    reveal(weights_loaded);
    reveal(no_lookback_reads);
    assert(looks_back(g.nodes[n].inputs[i]));
}

/// The last step of the group of an own step or a chain step is that step itself or a chain step.
proof fn lemma_group_stays(w: Served, l: LinksV, qid: ReqId, s: StepId)
    requires
        request_map_ok(w, l),
        w.m.contains_key(qid),
        w.m[qid].own.contains(s) || chain_of(w.r, l, w.m[qid]).contains(s),
    ensures
        group_end(w.r.step_graph, s) == s || chain_of(w.r, l, w.m[qid]).contains(
            group_end(w.r.step_graph, s),
        ),
{
    reveal(request_map_ok);
    reveal(groups_stay);
}

// ---------------------------------------------------------------- Closure
/// Where the walk from an own step or a chain step of `q` lands, `k >= 1` steps back on edge `e`,
/// when a window on the load edge reads at distance 1 at most: an own step, a chain step, padding,
/// a load step, or a step that holds an auxiliary input of `q`.
proof fn lemma_land(w: Served, l: LinksV, qid: ReqId, s: StepId, e: EdgeId, k: nat)
    requires
        request_map_ok(w, l),
        step_graph_pads_ok(optimized_graph(w.d), w.r.step_graph),
        w.m.contains_key(qid),
        w.m[qid].own.contains(s) || chain_of(w.r, l, w.m[qid]).contains(s),
        k >= 1,
        e == l.load_edge ==> k <= 1,
    ensures
        ancestor(w.r.step_graph, s, e, k) matches Some(p) ==> w.m[qid].own.contains(p) || chain_of(
            w.r,
            l,
            w.m[qid],
        ).contains(p) || is_pad(optimized_graph(w.d), w.r.step_graph, p) || load_step(w, l, p)
            || holds_aux_input(w, l, w.m[qid].input, p),
{
    if e != l.load_edge {
        lemma_back(w, l, qid, s, e, k);
    } else {
        reveal_with_fuel(ancestor, 2);
        lemma_parent_stays(w, l, qid, s, e);
    }
}

/// No step of `q`'s input chain takes its token in on the device.
proof fn lemma_chain_unfed(w: Served, l: LinksV, qid: ReqId, s: StepId)
    requires
        request_map_ok(w, l),
        w.m.contains_key(qid),
        chain_of(w.r, l, w.m[qid]).contains(s),
    ensures
        feed_parent(w.r.step_graph, l, s) is None,
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(took_input_tokens);
    let c = chain_of(w.r, l, w.m[qid]);
    assert(request_ok(w, l, w.m[qid]));
    let x = choose|x: int| 0 <= x < c.len() && c[x] == s;
    assert(takes_input_token(w.r, l, c[x]));
}

/// A member of `t` at a chain step that is not own is never read from an earlier window of an own
/// step or a chain step of `q`. Over the feed edge a chain step reads nothing
/// (`took_input_tokens`), and an own step its own steps or padding (`reads_own`). Any other such
/// read is `reads_parent`, which a row stage never does, and an own step of another stage reads its
/// own steps or padding there.
proof fn lemma_no_local_read(
    w: Served,
    l: LinksV,
    t: ISet<GraphNodeId>,
    qid: ReqId,
    v: ValueId,
    i: int,
    k: nat,
)
    requires
        request_map_ok(w, l),
        links_ok(optimized_graph(w.d), l),
        local_ok(optimized_graph(w.d), l, t),
        w.m.contains_key(qid),
        w.m[qid].own.contains(v.step) || chain_of(w.r, l, w.m[qid]).contains(v.step),
        instantiated(optimized_graph(w.d), w.r.step_graph, v),
        0 <= i < optimized_graph(w.d).nodes[v.node].inputs.len(),
        k >= 1,
        optimized_graph(w.d).nodes[v.node].inputs[i].window.hi matches Some(h) ==> k < h,
        t.contains(optimized_graph(w.d).nodes[v.node].inputs[i].source),
        ancestor(
            w.r.step_graph,
            v.step,
            optimized_graph(w.d).nodes[v.node].inputs[i].window.edge,
            k,
        ) matches Some(p) && !w.m[qid].own.contains(p),
    ensures
        ancestor(
            w.r.step_graph,
            v.step,
            optimized_graph(w.d).nodes[v.node].inputs[i].window.edge,
            k,
        ) matches Some(p) && is_pad(optimized_graph(w.d), w.r.step_graph, p),
{
    let g = optimized_graph(w.d);
    let d = w.r.step_graph;
    let q = w.m[qid];
    let s = v.step;
    let st = d.steps[s.0 as int].stage;
    let e = g.nodes[v.node].inputs[i].window.edge;
    lemma_local_read(g, l, t, st, v.node, i, k);
    reveal(request_map_ok);
    reveal(request_ok);
    assert(request_ok(w, l, q));
    reveal_with_fuel(ancestor, 2);
    if q.own.contains(s) {
        assert(reads_own(w, l, q.own, s));
        if input_token_stage(l, st) {
            lemma_row_stage_quiet(g, l, st);
        }
    } else if on_feed(l, e) {
        lemma_chain_unfed(w, l, qid, s);
    } else {
        let c = chain_of(w.r, l, q);
        let x = choose|x: int| 0 <= x < c.len() && c[x] == s;
        assert(input_token_step(w, l, c[x]));
        reveal(input_token_step);
        lemma_row_stage_quiet(g, l, st);
    }
}

/// **Closure**: every input of a value request `q` may read, at an instantiated node, is again one
/// it may read.
pub proof fn lemma_inputs_of_request(
    w: Served,
    l: LinksV,
    t: ISet<GraphNodeId>,
    qid: ReqId,
    v: ValueId,
    i: int,
    j: int,
)
    requires
        request_map_ok(w, l),
        links_ok(optimized_graph(w.d), l),
        local_ok(optimized_graph(w.d), l, t),
        step_graph_pads_ok(optimized_graph(w.d), w.r.step_graph),
        w.m.contains_key(qid),
        q_value(w, l, t, w.m[qid], v),
        instantiated(optimized_graph(w.d), w.r.step_graph, v),
        0 <= i < input_ids(optimized_graph(w.d), w.r.step_graph, v).len(),
        0 <= j < input_ids(optimized_graph(w.d), w.r.step_graph, v)[i].len(),
    ensures
        q_value(w, l, t, w.m[qid], input_ids(optimized_graph(w.d), w.r.step_graph, v)[i][j]),
{
    let g = optimized_graph(w.d);
    let d = w.r.step_graph;
    let q = w.m[qid];
    let s = v.step;
    let n = v.node;
    let inp = g.nodes[n].inputs[i];
    let win = inp.window;
    let e = win.edge;
    let ws = window_steps(d, s, win);
    let u = input_ids(g, d, v)[i][j];
    assert(u == ValueId { step: ws[j], node: inp.source });
    let k = lemma_member(d, s, win, j);
    if holds_aux_input(w, l, q.input, s) {
        lemma_aux_input_leaf(w, l, q.input, v, i);
        reveal_with_fuel(ancestor, 2);
        if looks_back(inp) {
            reveal(request_map_ok);
            reveal(values_loaded);
        }
        return;
    }
    if holds_group(d, win) {
        lemma_group_input(g, l, t, n, i);
        let z = group_end(d, s);
        if is_pad(g, d, s) {
            assert(z == s) by {
                reveal(request_map_ok);
                reveal(groups_stay);
            }
            lemma_pad_back(g, d, s, e, k);
        } else {
            lemma_group_stays(w, l, qid, s);
            lemma_back(w, l, qid, z, e, k);
        }
        return;
    }
    lemma_load_window(g, l, n, i, k);
    reveal_with_fuel(ancestor, 1);
    if is_pad(g, d, s) {
        lemma_pad_back(g, d, s, e, k);
    } else if load_step(w, l, s) {
        assert(k == 0);
    } else if k == 0 {
        if !q.own.contains(s) {
            lemma_local_now(g, l, t, n, i);
        }
    } else {
        lemma_land(w, l, qid, s, e, k);
        if t.contains(inp.source) && !q.own.contains(ws[j]) {
            lemma_no_local_read(w, l, t, qid, v, i, k);
        }
    }
}

// ---------------------------------------------------------------- Leaves
/// A client leaf other than the input node, outside `t`, is marked by place: it is named
/// (`leaves_covered`), not by request (those are in the set).
proof fn lemma_place_leaf(g: OperatorGraph, l: LinksV, t: ISet<GraphNodeId>, n: GraphNodeId)
    requires
        links_ok(g, l),
        local_ok(g, l, t),
        is_client_leaf(g, n),
        n != l.input_node && !aux_input_node(l, n),
        !t.contains(n),
    ensures
        l.marks(n, LeafDependence::ByPlace),
{
    reveal(links_ok);
    reveal(leaves_covered);
    reveal(closed_over_request_local);
    assert(l.names(n));
    reveal(LinksV::names);
    let k = choose|k: int| 0 <= k < l.leaves.len() && (#[trigger] l.leaves[k]).0 == n;
    assert(l.leaves[k] == (n, LeafDependence::ByPlace));
}

/// The leaf of an auxiliary input is none that the rule gives a value, and no step that takes in a
/// row has it.
pub proof fn lemma_value_leaf_apart(g: OperatorGraph, l: LinksV, n: GraphNodeId, st: StageId)
    requires
        links_ok(g, l) && aux_input_node(l, n),
    ensures
        !l.names(n) && forall|m: LeafDependence| !#[trigger] l.marks(n, m),
        input_token_stage(l, st) && g.stages.contains_key(st) ==> !g.stages[st].contains(n),
{
    reveal(links_ok);
    reveal(aux_input_kinds_ok);
    let k = choose|k: int|
        0 <= k < l.aux_input_kinds.len() && (#[trigger] l.aux_input_kinds[k]).leaf == n;
    assert(value_leaf_ok(g, l, l.aux_input_kinds[k]) && value_stage_ok(g, l, l.aux_input_kinds[k]));
    assert forall|m: LeafDependence| !#[trigger] l.marks(n, m) by {
        if l.marks(n, m) {
            reveal(LinksV::names);
            let x = choose|x: int| 0 <= x < l.leaves.len() && l.leaves[x] == (n, m);
            assert(l.leaves[x].0 == n);
        }
    }
}

/// **Leaves**: a leaf value request `q` may read is one of `leaf_case`.
pub proof fn lemma_leaf_of_request(
    w: Served,
    l: LinksV,
    place: spec_fn(Depth, GraphNodeId) -> TensorDataV,
    request: spec_fn(ReqInput, u64, Depth, GraphNodeId) -> TensorDataV,
    t: ISet<GraphNodeId>,
    qid: ReqId,
    v: ValueId,
)
    requires
        request_map_ok(w, l),
        links_ok(optimized_graph(w.d), l),
        local_ok(optimized_graph(w.d), l, t),
        leaves_ok(w, l, place, request),
        w.m.contains_key(qid),
        q_value(w, l, t, w.m[qid], v),
        instantiated(optimized_graph(w.d), w.r.step_graph, v),
        leaf_env(w.d, w.r).contains_key(v),
    ensures
        leaf_case(w, l, place, request, w.m[qid], v),
{
    reveal(leaf_case);
    let g = optimized_graph(w.d);
    let d = w.r.step_graph;
    let q = w.m[qid];
    let c = chain_of(w.r, l, q);
    let s = v.step;
    let n = v.node;
    if is_pad(g, d, s) || g.kinds[g.nodes[n].op] is Weight {
    } else if holds_aux_input(w, l, q.input, s) {
        let k = lemma_aux_input_kind(w, l, q.input, s);
        reveal(links_ok);
        reveal(aux_input_kinds_ok);
        assert(value_leaf_ok(g, l, l.aux_input_kinds[k]));
        assert(takes_in(g, n) && g.stages[l.aux_input_kinds[k].stage].contains(n));
        assert(n == l.aux_input_kinds[k].leaf);
        let j = choose|j: int|
            0 < j < q.input.inputs.len() && (#[trigger] q.input.inputs[j]).name
                == l.aux_input_kinds[k].name && step_holds_aux_input(
                served_step_context(w),
                l,
                l.aux_input_kinds[k],
                s,
                q.input.inputs[j].data,
            );
        assert(aux_input_leaf(served_step_context(w), l, q.input, v)) by {
            reveal(aux_input_leaf);
            assert(q.input.inputs[j].name == l.aux_input_kinds[k].name);
        }
    } else if load_step(w, l, s) {
        reveal(links_ok);
        reveal(weights_loaded);
        reveal(load_stage_ok);
        assert(g.stages[l.load_stage].contains(n));
        assert(is_client_leaf(g, n));
    } else if n == l.input_node {
        reveal(request_map_ok);
        reveal(request_ok);
        assert(request_ok(w, l, q));
        assert(v == input_value(l, s));
        if c.contains(s) {
            reveal(took_input_tokens);
            let x = choose|x: int| 0 <= x < c.len() && c[x] == s;
            assert(takes_input_token(w.r, l, c[x]));
        }
    } else {
        reveal(leaves_ok);
        if !q.own.contains(s) {
            reveal(request_map_ok);
            reveal(request_ok);
            assert(request_ok(w, l, q));
            let x = choose|x: int| 0 <= x < c.len() && c[x] == s;
            assert(input_token_step(w, l, c[x]));
            reveal(input_token_step);
        }
        if aux_input_node(l, n) {
            lemma_value_leaf_apart(g, l, n, d.steps[s.0 as int].stage);
        }
        if !q.own.contains(s) {
            lemma_place_leaf(g, l, t, n);
        }
    }
}

// ---------------------------------------------------------------- The fed token
/// **The token that step `s` of `q` was fed is `q`'s own.** The step graph says which case it is,
/// never `engine_fed`: the engine puts a value into the leaf of a device-fed step too.
// verus-lint: allow(no-new-open-spec): `request_dependencies_and_leaves_valid`'s sentence on the fed word, read as stated by the claim's readers
pub open spec fn fed_from_emitted(w: Served, l: LinksV, q: ReqId, s: StepId) -> bool {
    match feed_parent(w.r.step_graph, l, s) {
        None => host_fed_ok(w, l, q, s),
        Some(_) => device_fed_ok(w, l, q, s),
    }
}

/// The host fed `s`: the leaf holds an emitted output of `q`'s own step right before `s`.
// verus-lint: allow(no-new-open-spec): a named piece of `request_dependencies_and_leaves_valid`'s fed word, read as stated by the claim's readers
pub open spec fn host_fed_ok(w: Served, l: LinksV, q: ReqId, s: StepId) -> bool {
    &&& leaf_fed(w, l, s)
    &&& parent(w.r.step_graph, s, l.input_edge) matches Some(p) && emitted_for(
        w,
        l,
        q,
        p,
        w.r.ingress[input_value(l, s)],
    )
}

/// The device fed `s`: its feed parent is `q`'s own step right before `s`. The leaf holds a value
/// that nothing computes on.
// verus-lint: allow(no-new-open-spec): a named piece of `request_dependencies_and_leaves_valid`'s fed word, read as stated by the claim's readers
pub open spec fn device_fed_ok(w: Served, l: LinksV, q: ReqId, s: StepId) -> bool {
    &&& leaf_fed(w, l, s)
    &&& feed_parent(w.r.step_graph, l, s) matches Some(p) && parent(w.r.step_graph, s, l.input_edge)
        == Some(p) && w.m.contains_key(q) && w.m[q].own.contains(p)
}

/// The engine put a value into the input leaf of step `s`.
// verus-lint: allow(no-new-open-spec): a named piece of `request_dependencies_and_leaves_valid`'s fed word, read as stated by the claim's readers
pub open spec fn leaf_fed(w: Served, l: LinksV, s: StepId) -> bool {
    takes_input_token(w.r, l, s) && w.r.engine_fed.contains(input_value(l, s))
}

/// An output of `q`'s own step `p` came back from the devices, and it is `x`. It may not have been
/// delivered yet.
#[verifier::opaque]
pub open spec fn emitted_for(w: Served, l: LinksV, q: ReqId, p: StepId, x: Tensor) -> bool {
    &&& w.m.contains_key(q) && w.m[q].own.contains(p)
    &&& exists|i: int|
        0 <= i < w.r.emitted.len() && (#[trigger] w.r.emitted[i]).value == (ValueId {
            step: p,
            node: l.output,
        }) && w.r.emitted[i].out == x
}

/// **The token that each kept step was fed is its request's own**: every step that the history `h`
/// committed, that is off its request's chain and took a token, from the host or from the device,
/// took one that its own request put out at the step before (`fed_from_emitted`). It speaks of the
/// steps that a rule kept, so it holds also of a rule that feeds proposed tokens: a proposed token
/// that was not the output before it is never kept. Of a step that was not kept it says nothing.
#[verifier::opaque]
pub open spec fn committed_fed_ok<S>(w: Served, l: LinksV, h: Deliveries<S>) -> bool {
    forall|i: int, j: int|
        #![trigger h[i].commit.steps[j]]
        0 <= i < h.len() && 0 <= j < h[i].commit.steps.len() ==> {
            let (q, s) = (h[i].req, h[i].commit.steps[j]);
            w.m.contains_key(q) && w.m[q].own.contains(s) && !chain_of(w.r, l, w.m[q]).contains(s)
                && (takes_input_token(w.r, l, s) || feed_parent(w.r.step_graph, l, s) is Some)
                ==> fed_from_emitted(w, l, q, s)
        }
}

/// A request's last input step is the last one of its chain. Where the first output step takes in
/// the last row, it is that step.
pub proof fn lemma_last_input_in_chain(w: Served, l: LinksV, q: ReqId)
    ensures
        last_input(w.r, l, w.m[q]) matches Some(s) ==> chain_of(w.r, l, w.m[q]).contains(s),
{
    if let Some(s) = last_input(w.r, l, w.m[q]) {
        let c = chain_of(w.r, l, w.m[q]);
        lemma_chain_rises(w.r.step_graph, l.input_edge, s);
        assert(c[c.len() - 1] == s);
    }
}

/// An output that means `x`, emitted at `q`'s own step `p`, is a source of a fed token, delivered
/// or not.
pub proof fn lemma_emitted_for(w: Served, l: LinksV, q: ReqId, p: StepId, k: nat, t: TensorDataV)
    requires
        w.m.contains_key(q) && w.m[q].own.contains(p),
        emitted_at(w.sem, w.r, k, p, l.output, t),
    ensures
        t.meaning(w.sem.codecs) matches Some(x) && emitted_for(w, l, q, p, x),
{
    reveal(emitted_at);
    reveal(emitted_for);
}

// ----------------------------------------------------------------
// `request_dependencies_and_leaves_valid`
/// Every value on a path of reads that starts at a value request `q` may read is one it may read.
proof fn lemma_path_of_request(
    w: Served,
    l: LinksV,
    t: ISet<GraphNodeId>,
    qid: ReqId,
    p: Seq<ValueId>,
    m: int,
)
    requires
        request_map_ok(w, l),
        links_ok(optimized_graph(w.d), l),
        local_ok(optimized_graph(w.d), l, t),
        step_graph_pads_ok(optimized_graph(w.d), w.r.step_graph),
        w.m.contains_key(qid),
        read_path(optimized_graph(w.d), w.r.step_graph, p),
        q_value(w, l, t, w.m[qid], p[0]),
        0 <= m < p.len(),
    ensures
        q_value(w, l, t, w.m[qid], p[m]),
    decreases m,
{
    if m > 0 {
        lemma_path_of_request(w, l, t, qid, p, m - 1);
        reveal(read_path);
        reveal(reads);
        let g = optimized_graph(w.d);
        let m1 = m - 1;
        assert(reads(g, w.r.step_graph, p[m1], p[m1 + 1]));
        let (i, j) = choose|i: int, j: int|
            0 <= i < input_ids(g, w.r.step_graph, p[m - 1]).len() && 0 <= j < input_ids(
                g,
                w.r.step_graph,
                p[m - 1],
            )[i].len() && #[trigger] input_ids(g, w.r.step_graph, p[m - 1])[i][j] == p[m];
        lemma_inputs_of_request(w, l, t, qid, p[m - 1], i, j);
    }
}

/// `request_dependencies_and_leaves_valid` holds under its premises: the request map, the other
/// leaves, the links on the deployment's graph, and padding only where the graph says.
pub proof fn lemma_request_dependencies_and_leaves_valid(
    w: Served,
    l: LinksV,
    place: spec_fn(Depth, GraphNodeId) -> TensorDataV,
    request: spec_fn(ReqInput, u64, Depth, GraphNodeId) -> TensorDataV,
)
    requires
        request_map_ok(w, l),
        leaves_ok(w, l, place, request),
        links_ok(optimized_graph(w.d), l),
        step_graph_pads_ok(optimized_graph(w.d), w.r.step_graph),
    ensures
        request_dependencies_and_leaves_valid(w, l, place, request),
{
    reveal(request_dependencies_and_leaves_valid);
    let t = lemma_local_set(optimized_graph(w.d), l);
    assert forall|qid: ReqId, p: Seq<ValueId>, m: int|
        w.m.contains_key(qid) && read_path(optimized_graph(w.d), w.r.step_graph, p)
            && w.m[qid].own.contains(p[0].step) && 0 <= m < p.len() implies #[trigger] q_value(
        w,
        l,
        t,
        w.m[qid],
        p[m],
    ) && (instantiated(optimized_graph(w.d), w.r.step_graph, p[m]) && leaf_env(
        w.d,
        w.r,
    ).contains_key(p[m]) ==> leaf_case(w, l, place, request, w.m[qid], p[m])) by {
        lemma_request_dependencies_and_leaves_valid_on_path(w, l, place, request, t, qid, p);
    }
}

/// **`request_dependencies_and_leaves_valid`**: along any path of reads that starts at a value of
/// an own step of request `q` (so also at every step delivered to `q`, by `steps_owned`), every
/// value is one `q` may read, and every instantiated leaf on the path is a padding zero, a weight,
/// `q`'s row at its place, an auxiliary input of `q`, the rule's leaf value for `q`, or a token the
/// engine fed at an own step off the chain.
pub proof fn lemma_request_dependencies_and_leaves_valid_on_path(
    w: Served,
    l: LinksV,
    place: spec_fn(Depth, GraphNodeId) -> TensorDataV,
    request: spec_fn(ReqInput, u64, Depth, GraphNodeId) -> TensorDataV,
    t: ISet<GraphNodeId>,
    qid: ReqId,
    p: Seq<ValueId>,
)
    requires
        request_map_ok(w, l),
        leaves_ok(w, l, place, request),
        links_ok(optimized_graph(w.d), l),
        local_ok(optimized_graph(w.d), l, t),
        step_graph_pads_ok(optimized_graph(w.d), w.r.step_graph),
        w.m.contains_key(qid),
        read_path(optimized_graph(w.d), w.r.step_graph, p),
        w.m[qid].own.contains(p[0].step),
    ensures
        forall|m: int| 0 <= m < p.len() ==> #[trigger] q_value(w, l, t, w.m[qid], p[m]),
        forall|m: int|
            0 <= m < p.len() && instantiated(optimized_graph(w.d), w.r.step_graph, p[m])
                && leaf_env(w.d, w.r).contains_key(p[m]) ==> #[trigger] leaf_case(
                w,
                l,
                place,
                request,
                w.m[qid],
                p[m],
            ),
{
    reveal(read_path);
    assert forall|m: int| 0 <= m < p.len() implies #[trigger] q_value(w, l, t, w.m[qid], p[m]) by {
        lemma_path_of_request(w, l, t, qid, p, m);
    }
    assert forall|m: int|
        0 <= m < p.len() && instantiated(optimized_graph(w.d), w.r.step_graph, p[m]) && leaf_env(
            w.d,
            w.r,
        ).contains_key(p[m]) implies #[trigger] leaf_case(w, l, place, request, w.m[qid], p[m]) by {
        lemma_path_of_request(w, l, t, qid, p, m);
        lemma_leaf_of_request(w, l, place, request, t, qid, p[m]);
    }
}

} // verus!
