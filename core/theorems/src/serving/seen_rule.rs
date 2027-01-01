//! **What an engine shows of the run as it was holds of the run as it is read** (`seen_read`). A
//! step that took its word on the GPU, whose word the host has read, has no feed edge there and
//! holds the word in its leaf. So each path of reads is one of the run as it was, each chain is the
//! same, and a step that goes on has the very word that the client got.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{env_matches, optimized_graph, policy_env_ok, seal_data};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{leaf_env, reachable, run_faults, run_misses, run_taint};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::emissions_explained::serve_holds::{serve_holds};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{
    group_whole, input_ids, instantiated, is_pad, looks_back, parent, step_graph_wf,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{
    aux_input_leaf, aux_input_step, keeps_aux_inputs, reads_no_aux_input, reads_own_aux_inputs,
    step_holds_aux_input, together_end, uses, uses_kind,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    chain_of, edge_chain, feed_parent, input_token_step, input_tokens, input_value, keeps_parents,
    leaf_case, leaf_value, load_step, local_ok, q_value, read_path, reads,
    request_dependencies_and_leaves_valid, served_step_context, steps_before,
    steps_before_on_edges, takes_input_token, took_input_tokens,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::{
    fed_by, feed_edge_apart, is_feed, join_right, seen_run, seen_step_graph, word_at, word_read,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    chain_ok, client_output_valid, ends_with, every_word, gave, given_before, goes_on,
    group_of_one, input_whole, load_alone, output_chain_reads_own_only, output_chain_valid_from,
    output_tokens_in_order, put_out_unread, request_id_of_attempt, segment_ok, segments_ok,
    token_came_from_host,
};
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::pre::{lemma_pre_intro};
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::serve_holds::{lemma_serve_holds};
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::{
    lemma_seen_leaf, lemma_seen_parent, lemma_seen_rest, lemma_seen_unfed, lemma_word_feed,
    lemma_word_out,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::joins::{join_apart, join_placed, leaf_filled, one_feed, reads_backed};
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::left::{lemma_sources_left};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::promised::{sources_promised};
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::serve::{emitted_reads, lemma_read_taint, theorem_serve_seen};
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::took::{theorem_joins_took};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::joins::{sources_apart};
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::unit::same::{lemma_join_ids, lemma_window_same};
use coral_spec::execution::plan_verifier::{Deployment, SemanticsEnv};
use coral_spec::execution::run::{Run};
use coral_spec::execution::session::{ClaimRule};
use coral_spec::model::eval::{Sem};
use coral_spec::model::graph::{DepWindow, EdgeId, GraphNodeId, StepId, ValueId};
use coral_spec::model::value::{TensorDataV};
use coral_spec::optimization::rewrite::{Pick};
use coral_spec::serving::links::{LinksV};
use coral_spec::serving::request::{Depth, ReqId, ReqInput, ReqSpec, Served};
use coral_spec::serving::seen::{TokenSources};
use coral_spec::serving::session::{ClientOutput, Segment};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::joins::{feed_facts};
use vstd::prelude::*;

verus! {

/// The run of `w` as it is read, where its steps take a word at `a`.
// verus-lint: allow(no-new-open-spec-theorems): one field of the served run, replaced
pub open spec fn seen_of(w: Served, a: TokenSources) -> Served {
    Served { r: seen_run(w.r, a, w.r.emitted), ..w }
}

/// The feed edge has no other use for the rule, and what a request brings has leaves of its own.
#[verifier::opaque]
pub open spec fn feed_alone_in(l: LinksV, a: TokenSources) -> bool {
    &&& feed_edge_apart(l, a) && forall|k: int|
        0 <= k < l.aux_input_kinds.len() ==> (#[trigger] l.aux_input_kinds[k]).leaf != l.input_node
    &&& l.feed matches Some(f) && f.from == l.output && l.fed
}

/// A step that took its word on the GPU has a leaf for it too, which the host filled; and two
/// outputs of one value are one word.
#[verifier::opaque]
pub open spec fn feeds_noted(w: Served, l: LinksV) -> bool {
    &&& forall|s: StepId| #[trigger]
        feed_parent(w.r.step_graph, l, s) is Some ==> w.r.engine_fed.contains(
            ValueId { step: s, node: l.input_node },
        ) && w.r.ingress.contains_key(ValueId { step: s, node: l.input_node })
    &&& forall|i: int, j: int|
        0 <= i < w.r.emitted.len() && 0 <= j < w.r.emitted.len() && (
        #[trigger] w.r.emitted[i]).value == (#[trigger] w.r.emitted[j]).value ==> w.r.emitted[i].out
            == w.r.emitted[j].out
}

/// The rule's own leaf values do not hang on how many steps in a row took their word on the GPU.
#[verifier::opaque]
pub open spec fn unfed_depths(
    a: TokenSources,
    place: spec_fn(Depth, GraphNodeId) -> TensorDataV,
    request: spec_fn(ReqInput, u64, Depth, GraphNodeId) -> TensorDataV,
) -> bool {
    forall|x: Depth, y: Depth, n: GraphNodeId|
        (forall|e: EdgeId| !is_feed(a, e) ==> x(e) == #[trigger] y(e)) ==> #[trigger] place(x, n)
            == #[trigger] place(y, n) && forall|q: ReqInput, z: u64| #[trigger]
            request(q, z, x, n) == request(q, z, y, n)
}

/// What the lemmas below ask of a run and its rule.
#[verifier::opaque]
pub open spec fn reads_so(w: Served, l: LinksV, a: TokenSources) -> bool {
    &&& l.feed is Some && a == word_at(w.d, l, every_word())
    &&& join_placed(w.d, a) && step_graph_wf(w.r.step_graph) && !is_feed(a, w.r.step_graph.group)
    &&& feed_alone_in(l, a) && feeds_noted(w, l)
}

/// The seen graph of steps is well formed, as the run's is.
pub proof fn lemma_seen_wf(w: Served, a: TokenSources)
    requires
        step_graph_wf(w.r.step_graph) && !is_feed(a, w.r.step_graph.group),
    ensures
        step_graph_wf(seen_of(w, a).r.step_graph),
{
    let (r, rd) = (w.r, w.r.emitted);
    let (x, d) = (seen_step_graph(r, a, rd), r.step_graph);
    lemma_seen_rest(r, a, rd);
    assert forall|i: int, e: EdgeId|
        0 <= i < x.steps.len() && #[trigger] x.steps[i].parents.contains_key(
            e,
        ) implies x.steps[i].parents[e].0 < i by {
        assert(d.steps[i].parents.contains_key(e));
    }
    assert forall|s: StepId| s.0 < x.steps.len() implies #[trigger] group_whole(x, s) by {
        assert(group_whole(d, s));
        reveal(group_whole);
        let z = d.steps[s.0 as int].last;
        assert forall|t: int| 0 <= t < d.steps.len() implies (#[trigger] x.steps[t]).last
            == d.steps[t].last by {}
        assert forall|t: int| s.0 < t <= z.0 implies (#[trigger] x.steps[t]).last == z && parent(
            x,
            StepId(t as nat),
            x.group,
        ) == Some(StepId((t - 1) as nat)) by {
            assert(d.steps[t].last == z);
            lemma_seen_parent(r, a, rd, StepId(t as nat), d.group);
        }
        assert forall|t: StepId, e: EdgeId| s.0 <= t.0 <= z.0 && e != x.group implies ((
        #[trigger] parent(x, t, e)) matches Some(p) ==> x.steps[p.0 as int].last != z) by {
            lemma_seen_parent(r, a, rd, t, e);
            if let Some(p) = parent(x, t, e) {
                assert(parent(d, t, e) == Some(p));
            }
        }
    }
}

/// The chain on an edge that is no feed edge.
pub proof fn lemma_chain_seen(w: Served, a: TokenSources, e: EdgeId, s: StepId)
    requires
        step_graph_wf(w.r.step_graph) && !is_feed(a, e),
    ensures
        edge_chain(seen_of(w, a).r.step_graph, e, s) == edge_chain(w.r.step_graph, e, s),
{
    reveal(edge_chain);
    let y = DepWindow { edge: e, lo: 0, hi: None, pick: Pick::Each };
    lemma_seen_rest(w.r, a, w.r.emitted);
    lemma_window_same(w.r, a, w.r.emitted, s, y);
}

/// The input chain of a request.
pub proof fn lemma_input_chain_seen(w: Served, l: LinksV, a: TokenSources, q: ReqSpec)
    requires
        reads_so(w, l, a),
    ensures
        chain_of(seen_of(w, a).r, l, q) == chain_of(w.r, l, q),
{
    reveal(reads_so);
    reveal(feed_alone_in);
    reveal(feed_edge_apart);
    lemma_seen_rest(w.r, a, w.r.emitted);
    lemma_seen_parent(w.r, a, w.r.emitted, StepId(q.first_out), l.input_edge);
    assert forall|s: StepId|
        edge_chain(seen_of(w, a).r.step_graph, l.input_edge, s) == edge_chain(
            w.r.step_graph,
            l.input_edge,
            s,
        ) by {
        lemma_chain_seen(w, a, l.input_edge, s);
    }
}

/// **What a value reads in the seen run, it read in the run.**
proof fn lemma_reads_seen(w: Served, l: LinksV, a: TokenSources, v: ValueId, u: ValueId)
    requires
        reads_so(w, l, a),
        reads(optimized_graph(w.d), seen_of(w, a).r.step_graph, v, u),
    ensures
        reads(optimized_graph(w.d), w.r.step_graph, v, u),
{
    reveal(reads_so);
    reveal(reads);
    let (g, d, x, rd) = (
        optimized_graph(w.d),
        w.r.step_graph,
        seen_of(w, a).r.step_graph,
        w.r.emitted,
    );
    lemma_seen_rest(w.r, a, rd);
    let (i, j) = choose|i: int, j: int|
        0 <= i < input_ids(g, x, v).len() && 0 <= j < input_ids(g, x, v)[i].len()
            && #[trigger] input_ids(g, x, v)[i][j] == u;
    let inp = g.nodes[v.node].inputs[i];
    if a.joins.contains(v.node) {
        lemma_join_ids(w.d, a, v.node, g, d, v.step);
        lemma_join_ids(w.d, a, v.node, g, x, v.step);
        if i > 0 {
            let k = i - 1;
            assert(fed_by(x, a, v.step, k) is Some);
            lemma_seen_parent(w.r, a, rd, v.step, a.feeds[k].edge);
            assert(fed_by(d, a, v.step, k) == fed_by(x, a, v.step, k));
        }
        assert(input_ids(g, d, v)[i] == input_ids(g, x, v)[i]);
        assert(input_ids(g, d, v)[i][j] == u);
    } else {
        assert(!is_feed(a, inp.window.edge) || !looks_back(inp)) by {
            reveal(join_placed);
        }
        lemma_window_same(w.r, a, rd, v.step, inp.window);
        assert(input_ids(g, d, v)[i] == input_ids(g, x, v)[i]);
        assert(input_ids(g, d, v)[i][j] == u);
    }
}

/// So a path of reads in the seen run is one in the run.
proof fn lemma_path_seen(w: Served, l: LinksV, a: TokenSources, p: Seq<ValueId>)
    requires
        reads_so(w, l, a),
        read_path(optimized_graph(w.d), seen_of(w, a).r.step_graph, p),
    ensures
        read_path(optimized_graph(w.d), w.r.step_graph, p),
{
    reveal(read_path);
    assert forall|m: int| 0 <= m < p.len() - 1 implies #[trigger] reads(
        optimized_graph(w.d),
        w.r.step_graph,
        p[m],
        p[m + 1],
    ) by {
        assert(reads(optimized_graph(w.d), seen_of(w, a).r.step_graph, p[m], p[m + 1]));
        lemma_reads_seen(w, l, a, p[m], p[m + 1]);
    }
}

/// A step that holds a value which a request brought holds it in the seen run.
pub proof fn lemma_brought_seen(
    w: Served,
    l: LinksV,
    a: TokenSources,
    k: int,
    e: StepId,
    v: TensorDataV,
)
    requires
        reads_so(w, l, a),
        0 <= k < l.aux_input_kinds.len(),
        step_holds_aux_input(served_step_context(w), l, l.aux_input_kinds[k], e, v),
    ensures
        step_holds_aux_input(served_step_context(seen_of(w, a)), l, l.aux_input_kinds[k], e, v),
{
    reveal(reads_so);
    reveal(feed_alone_in);
    reveal(feed_edge_apart);
    reveal(step_holds_aux_input);
    lemma_seen_rest(w.r, a, w.r.emitted);
    let leaf = ValueId { step: e, node: l.aux_input_kinds[k].leaf };
    lemma_seen_leaf(w.r, a, w.r.emitted, leaf);
    assert forall|y: EdgeId| y != l.load_edge implies #[trigger] parent(
        seen_of(w, a).r.step_graph,
        e,
        y,
    ) is None by {
        lemma_seen_parent(w.r, a, w.r.emitted, e, y);
        assert(parent(w.r.step_graph, e, y) is None);
    }
}

/// The same of a step and of a leaf of any kind of value.
pub proof fn lemma_brought_same(w: Served, l: LinksV, a: TokenSources, q: ReqInput)
    requires
        reads_so(w, l, a),
    ensures
        forall|e: StepId| #[trigger]
            aux_input_step(served_step_context(w), l, q, e) ==> aux_input_step(
                served_step_context(seen_of(w, a)),
                l,
                q,
                e,
            ),
        forall|v: ValueId| #[trigger]
            aux_input_leaf(served_step_context(w), l, q, v) ==> aux_input_leaf(
                served_step_context(seen_of(w, a)),
                l,
                q,
                v,
            ),
{
    reveal(aux_input_step);
    reveal(aux_input_leaf);
    assert forall|e: StepId| #[trigger]
        aux_input_step(served_step_context(w), l, q, e) implies aux_input_step(
        served_step_context(seen_of(w, a)),
        l,
        q,
        e,
    ) by {
        let (k, j) = choose|k: int, j: int|
            0 <= k < l.aux_input_kinds.len() && 0 < j < q.inputs.len() && (
            #[trigger] q.inputs[j]).name == (#[trigger] l.aux_input_kinds[k]).name
                && step_holds_aux_input(
                served_step_context(w),
                l,
                l.aux_input_kinds[k],
                e,
                q.inputs[j].data,
            );
        lemma_brought_seen(w, l, a, k, e, q.inputs[j].data);
    }
    assert forall|v: ValueId| #[trigger]
        aux_input_leaf(served_step_context(w), l, q, v) implies aux_input_leaf(
        served_step_context(seen_of(w, a)),
        l,
        q,
        v,
    ) by {
        let (k, j) = choose|k: int, j: int|
            0 <= k < l.aux_input_kinds.len() && 0 < j < q.inputs.len() && (
            #[trigger] q.inputs[j]).name == (#[trigger] l.aux_input_kinds[k]).name && v.node
                == l.aux_input_kinds[k].leaf && step_holds_aux_input(
                served_step_context(w),
                l,
                l.aux_input_kinds[k],
                v.step,
                q.inputs[j].data,
            );
        lemma_brought_seen(w, l, a, k, v.step, q.inputs[j].data);
    }
}

/// A step without a parent on the feed edge took no word that was read: its leaf is as it was.
proof fn lemma_unfed_leaf(w: Served, l: LinksV, a: TokenSources, s: StepId)
    requires
        reads_so(w, l, a),
        feed_parent(w.r.step_graph, l, s) is None,
    ensures
        feed_parent(seen_of(w, a).r.step_graph, l, s) is None,
        forall|v: ValueId| #[trigger]
            w.r.ingress.contains_key(v) && v.step == s ==> seen_of(w, a).r.ingress[v]
                == w.r.ingress[v],
{
    reveal(reads_so);
    if word_read(w.r, a, w.r.emitted, s) is Some {
        let i = lemma_word_feed(w.r, a, w.r.emitted, s);
        assert(i == 0 && fed_by(w.r.step_graph, a, s, 0) is Some);
    }
    lemma_seen_parent(w.r, a, w.r.emitted, s, l.feed->0.edge);
    lemma_seen_rest(w.r, a, w.r.emitted);
    assert forall|v: ValueId| #[trigger] w.r.ingress.contains_key(v) && v.step == s implies seen_of(
        w,
        a,
    ).r.ingress[v] == w.r.ingress[v] by {
        lemma_seen_leaf(w.r, a, w.r.emitted, v);
    }
}

/// How many steps come before a step on an edge that is no feed edge.
proof fn lemma_before_seen(w: Served, a: TokenSources, s: StepId, e: EdgeId)
    requires
        !is_feed(a, e),
    ensures
        steps_before(optimized_graph(w.d), seen_of(w, a).r.step_graph, s, e) == steps_before(
            optimized_graph(w.d),
            w.r.step_graph,
            s,
            e,
        ),
    decreases s.0,
{
    lemma_seen_rest(w.r, a, w.r.emitted);
    lemma_seen_parent(w.r, a, w.r.emitted, s, e);
    reveal_with_fuel(steps_before, 2);
    if let Some(p) = parent(w.r.step_graph, s, e) {
        lemma_before_seen(w, a, p, e);
    }
}

/// The value that the rule gives a leaf is the same.
pub proof fn lemma_leaf_value_seen(
    w: Served,
    l: LinksV,
    a: TokenSources,
    place: spec_fn(Depth, GraphNodeId) -> TensorDataV,
    request: spec_fn(ReqInput, u64, Depth, GraphNodeId) -> TensorDataV,
    q: ReqSpec,
    v: ValueId,
)
    requires
        unfed_depths(a, place, request),
    ensures
        leaf_value(seen_of(w, a), l, place, request, q, v.step, v.node) == leaf_value(
            w,
            l,
            place,
            request,
            q,
            v.step,
            v.node,
        ),
{
    let (x, y) = (
        steps_before_on_edges(optimized_graph(w.d), seen_of(w, a).r.step_graph, v.step),
        steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, v.step),
    );
    assert forall|e: EdgeId| !is_feed(a, e) implies x(e) == #[trigger] y(e) by {
        lemma_before_seen(w, a, v.step, e);
    }
    reveal(unfed_depths);
    assert(place(x, v.node) == place(y, v.node));
    assert(request(q.input, q.resolved_seed, x, v.node) == request(
        q.input,
        q.resolved_seed,
        y,
        v.node,
    ));
}

/// What a leaf is for a request, it is in the seen run.
proof fn lemma_leaf_seen(
    w: Served,
    l: LinksV,
    a: TokenSources,
    place: spec_fn(Depth, GraphNodeId) -> TensorDataV,
    request: spec_fn(ReqInput, u64, Depth, GraphNodeId) -> TensorDataV,
    q: ReqSpec,
    v: ValueId,
)
    requires
        reads_so(w, l, a) && unfed_depths(a, place, request),
        took_input_tokens(w.r, l, w.sem.codecs, chain_of(w.r, l, q), input_tokens(q.input)),
        w.r.ingress.contains_key(v) || is_pad(optimized_graph(w.d), w.r.step_graph, v.step)
            || optimized_graph(w.d).kinds[optimized_graph(w.d).nodes[v.node].op] is Weight,
        leaf_case(w, l, place, request, q, v),
    ensures
        leaf_case(seen_of(w, a), l, place, request, q, v),
{
    let z = seen_of(w, a);
    let c = chain_of(w.r, l, q);
    lemma_input_chain_seen(w, l, a, q);
    lemma_brought_same(w, l, a, q.input);
    lemma_leaf_value_seen(w, l, a, place, request, q, v);
    lemma_seen_rest(w.r, a, w.r.emitted);
    lemma_seen_leaf(w.r, a, w.r.emitted, v);
    assert(a.leaf == l.input_node) by {
        reveal(reads_so);
    }
    assert(v.node == l.input_node && c.contains(v.step) ==> z.r.ingress[v] == w.r.ingress[v]) by {
        if v.node == l.input_node && c.contains(v.step) {
            reveal(took_input_tokens);
            let i = choose|i: int| 0 <= i < c.len() && c[i] == v.step;
            assert(takes_input_token(w.r, l, c[i]));
            assert(feed_parent(w.r.step_graph, l, c[i]) is None);
            lemma_unfed_leaf(w, l, a, v.step);
            assert(v == (ValueId { step: v.step, node: v.node }));
        }
    }
    reveal(leaf_case);
}

/// **Each request reads only its own values in the seen run.**
pub proof fn lemma_dependencies_seen(
    w: Served,
    l: LinksV,
    a: TokenSources,
    place: spec_fn(Depth, GraphNodeId) -> TensorDataV,
    request: spec_fn(ReqInput, u64, Depth, GraphNodeId) -> TensorDataV,
)
    requires
        reads_so(w, l, a) && unfed_depths(a, place, request),
        forall|q: ReqId| #[trigger] w.m.contains_key(q) ==> input_whole(w, l, w.m[q]),
        request_dependencies_and_leaves_valid(w, l, place, request),
    ensures
        request_dependencies_and_leaves_valid(seen_of(w, a), l, place, request),
{
    let z = seen_of(w, a);
    let g = optimized_graph(w.d);
    reveal(request_dependencies_and_leaves_valid);
    let t = choose|t: ISet<GraphNodeId>| #[trigger]
        local_ok(g, l, t) && forall|qid: ReqId, p: Seq<ValueId>, m: int|
            #![trigger q_value(w, l, t, w.m[qid], p[m])]
            w.m.contains_key(qid) && read_path(g, w.r.step_graph, p) && w.m[qid].own.contains(
                p[0].step,
            ) && 0 <= m < p.len() ==> q_value(w, l, t, w.m[qid], p[m]) && (instantiated(
                g,
                w.r.step_graph,
                p[m],
            ) && leaf_env(w.d, w.r).contains_key(p[m]) ==> leaf_case(
                w,
                l,
                place,
                request,
                w.m[qid],
                p[m],
            ));
    lemma_seen_rest(w.r, a, w.r.emitted);
    assert forall|qid: ReqId, p: Seq<ValueId>, m: int|
        #![trigger q_value(z, l, t, z.m[qid], p[m])]
        z.m.contains_key(qid) && read_path(g, z.r.step_graph, p) && z.m[qid].own.contains(p[0].step)
            && 0 <= m < p.len() implies q_value(z, l, t, z.m[qid], p[m]) && (instantiated(
        g,
        z.r.step_graph,
        p[m],
    ) && leaf_env(z.d, z.r).contains_key(p[m]) ==> leaf_case(
        z,
        l,
        place,
        request,
        z.m[qid],
        p[m],
    )) by {
        let (q, v) = (w.m[qid], p[m]);
        lemma_path_seen(w, l, a, p);
        assert(q_value(w, l, t, q, v));
        lemma_input_chain_seen(w, l, a, q);
        lemma_brought_same(w, l, a, q.input);
        assert(load_step(w, l, v.step) ==> load_step(z, l, v.step));
        if instantiated(g, z.r.step_graph, v) && leaf_env(z.d, z.r).contains_key(v) {
            lemma_seen_leaf(w.r, a, w.r.emitted, v);
            assert(leaf_env(w.d, w.r).contains_key(v));
            assert(input_whole(w, l, q));
            reveal(input_whole);
            lemma_leaf_seen(w, l, a, place, request, q, v);
        }
    }
}

/// **A request took in its whole input in the seen run.**
pub proof fn lemma_input_seen(w: Served, l: LinksV, a: TokenSources, q: ReqSpec)
    requires
        reads_so(w, l, a),
        input_whole(w, l, q),
    ensures
        input_whole(seen_of(w, a), l, q),
{
    let z = seen_of(w, a);
    let (c, f) = (chain_of(w.r, l, q), StepId(q.first_out));
    reveal(input_whole);
    lemma_input_chain_seen(w, l, a, q);
    lemma_seen_rest(w.r, a, w.r.emitted);
    assert(took_input_tokens(z.r, l, z.sem.codecs, c, input_tokens(q.input))) by {
        reveal(took_input_tokens);
        assert forall|i: int| 0 <= i < c.len() implies #[trigger] takes_input_token(z.r, l, c[i])
            && feed_parent(z.r.step_graph, l, c[i]) is None && input_tokens(q.input)[i].meaning(
            z.sem.codecs,
        ) == Some(z.r.ingress[input_value(l, c[i])]) by {
            assert(takes_input_token(w.r, l, c[i]));
            lemma_unfed_leaf(w, l, a, c[i]);
        }
    }
    assert forall|i: int| 0 <= i < c.len() implies input_token_step(z, l, #[trigger] c[i])
        && !is_pad(optimized_graph(z.d), z.r.step_graph, c[i]) by {
        assert(input_token_step(w, l, c[i]));
        reveal(input_token_step);
    }
    assert forall|s: StepId, k: int| 0 <= k < l.aux_input_kinds.len() implies parent(
        z.r.step_graph,
        s,
        (#[trigger] l.aux_input_kinds[k]).edge,
    ) == #[trigger] parent(w.r.step_graph, s, l.aux_input_kinds[k].edge) by {
        reveal(reads_so);
        reveal(feed_alone_in);
        reveal(feed_edge_apart);
        lemma_seen_parent(w.r, a, w.r.emitted, s, l.aux_input_kinds[k].edge);
    }
    assert forall|i: int| 0 <= i < c.len() implies ends_with(
        z.r.step_graph,
        c,
        i,
        together_end(l, q.input, i),
    ) by {
        assert(reads_own_aux_inputs(served_step_context(w), l, q.input, c[i], i));
        assert(input_token_step(w, l, c[i]));
        reveal(input_token_step);
    }
    assert forall|i: int| 0 <= i < c.len() implies reads_own_aux_inputs(
        served_step_context(z),
        l,
        q.input,
        #[trigger] c[i],
        i,
    ) by {
        assert(reads_own_aux_inputs(served_step_context(w), l, q.input, c[i], i));
        reveal(reads_own_aux_inputs);
        assert forall|k: int| 0 <= k < l.aux_input_kinds.len() implies uses_kind(
            served_step_context(z),
            l,
            #[trigger] l.aux_input_kinds[k],
            q.input,
            c[i],
            i,
        ) by {
            assert(uses_kind(served_step_context(w), l, l.aux_input_kinds[k], q.input, c[i], i));
            assert(parent(z.r.step_graph, c[i], l.aux_input_kinds[k].edge) == parent(
                w.r.step_graph,
                c[i],
                l.aux_input_kinds[k].edge,
            ));
            if let Some(j) = uses(l.aux_input_kinds[k], q.input, i) {
                lemma_brought_seen(
                    w,
                    l,
                    a,
                    k,
                    parent(w.r.step_graph, c[i], l.aux_input_kinds[k].edge)->0,
                    q.input.inputs[j as int].data,
                );
            }
        }
    }
    lemma_seen_parent(w.r, a, w.r.emitted, f, l.across);
    lemma_seen_parent(w.r, a, w.r.emitted, f, l.within);
    reveal(keeps_aux_inputs);
    reveal(reads_no_aux_input);
}

/// A step that goes on does so in the seen run, on the word that the run wrote down for the step
/// before it.
proof fn lemma_goes_on_seen(
    w: Served,
    l: LinksV,
    a: TokenSources,
    s: StepId,
    p: StepId,
    out: TensorDataV,
)
    requires
        reads_so(w, l, a),
        goes_on(w, l, s, p, out),
        feed_parent(w.r.step_graph, l, s) is None || gave(w, l, p, out),
    ensures
        goes_on(seen_of(w, a), l, s, p, out),
{
    let (z, rd, id) = (seen_of(w, a), w.r.emitted, ValueId { step: s, node: l.input_node });
    lemma_seen_rest(w.r, a, rd);
    reveal(reads_so);
    reveal(feed_alone_in);
    reveal(feed_edge_apart);
    lemma_seen_parent(w.r, a, rd, s, l.across);
    lemma_seen_parent(w.r, a, rd, s, l.within);
    assert(keeps_parents(z.r.step_graph, s, p, l.kept)) by {
        reveal(keeps_parents);
        assert forall|k: int| 0 <= k < l.kept.len() implies parent(
            z.r.step_graph,
            s,
            #[trigger] l.kept[k],
        ) == parent(z.r.step_graph, p, l.kept[k]) by {
            lemma_seen_parent(w.r, a, rd, s, l.kept[k]);
            lemma_seen_parent(w.r, a, rd, p, l.kept[k]);
            assert(parent(w.r.step_graph, s, l.kept[k]) == parent(w.r.step_graph, p, l.kept[k]));
        }
    }
    let f = l.feed->0;
    lemma_seen_parent(w.r, a, rd, s, f.edge);
    if feed_parent(w.r.step_graph, l, s) is None {
        lemma_unfed_leaf(w, l, a, s);
        assert(w.r.ingress.contains_key(id));
    } else if word_read(w.r, a, rd, s) is Some {
        let i = lemma_word_feed(w.r, a, rd, s);
        let v = ValueId { step: p, node: l.output };
        assert(i == 0 && fed_by(w.r.step_graph, a, s, 0) == Some(v));
        let k = lemma_word_out(rd, a, v);
        reveal(gave);
        let e = choose|e: int|
            0 <= e < rd.len() && (#[trigger] rd[e]).value == v && TensorDataV::meaning(
                out,
                w.sem.codecs,
            ) == Some(rd[e].out);
        reveal(feeds_noted);
        assert(rd[k].out == rd[e].out);
        lemma_seen_leaf(w.r, a, rd, id);
        assert(is_feed(a, f.edge)) by {
            reveal(is_feed);
            assert(a.feeds[0].edge == f.edge);
        }
    }
}

/// No output that a later run gives reads one of the words that it was told, in the seen run.
proof fn lemma_unread_seen(w: Served, l: LinksV, a: TokenSources, c: Seq<StepId>, from: nat)
    requires
        reads_so(w, l, a),
        put_out_unread(w, l, c, from),
    ensures
        put_out_unread(seen_of(w, a), l, c, from),
{
    let z = seen_of(w, a);
    reveal(put_out_unread);
    assert forall|x: Seq<ValueId>, m: int, i: int, j: int|
        #![trigger read_path(optimized_graph(z.d), z.r.step_graph, x), x[m], c[i], c[j]]
        read_path(optimized_graph(z.d), z.r.step_graph, x) && 0 <= m < x.len() && 0 <= j < from <= i
            < c.len() && x[0] == (ValueId { step: c[i], node: l.output }) implies x[m] != (ValueId {
        step: c[j],
        node: l.output,
    }) by {
        lemma_path_seen(w, l, a, x);
    }
}

/// A chain of a request's own steps, in the seen run.
pub proof fn lemma_chain_from_seen(
    w: Served,
    rule: ClaimRule,
    a: TokenSources,
    p: ReqId,
    c: Seq<StepId>,
    ys: Seq<TensorDataV>,
    from: nat,
)
    requires
        reads_so(w, rule.links, a),
        output_chain_valid_from(w, rule.links, rule.valid, p, c, ys, from),
    ensures
        output_chain_valid_from(seen_of(w, a), rule.links, rule.valid, p, c, ys, from),
{
    let (z, l) = (seen_of(w, a), rule.links);
    lemma_seen_rest(w.r, a, w.r.emitted);
    reveal(output_chain_valid_from);
    reveal(chain_ok);
    assert forall|x: StepId, y: TensorDataV| #[trigger] gave(w, l, x, y) implies gave(
        z,
        l,
        x,
        y,
    ) by {
        reveal(gave);
        let e = choose|e: int|
            0 <= e < w.r.emitted.len() && (#[trigger] w.r.emitted[e]).value == (ValueId {
                step: x,
                node: l.output,
            }) && TensorDataV::meaning(y, w.sem.codecs) == Some(w.r.emitted[e].out);
        assert(z.r.emitted[e] == w.r.emitted[e]);
    }
    assert forall|i: int| 0 <= i < c.len() implies z.m[p].own.contains(#[trigger] c[i])
        && rule.valid.contains(ys[i]) && (from <= i ==> gave(z, l, c[i], ys[i])) by {
        assert(w.m[p].own.contains(c[i]));
        assert(from <= i ==> gave(w, l, c[i], ys[i]));
    }
    assert forall|i: int| 0 < i < c.len() implies goes_on(
        z,
        l,
        #[trigger] c[i],
        c[i - 1],
        ys[i - 1],
    ) by {
        assert(goes_on(w, l, c[i], c[i - 1], ys[i - 1]));
        assert(w.m[p].own.contains(c[i - 1]));
        if from <= i - 1 {
            assert(gave(w, l, c[i - 1], ys[i - 1]));
        } else {
            assert(token_came_from_host(w, l, c[i]));
        }
        lemma_goes_on_seen(w, l, a, c[i], c[i - 1], ys[i - 1]);
    }
    if from > 0 {
        assert forall|i: int| 0 < i <= from && i < c.len() implies token_came_from_host(
            z,
            l,
            #[trigger] c[i],
        ) by {
            assert(token_came_from_host(w, l, c[i]));
            lemma_unfed_leaf(w, l, a, c[i]);
        }
        lemma_unread_seen(w, l, a, c, from);
    }
}

/// And it reads nothing but itself and the request's input.
proof fn lemma_alone_seen(w: Served, l: LinksV, a: TokenSources, p: ReqId, c: Seq<StepId>)
    requires
        reads_so(w, l, a),
        output_chain_reads_own_only(w, l, p, c),
    ensures
        output_chain_reads_own_only(seen_of(w, a), l, p, c),
{
    let z = seen_of(w, a);
    lemma_seen_rest(w.r, a, w.r.emitted);
    reveal(output_chain_reads_own_only);
    lemma_input_chain_seen(w, l, a, w.m[p]);
    lemma_brought_same(w, l, a, w.m[p].input);
    assert forall|i: int| 0 <= i < c.len() implies #[trigger] group_of_one(
        z.r.step_graph,
        c[i],
    ) by {
        assert(group_of_one(w.r.step_graph, c[i]));
    }
    assert forall|x: Seq<ValueId>, m: int|
        #![trigger read_path(optimized_graph(z.d), z.r.step_graph, x), x[m]]
        read_path(optimized_graph(z.d), z.r.step_graph, x) && c.contains(x[0].step) && 0 <= m
            < x.len() implies {
        ||| c.contains(x[m].step)
        ||| chain_of(z.r, l, z.m[p]).contains(x[m].step)
        ||| is_pad(optimized_graph(z.d), z.r.step_graph, x[m].step)
        ||| load_alone(z, l, x[m].node)
        ||| aux_input_step(served_step_context(z), l, z.m[p].input, x[m].step)
    } by {
        lemma_path_seen(w, l, a, x);
    }
}

/// One run's part of the answer to request `of.0`, whose later runs are `of.1`, in the seen run.
proof fn lemma_segment_seen(
    w: Served,
    rule: ClaimRule,
    a: TokenSources,
    of: (ReqId, Seq<ReqId>),
    segs: Seq<Segment>,
    outs: Seq<TensorDataV>,
    k: int,
)
    requires
        reads_so(w, rule.links, a),
        segment_ok(w, rule, of.0, of.1, segs, outs, k),
    ensures
        segment_ok(seen_of(w, a), rule, of.0, of.1, segs, outs, k),
{
    reveal(segment_ok);
    let (p, c, from) = (
        request_id_of_attempt(of.0, of.1, segs[k].run),
        segs[k].steps,
        given_before(segs, k),
    );
    lemma_chain_from_seen(w, rule, a, p, c, outs.take(c.len() as int), from);
    lemma_alone_seen(w, rule.links, a, p, c);
}

/// **What a client was told is its own in the seen run.**
pub proof fn lemma_told_seen(
    w: Served,
    rule: ClaimRule,
    a: TokenSources,
    again: Seq<ReqId>,
    q: ReqId,
    x: ClientOutput,
)
    requires
        reads_so(w, rule.links, a),
        client_output_valid(w, rule, again, q, x),
    ensures
        client_output_valid(seen_of(w, a), rule, again, q, x),
{
    reveal(client_output_valid);
    let z = seen_of(w, a);
    if x.chunks.len() > 0 || x.done {
        let (segs, outs) = choose|segs: Seq<Segment>, outs: Seq<TensorDataV>| #[trigger]
            segments_ok(w, rule, q, again, segs, outs) && output_tokens_in_order(x, outs) && (
            rule.cut)(w.m[q].input, x, outs);
        assert(segments_ok(z, rule, q, again, segs, outs)) by {
            reveal(segments_ok);
            assert forall|k: int| 0 <= k < segs.len() implies #[trigger] segment_ok(
                z,
                rule,
                q,
                again,
                segs,
                outs,
                k,
            ) by {
                assert(segment_ok(w, rule, q, again, segs, outs, k));
                lemma_segment_seen(w, rule, a, (q, again), segs, outs, k);
            }
        }
    }
}

/// The faults and the misses are the records', and the run as it is read has those of the run as it
/// was.
pub proof fn lemma_seen_taint(sem: Sem, d: Deployment, r: Run, a: TokenSources)
    ensures
        run_taint(sem, d, seen_run(r, a, r.emitted)) == run_taint(sem, d, r),
{
    lemma_seen_rest(r, a, r.emitted);
    lemma_read_taint(sem, d, r, a, r.emitted);
    assert((Run { emitted: r.emitted, ..seen_run(r, a, r.emitted) }) == seen_run(r, a, r.emitted));
}

/// So has it their faults and their misses, each alone.
pub proof fn lemma_seen_misses(sem: Sem, d: Deployment, r: Run, a: TokenSources)
    ensures
        run_faults(sem.codecs, d, seen_run(r, a, r.emitted)) == run_faults(sem.codecs, d, r),
        run_misses(sem, d, seen_run(r, a, r.emitted)) == run_misses(sem, d, r),
{
    let y = seen_run(r, a, r.emitted);
    lemma_seen_rest(r, a, r.emitted);
    reveal(run_misses);
    assert(run_faults(sem.codecs, d, y) =~= run_faults(sem.codecs, d, r));
    assert(run_misses(sem, d, y) =~= run_misses(sem, d, r));
}

/// **The values of the run as it is read are the reference's**, but behind a fault or a miss.
pub proof fn lemma_serve_read(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, a: TokenSources)
    requires
        seal_data(d, pe) && policy_env_ok(pe) && env_matches(pe, sem) && reachable(sem, d, r),
        feed_facts(sem, d, r, a),
    ensures
        serve_holds(sem, d, seen_run(r, a, r.emitted)),
{
    reveal(feed_facts);
    if a.feeds.len() == 0 {
        lemma_seen_unfed(r, a, r.emitted);
        lemma_serve_holds(pe, sem, d, r);
    } else {
        lemma_pre_intro(pe, sem, d, r);
        lemma_sources_left(pe, sem, d, r, a);
        theorem_joins_took(pe, sem, d, r, a, r.emitted);
        assert(emitted_reads(r) == r.emitted);
        theorem_serve_seen(pe, sem, d, r, a);
        lemma_seen_rest(r, a, r.emitted);
        assert((Run { emitted: r.emitted, ..seen_run(r, a, r.emitted) }) == seen_run(
            r,
            a,
            r.emitted,
        ));
    }
}

} // verus!
