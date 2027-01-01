//! `lemma_derive_clean_exact`, shared pieces: the opaque premises (`explains_optimized_graph`,
//! `is_reference_env`, `clean_set`) with one elimination lemma per fact, how a rewired node's
//! optimized-graph inputs mirror its base's reference-graph inputs (`lemma_ids_mirror`), the
//! closing step for a node computed from inputs equal to its reference inputs
//! (`lemma_agree_finish`), and the lemmas about windows over the step graph that make the
//! inductions end (`lemma_lands`, `lemma_input_smaller`).
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::expand_lemmas::lemmas::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

/// The exact reference world (`reference_env`'s world).
pub open spec fn exact_reference_context(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
) -> EvaluationContext {
    EvaluationContext {
        operator_graph: g1,
        step_graph,
        policy: exact_only_policy(p),
        codecs: no_codecs(),
        ingress,
        weights,
    }
}

/// The reference-graph value an optimized-graph value stands for: the same step, its base.
pub open spec fn base_val(w: ValueId) -> ValueId {
    ValueId { step: w.step, node: base_id(w.node) }
}

// ---------------------------------------------------------------- The measure over the step graph
/// Along edge `e`, the ancestor of `s` at distance `k <= depth` exists, has depth `depth(s) - k`,
/// and is strictly earlier than `s` when `k >= 1`.
pub proof fn lemma_ancestor_earlier(d: StepGraph, s: StepId, e: EdgeId, k: nat)
    requires
        k <= depth(d, s, e),
    ensures
        ancestor(d, s, e, k) is Some,
        depth(d, ancestor(d, s, e, k).unwrap(), e) == depth(d, s, e) - k,
        ancestor(d, s, e, k).unwrap().0 <= s.0,
        k >= 1 ==> ancestor(d, s, e, k).unwrap().0 < s.0,
    decreases k,
{
    if k > 0 {
        lemma_ancestor_earlier(d, s, e, (k - 1) as nat);
        let a = ancestor(d, s, e, (k - 1) as nat).unwrap();
        assert(depth(d, a, e) >= 1);
        // depth(a) > 0 only through its parent branch.
        assert(parent(d, a, e) is Some && parent(d, a, e).unwrap().0 < a.0);
    }
}

/// Every step a window that looks back reaches from `s` is `s` itself (only when the window starts
/// at 0) or strictly earlier.
pub proof fn lemma_window_earlier(d: StepGraph, s: StepId, w: DepWindow, j: int)
    requires
        !holds_group(d, w),
        0 <= j < window_steps(d, s, w).len(),
    ensures
        window_steps(d, s, w)[j].0 < s.0 || (window_steps(d, s, w)[j] == s && w.lo == 0),
{
    if let Pick::Ends(b) = w.pick {
        let back = crate::optimization::graph::lemma_end_at(d, s, w, b, j);
        lemma_ancestor_earlier(d, s, w.edge, back);
        return;
    }
    let reach: nat = depth(d, s, w.edge) + 1;
    let top: nat = match w.hi {
        Some(h) => if h < reach {
            h
        } else {
            reach
        },
        None => reach,
    };
    assert(w.lo < top);
    let k: nat = (top - 1 - j) as nat;
    assert(window_steps(d, s, w)[j] == ancestor(d, s, w.edge, k).unwrap());
    assert(k <= depth(d, s, w.edge));
    lemma_ancestor_earlier(d, s, w.edge, k);
    if k == 0 {
        assert(w.lo == 0);
    }
}

/// **Where step `s` stands in the order in which values are defined**: at the last step of its
/// group if the group is whole. `grouped`: some input of the graph reads whole groups. If none
/// does, each step stands for itself.
// verus-lint: allow(no-new-open-spec-theorems): the switch between a graph with groups and one without, one case each
pub open spec fn turn(grouped: bool, d: StepGraph, s: StepId) -> nat {
    if grouped {
        group_end(d, s).0
    } else {
        s.0
    }
}

/// No step stands earlier than itself.
pub proof fn lemma_turn_late(grouped: bool, d: StepGraph, s: StepId)
    ensures
        s.0 <= turn(grouped, d, s),
{
    reveal(group_whole);
}

/// **Where each step is the last of its own group and no parent comes later, every group is
/// whole.**
pub proof fn lemma_lone_whole(d: StepGraph)
    requires
        forall|i: int| 0 <= i < d.steps.len() ==> (#[trigger] d.steps[i]).last == StepId(i as nat),
        forall|i: int, e: EdgeId|
            0 <= i < d.steps.len() && #[trigger] d.steps[i].parents.contains_key(e)
                ==> d.steps[i].parents[e].0 < i,
    ensures
        step_graph_wf(d),
{
    assert forall|s: StepId| s.0 < d.steps.len() implies #[trigger] group_whole(d, s) by {
        reveal(group_whole);
        assert(d.steps[s.0 as int].last == StepId(s.0 as int as nat));
        assert forall|t: StepId, e: EdgeId|
            s.0 <= t.0 <= s.0 && (#[trigger] parent(d, t, e)) is Some implies d.steps[(parent(
            d,
            t,
            e,
        )->0).0 as int].last != s by {
            assert(d.steps[t.0 as int].parents.contains_key(e));
            assert(d.steps[(parent(d, t, e)->0).0 as int].last.0 < s.0);
        }
    }
}

/// A step in a group of its own stands at itself.
pub proof fn lemma_turn_alone(grouped: bool, d: StepGraph, s: StepId)
    requires
        s.0 < d.steps.len() ==> d.steps[s.0 as int].last == s,
    ensures
        turn(grouped, d, s) == s.0,
{
}

/// A step of the group of `u` after `u` stands where `u` does.
pub(crate) proof fn lemma_turn_in_group(d: StepGraph, u: StepId, s: StepId)
    requires
        u.0 < d.steps.len() && group_whole(d, u),
        u.0 <= s.0 <= d.steps[u.0 as int].last.0,
    ensures
        s.0 < d.steps.len() && group_whole(d, s),
        d.steps[s.0 as int].last == d.steps[u.0 as int].last,
{
    reveal(group_whole);
}

/// An earlier step stands no later than `s`, whatever graph of steps it is; where it stands at the
/// same place, the two are of one group.
proof fn lemma_turn_mono(d: StepGraph, u: StepId, s: StepId)
    requires
        u.0 < s.0 < d.steps.len(),
    ensures
        turn(true, d, u) <= turn(true, d, s),
        turn(true, d, u) == turn(true, d, s) ==> group_whole(d, u) && s.0
            <= d.steps[u.0 as int].last.0,
{
    lemma_turn_late(true, d, s);
    if group_whole(d, u) && s.0 <= d.steps[u.0 as int].last.0 {
        lemma_turn_in_group(d, u, s);
    }
}

/// An ancestor in the same group lies along the groups' edge: a step of a group has no parent in it
/// along another.
proof fn lemma_inner_edge(d: StepGraph, s: StepId, e: EdgeId, n: nat)
    requires
        1 <= n <= depth(d, s, e),
        s.0 < d.steps.len(),
        ({
            let u = ancestor(d, s, e, n).unwrap();
            group_whole(d, u) && s.0 <= d.steps[u.0 as int].last.0
        }),
    ensures
        e == d.group,
{
    let u = ancestor(d, s, e, n).unwrap();
    lemma_ancestor_earlier(d, s, e, n);
    lemma_ancestor_earlier(d, s, e, 1);
    let q = ancestor(d, s, e, 1).unwrap();
    assert(ancestor(d, s, e, 0) == Some(s));
    assert(parent(d, s, e) == Some(q));
    lemma_ancestor_between(d, s, e, 1, n);
    lemma_turn_in_group(d, u, s);
    lemma_turn_in_group(d, u, q);
    reveal(group_whole);
}

/// A further ancestor is no later one.
proof fn lemma_ancestor_between(d: StepGraph, s: StepId, e: EdgeId, m: nat, n: nat)
    requires
        m <= n <= depth(d, s, e),
    ensures
        ancestor(d, s, e, m) is Some && ancestor(d, s, e, n) is Some,
        ancestor(d, s, e, n).unwrap().0 <= ancestor(d, s, e, m).unwrap().0,
    decreases n,
{
    lemma_ancestor_earlier(d, s, e, n);
    lemma_ancestor_earlier(d, s, e, m);
    if m < n {
        lemma_ancestor_between(d, s, e, m, (n - 1) as nat);
        lemma_ancestor_earlier(d, s, e, (n - 1) as nat);
        assert(ancestor(d, s, e, n) == parent(d, ancestor(d, s, e, (n - 1) as nat).unwrap(), e));
    }
}

/// **Every step that a read lands on stands earlier than the reader, or at the same place**, in any
/// graph of steps; and at the same place only through a window that includes the reader's own step
/// or goes along the groups' edge. The form of a window is looked at here and nowhere else in the
/// inductions.
pub proof fn lemma_lands(grouped: bool, d: StepGraph, s: StepId, w: DepWindow, j: int)
    requires
        holds_group(d, w) ==> grouped,
        0 <= j < window_steps(d, s, w).len(),
    ensures
        ({
            let u = window_steps(d, s, w)[j];
            turn(grouped, d, u) < turn(grouped, d, s) || (turn(grouped, d, u) == turn(grouped, d, s)
                && (w.lo == 0 || grouped && w.edge == d.group))
        }),
{
    let u = window_steps(d, s, w)[j];
    if holds_group(d, w) {
        let z = group_end(d, s);
        lemma_group_member(d, s, w, j);
        lemma_turn_late(true, d, s);
        if s.0 < d.steps.len() {
            if group_whole(d, s) {
                lemma_turn_in_group(d, s, z);
            }
            assert(group_end(d, z) == z);
            if u != z {
                lemma_turn_mono(d, u, z);
            }
        } else {
            assert(depth(d, s, w.edge) == 0 && parent(d, s, w.edge) is None);
        }
    } else {
        lemma_window_earlier(d, s, w, j);
        if u != s && grouped {
            let n = lemma_window_dist(d, s, w, j);
            if s.0 < d.steps.len() {
                lemma_turn_mono(d, u, s);
                if turn(true, d, u) == turn(true, d, s) {
                    lemma_inner_edge(d, s, w.edge, n);
                }
            } else {
                assert(parent(d, s, w.edge) is None);
                assert(depth(d, s, w.edge) == 0);
            }
        }
    }
}

/// Member `j` of a window that holds the reader's group is on the chain, no later than the group's
/// end, and near the reader or of its group.
pub proof fn lemma_group_member(d: StepGraph, s: StepId, w: DepWindow, j: int)
    requires
        holds_group(d, w),
        0 <= j < window_steps(d, s, w).len(),
    ensures
        ({
            let (u, z) = (window_steps(d, s, w)[j], group_end(d, s));
            &&& u.0 <= z.0 && (u == z || 0 < depth(d, z, w.edge))
            &&& chain_steps(d, z, w.edge).contains(u)
            &&& near(d, s, w, u) || group_end(d, u) == z
        }),
{
    let z = group_end(d, s);
    let all = DepWindow { edge: w.edge, lo: 0, hi: None, pick: Pick::Each };
    let i = lemma_filter_from(chain_steps(d, z, w.edge), taken(d, s, w), j);
    assert(window_steps(d, z, all) == chain_steps(d, z, w.edge));
    lemma_window_earlier(d, z, all, i);
    if depth(d, z, w.edge) == 0 {
        assert(ancestor(d, z, w.edge, 0) == Some(z));
    }
}

/// What a filter keeps, the sequence has.
pub proof fn lemma_filter_from<A>(s: Seq<A>, p: spec_fn(A) -> bool, j: int) -> (i: int)
    requires
        0 <= j < s.filter(p).len(),
    ensures
        0 <= i < s.len() && s[i] == s.filter(p)[j] && p(s[i]),
    decreases s.len(),
{
    reveal(Seq::filter);
    let r = s.drop_last();
    if j < r.filter(p).len() {
        let i = lemma_filter_from(r, p, j);
        assert(r[i] == s[i]);
        i
    } else {
        s.len() - 1
    }
}

/// Two filters that agree on the sequence keep the same.
pub proof fn lemma_filter_same<A>(s: Seq<A>, p: spec_fn(A) -> bool, q: spec_fn(A) -> bool)
    requires
        forall|i: int| 0 <= i < s.len() ==> p(#[trigger] s[i]) == q(s[i]),
    ensures
        s.filter(p) == s.filter(q),
    decreases s.len(),
{
    reveal(Seq::filter);
    if s.len() > 0 {
        let r = s.drop_last();
        assert forall|i: int| 0 <= i < r.len() implies p(#[trigger] r[i]) == q(r[i]) by {
            assert(r[i] == s[i]);
        }
        lemma_filter_same(r, p, q);
        assert(s.last() == s[s.len() - 1]);
    }
}

/// A filter that keeps all from `m` on and nothing before it.
pub proof fn lemma_filter_tail<A>(s: Seq<A>, p: spec_fn(A) -> bool, m: int)
    requires
        0 <= m <= s.len(),
        forall|i: int| 0 <= i < s.len() ==> p(#[trigger] s[i]) == (m <= i),
    ensures
        s.filter(p) =~= s.skip(m),
    decreases s.len(),
{
    reveal(Seq::filter);
    if s.len() > 0 {
        let r = s.drop_last();
        assert(s.last() == s[s.len() - 1]);
        if m < s.len() {
            assert forall|i: int| 0 <= i < r.len() implies p(#[trigger] r[i]) == (m <= i) by {
                assert(r[i] == s[i]);
            }
            lemma_filter_tail(r, p, m);
        } else {
            assert forall|i: int| 0 <= i < r.len() implies p(#[trigger] r[i]) == (r.len() <= i) by {
                assert(r[i] == s[i]);
            }
            lemma_filter_tail(r, p, r.len() as int);
        }
    }
}

/// How far back member `j` of a window that looks back lies.
proof fn lemma_window_dist(d: StepGraph, s: StepId, w: DepWindow, j: int) -> (n: nat)
    requires
        !holds_group(d, w),
        0 <= j < window_steps(d, s, w).len(),
        window_steps(d, s, w)[j] != s,
    ensures
        1 <= n <= depth(d, s, w.edge),
        ancestor(d, s, w.edge, n) == Some(window_steps(d, s, w)[j]),
{
    if let Pick::Ends(b) = w.pick {
        let back = crate::optimization::graph::lemma_end_at(d, s, w, b, j);
        lemma_ancestor_earlier(d, s, w.edge, back);
        return back;
    }
    let reach: nat = depth(d, s, w.edge) + 1;
    let top: nat = match w.hi {
        Some(h) => if h < reach {
            h
        } else {
            reach
        },
        None => reach,
    };
    let n: nat = (top - 1 - j) as nat;
    lemma_ancestor_earlier(d, s, w.edge, n);
    assert(window_steps(d, s, w)[j] == ancestor(d, s, w.edge, n).unwrap());
    if n == 0 {
        assert(ancestor(d, s, w.edge, 0) == Some(s));
    }
    n
}

/// Where step `s` stands (`turn`), with whole groups if some input of `g` reads them.
// verus-lint: allow(no-new-open-spec-theorems): `turn` at the graph's own answer, a name
pub open spec fn value_definition_rank(g: OperatorGraph, step_graph: StepGraph, s: StepId) -> nat {
    turn(reads_group(g, step_graph.group), step_graph, s)
}

/// A window that holds whole groups makes the graph one that reads them, along the window's edge.
pub proof fn lemma_reads_group(g: OperatorGraph, n: GraphNodeId, i: int)
    requires
        g.nodes.contains_key(n),
        0 <= i < g.nodes[n].inputs.len(),
        g.nodes[n].inputs[i].window.pick is Group,
    ensures
        reads_group(g, g.nodes[n].inputs[i].window.edge),
{
    reveal(reads_group);
}

/// **In a graph whose inputs all take each step of their range an order has to fall along the reads
/// of the current step alone.**
pub proof fn lemma_ranked_each(g: OperatorGraph, order: spec_fn(GraphNodeId) -> nat)
    requires
        forall|n: GraphNodeId, i: int|
            #![trigger g.nodes[n].inputs[i]]
            g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len()
                ==> g.nodes[n].inputs[i].window.pick is Each && (g.nodes[n].inputs[i].window.lo == 0
                ==> order(g.nodes[n].inputs[i].source) < order(n)),
    ensures
        ranked_by(g, order),
{
    assert forall|e: EdgeId| !#[trigger] reads_group(g, e) by {
        reveal(reads_group);
    }
}

/// An input value of a value whose node is in the graph stands earlier, or at the same place and
/// lower in `order`.
pub proof fn lemma_input_smaller(
    g1: OperatorGraph,
    step_graph: StepGraph,
    order: spec_fn(GraphNodeId) -> nat,
    v: ValueId,
    i: int,
    j: int,
)
    requires
        ranked_by(g1, order),
        g1.nodes.contains_key(v.node),
        0 <= i < input_ids(g1, step_graph, v).len(),
        0 <= j < input_ids(g1, step_graph, v)[i].len(),
    ensures
        ({
            let x = input_ids(g1, step_graph, v)[i][j];
            value_definition_rank(g1, step_graph, x.step) < value_definition_rank(
                g1,
                step_graph,
                v.step,
            ) || (value_definition_rank(g1, step_graph, x.step) == value_definition_rank(
                g1,
                step_graph,
                v.step,
            ) && order(x.node) < order(v.node))
        }),
{
    let inp = g1.nodes[v.node].inputs[i];
    assert(input_ids(g1, step_graph, v)[i] == window_steps(
        step_graph,
        v.step,
        inp.window,
    ).map_values(|s: StepId| ValueId { step: s, node: inp.source }));
    if holds_group(step_graph, inp.window) {
        lemma_reads_group(g1, v.node, i);
    }
    lemma_lands(reads_group(g1, step_graph.group), step_graph, v.step, inp.window, j);
    if in_group(g1, inp.window) {
        assert(order(g1.nodes[v.node].inputs[i].source) < order(v.node));
    }
}

// ---------------------------------------------------------------- Inputs mirror the base's
// reference-graph inputs
/// The optimized-graph inputs of a full node of an `Identity` / `Replicate` base, rewired as `me`,
/// are the base's reference-graph inputs with each source replaced by `read_of`: the same shape and
/// steps, and each optimized-graph input's base value is the reference-graph input.
pub proof fn lemma_ids_mirror(
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    w: ValueId,
    me: GraphNodeId,
)
    requires
        rewrites_ok(g1, cert),
        g1.nodes.contains_key(base_id(w.node)),
        derive(g1, cert).nodes.contains_key(w.node),
        derive(g1, cert).nodes[w.node] == rewire(
            cert,
            base_id(w.node),
            me,
            g1.nodes[base_id(w.node)],
        ),
    ensures
        ({
            let ids2 = input_ids(derive(g1, cert), step_graph, w);
            let ids1 = input_ids(g1, step_graph, base_val(w));
            &&& ids2.len() == ids1.len()
            &&& forall|i: int| 0 <= i < ids2.len() ==> (#[trigger] ids2[i]).len() == ids1[i].len()
            &&& forall|i: int, j: int|
                0 <= i < ids2.len() && 0 <= j < ids2[i].len() ==> {
                    &&& base_val(#[trigger] ids2[i][j]) == ids1[i][j]
                    &&& full_node(cert, ids2[i][j].node)
                }
        }),
{
    let b = base_id(w.node);
    let nd = g1.nodes[b];
    let x = derive(g1, cert).nodes[w.node];
    let ids2 = input_ids(derive(g1, cert), step_graph, w);
    let ids1 = input_ids(g1, step_graph, base_val(w));
    assert(operator_graph_nodes_ok(g1));
    lemma_rewire(cert, b, me, nd);
    assert forall|i: int| 0 <= i < ids2.len() implies (#[trigger] ids2[i]).len()
        == ids1[i].len() by {}
    assert forall|i: int, j: int| 0 <= i < ids2.len() && 0 <= j < ids2[i].len() implies {
        &&& base_val(#[trigger] ids2[i][j]) == ids1[i][j]
        &&& full_node(cert, ids2[i][j].node)
    } by {
        let src = nd.inputs[i].source;
        assert(g1.nodes.contains_key(src));
        assert(src.sub == 0);
        lemma_read_of(cert, b, me, i as nat, src);
    }
}

// ---------------------------------------------------------------- Opaque premises and their
// eliminations
/// The valuation explains the optimized graph (opaque: one elimination lemma per fact the induction
/// reads).
#[verifier::opaque]
pub open spec fn explains_optimized_graph(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
) -> bool {
    explains(optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights), faults, env)
}

/// `ref_env` is (part of) the exact reference (opaque).
#[verifier::opaque]
pub open spec fn is_reference_env(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    ref_env: Env,
) -> bool {
    reference_env(p, g1, step_graph, ingress, weights, ref_env)
}

/// The clean set `s` of optimized-graph values: input-closed and fault-free (opaque).
#[verifier::opaque]
pub open spec fn clean_set(w2: EvaluationContext, faults: ISet<ValueId>, s: ISet<ValueId>) -> bool {
    &&& ancestor_closed(w2, s)
    &&& forall|x: ValueId| #[trigger] s.contains(x) ==> !faults.contains(x)
}

/// The node of a named optimized-graph value is a node of the optimized graph.
pub proof fn lemma_env_node(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    w: ValueId,
)
    requires
        explains_optimized_graph(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        env.contains_key(w),
    ensures
        derive(g1, cert).nodes.contains_key(w.node),
{
    reveal(explains_optimized_graph);
    assert(node_ok(
        optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights),
        faults,
        env,
        w,
    ));
}

/// A named optimized-graph value at a padding step is zero.
pub proof fn lemma_env_pad(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    w: ValueId,
)
    requires
        explains_optimized_graph(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        env.contains_key(w),
        is_pad(g1, step_graph, w.step),
    ensures
        env[w] == Outcome::Ok(zero_tensor((derive(g1, cert).lens)(w))),
{
    reveal(explains_optimized_graph);
    assert(node_ok(
        optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights),
        faults,
        env,
        w,
    ));
}

/// A named reference value at a padding step is zero.
pub proof fn lemma_ref_pad(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    ref_env: Env,
    v: ValueId,
)
    requires
        is_reference_env(p, g1, step_graph, ingress, weights, ref_env),
        ref_env.contains_key(v),
        is_pad(g1, step_graph, v.step),
    ensures
        ref_env[v] == Outcome::Ok(zero_tensor((g1.lens)(v))),
{
    reveal(is_reference_env);
    assert(node_ok(
        exact_reference_context(p, g1, step_graph, ingress, weights),
        ISet::empty(),
        ref_env,
        v,
    ));
}

/// A named optimized-graph value of a leaf op is its ingress value or its weight.
pub proof fn lemma_env_leaf(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    w: ValueId,
)
    requires
        explains_optimized_graph(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        env.contains_key(w),
        !is_pad(g1, step_graph, w.step),
        derive(g1, cert).kinds == g1.kinds,
    ensures
        g1.kinds[derive(g1, cert).nodes[w.node].op] is ClientInput ==> ingress.contains_key(w)
            && env[w] == Outcome::Ok(ingress[w]),
        g1.kinds[derive(g1, cert).nodes[w.node].op] is Weight ==> weights.contains_key(w.node)
            && env[w] == Outcome::Ok(weights[w.node]),
{
    reveal(explains_optimized_graph);
    assert(node_ok(
        optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights),
        faults,
        env,
        w,
    ));
}

/// A named reference value of a leaf op is its ingress value or its weight.
pub proof fn lemma_ref_leaf(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    ref_env: Env,
    v: ValueId,
)
    requires
        is_reference_env(p, g1, step_graph, ingress, weights, ref_env),
        ref_env.contains_key(v),
        !is_pad(g1, step_graph, v.step),
    ensures
        g1.kinds[g1.nodes[v.node].op] is ClientInput ==> ref_env[v] == Outcome::Ok(ingress[v]),
        g1.kinds[g1.nodes[v.node].op] is Weight ==> ref_env[v] == Outcome::Ok(weights[v.node]),
{
    reveal(is_reference_env);
    assert(node_ok(
        exact_reference_context(p, g1, step_graph, ingress, weights),
        ISet::empty(),
        ref_env,
        v,
    ));
}

/// A named optimized-graph value of a non-leaf op: its inputs are named; with all of them `Ok` and
/// the value not faulted, it is `Ok` and the exact function of them.
pub proof fn lemma_env_step(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    w: ValueId,
)
    requires
        explains_optimized_graph(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        exact_policy(p),
        env.contains_key(w),
        !is_pad(g1, step_graph, w.step),
        derive(g1, cert).kinds == g1.kinds,
        !(g1.kinds[derive(g1, cert).nodes[w.node].op] is ClientInput),
        !(g1.kinds[derive(g1, cert).nodes[w.node].op] is Weight),
    ensures
        ({
            let ids = input_ids(derive(g1, cert), step_graph, w);
            let op = derive(g1, cert).nodes[w.node].op;
            &&& forall|i: int, j: int|
                0 <= i < ids.len() && 0 <= j < ids[i].len() ==> env.contains_key(
                    #[trigger] ids[i][j],
                )
            &&& (all_ok(env, ids) && !faults.contains(w)) ==> env[w] is Ok && (p.exact)(
                op,
                ok_values(env, ids),
            ) == Some(ok_value(env[w]))
        }),
{
    reveal(explains_optimized_graph);
    assert(node_ok(
        optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights),
        faults,
        env,
        w,
    ));
}

/// A named reference value of a non-leaf op: its inputs are named; with all of them `Ok`, it is
/// `Ok` and the exact function of them.
pub proof fn lemma_ref_step(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    ref_env: Env,
    v: ValueId,
)
    requires
        is_reference_env(p, g1, step_graph, ingress, weights, ref_env),
        ref_env.contains_key(v),
        !is_pad(g1, step_graph, v.step),
        !(g1.kinds[g1.nodes[v.node].op] is ClientInput),
        !(g1.kinds[g1.nodes[v.node].op] is Weight),
    ensures
        ({
            let ids = input_ids(g1, step_graph, v);
            &&& forall|i: int, j: int|
                0 <= i < ids.len() && 0 <= j < ids[i].len() ==> ref_env.contains_key(
                    #[trigger] ids[i][j],
                )
            &&& all_ok(ref_env, ids) ==> ref_env[v] is Ok && (p.exact)(
                g1.nodes[v.node].op,
                ok_values(ref_env, ids),
            ) == Some(ok_value(ref_env[v]))
        }),
{
    reveal(is_reference_env);
    assert(node_ok(
        exact_reference_context(p, g1, step_graph, ingress, weights),
        ISet::empty(),
        ref_env,
        v,
    ));
    assert(!ISet::<ValueId>::empty().contains(v));
}

/// The clean set holds every input of a value it holds, and no faulted value.
pub proof fn lemma_clean_step(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    s: ISet<ValueId>,
    w: ValueId,
)
    requires
        clean_set(optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights), faults, s),
        s.contains(w),
    ensures
        !faults.contains(w),
        forall|i: int, j: int|
            0 <= i < input_ids(derive(g1, cert), step_graph, w).len() && 0 <= j < input_ids(
                derive(g1, cert),
                step_graph,
                w,
            )[i].len() ==> s.contains(#[trigger] input_ids(derive(g1, cert), step_graph, w)[i][j]),
{
    reveal(clean_set);
    let w2 = optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights);
    assert(w2.operator_graph == derive(g1, cert) && w2.step_graph == step_graph);
    assert forall|i: int, j: int|
        0 <= i < input_ids(derive(g1, cert), step_graph, w).len() && 0 <= j < input_ids(
            derive(g1, cert),
            step_graph,
            w,
        )[i].len() implies s.contains(
        #[trigger] input_ids(derive(g1, cert), step_graph, w)[i][j],
    ) by {
        assert(s.contains(input_ids(w2.operator_graph, w2.step_graph, w)[i][j]));
    }
}

/// From agreement on every input (both sides `Ok`), the value and its reference agree and the
/// reference is `Ok`: both are the exact function of equal arguments.
pub proof fn lemma_agree_finish(
    p: OperatorSemantics,
    op: OpId,
    env: Env,
    ref_env: Env,
    faults: ISet<ValueId>,
    ids2: Seq<Seq<ValueId>>,
    ids1: Seq<Seq<ValueId>>,
    w: ValueId,
    bv: ValueId,
)
    requires
        ids2.len() == ids1.len(),
        forall|i: int| 0 <= i < ids2.len() ==> (#[trigger] ids2[i]).len() == ids1[i].len(),
        forall|i: int, j: int|
            0 <= i < ids2.len() && 0 <= j < ids2[i].len() ==> env[#[trigger] ids2[i][j]]
                == ref_env[ids1[i][j]],
        forall|i: int, j: int|
            0 <= i < ids1.len() && 0 <= j < ids1[i].len() ==> (
            #[trigger] ref_env[ids1[i][j]]) is Ok,
        !faults.contains(w),
        (all_ok(env, ids2) && !faults.contains(w)) ==> env[w] is Ok && (p.exact)(
            op,
            ok_values(env, ids2),
        ) == Some(ok_value(env[w])),
        all_ok(ref_env, ids1) ==> ref_env[bv] is Ok && (p.exact)(op, ok_values(ref_env, ids1))
            == Some(ok_value(ref_env[bv])),
    ensures
        ref_env[bv] is Ok,
        env[w] == ref_env[bv],
{
    assert forall|i: int, j: int| 0 <= i < ids2.len() && 0 <= j < ids2[i].len() implies (
    #[trigger] env[ids2[i][j]]) is Ok by {
        assert(env[ids2[i][j]] == ref_env[ids1[i][j]]);
        assert(ref_env[ids1[i][j]] is Ok);
    }
    assert(all_ok(env, ids2));
    assert(all_ok(ref_env, ids1));
    assert forall|i: int| 0 <= i < ids2.len() implies #[trigger] ok_values(env, ids2)[i]
        =~= ok_values(ref_env, ids1)[i] by {}
    assert(ok_values(env, ids2) =~= ok_values(ref_env, ids1));
}

} // verus!
