//! What the runs of two worlds share: their stages, their groups and windows, the bindings that a
//! unit reads.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{*, KernelContract, UnitEvent};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{*, Names, View};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{*, Env};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::*;
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::lemma_filter_same;
#[cfg(verus_keep_ghost)]
use super::agree_on;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The seen step graph
/// Stages and padding are the run's.
pub(super) proof fn lemma_stage_same(g: OperatorGraph, r: Run, a: TokenSources, rd: Seq<Emission>)
    ensures
        forall|s: StepId| #[trigger]
            is_pad(g, seen_step_graph(r, a, rd), s) == is_pad(g, r.step_graph, s),
        forall|id: ValueId| #[trigger]
            instantiated(g, seen_step_graph(r, a, rd), id) == instantiated(g, r.step_graph, id),
{
    lemma_seen_rest(r, a, rd);
}

pub(super) proof fn lemma_other_edge(
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    s: StepId,
    e: EdgeId,
    k: nat,
)
    requires
        !is_feed(a, e),
    ensures
        ancestor(seen_step_graph(r, a, rd), s, e, k) == ancestor(r.step_graph, s, e, k),
    decreases k,
{
    reveal(is_feed);
    if k > 0 {
        lemma_other_edge(r, a, rd, s, e, (k - 1) as nat);
        if let Some(p) = ancestor(r.step_graph, s, e, (k - 1) as nat) {
            lemma_seen_parent(r, a, rd, p, e);
        }
    }
}

pub(super) proof fn lemma_other_depth(
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    s: StepId,
    e: EdgeId,
)
    requires
        !is_feed(a, e),
    ensures
        depth(seen_step_graph(r, a, rd), s, e) == depth(r.step_graph, s, e),
    decreases s.0,
{
    reveal(is_feed);
    lemma_seen_parent(r, a, rd, s, e);
    if let Some(p) = parent(r.step_graph, s, e) {
        lemma_other_depth(r, a, rd, p, e);
    }
}

/// The groups are the run's, if the groups' edge is no feed edge: the seen run has fewer parents
/// and no other.
pub(super) proof fn lemma_groups_same(r: Run, a: TokenSources, rd: Seq<Emission>, s: StepId)
    requires
        step_graph_wf(r.step_graph),
        !is_feed(a, r.step_graph.group),
    ensures
        group_end(seen_step_graph(r, a, rd), s) == group_end(r.step_graph, s),
{
    let (x, d) = (seen_step_graph(r, a, rd), r.step_graph);
    if s.0 < d.steps.len() {
        assert(group_whole(d, s));
        reveal(group_whole);
        let z = d.steps[s.0 as int].last;
        assert forall|t: int| 0 <= t < d.steps.len() implies (#[trigger] x.steps[t]).last
            == d.steps[t].last by {}
        assert forall|t: int| s.0 < t <= z.0 implies (#[trigger] x.steps[t]).last == z && parent(
            x,
            StepId(t as nat),
            d.group,
        ) == Some(StepId((t - 1) as nat)) by {
            assert(d.steps[t].last == z);
            lemma_seen_parent(r, a, rd, StepId(t as nat), d.group);
        }
        assert forall|t: StepId, e: EdgeId| s.0 <= t.0 <= z.0 && e != d.group implies ((
        #[trigger] parent(x, t, e)) matches Some(p) ==> x.steps[p.0 as int].last != z) by {
            lemma_seen_parent(r, a, rd, t, e);
            if let Some(p) = parent(x, t, e) {
                assert(parent(d, t, e) == Some(p));
            }
        }
        assert(group_whole(x, s));
    }
}

/// The window of a group's end takes the same steps.
pub(super) proof fn lemma_group_window_same(
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    s: StepId,
    w: DepWindow,
)
    requires
        step_graph_wf(r.step_graph),
        !is_feed(a, w.edge) || w.hi == Some(1nat) && w.pick is Each,
        holds_group(r.step_graph, w),
    ensures
        window_steps(seen_step_graph(r, a, rd), s, w) == window_steps(r.step_graph, s, w),
{
    let (z, d) = (seen_step_graph(r, a, rd), r.step_graph);
    let (t, e) = (group_end(d, s), w.edge);
    lemma_groups_same(r, a, rd, s);
    assert forall|u: StepId, k: nat| #[trigger] ancestor(z, u, e, k) == ancestor(d, u, e, k) by {
        lemma_other_edge(r, a, rd, u, e, k);
    }
    lemma_other_depth(r, a, rd, t, e);
    lemma_other_depth(r, a, rd, s, e);
    let chain = chain_steps(d, t, e);
    assert(chain_steps(z, t, e) =~= chain);
    assert forall|i: int| 0 <= i < chain.len() implies taken(z, s, w)(#[trigger] chain[i]) == taken(
        d,
        s,
        w,
    )(chain[i]) by {
        lemma_groups_same(r, a, rd, chain[i]);
        lemma_other_depth(r, a, rd, chain[i], e);
    }
    lemma_filter_same(chain, taken(z, s, w), taken(d, s, w));
}

/// A window that neither looks back nor takes a group over the feed edge is the run's.
pub(super) proof fn lemma_window_same(
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    s: StepId,
    w: DepWindow,
)
    requires
        step_graph_wf(r.step_graph),
        !is_feed(a, w.edge) || w.hi == Some(1nat) && w.pick is Each,
    ensures
        window_steps(seen_step_graph(r, a, rd), s, w) == window_steps(r.step_graph, s, w),
{
    let (z, d) = (seen_step_graph(r, a, rd), r.step_graph);
    if holds_group(d, w) {
        lemma_group_window_same(r, a, rd, s, w);
        return;
    }
    reveal(is_feed);
    let (x, y) = (window_steps(z, s, w), window_steps(d, s, w));
    if !is_feed(a, w.edge) {
        lemma_other_depth(r, a, rd, s, w.edge);
        assert forall|k: nat| #[trigger]
            ancestor(seen_step_graph(r, a, rd), s, w.edge, k) == ancestor(
                r.step_graph,
                s,
                w.edge,
                k,
            ) by {
            lemma_other_edge(r, a, rd, s, w.edge, k);
        }
    }
    if let Pick::Ends(b) = w.pick {
        assert(end_steps(z, s, w, b) =~= end_steps(d, s, w, b));
    } else {
        assert(x =~= y);
    }
}

/// The inputs of the join at step `s`: the leaf, and what each feed brings.
pub(super) proof fn lemma_join_ids(
    d: Deployment,
    a: TokenSources,
    join: GraphNodeId,
    g: OperatorGraph,
    step_graph: StepGraph,
    s: StepId,
)
    requires
        join_placed(d, a) && a.joins.contains(join),
        g.nodes[join] == optimized_graph(d).nodes[join],
    ensures
        input_ids(g, step_graph, ValueId { step: s, node: join }).len() == a.feeds.len() + 1,
        input_ids(g, step_graph, ValueId { step: s, node: join })[0] == seq![
            ValueId { step: s, node: a.leaf },
        ],
        forall|i: int|
            0 <= i < a.feeds.len() ==> input_ids(g, step_graph, ValueId { step: s, node: join })[i
                + 1] == match #[trigger] fed_by(step_graph, a, s, i) {
                Some(id) => seq![id],
                None => Seq::<ValueId>::empty(),
            },
{
    reveal(join_reads);
    reveal(join_placed);
    let ids = input_ids(g, step_graph, ValueId { step: s, node: join });
    let inp = g.nodes[join].inputs;
    assert(window_steps(step_graph, s, inp[0].window) =~= seq![s]) by {
        reveal_with_fuel(ancestor, 1);
    }
    assert(ids[0] =~= seq![ValueId { step: s, node: a.leaf }]);
    assert forall|i: int| 0 <= i < a.feeds.len() implies ids[i + 1] == match #[trigger] fed_by(
        step_graph,
        a,
        s,
        i,
    ) {
        Some(id) => seq![id],
        None => Seq::<ValueId>::empty(),
    } by {
        let e = a.feeds[i].edge;
        let w = DepWindow { edge: e, lo: 1, hi: Some(2), pick: Pick::Each };
        assert(inp[i + 1] == (Input { source: a.feeds[i].output, window: w }));
        lemma_one_back(step_graph, s, e);
        match parent(step_graph, s, e) {
            Some(p) => {
                assert(ids[i + 1] =~= seq![ValueId { step: p, node: a.feeds[i].output }]);
            },
            None => {
                assert(ids[i + 1] =~= Seq::<ValueId>::empty());
            },
        }
    }
}

/// The window one step back over edge `e`.
pub(super) proof fn lemma_one_back(step_graph: StepGraph, s: StepId, e: EdgeId)
    ensures
        window_steps(step_graph, s, DepWindow { edge: e, lo: 1, hi: Some(2), pick: Pick::Each })
            == match parent(step_graph, s, e) {
            Some(p) => seq![p],
            None => Seq::<StepId>::empty(),
        },
{
    reveal_with_fuel(ancestor, 3);
    let w = DepWindow { edge: e, lo: 1, hi: Some(2), pick: Pick::Each };
    match parent(step_graph, s, e) {
        Some(p) => {
            assert(window_steps(step_graph, s, w) =~= seq![p]);
        },
        None => {
            assert(window_steps(step_graph, s, w) =~= Seq::<StepId>::empty());
        },
    }
}

pub(super) proof fn lemma_port_agree(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    p: Port,
    t: TargetName,
    e: (Env, Env),
)
    requires
        port_stored(cx, m, args, names, p, t, e.0),
        agree_on(e.0, e.1, t.node),
    ensures
        port_stored(cx, m, args, names, p, t, e.1),
{
    assert forall|pt: Point| #[trigger]
        stores_at(cx, m, args, names, p.view, t, e.0, pt) implies stores_at(
        cx,
        m,
        args,
        names,
        p.view,
        t,
        e.1,
        pt,
    ) by {}
    if p.zero.len() == 0 {
        let a = MemAssert::Stores { view: p.view, target: t };
        assert(holds(cx, m, args, names, a, e.0));
        assert(holds(cx, m, args, names, a, e.1));
    }
}

pub(super) proof fn lemma_holds_agree(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    v: View,
    t: TargetName,
    e: (Env, Env),
)
    requires
        holds(cx, m, args, names, MemAssert::Stores { view: v, target: t }, e.0),
        agree_on(e.0, e.1, t.node),
    ensures
        holds(cx, m, args, names, MemAssert::Stores { view: v, target: t }, e.1),
{
    assert forall|pt: Point| #[trigger]
        stores_at(cx, m, args, names, v, t, e.0, pt) implies stores_at(
        cx,
        m,
        args,
        names,
        v,
        t,
        e.1,
        pt,
    ) by {}
}

/// The leaf as memory holds it has a value of the right length, and it is the seen one at a step
/// whose word was not read.
pub(super) proof fn lemma_held_leaf(sn: ReadRun, taint: ISet<ValueId>, env: Env, id: ValueId)
    requires
        join_placed(sn.d, sn.a),
        explains(evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)), taint, env),
        explains(evaluation_context_of(sn.sem, sn.d, sn.r), taint, leaf_env(sn.d, sn.r)),
        id.node == sn.a.leaf,
        env.contains_key(id),
    ensures
        as_held(sn.d, sn.r, sn.a, env)[id] is Ok,
        ok_value(as_held(sn.d, sn.r, sn.a, env)[id]).len() == (optimized_graph(sn.d).lens)(id),
        word_read(sn.r, sn.a, sn.rd, id.step) is None ==> as_held(sn.d, sn.r, sn.a, env)[id]
            == env[id],
        word_read(sn.r, sn.a, sn.rd, id.step) is Some && !is_pad(
            optimized_graph(sn.d),
            sn.r.step_graph,
            id.step,
        ) ==> env[id] == Outcome::Ok(word_read(sn.r, sn.a, sn.rd, id.step)->0),
        is_pad(optimized_graph(sn.d), sn.r.step_graph, id.step) ==> as_held(
            sn.d,
            sn.r,
            sn.a,
            env,
        )[id] == env[id],
{
    reveal(join_reads);
    reveal(join_placed);
    lemma_stage_same(optimized_graph(sn.d), sn.r, sn.a, sn.rd);
    lemma_seen_rest(sn.r, sn.a, sn.rd);
    lemma_seen_leaf(sn.r, sn.a, sn.rd, id);
    let z = evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd));
    assert(node_ok(z, taint, env, id));
    assert(leaf_env(sn.d, sn.r).contains_key(id));
    assert(node_ok(evaluation_context_of(sn.sem, sn.d, sn.r), taint, leaf_env(sn.d, sn.r), id));
}

/// A value that the unit defines is a value of one of its body nodes.
pub(super) proof fn lemma_defined_node(
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    id: ValueId,
)
    requires
        defines(k, b, ev, names, id),
        b.body_nodes.len() == k.body.len(),
    ensures
        b.body_nodes.contains(id.node),
{
    let ib = choose|ib: (int, int)|
        0 <= ib.0 < item_count(entry(ev), ev.args, k) && 0 <= ib.1 < k.body.len()
            && #[trigger] body_value_id(entry(ev), ev.args, names, b, ib.0, ib.1) == Some(id);
    assert(b.body_nodes[ib.1] == id.node);
}

} // verus!
