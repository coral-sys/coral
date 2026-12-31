//! **The graph of steps, read**: it is well formed, the two places of the picture are one group
//! that one record computes, and which steps each kind of read reaches from each step.
use crate::{data::*, run::*};
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::lemma_derive_identity;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::serving::request::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The model's graph
/// Each node reads nodes of lower numbers alone.
pub proof fn lemma_ranked()
    ensures
        ranked_by(graph(), |n: GraphNodeId| n.base),
        forall|n: GraphNodeId, i: int|
            graph().nodes.contains_key(n) && 0 <= i < graph().nodes[n].inputs.len() ==> {
                let x = #[trigger] graph().nodes[n].inputs[i];
                x.source.sub == 0 && x.source.base < n.base && window_wf(x.window)
            },
{
    assert forall|n: GraphNodeId, i: int|
        graph().nodes.contains_key(n) && 0 <= i < graph().nodes[n].inputs.len() implies {
        let x = #[trigger] graph().nodes[n].inputs[i];
        x.source.sub == 0 && x.source.base < n.base && window_wf(x.window)
    } by {}
}

/// The graph is well formed: each node reads nodes of lower numbers alone.
pub proof fn lemma_graph()
    ensures
        operator_graph_wf(graph()),
{
    let g = graph();
    lemma_ranked();
    assert forall|s: StageId, n: GraphNodeId, i: int|
        #![trigger g.stages[s].contains(n), g.nodes[n].inputs[i]]
        g.stages.contains_key(s) && g.stages[s].contains(n) && g.nodes.contains_key(n) && 0 <= i
            < g.nodes[n].inputs.len() && g.nodes[n].inputs[i].window.lo
            == 0 implies g.stages[s].contains(g.nodes[n].inputs[i].source) by {}
}

/// **The graph that the plans compute is the model's**: no node is rewritten.
pub proof fn lemma_no_rewrite()
    ensures
        ({
            let g = optimized_graph(deployment());
            g.nodes == graph().nodes && g.stages == graph().stages && g.kinds == graph().kinds
                && g.outputs == graph().outputs && g.padding == graph().padding
        }),
        forall|v: ValueId|
            v.node.sub == 0 ==> #[trigger] (optimized_graph(deployment()).lens)(v) == len_of(
                v.node.base,
            ),
{
    lemma_graph();
    lemma_derive_identity(graph(), cert());
}

// ---------------------------------------------------------------- The steps
/// Step `s`'s parent, as the core reads it.
pub proof fn lemma_parent(s: nat, e: EdgeId)
    ensures
        s < 5 ==> parent(step_graph(), StepId(s), e) == parent_of(s, e)
            && step_graph().steps[s as int] == step_at(s),
        s >= 5 ==> parent(step_graph(), StepId(s), e) is None,
{
}

/// **The graph of steps is well formed**, and the two places of the picture are one group.
pub proof fn lemma_step_graph()
    ensures
        step_graph_wf(step_graph()),
        forall|s: nat| s < 5 ==> #[trigger] group_end(step_graph(), StepId(s)) == last_of(s),
{
    let d = step_graph();
    assert forall|i: int, e: EdgeId|
        0 <= i < d.steps.len() && #[trigger] d.steps[i].parents.contains_key(
            e,
        ) implies d.steps[i].parents[e].0 < i by {}
    assert forall|s: StepId| s.0 < d.steps.len() implies #[trigger] group_whole(d, s) by {
        reveal(group_whole);
        assert forall|t: StepId, e: EdgeId| #[trigger]
            parent(d, t, e) == if t.0 < 5 {
                parent_of(t.0, e)
            } else {
                None
            } by {
            lemma_parent(t.0, e);
        }
    }
    assert forall|s: nat| s < 5 implies #[trigger] group_end(d, StepId(s)) == last_of(s) by {}
}

/// **One record computes both places of the picture**, and no step is padding.
pub proof fn lemma_groups()
    ensures
        groups_in_one_invocation(optimized_graph(deployment()), run()),
{
    lemma_no_rewrite();
    let r = run();
    reveal(groups_in_one_invocation);
    reveal(runs_last_of_group);
    assert forall|k: int, s: StepId| #[trigger] in_invocation(r, k, s) implies runs_last_of_group(
        r,
        k,
        s,
    ) by {
        let l = steps_of(k as nat);
        let i = choose|i: int| 0 <= i < l.len() && l[i] == s;
    }
}

// ---------------------------------------------------------------- Chains
/// How far step `s` is from the first of its input chain.
pub open spec fn depth_of(s: nat) -> nat {
    if s < 2 {
        0
    } else {
        (s - 2) as nat
    }
}

/// The depths and the ancestors on the input chain.
proof fn lemma_chain(s: nat)
    requires
        s < 5,
    ensures
        depth(step_graph(), StepId(s), next()) == depth_of(s),
        forall|k: nat|
            k <= depth_of(s) ==> #[trigger] ancestor(step_graph(), StepId(s), next(), k) == Some(
                StepId((s - k) as nat),
            ),
{
    let d = step_graph();
    assert forall|t: nat| t < 5 implies #[trigger] parent(d, StepId(t), next()) == parent_of(
        t,
        next(),
    ) by {
        lemma_parent(t, next());
    }
    reveal_with_fuel(depth, 4);
    assert forall|k: nat| k <= depth_of(s) implies #[trigger] ancestor(d, StepId(s), next(), k)
        == Some(StepId((s - k) as nat)) by {
        reveal_with_fuel(ancestor, 4);
    }
}

/// **The rows of the prompt up to step `s`**: a read of the whole chain, from the first row on.
pub proof fn lemma_whole_chain(s: nat, w: DepWindow)
    requires
        s < 5 && w.edge == next() && w.lo == 0 && w.hi is None && w.pick is Each,
    ensures
        window_steps(step_graph(), StepId(s), w) == Seq::new(
            depth_of(s) + 1,
            |k: int| StepId((s - depth_of(s) + k) as nat),
        ),
{
    lemma_chain(s);
    let top = window_top(step_graph(), StepId(s), w);
    let got = window_steps(step_graph(), StepId(s), w);
    assert forall|k: int| 0 <= k < top implies #[trigger] got[k] == StepId(
        (s - depth_of(s) + k) as nat,
    ) by {}
}

/// A read at the step itself.
pub proof fn lemma_here(s: nat, w: DepWindow)
    requires
        s < 5 && w.lo == 0 && w.hi == Some(1nat) && w.pick is Each,
    ensures
        window_steps(step_graph(), StepId(s), w) == seq![StepId(s)],
{
    reveal_with_fuel(ancestor, 1);
}

/// A read one step back, where there is a step.
pub proof fn lemma_back(s: nat, w: DepWindow)
    requires
        s < 5 && w.lo == 1 && w.hi == Some(2nat) && w.pick is Each,
    ensures
        window_steps(step_graph(), StepId(s), w) == match parent_of(s, w.edge) {
            Some(p) => seq![p],
            None => Seq::empty(),
        },
{
    lemma_parent(s, w.edge);
    reveal_with_fuel(ancestor, 2);
    reveal_with_fuel(depth, 1);
    match parent_of(s, w.edge) {
        Some(p) => {},
        None => {},
    }
}

/// **A read of all that is computed together**: each place of the picture reads both, so the first
/// reads the one after it too; a word reads itself.
pub proof fn lemma_group_read(s: nat, w: DepWindow)
    requires
        s < 5 && w.edge == next() && w.lo == 0 && w.hi == Some(1nat) && w.pick is Group,
    ensures
        window_steps(step_graph(), StepId(s), w) == if s == 2 || s == 3 {
            seq![StepId(2), StepId(3)]
        } else {
            seq![StepId(s)]
        },
{
    let d = step_graph();
    lemma_step_graph();
    let z = last_of(s).0;
    let all = DepWindow { edge: next(), lo: 0, hi: None, pick: Pick::Each };
    lemma_whole_chain(z, all);
    let chain = chain_steps(d, StepId(z), next());
    let p = taken(d, StepId(s), w);
    assert forall|i: int| 0 <= i < chain.len() implies p(#[trigger] chain[i]) == (s != 4 || i
        == 2) by {
        let a = (z - depth_of(z) + i) as nat;
        lemma_chain(a);
        lemma_chain(s);
    }
    lemma_kept(chain, p, s != 4);
}

/// Of at most three steps, all are kept, or of three the last alone.
proof fn lemma_kept(l: Seq<StepId>, p: spec_fn(StepId) -> bool, all: bool)
    requires
        l.len() <= 3 && (all || l.len() == 3),
        forall|i: int| 0 <= i < l.len() ==> p(#[trigger] l[i]) == (all || i == 2),
    ensures
        l.filter(p) == if all {
            l
        } else {
            seq![l[2]]
        },
{
    reveal_with_fuel(Seq::filter, 4);
    let (a, b) = (l.drop_last(), l.drop_last().drop_last());
}

// ---------------------------------------------------------------- Which values a value reads
/// The steps that input `i` of node `n` reads from step `s`.
pub open spec fn steps_read(s: nat, n: nat, i: int) -> Seq<StepId> {
    let w = node_inputs(n)[i].window;
    if w.pick is Group {
        if s == 2 || s == 3 {
            seq![StepId(2), StepId(3)]
        } else {
            seq![StepId(s)]
        }
    } else if w.hi is None {
        Seq::new(depth_of(s) + 1, |k: int| StepId((s - depth_of(s) + k) as nat))
    } else if w.lo == 0 {
        seq![StepId(s)]
    } else {
        match parent_of(s, w.edge) {
            Some(p) => seq![p],
            None => Seq::empty(),
        }
    }
}

/// They are what the graph's window holds.
pub proof fn lemma_steps_read(s: nat, n: nat, i: int)
    requires
        s < 5 && n < 7 && 0 <= i < node_inputs(n).len(),
    ensures
        window_steps(step_graph(), StepId(s), node_inputs(n)[i].window) == steps_read(s, n, i),
{
    let w = node_inputs(n)[i].window;
    if w.pick is Group {
        lemma_group_read(s, w);
    } else if w.hi is None {
        lemma_whole_chain(s, w);
    } else if w.lo == 0 {
        lemma_here(s, w);
    } else {
        lemma_back(s, w);
    }
}

/// Value `u` is one that `v` reads.
pub proof fn lemma_reads(v: ValueId, u: ValueId, i: int, j: int)
    requires
        v.node.sub == 0 && v.node.base < 7 && v.step.0 < 5 && in_stage(
            stage_of(v.step.0).0,
            v.node.base,
        ),
        0 <= i < node_inputs(v.node.base).len() && 0 <= j < steps_read(
            v.step.0,
            v.node.base,
            i,
        ).len(),
        u == (ValueId {
            step: steps_read(v.step.0, v.node.base, i)[j],
            node: node_inputs(v.node.base)[i].source,
        }),
    ensures
        reads(optimized_graph(deployment()), step_graph(), v, u),
{
    let (g, d) = (optimized_graph(deployment()), step_graph());
    lemma_no_rewrite();
    lemma_steps_read(v.step.0, v.node.base, i);
    reveal(reads);
    assert(d.steps[v.step.0 as int] == step_at(v.step.0));
    assert(StepId(v.step.0) == v.step);
    assert(instantiated(g, d, v));
    assert(input_ids(g, d, v)[i][j] == u);
}

/// A step that is read is one of the five, and the load step is read for the weight alone.
proof fn lemma_step_read(s: nat, n: nat, i: int, j: int)
    requires
        s < 5 && n < 7 && in_stage(stage_of(s).0, n) && 0 <= i < node_inputs(n).len() && 0 <= j
            < steps_read(s, n, i).len(),
    ensures
        steps_read(s, n, i)[j].0 < 5 && (steps_read(s, n, i)[j].0 == 0 ==> node_inputs(n)[i].source
            == node(2)),
{
}

/// **What a value reads is of one of the five steps, and of the load step it is the weight.**
pub proof fn lemma_reads_what(v: ValueId, u: ValueId)
    requires
        reads(optimized_graph(deployment()), step_graph(), v, u),
    ensures
        v.step.0 < 5 && v.node.sub == 0 && v.node.base < 7 && in_stage(
            stage_of(v.step.0).0,
            v.node.base,
        ),
        u.step.0 < 5 && (u.step.0 == 0 ==> u.node == node(2)),
{
    let (g, d) = (optimized_graph(deployment()), step_graph());
    lemma_no_rewrite();
    reveal(reads);
    let (i, j) = choose|i: int, j: int|
        0 <= i < input_ids(g, d, v).len() && 0 <= j < input_ids(g, d, v)[i].len()
            && #[trigger] input_ids(g, d, v)[i][j] == u;
    let n = v.node.base;
    lemma_steps_read(v.step.0, n, i);
    lemma_step_read(v.step.0, n, i, j);
}

/// So of every value on a path of reads that begins at a step of the prompt.
pub proof fn lemma_on_path(p: Seq<ValueId>, m: int)
    requires
        read_path(optimized_graph(deployment()), step_graph(), p) && 0 <= m < p.len() && 2
            <= p[0].step.0 < 5,
    ensures
        p[m].step.0 < 5 && (p[m].step.0 == 0 ==> p[m].node == node(2)),
{
    reveal(read_path);
    if m > 0 {
        assert(reads(optimized_graph(deployment()), step_graph(), p[m - 1], p[m - 1 + 1]));
        lemma_reads_what(p[m - 1], p[m]);
    }
}

// ---------------------------------------------------------------- From the token to the picture
/// **The token was computed from the picture**: from the token to the sum at the picture's first
/// place, from there to the hidden number of the place after it, which only a group reads, to the
/// picture's rows, and to the picture.
pub open spec fn path_to_picture() -> Seq<ValueId> {
    seq![
        ValueId { step: StepId(4), node: node(6) },
        ValueId { step: StepId(2), node: node(5) },
        ValueId { step: StepId(3), node: node(4) },
        ValueId { step: picture_step(), node: node(3) },
        ValueId { step: picture_step(), node: node(1) },
    ]
}

/// It is a path of reads in the graph.
pub proof fn lemma_path_to_picture()
    ensures
        read_path(optimized_graph(deployment()), step_graph(), path_to_picture()),
{
    let p = path_to_picture();
    reveal(read_path);
    lemma_reads(p[0], p[1], 0, 0);
    lemma_reads(p[1], p[2], 0, 1);
    lemma_reads(p[2], p[3], 1, 0);
    lemma_reads(p[3], p[4], 0, 0);
    assert forall|m: int| 0 <= m < p.len() - 1 implies #[trigger] reads(
        optimized_graph(deployment()),
        step_graph(),
        p[m],
        p[m + 1],
    ) by {}
}

} // verus!
