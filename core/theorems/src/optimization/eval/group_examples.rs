//! Controls for a group of steps that read each other both ways: a run that has one is a
//! well-formed graph of steps, its first place reads its third, and each way to break the group is
//! refused. And why a graph that reads whole groups has to rank its reads of the step before along
//! the same edge: without that, two values can each need the other.
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::derive_proof::exact::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

/// The edge along which steps follow each other.
spec fn next() -> EdgeId {
    EdgeId(0)
}

/// Step `s` after the step before it, with last step `z`.
spec fn step_in_group(s: int, z: int) -> Step {
    Step {
        stage: StageId(0),
        parents: IMap::new(|e: EdgeId| e == next() && s > 0, |e: EdgeId| StepId((s - 1) as nat)),
        last: StepId(z as nat),
    }
}

/// Two words, a picture of three places, two words.
spec fn honest() -> StepGraph {
    StepGraph {
        steps: Seq::new(
            7,
            |s: int|
                step_in_group(
                    s,
                    if 2 <= s <= 4 {
                        4
                    } else {
                        s
                    },
                ),
        ),
        group: next(),
    }
}

/// The step itself and the one before it, and the whole group.
spec fn picture() -> DepWindow {
    DepWindow { edge: next(), lo: 0, hi: Some(2), pick: Pick::Group }
}

/// In a run whose steps follow each other, a step's chain is all steps up to it.
proof fn lemma_straight(d: StepGraph, s: nat)
    requires
        s < d.steps.len(),
        forall|t: StepId|
            t.0 < d.steps.len() ==> #[trigger] parent(d, t, next()) == if t.0 > 0 {
                Some(StepId((t.0 - 1) as nat))
            } else {
                None
            },
    ensures
        depth(d, StepId(s), next()) == s,
        chain_steps(d, StepId(s), next()) =~= Seq::new((s + 1) as nat, |k: int| StepId(k as nat)),
{
    lemma_straight_depth(d, s);
    assert forall|k: int| 0 <= k <= s implies #[trigger] chain_steps(d, StepId(s), next())[k]
        == StepId(k as nat) by {
        lemma_straight_back(d, s, (s - k) as nat);
    }
}

proof fn lemma_straight_depth(d: StepGraph, s: nat)
    requires
        s < d.steps.len(),
        forall|t: StepId|
            t.0 < d.steps.len() ==> #[trigger] parent(d, t, next()) == if t.0 > 0 {
                Some(StepId((t.0 - 1) as nat))
            } else {
                None
            },
    ensures
        depth(d, StepId(s), next()) == s,
    decreases s,
{
    assert(parent(d, StepId(s), next()) == if s > 0 {
        Some(StepId((s - 1) as nat))
    } else {
        None
    });
    if s > 0 {
        lemma_straight_depth(d, (s - 1) as nat);
    }
}

proof fn lemma_straight_back(d: StepGraph, s: nat, k: nat)
    requires
        k <= s < d.steps.len(),
        forall|t: StepId|
            t.0 < d.steps.len() ==> #[trigger] parent(d, t, next()) == if t.0 > 0 {
                Some(StepId((t.0 - 1) as nat))
            } else {
                None
            },
    ensures
        ancestor(d, StepId(s), next(), k) == Some(StepId((s - k) as nat)),
    decreases k,
{
    if k > 0 {
        lemma_straight_back(d, s, (k - 1) as nat);
        assert(parent(d, StepId((s - (k - 1)) as nat), next()) == Some(StepId((s - k) as nat)));
    }
}

/// The honest run's groups and chains.
proof fn lemma_honest()
    ensures
        step_graph_wf(honest()),
        forall|a: StepId|
            a.0 < 7 ==> #[trigger] group_end(honest(), a) == if 2 <= a.0 <= 4 {
                StepId(4)
            } else {
                a
            },
        forall|a: StepId| a.0 < 7 ==> #[trigger] depth(honest(), a, next()) == a.0,
        forall|a: StepId|
            a.0 < 7 ==> #[trigger] chain_steps(honest(), a, next()) =~= Seq::new(
                (a.0 + 1) as nat,
                |k: int| StepId(k as nat),
            ),
{
    let d = honest();
    assert forall|t: StepId, e: EdgeId| t.0 < 7 implies #[trigger] parent(d, t, e) == if e == next()
        && t.0 > 0 {
        Some(StepId((t.0 - 1) as nat))
    } else {
        None
    } by {
        assert(d.steps[t.0 as int] == step_in_group(
            t.0 as int,
            if 2 <= t.0 <= 4 {
                4
            } else {
                t.0 as int
            },
        ));
    }
    assert forall|s: StepId| s.0 < d.steps.len() implies #[trigger] group_whole(d, s) by {
        reveal(group_whole);
    }
    assert forall|a: StepId| a.0 < 7 implies #[trigger] depth(d, a, next()) == a.0 by {
        lemma_straight(d, a.0);
    }
    assert forall|a: StepId| a.0 < 7 implies #[trigger] chain_steps(d, a, next()) =~= Seq::new(
        (a.0 + 1) as nat,
        |k: int| StepId(k as nat),
    ) by {
        lemma_straight(d, a.0);
    }
}

/// What a step of the honest run reads: of its chain `0..=z`, all from step `m` on.
proof fn lemma_honest_reads(s: nat, z: nat, m: nat)
    requires
        s < 7 && z == (if 2 <= s <= 4 {
            4
        } else {
            s
        }),
        m == (if s == 2 {
            1
        } else if s == 0 {
            0
        } else if s == 4 {
            2
        } else {
            (s - 1) as nat
        }),
        s != 3,
    ensures
        window_steps(honest(), StepId(s), picture()) =~= Seq::new(
            (z + 1 - m) as nat,
            |k: int| StepId((m + k) as nat),
        ),
{
    let (d, w) = (honest(), picture());
    lemma_honest();
    let chain = chain_steps(d, StepId(z), next());
    assert(chain.len() == z + 1);
    assert forall|i: int| 0 <= i < chain.len() implies taken(d, StepId(s), w)(#[trigger] chain[i])
        == (m <= i) by {
        assert(chain[i] == StepId(i as nat));
        assert(depth(d, chain[i], next()) == i);
        assert(depth(d, StepId(s), next()) == s);
    }
    lemma_filter_tail(chain, taken(d, StepId(s), w), m as int);
    assert(group_end(d, StepId(s)) == StepId(z));
}

/// **The run is well formed, and the first and the last place of the picture read all three**: the
/// first reads the two after it, and the third reads the first, which is further back than the
/// window goes. A word reads the word itself and the step before, as a window without a group does;
/// after the picture that is its last place alone.
proof fn an_honest_group_is_well_formed()
    ensures
        step_graph_wf(honest()),
        window_steps(honest(), StepId(2), picture()) =~= seq![
            StepId(1),
            StepId(2),
            StepId(3),
            StepId(4),
        ],
        window_steps(honest(), StepId(4), picture()) =~= seq![StepId(2), StepId(3), StepId(4)],
        window_steps(honest(), StepId(1), picture()) =~= seq![StepId(0), StepId(1)],
        window_steps(honest(), StepId(5), picture()) =~= seq![StepId(4), StepId(5)],
{
    lemma_honest();
    lemma_honest_reads(2, 4, 1);
    lemma_honest_reads(4, 4, 2);
    lemma_honest_reads(1, 1, 0);
    lemma_honest_reads(5, 5, 4);
}

/// Where a step's group ends at the step itself, as one that is not whole does by `group_end`, its
/// window holds no later step.
proof fn lemma_none_later(d: StepGraph, s: StepId, w: DepWindow, j: int)
    requires
        group_end(d, s) == s,
        0 <= j < window_steps(d, s, w).len(),
    ensures
        window_steps(d, s, w)[j].0 <= s.0,
{
    if holds_group(d, w) {
        lemma_group_member(d, s, w, j);
    } else {
        lemma_window_earlier(d, s, w, j);
    }
}

/// The picture is cut: the run ends after its second place, whose group ends at the third.
spec fn cut_picture() -> StepGraph {
    StepGraph {
        steps: Seq::new(
            4,
            |s: int|
                step_in_group(
                    s,
                    if 2 <= s {
                        4
                    } else {
                        s
                    },
                ),
        ),
        group: next(),
    }
}

/// **A cut picture is refused**, and nothing in it reads a later step.
proof fn a_cut_group_is_refused()
    ensures
        !step_graph_wf(cut_picture()),
        forall|j: int|
            0 <= j < window_steps(cut_picture(), StepId(2), picture()).len() ==> (
            #[trigger] window_steps(cut_picture(), StepId(2), picture())[j]).0 <= 2,
{
    reveal(group_whole);
    assert(!group_whole(cut_picture(), StepId(2)));
    assert forall|j: int| 0 <= j < window_steps(cut_picture(), StepId(2), picture()).len() implies (
    #[trigger] window_steps(cut_picture(), StepId(2), picture())[j]).0 <= 2 by {
        lemma_none_later(cut_picture(), StepId(2), picture(), j);
    }
}

/// The picture's second place names itself as its last step: the group that the first and the third
/// place name ends later than the group of the step between them.
spec fn ends_later() -> StepGraph {
    StepGraph {
        steps: Seq::new(
            7,
            |s: int|
                step_in_group(
                    s,
                    if 2 <= s <= 4 && s != 3 {
                        4
                    } else {
                        s
                    },
                ),
        ),
        group: next(),
    }
}

/// **A parent whose group ends later is refused**: step 3 is alone, and its parent, step 2, is in a
/// group that ends at step 4.
proof fn a_parent_that_ends_later_is_refused()
    ensures
        parent(ends_later(), StepId(3), next()) == Some(StepId(2)),
        ends_later().steps[2].last.0 > ends_later().steps[3].last.0,
        !step_graph_wf(ends_later()),
{
    reveal(group_whole);
    let d = ends_later();
    assert(d.steps[3].last != d.steps[2].last);
    assert(!group_whole(d, StepId(2)));
}

/// In a well-formed graph of steps the group of a parent ends no later, along any edge; and a
/// parent in the step's own group is along the groups' edge.
proof fn a_parents_group_ends_no_later(d: StepGraph, s: StepId, e: EdgeId)
    requires
        step_graph_wf(d),
        parent(d, s, e) is Some,
    ensures
        d.steps[(parent(d, s, e)->0).0 as int].last.0 <= d.steps[s.0 as int].last.0,
        d.steps[(parent(d, s, e)->0).0 as int].last == d.steps[s.0 as int].last ==> e == d.group,
{
    let p = parent(d, s, e)->0;
    assert(group_whole(d, p) && group_whole(d, s));
    reveal(group_whole);
    let z = d.steps[p.0 as int].last;
    if s.0 <= z.0 {
        assert(d.steps[s.0 as int].last == z);
    }
}

/// An edge that is not the groups' edge.
spec fn other() -> EdgeId {
    EdgeId(1)
}

/// Step 1 ends at 3, step 2 is alone after it on the other edge, step 3 ends at 3, after 1 on the
/// groups' edge and after 2 on the other. Step 0 is alone. The members 1 and 3 name one end and
/// follow each other on the groups' edge, and every parent comes before its step.
spec fn gap() -> StepGraph {
    StepGraph {
        steps: seq![
            Step { stage: StageId(0), parents: IMap::empty(), last: StepId(0) },
            Step { stage: StageId(0), parents: IMap::empty(), last: StepId(3) },
            Step {
                stage: StageId(0),
                parents: IMap::empty().insert(other(), StepId(1)),
                last: StepId(2),
            },
            Step {
                stage: StageId(0),
                parents: IMap::empty().insert(next(), StepId(1)).insert(other(), StepId(2)),
                last: StepId(3),
            },
        ],
        group: next(),
    }
}

/// **A group with a stranger between its members gives no later step.** If step 1 read step 3, then
/// 3 reads 2, 2 reads 1 and 1 reads 3 would be a circle; the group is not whole by number, so step
/// 1 reads no later step, with no premise that the graph of steps is well formed (it is not).
proof fn a_group_with_a_gap_reads_no_later_step()
    ensures
        parent(gap(), StepId(3), next()) == Some(StepId(1)),
        parent(gap(), StepId(3), other()) == Some(StepId(2)),
        parent(gap(), StepId(2), other()) == Some(StepId(1)),
        forall|j: int|
            0 <= j < window_steps(gap(), StepId(1), picture()).len() ==> (#[trigger] window_steps(
                gap(),
                StepId(1),
                picture(),
            )[j]).0 <= 1,
        !step_graph_wf(gap()),
{
    reveal(group_whole);
    let d = gap();
    assert(d.steps[2].last != d.steps[1].last);
    assert(!group_whole(d, StepId(1)));
    assert forall|j: int| 0 <= j < window_steps(d, StepId(1), picture()).len() implies (
    #[trigger] window_steps(d, StepId(1), picture())[j]).0 <= 1 by {
        lemma_none_later(d, StepId(1), picture(), j);
    }
}

/// **A group picked along an edge that is not the groups' edge reads what a window without a group
/// reads** (`past_steps`). Were it not so, a circle would pass: node 0 reads whole groups along
/// another edge, node 1 reads node 0 one step back along the groups' edge, and nothing asks that
/// edge to go down in a graph that has no group window on it.
proof fn a_group_along_another_edge_counts_for_nothing(d: StepGraph, s: StepId, w: DepWindow)
    requires
        w.edge != d.group && !(w.pick is Ends),
    ensures
        window_steps(d, s, w) == past_steps(d, s, w),
{
}

// ---------------------------------------------------------------- Why reads of the step before are
// ranked too
/// The node with number `n`.
spec fn node(n: nat) -> GraphNodeId {
    GraphNodeId { base: n, sub: 0 }
}

/// Node 0 reads node 1 over the whole group, or at its own step if not `both`; node 1 reads node 0
/// at the step before.
spec fn circle(both: bool) -> OperatorGraph {
    let first = if both {
        picture()
    } else {
        now()
    };
    let back = DepWindow { edge: next(), lo: 1, hi: Some(2), pick: Pick::Each };
    OperatorGraph {
        nodes: IMap::new(
            |n: GraphNodeId| n == node(0) || n == node(1),
            |n: GraphNodeId|
                if n == node(0) {
                    GraphNode {
                        op: OpId(0),
                        inputs: seq![Input { source: node(1), window: first }],
                    }
                } else {
                    GraphNode { op: OpId(0), inputs: seq![Input { source: node(0), window: back }] }
                },
        ),
        ..arbitrary()
    }
}

/// **Reading a whole group and back in a circle is refused**: in the honest run node 0 at the first
/// place needs node 1 at the second, and that needs node 0 at the first. The same graph without the
/// group has an order, as every recurrent model does.
proof fn a_circle_through_the_group_is_refused()
    ensures
        !same_step_acyclic(circle(true)),
        same_step_acyclic(circle(false)),
{
    let g = circle(true);
    assert(g.nodes[node(0)].inputs[0].window.pick is Group);
    assert(reads_group(g, next())) by {
        reveal(reads_group);
    }
    assert forall|order: spec_fn(GraphNodeId) -> nat| !#[trigger] ranked_by(g, order) by {
        if ranked_by(g, order) {
            assert(in_group(g, g.nodes[node(0)].inputs[0].window));
            assert(order(g.nodes[node(0)].inputs[0].source) < order(node(0)));
            assert(in_group(g, g.nodes[node(1)].inputs[0].window));
            assert(order(g.nodes[node(1)].inputs[0].source) < order(node(1)));
        }
    }
    let h = circle(false);
    assert forall|e: EdgeId| !#[trigger] reads_group(h, e) by {
        reveal(reads_group);
    }
    let order = |n: GraphNodeId|
        if n == node(0) {
            1nat
        } else {
            0nat
        };
    assert(ranked_by(h, order));
}

} // verus!
