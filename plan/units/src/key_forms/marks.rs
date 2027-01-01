//! **The members of a graph's stage as marks**, one for each node of the graph that the plan is
//! certified from. The check of a unit's keys finds with them whether a node is of a stage, without
//! a search of the stage's list for each.
use coral_graph_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_graph_rewrites::derived::*;
use coral_graph_ir::steps::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use vstd::prelude::*;

verus! {

/// The marked bases are in the graph's stage `s`, so a node of the derived graph over a marked base
/// is in its stage `s` too.
pub closed spec fn marked(g1: GraphData, s: int, mark: Seq<bool>) -> bool {
    forall|x: int|
        0 <= x < mark.len() && #[trigger] mark[x] ==> exists|j: int|
            0 <= j < g1.stages@[s].nodes@.len() && #[trigger] g1.stages@[s].nodes@[j] == x
}

/// A marked base is in the graph's stage.
pub(crate) proof fn lemma_marked(g1: GraphData, s: int, mark: Seq<bool>, b: int)
    requires
        0 <= s < g1.stages@.len(),
        marked(g1, s, mark),
        0 <= b < mark.len() && b <= u64::MAX,
        mark[b],
    ensures
        g1.den().stages[StageId(s as nat)].contains(reference_node_id(b as u64)),
{
    reveal(GraphData::den);
    let j = choose|j: int|
        0 <= j < g1.stages@[s].nodes@.len() && #[trigger] g1.stages@[s].nodes@[j] == b;
    assert(reference_node_id(g1.stages@[s].nodes@[j]) == reference_node_id(b as u64));
}

/// The members of stage `s`, one mark a base.
pub(crate) fn mark_stage_members(g1: &GraphData, s: usize, steps: &mut u64) -> (mark: Vec<bool>)
    requires
        s < g1.stages@.len(),
    ensures
        marked(*g1, s as int, mark@),
{
    let n = g1.nodes.len();
    let mut mark: Vec<bool> = Vec::new();
    while mark.len() < n
        invariant
            mark@.len() <= n,
            forall|x: int| 0 <= x < mark@.len() ==> !#[trigger] mark@[x],
        decreases n - mark@.len(),
    {
        mark.push(false);
    }
    let st = &g1.stages[s];
    let mut j: usize = 0;
    while j < st.nodes.len()
        invariant
            j <= st.nodes@.len(),
            s < g1.stages@.len(),
            *st == g1.stages@[s as int],
            mark@.len() == n,
            marked(*g1, s as int, mark@),
        decreases st.nodes@.len() - j,
    {
        count(steps, 1);
        let b = st.nodes[j];
        if b < n as u64 {
            let ghost was = mark@;
            mark.set(b as usize, true);
            assert forall|x: int| 0 <= x < mark@.len() && #[trigger] mark@[x] implies exists|j: int|

                0 <= j < g1.stages@[s as int].nodes@.len()
                    && #[trigger] g1.stages@[s as int].nodes@[j] == x by {
                if x == b {
                    assert(g1.stages@[s as int].nodes@[j as int] == x);
                } else {
                    assert(was[x]);
                }
            }
        }
        j += 1;
    }
    mark
}

} // verus!
