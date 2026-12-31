//! The cone of every value off step 2 (request 0's decode step). It is closed under taking inputs
//! in any graph over the miniature's step graph, because a value's inputs live at its step's
//! ancestors (`model::graph::input_ids`) and no step of the miniature other than 2 has step 2 as an
//! ancestor (steps 0 and 1 precede it; step 3's parents are 1 and 0). So it needs nothing of the
//! optimized graph's nodes. This set shows that request 1's emission on the overflow run is clean
//! (`t1_witness`).
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::reach::lemma_member;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use crate::model::*;
use vstd::prelude::*;

verus! {

// ------------------------------------------ Step 2 is no ancestor of another step of the miniature
/// No step of the miniature other than 2 has step 2 as a parent.
proof fn lemma_b1_parent_not_2(s: StepId, e: EdgeId)
    requires
        s != StepId(2),
    ensures
        parent(b1_step_graph(), s, e) matches Some(p) ==> p != StepId(2),
{
    if s.0 < 4 {
        assert(s.0 == 0 || s.0 == 1 || s.0 == 3);
    }
}

/// No step of the miniature other than 2 has step 2 as an ancestor.
proof fn lemma_b1_ancestor_not_2(s: StepId, e: EdgeId, k: nat)
    requires
        s != StepId(2),
    ensures
        ancestor(b1_step_graph(), s, e, k) matches Some(p) ==> p != StepId(2),
    decreases k,
{
    if k > 0 {
        lemma_b1_ancestor_not_2(s, e, (k - 1) as nat);
        if let Some(p) = ancestor(b1_step_graph(), s, e, (k - 1) as nat) {
            lemma_b1_parent_not_2(p, e);
        }
    }
}

/// Every step one input window reaches from a step of the miniature other than 2 is other than 2.
proof fn lemma_b1_window_not_2(s: StepId, w: DepWindow, j: int)
    requires
        s != StepId(2),
        0 <= j < window_steps(b1_step_graph(), s, w).len(),
    ensures
        window_steps(b1_step_graph(), s, w)[j] != StepId(2),
{
    let d = b1_step_graph();
    let k = lemma_member(d, s, w, j);
    lemma_b1_ancestor_not_2(s, w.edge, k);
}

// ---------------------------------------------------------------- The clean cone
/// Every value not of step 2.
pub open spec fn b1_off_step2() -> ISet<ValueId> {
    ISet::new(|x: ValueId| x.step != StepId(2))
}

/// **The values off step 2 are closed under taking inputs**, in any graph over the miniature's step
/// graph.
pub proof fn lemma_b1_off_step2_closed(w: EvaluationContext)
    requires
        w.step_graph == b1_step_graph(),
    ensures
        ancestor_closed(w, b1_off_step2()),
{
    let s = b1_off_step2();
    assert forall|x: ValueId, i: int, j: int|
        #![trigger s.contains(x), input_ids(w.operator_graph, w.step_graph, x)[i][j]]
        s.contains(x) && 0 <= i < input_ids(w.operator_graph, w.step_graph, x).len() && 0 <= j
            < input_ids(w.operator_graph, w.step_graph, x)[i].len() implies s.contains(
        input_ids(w.operator_graph, w.step_graph, x)[i][j],
    ) by {
        let inp = w.operator_graph.nodes[x.node].inputs[i];
        lemma_b1_window_not_2(x.step, inp.window, j);
    }
}

} // verus!
