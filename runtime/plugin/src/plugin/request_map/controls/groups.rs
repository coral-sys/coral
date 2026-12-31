//! Controls of [`groups_stay`]: a request that goes on inside a group of steps computed together,
//! and an output inside one, each beside a run that is right.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{group_end, group_whole};
use vstd::prelude::*;

verus! {

/// Steps 0 -> 1 -> 2 on edge 0, and step 3 after step 2, or with `cut` after step 1. Steps 1 and 2
/// are computed together; the others alone.
spec fn step_graph_group(cut: bool) -> StepGraph {
    let s = lone(
        seq![
            first(),
            after(0),
            after(1),
            after(
                if cut {
                    1
                } else {
                    2
                },
            ),
        ],
    );
    StepGraph { steps: s.steps.update(1, Step { last: StepId(2), ..s.steps[1] }), ..s }
}

/// Request 0 owns all four steps, and its first output is step `first_out`. Its input is not said
/// here: it follows from the graph ([`lemma_input`]), so a run that nobody could have is seen.
spec fn grouped(w: Served, cut: bool, first_out: nat) -> bool {
    &&& w.r.step_graph == step_graph_group(cut) && optimized_graph(w.d).padding.pad is None
    &&& w.m.dom() == set![ReqId(0)]
    &&& w.m[ReqId(0)].own == steps(0, 3) && w.m[ReqId(0)].first_out == first_out
}

/// Where each group of the graph ends.
proof fn lemma_ends(cut: bool)
    ensures
        ({
            let d = step_graph_group(cut);
            group_end(d, StepId(0)) == StepId(0) && group_end(d, StepId(1)) == StepId(2)
                && group_end(d, StepId(2)) == StepId(2) && group_end(d, StepId(3)) == StepId(3)
        }),
{
    let d = step_graph_group(cut);
    assert(d.steps[1].parents.contains_key(EdgeId(0)) && d.steps[2].parents.contains_key(
        EdgeId(0),
    ));
    assert(parent(d, StepId(2), EdgeId(0)) == Some(StepId(1)) && parent(d, StepId(1), EdgeId(0))
        == Some(StepId(0)));
    assert(group_whole(d, StepId(1))) by {
        reveal(group_whole);
    }
}

/// The request's input, by the graph: the steps before its first output.
proof fn lemma_input(w: Served, cut: bool, first_out: nat)
    requires
        grouped(w, cut, first_out),
    ensures
        ({
            let c = chain_of(w.r, links0(false), w.m[ReqId(0)]);
            &&& !cut && first_out == 3 ==> c == seq![StepId(0), StepId(1), StepId(2)]
            &&& cut && first_out == 3 ==> c == seq![StepId(0), StepId(1)]
            &&& first_out == 1 ==> c == seq![StepId(0)]
        }),
{
    let (d, e) = (w.r.step_graph, EdgeId(0));
    assert(parent(d, StepId(0), e) is None);
    assert(parent(d, StepId(1), e) == Some(StepId(0)) && parent(d, StepId(2), e) == Some(
        StepId(1),
    ));
    assert(parent(d, StepId(3), e) == Some(
        StepId(
            if cut {
                1
            } else {
                2
            },
        ),
    ));
    lemma_chain_first(d, e, StepId(0));
    lemma_chain_step(d, e, StepId(1), StepId(0));
    lemma_chain_step(d, e, StepId(2), StepId(1));
    let c = chain_of(w.r, links0(false), w.m[ReqId(0)]);
    if first_out == 1 {
        assert(c =~= seq![StepId(0)]);
    } else if first_out == 3 && cut {
        assert(c =~= seq![StepId(0), StepId(1)]);
    } else if first_out == 3 {
        assert(c =~= seq![StepId(0), StepId(1), StepId(2)]);
    }
}

/// The accepted run: the input is steps 0 to 2, so the group lies in it whole, and the first output
/// is step 3.
proof fn control_whole_group(w: Served)
    requires
        grouped(w, false, 3),
    ensures
        groups_stay(w, links0(false)),
{
    reveal(groups_stay);
    lemma_ends(false);
    lemma_input(w, false, 3);
    let c = chain_of(w.r, links0(false), w.m[ReqId(0)]);
    assert(c[0] == StepId(0) && c[1] == StepId(1) && c[2] == StepId(2));
    assert forall|s: StepId| #[trigger] c.contains(s) implies c.contains(
        group_end(w.r.step_graph, s),
    ) by {
        assert(s == c[s.0 as int]);
        assert(c.contains(c[2]) && c.contains(c[0]));
    }
    assert forall|s: StepId| #[trigger] w.m[ReqId(0)].own.contains(s) && s.0 < 3 implies c.contains(
        s,
    ) by {
        assert(c[s.0 as int] == s);
    }
}

/// Refused: the request's input ends at step 1, inside the group: its next step goes on from half a
/// group.
proof fn control_goes_on_inside_a_group(w: Served)
    requires
        grouped(w, true, 3),
    ensures
        !groups_stay(w, links0(false)),
        !request_map_ok(w, links0(false)),
{
    reveal(groups_stay);
    reveal(request_map_ok);
    lemma_ends(true);
    lemma_input(w, true, 3);
    let c = chain_of(w.r, links0(false), w.m[ReqId(0)]);
    assert(c[1] == StepId(1));
    assert(c.contains(StepId(1)) && !c.contains(StepId(2)));
    assert(w.m.contains_key(ReqId(0)));
}

/// Refused: the first output is step 1, which is computed together with a step after it. The input,
/// step 0, is right.
proof fn control_output_inside_a_group(w: Served)
    requires
        grouped(w, false, 1),
    ensures
        !groups_stay(w, links0(false)),
        !request_map_ok(w, links0(false)),
{
    reveal(groups_stay);
    reveal(request_map_ok);
    lemma_input(w, false, 1);
    let c = chain_of(w.r, links0(false), w.m[ReqId(0)]);
    assert(!c.contains(StepId(1)));
    assert(w.m.contains_key(ReqId(0)) && w.m[ReqId(0)].own.contains(StepId(1)));
    assert(!group_of_one(w.r.step_graph, StepId(1)));
}

/// Refused: the same steps belong to no request, and they are padding, of which each step is
/// computed alone.
proof fn control_padding_in_a_group(w: Served)
    requires
        w.r.step_graph == step_graph_group(false) && optimized_graph(w.d).padding.pad == Some(
            StageId(0),
        ) && w.m == Map::<ReqId, ReqSpec>::empty(),
    ensures
        !groups_stay(w, links0(false)),
        !request_map_ok(w, links0(false)),
{
    reveal(groups_stay);
    reveal(request_map_ok);
    assert(is_pad(optimized_graph(w.d), w.r.step_graph, StepId(1)) && !group_of_one(
        w.r.step_graph,
        StepId(1),
    ));
}

} // verus!
