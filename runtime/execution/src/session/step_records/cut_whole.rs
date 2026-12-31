//! **Cutting a run after a record splits no group** (`lemma_cut_whole`). The lineage calls this
//! `Lineage::no_group_crosses`, and the request map of the cut run asks for it. The cut is at the
//! first step that a later record runs (`invocations_floor`), which is where the steps of the
//! record end.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, reason = "only proofs"))]
use super::*;
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::{lemma_cut_parts, lemma_invocations_floor};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::{cut, invocations_floor};
use vstd::prelude::*;

verus! {

/// The first step of a later record comes right after the steps of the first `j` records. If no
/// later record runs a step, both are the end of the run.
proof fn lemma_floor_first(r: Run, j: nat)
    requires
        steps_in_turn(r) && j <= r.invocations.len(),
    ensures
        invocations_floor(r, j) == first_step(r.invocations, j as int),
{
    let (f, n, len) = (
        invocations_floor(r, j),
        first_step(r.invocations, j as int),
        r.step_graph.steps.len(),
    );
    lemma_invocations_floor(r, j);
    lemma_first_grows(r.invocations, j as int, r.invocations.len() as int);
    reveal(steps_in_turn);
    assert(n <= f) by {
        if f != len {
            let (k2, i) = choose|k2: int, i: int|
                j <= k2 < r.invocations.len() && 0 <= i < r.invocations[k2].steps.len() && (
                #[trigger] r.invocations[k2].steps[i]).0 == f;
            lemma_first_grows(r.invocations, j as int, k2);
            assert(r.invocations[k2].steps[i] == StepId(first_step(r.invocations, k2) + i as nat));
        }
    }
    if n < len {
        let s = StepId(n);
        let k2 = lemma_has_record(r, r.invocations.len() as int, s);
        let i = choose|i: int|
            0 <= i < r.invocations[k2].steps.len() && r.invocations[k2].steps[i] == s;
        assert(r.invocations[k2].steps[i] == StepId(first_step(r.invocations, k2) + i as nat));
        // All steps of an earlier record come before it.
        if k2 < j {
            lemma_first_grows(r.invocations, k2 + 1, j as int);
        }
        assert(f <= r.invocations[k2].steps[i].0);
    }
}

/// **The steps of records `0..=k` are whole** in a lineage whose steps begin with those of the run.
pub proof fn lemma_cut_whole(s: Lineage, r: Run, k: nat)
    requires
        steps_in_turn(r) && k < r.invocations.len() && r.step_graph.steps.is_prefix_of(
            s.step_graph().steps,
        ),
    ensures
        s.no_group_crosses(cut(r, k).step_graph.steps.len()),
{
    let n = first_step(r.invocations, k as int + 1);
    lemma_cut_parts(r, k);
    lemma_floor_first(r, k + 1);
    lemma_floor_whole(r, k as int + 1);
    reveal(Lineage::no_group_crosses);
    assert forall|i: int| 0 <= i < n implies #[trigger] s.step_graph().steps[i]
        == r.step_graph.steps[i] by {
        assert(r.step_graph.steps[i] == s.step_graph().steps.subrange(
            0,
            r.step_graph.steps.len() as int,
        )[i]);
    }
}

} // verus!
