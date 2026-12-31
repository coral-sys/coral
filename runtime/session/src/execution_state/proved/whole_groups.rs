//! **The steps that ran end where a group ends** (`Lineage::no_group_crosses`, in
//! `clauses::engine_right`): no group of steps that are computed together has run only in part.
//! This holds of all linked steps, since the step graph is well formed. The steps that had run
//! before a call still end so when more are linked, also where the call failed and none of the new
//! ones ran.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{step_graph_wf, group_whole, StepId};
use vstd::prelude::*;

verus! {

/// All steps of the lineage end where a group ends.
pub(super) proof fn lemma_whole_now(s: Lineage)
    requires
        s.inv(),
    ensures
        s.no_group_crosses(s.step_graph().steps.len()),
{
    let d = s.step_graph();
    s.lemma_step_graph_wf();
    reveal(Lineage::no_group_crosses);
    assert forall|i: int| 0 <= i < d.steps.len() implies (#[trigger] d.steps[i]).last.0
        < d.steps.len() by {
        assert(group_whole(d, StepId(i as nat)));
        reveal(group_whole);
    }
}

/// The first `n` steps still end where a group ends when more are linked after them.
pub(super) proof fn lemma_whole_stays(a: Lineage, b: Lineage, n: nat)
    requires
        a.no_group_crosses(n) && n <= a.step_graph().steps.len(),
        b.schema() == a.schema() && a.step_graph().steps.is_prefix_of(b.step_graph().steps),
    ensures
        b.no_group_crosses(n),
{
    reveal(Lineage::no_group_crosses);
    assert forall|i: int| 0 <= i < n implies #[trigger] b.step_graph().steps[i]
        == a.step_graph().steps[i] by {
        assert(a.step_graph().steps[i] == b.step_graph().steps.subrange(
            0,
            a.step_graph().steps.len() as int,
        )[i]);
    }
}

} // verus!
