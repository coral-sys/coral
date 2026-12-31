//! **Every input row of the session's steps has the session's one row shape** (`rows_shaped`),
//! whether a client sent it or the engine fed it back. Lineage writes each step's row into its
//! request record from the bytes that it links, in the form of the graph's input row, so the
//! dimensions are known for every linked step.
//!
//! The run's steps are the first steps of the session (`record_below`): the session may have linked
//! steps that no record has run yet. The run agrees only with the lines of its own steps
//! (`run_matches_log_inputs`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    in_form, line, lines_in_form, record_below, Lineage, LineageLog,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// The row of every line has the dimensions `shape`, whether a client sent it or the engine fed it
/// back.
// verus-lint: allow(no-new-open-spec): the input leaves' ingress lemma, in another module, reads a line's row with it
#[verifier::opaque]
pub open spec fn rows_shaped(t: LineageLog, shape: Seq<nat>) -> bool {
    let shaped = forall|s: StepId|
        s.0 < t.steps.len() ==> ((#[trigger] line(t.steps, s)).token matches Some(x) ==> x.shape
            == shape);
    shaped
}

/// **The input rows of the session's first `n` steps have the dimensions of its graph's row form.**
pub proof fn lemma_rows_shaped(steps: &Lineage, n: nat)
    requires
        steps.inv(),
        n <= steps.step_graph().steps.len(),
    ensures
        rows_shaped(record_below(steps.requests(), n), nats(steps.schema().input_form.shape@)),
{
    steps.lemma_lines();
    reveal(lines_in_form);
    reveal(rows_shaped);
    let t = record_below(steps.requests(), n);
    assert forall|s: StepId| s.0 < t.steps.len() implies ((#[trigger] line(
        t.steps,
        s,
    )).token matches Some(x) ==> x.shape == nats(steps.schema().input_form.shape@)) by {
        assert(in_form(steps.requests().steps[s.0 as int], steps.schema()));
    }
}

} // verus!
