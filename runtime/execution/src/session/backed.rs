//! What the plan states about an output that a readback brought to the host: where the exit fact
//! puts its rows, and in which number format (`fact_of_plan`). That each output so written is the
//! value of its step is proved in `execution_state/needs_proof/readouts_backed.rs`
//! (`lemma_backed_by_key`).
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::output_fact::output_fact_ok;
use coral_plan_verifier::output_fact::OutputFact;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::decodes_word;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorCodec;
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::GraphNodeId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{word_width, TargetName, View};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{exit_of, Run};
use vstd::prelude::*;

verus! {

/// One output of a record, as read back: where the plan puts the outputs, the bytes read there, and
/// which row is this one.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
pub ghost struct Returned {
    /// Where the plan hands the node to the host.
    pub output_fact: OutputFact,
    /// The bytes read there, one row per output.
    pub tensor: TensorDataV,
    /// The index of this output's row in them.
    pub output_index: int,
}

/// The view of exit fact `f.exit` of record `k`'s plan: how the output is laid out in host memory.
// verus-lint: allow(no-new-open-spec): the caller proves the record's facts of this view
pub open spec fn view_of(d: Deployment, r: Run, k: int, f: OutputFact) -> View {
    exit_of(d, r, k)[f.exit as int]->Stores_view
}

/// The target that this fact says is stored there.
// verus-lint: allow(no-new-open-spec): the caller proves the record's facts of this target
pub open spec fn target_of(d: Deployment, r: Run, k: int, f: OutputFact) -> TargetName {
    exit_of(d, r, k)[f.exit as int]->Stores_target
}

/// What the plan contributes: `o.f` is where record `k`'s plan hands node `node` to the host
/// (`output_fact` finds it for each serving plan), and `o.t` is a tensor of such rows in the number
/// format that the plan reads there.
// verus-lint: allow(no-new-open-spec): the caller proves it, from output_fact's result and the slot's tensor
pub open spec fn fact_of_plan(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    k: int,
    node: GraphNodeId,
    o: Returned,
) -> bool {
    let (t, f) = (o.tensor, o.output_fact);
    &&& output_fact_ok(d, r.invocations[k].plan as nat, node, f)
    &&& t.codec matches TensorCodec::Int(w) && decodes_word(cx, view_of(d, r, k, f).codec, w.den())
        && f.width == word_width(w.den())
    &&& t.shape.len() == 2 && t.shape[1] == f.n && t.wf()
}

} // verus!
