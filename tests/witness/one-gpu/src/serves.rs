//! **What this run serves, and what the deployment's operations say of its values**: the parts of
//! the result (`together`) that name a token or an operation.
#[cfg(verus_keep_ghost)]
use {
    super::deploy::one_d,
    super::env::*,
    super::fits::lemma_runs_on,
    super::like::run_like,
    super::rules::{lemma_complete, lemma_submitted},
    super::ops::{lemma_logits, lemma_token},
    super::plan_numbers::{LOAD_PLAN, TOKEN_PLAN},
    super::run::*,
    super::unit_runs::{kernel_computes, ops_relate},
    super::formats::{formats_are, lemma_formats_are},
    super::world::*,
    coral_spec::execution::plan_verifier::Deployment,
    coral_spec::model::graph::StepId,
    coral_spec::execution::run::*,
};
use vstd::prelude::*;

verus! {

/// Output `e` was read by an op of its own record that finished.
pub open spec fn output_read(r: Run, e: Emission) -> bool {
    exists|i: int|
        0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e.read
            && r.trace.ops[i].step == e.invocation && finished(r.trace.ops[i])
}

/// **A run that serves**: a load record and two records of one step each, every op of them ran to
/// its end, every call is the one that its plan asks for, and two outputs are written down, the
/// tokens 0 and 1, each read by the host in its own record.
pub open spec fn serves_here(d: Deployment, r: Run) -> bool {
    &&& r.invocations.len() == 3 && r.invocations[0].plan == LOAD_PLAN && r.invocations[1].plan
        == TOKEN_PLAN && r.invocations[2].plan == TOKEN_PLAN
    &&& r.invocations[1].steps == seq![StepId(1)] && r.invocations[2].steps == seq![StepId(2)]
    &&& invocations_complete(d, r, 2) && submitted_launches_ok(d, r)
    &&& r.emitted.len() == 2 && r.emitted[0].out == seq![0real] && r.emitted[1].out == seq![1real]
    &&& output_read(r, r.emitted[0]) && output_read(r, r.emitted[1])
}

/// **Every run like the example's that wrote down its two outputs does.**
pub proof fn lemma_real(r: Run)
    requires
        run_like(r),
        r.emitted == seq![run_emission(1), run_emission(2)],
    ensures
        serves_here(one_d(), r),
{
    hide(one_d);
    let d = one_d();
    lemma_runs_on();
    lemma_run_record(0);
    lemma_run_record(1);
    lemma_run_record(2);
    lemma_complete(d, r);
    lemma_submitted(d, r);
    assert forall|k: nat| k == 1 || k == 2 implies output_read(r, #[trigger] run_emission(k)) by {
        let i = (first_event(k) + 5) as nat;
        lemma_op_event(i);
        assert(op_ref(r.trace.ops[i as int]) == run_emission(k).read);
    }
    assert(r.emitted[0] == run_emission(1) && r.emitted[1] == run_emission(2));
}

/// The kernel's ops relate its values, and the number formats read words, at the meaning of this
/// deployment.
pub proof fn lemma_meaning()
    ensures
        formats_are(one_semantics().codecs) && kernel_computes(one_semantics()),
{
    lemma_formats_are();
    assert forall|s: nat| 1 <= s < n_steps() implies #[trigger] ops_relate(one_semantics(), s) by {
        lemma_logits(s);
        lemma_token(s);
    }
}

} // verus!
