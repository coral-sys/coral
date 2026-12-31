//! **What the run with a rejected draft token serves, and what the deployment's operations say of
//! its values.**
#[cfg(verus_keep_ghost)]
use {
    super::deploy::one_d,
    super::env::*,
    super::fits::lemma_runs_on,
    super::like::run_like,
    super::ops::{lemma_logits, lemma_token},
    super::rules::{lemma_complete, lemma_submitted},
    super::run::*,
    super::unit_runs::{kernel_computes, ops_relate},
    super::values::formats_are,
    super::world::*,
    coral_plan_ir::plugin::library::decodes_word,
    coral_spec::execution::plan_verifier::Deployment,
    coral_spec::execution::run::*,
};
#[cfg(verus_keep_ghost)]
pub use crate::serves::output_read;
use vstd::prelude::*;

verus! {

/// **A run that serves with a draft token**: a load record, and token records with the run's steps,
/// the second of a token and its draft token; every op of them ran to its end, and every call is
/// the one that its plan asks for. Every step's output is written down, that of a refused one too,
/// and each was read by the host in its own record.
pub open spec fn serves_here(d: Deployment, r: Run) -> bool {
    &&& r.invocations.len() == n_records() && r.invocations[2].steps.len() == 2
    &&& forall|k: nat|
        k < n_records() ==> (#[trigger] r.invocations[k as int]).plan == plan_of(k)
            && r.invocations[k as int].steps == steps_of(k)
    &&& invocations_complete(d, r, last_record() as int) && submitted_launches_ok(d, r)
    &&& outputs_here(r.emitted) && forall|i: int|
        0 <= i < r.emitted.len() ==> output_read(r, #[trigger] r.emitted[i])
}

/// The output of step `s` was read in the record that ran it.
proof fn lemma_output_read(r: Run, s: nat)
    requires
        run_like(r) && 1 <= s < n_steps(),
    ensures
        output_read(r, run_emission(s)),
{
    let i = read_event(step_record(s));
    lemma_op_event(i);
    assert(op_ref(r.trace.ops[i as int]) == run_emission(s).read);
}

/// The run's outputs are those of its steps.
proof fn lemma_emitted_of(e: Emission) -> (s: nat)
    requires
        run_emitted().contains(e),
    ensures
        1 <= s < n_steps() && e == run_emission(s),
{
    let i = choose|i: int| 0 <= i < run_emitted().len() && run_emitted()[i] == e;
    (i + 1) as nat
}

/// **Every run like the example's that wrote down its outputs serves so.**
pub proof fn lemma_real(r: Run)
    requires
        run_like(r),
        outputs_here(r.emitted),
    ensures
        serves_here(one_d(), r),
{
    hide(one_d);
    let d = one_d();
    lemma_runs_on();
    assert forall|k: nat| k < n_records() implies (#[trigger] r.invocations[k as int]).plan
        == plan_of(k) && r.invocations[k as int].steps == steps_of(k) by {
        lemma_run_record(k);
        assert(r.invocations[k as int] == run_invocation(k));
    }
    lemma_complete(d, r);
    lemma_submitted(d, r);
    assert forall|i: int| 0 <= i < r.emitted.len() implies output_read(
        r,
        #[trigger] r.emitted[i],
    ) by {
        let s = lemma_emitted_of(r.emitted[i]);
        lemma_output_read(r, s);
    }
}

/// The kernels' ops relate the values of each step, and the number formats read words, at the
/// meaning of this deployment.
pub proof fn lemma_meaning()
    ensures
        formats_are(one_semantics().codecs) && kernel_computes(one_semantics()),
{
    reveal(decodes_word);
    assert forall|s: nat| 1 <= s < n_steps() implies #[trigger] ops_relate(one_semantics(), s) by {
        lemma_logits(s);
        lemma_token(s);
    }
}

} // verus!
