//! **What this run serves, and what the deployment's operations say of its values**: the parts of
//! the result (`together`) that name a token or an operation.
#[cfg(verus_keep_ghost)]
use {
    super::deploy::one_d,
    super::env::*,
    super::fits::lemma_runs_on,
    super::like::run_like,
    super::rules::{lemma_complete, lemma_submitted},
    super::mem::*,
    super::stated::{block_there, lemma_run_decides},
    super::ops::{lemma_logits, lemma_token, lemma_word},
    super::run::*,
    super::unit_runs::{kernel_computes, ops_relate},
    super::values::formats_are,
    super::world::*,
    coral_plan_ir::plugin::library::decodes_word,
    coral_spec::execution::plan_verifier::Deployment,
    coral_spec::model::graph::StepId,
    coral_spec::execution::memory::{addr_plus, Addr},
    coral_spec::execution::run::*,
};
#[cfg(verus_keep_ghost)]
pub use crate::serves::output_read;
use vstd::prelude::*;

verus! {

/// **Record 2 took its token on the GPU**: it names record 1's step as the one whose output is kept
/// there; its lookup read the very bytes that record 1's sampler wrote; and the block that its
/// lookup found has a filler in that word's place, and says that the row takes the kept output
/// (`block_byte`). The filler is not the word: already its first byte is another than the first of
/// what the sampler wrote. So the host did not send the word.
pub open spec fn took_on_gpu(r: Run) -> bool {
    let (made, looked) = (r.trace.ops[event_at(1, 3) as int], r.trace.ops[event_at(2, 2) as int]);
    &&& r.invocations[2].names.contains_key(kept_key()) && r.invocations[2].names[kept_key()]
        == StepId(1)
    &&& made.step == 1 && made.unit == 3 && looked.step == 2 && looked.unit == 2
    &&& made.event.stores == slot_bytes(18) && forall|x: Addr| #[trigger]
        in_slot(x, 18) ==> looked.event.loads.contains(x) && looked.event.m0.bytes[x]
            == made.event.m1.bytes[x]
    &&& block_there(looked.event.m0, 17, 2)
    &&& looked.event.m0.bytes[addr_plus(slot_addr(17), 8)] != made.event.m1.bytes[addr_plus(
        slot_addr(18),
        0,
    )]
}

/// Every run like the example's does.
proof fn lemma_took_on_gpu(r: Run)
    requires
        run_like(r),
    ensures
        took_on_gpu(r),
{
    let (i, j) = (event_at(1, 3), event_at(2, 2));
    lemma_run_record(2);
    lemma_op_event(i);
    lemma_op_event(j);
    lemma_run_decides(j);
    assert forall|x: Addr| #[trigger] in_slot(x, 18) implies step_event(j).loads.contains(x)
        && run_mem(j).bytes[x] == run_mem(i + 1).bytes[x] by {
        lemma_run_mem(j, x);
        lemma_run_mem(i + 1, x);
        assert(reads_slot(j, 18));
    }
    lemma_slot_byte(j, 17, 8);
    lemma_slot_byte(i + 1, 18, 0);
}

/// **A run that serves and feeds**: a load record and two records of one step each, every op of
/// them ran to its end, every call is the one that its plan asks for, record 2 took its token on
/// the GPU, and two outputs are written down, the tokens 1 and 0, each read by the host in its own
/// record. What a client gets of them is not said.
pub open spec fn serves_here(d: Deployment, r: Run) -> bool {
    &&& r.invocations.len() == 3 && r.invocations[0].plan == 0 && r.invocations[1].plan == 1
        && r.invocations[2].plan == 1
    &&& r.invocations[1].steps == seq![StepId(1)] && r.invocations[2].steps == seq![StepId(2)]
    &&& invocations_complete(d, r, 2) && submitted_launches_ok(d, r)
    &&& r.emitted.len() == 2 && r.emitted[0].out == seq![1real] && r.emitted[1].out == seq![0real]
    &&& output_read(r, r.emitted[0]) && output_read(r, r.emitted[1])
    &&& took_on_gpu(r)
}

/// The host read both outputs, each in its own record.
proof fn lemma_outputs_read(r: Run)
    requires
        run_like(r),
    ensures
        output_read(r, run_emission(1)) && output_read(r, run_emission(2)),
{
    assert forall|k: nat| k == 1 || k == 2 implies output_read(r, #[trigger] run_emission(k)) by {
        let i = (first_event(k) + 5) as nat;
        lemma_op_event(i);
        assert(op_ref(r.trace.ops[i as int]) == run_emission(k).read);
    }
    assert(output_read(r, run_emission(1)) && output_read(r, run_emission(2)));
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
    lemma_outputs_read(r);
    assert(r.emitted[0] == run_emission(1) && r.emitted[1] == run_emission(2));
    lemma_took_on_gpu(r);
}

/// The kernels' ops relate their values, and the number formats read words, at the meaning of this
/// deployment.
pub proof fn lemma_meaning()
    ensures
        formats_are(one_semantics().codecs) && kernel_computes(one_semantics()),
{
    reveal(decodes_word);
    assert forall|k: nat| k == 1 || k == 2 implies #[trigger] ops_relate(one_semantics(), k) by {
        lemma_word(k);
        lemma_logits(k);
        lemma_token(k);
    }
}

} // verus!
