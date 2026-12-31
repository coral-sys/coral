//! **The claim's own assumptions, all of one run** (`lemma_one_run`), for the block rule. The
//! release claim assumes of a session: that a run is one of its runs (`is_run`), what the devices
//! and the host did with what it submitted (`ran_physical`, nine rows), and that each unit kept to
//! its contract's bytes and copied exactly (`device_ok`). That no result in the run was wrong or
//! not finite stands beside them (`run_taint` is empty). What three of the rows promise hangs on
//! conditions, and those hold as well (`conditions_met`). Every session state that served the
//! example's request (`parts_hold`) has such a run. It is no empty one: a load, the prompt and two
//! rounds of one request. The first round fills place 1 while place 0 is masked, the second settles
//! the block, and the host read both (`serves_rounds`).
//!
//! | Part | Shown by |
//! |---|---|
//! | the run is one of the session's | `is_run::lemma_session_run` |
//! | the session's logs, and what its host rows did, fit the example | `ran::lemma_session_fits` |
//! | the nine rows, of every run whose logs fit | `lemma_rows` |
//! | each unit met its contract, so `device_ok` holds and nothing faulted or missed | `units::lemma_units_met`, at what the ops and formats mean |
//! | the conditions that the rows ask first | `conditions::lemma_conditions`, by the engine's own lemma |
//! | it serves two rounds | `lemma_real` |
#[cfg(verus_keep_ghost)]
use {
    super::checked::lemma_lines_of_session,
    super::conditions::{conditions_met, lemma_conditions, opened_by},
    super::deploy::*,
    super::env::*,
    super::fit::{lemma_path_facts, path_facts},
    super::fits::*,
    super::host::*,
    super::is_run::*,
    super::like::*,
    super::opens::Opens,
    super::path_run::run_subs,
    super::plans::*,
    super::ran::{lemma_session_fits, logs_values},
    super::rules::*,
    super::run::*,
    super::ops::lemma_kernel_computes,
    super::units::lemma_units_met,
    super::world::*,
    coral_runtime_execution::session::control::PageReusePolicy,
    coral_runtime_execution::session::opened_ok::opened_ok,
    coral_runtime_execution::session::opened_ok::OpenCtx,
    coral_runtime_execution::session::path::groups::path_state,
    coral_runtime_execution::session::producer::ran_physical,
    coral_runtime_execution::session::session_run::SessionParts,
    coral_kernel_host::fill::FillKernel,
    coral_plan_devices::declared::lemma_contracts_declared,
    super::linked::OneLinked,
    coral_runtime_plugin::plugin::backend::{Backend, HostKernel},
    coral_runtime_plugin::plugin::checkpoint::CheckpointFormat,
    coral_spec::execution::plan_verifier::Deployment,
    coral_spec::model::eval::Tensor,
    coral_spec::model::graph::{StepId, ValueId},
    coral_spec::execution::run::*,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
use vstd::prelude::*;

verus! {

/// The claim's nine rows about what ran, of `r` and the session `h`.
pub open spec fn rows_hold<B: Backend, K: HostKernel<B>>(
    h: SessionParts<'static, B, K>,
    d: Deployment,
    r: Run,
) -> bool {
    let more = true;
    &&& ran_physical(h, d, r)
    &&& more
}

/// **The nine rows about what ran**, of every run like the example's, for a session whose host rows
/// did the run's work.
pub proof fn lemma_rows<B: Backend, K: HostKernel<B>>(h: SessionParts<'static, B, K>, r: Run)
    requires
        run_like(r) && ran_fits(r, h.sides.ran()),
    ensures
        rows_hold(h, one_d(), r),
{
    let d = one_d();
    lemma_runs_on();
    lemma_back_to_back(d, r);
    lemma_device_orders(d, r);
    lemma_known_true(d, r);
    lemma_ops_ran(d, r);
    lemma_device_safe(d, r);
    lemma_thread_logged(d, r, h.sides.ran());
    lemma_memory_truthful(d, r, h.sides.ran());
    lemma_slots_truthful(d, r, h.sides.ran());
    reveal(ran_physical);
}

/// Output `e` was read by an op of its own record that finished.
pub open spec fn output_read(r: Run, e: Emission) -> bool {
    exists|i: int|
        0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e.read
            && r.trace.ops[i].step == e.invocation && finished(r.trace.ops[i])
}

/// **A block is settled**: no place of it holds the mask, the word 2.
pub open spec fn settled(block: Tensor) -> bool {
    block.len() == 2 && forall|i: int| 0 <= i < 2 ==> #[trigger] block[i] != 2real
}

/// **A run that serves a block over two rounds**: four records of one step each, the load, the
/// prompt and two rounds. Every op of them ran to its end, and every call is the one that its plan
/// asks for. Two outputs are written down, each read by the host in its own record: after the first
/// round place 1 is filled and place 0 is the mask, so the block is not settled; after the second
/// it is, with place 1 as it was. A run that stops before the second round is none.
pub open spec fn serves_rounds(d: Deployment, r: Run) -> bool {
    &&& r.invocations.len() == 4 && r.invocations[0].plan == 2 && r.invocations[1].plan == 0
        && r.invocations[2].plan == 1 && r.invocations[3].plan == 1
    &&& r.invocations[1].steps == seq![StepId(1)] && r.invocations[2].steps == seq![StepId(2)]
        && r.invocations[3].steps == seq![StepId(3)]
    &&& invocations_complete(d, r, 3) && submitted_launches_ok(d, r)
    &&& r.emitted.len() == 2 && r.emitted[0].out == seq![2real, 1real] && r.emitted[1].out == seq![
        0real,
        1real,
    ]
    &&& !settled(r.emitted[0].out) && settled(r.emitted[1].out)
    &&& output_read(r, r.emitted[0]) && output_read(r, r.emitted[1])
}

/// The output of round `k` was read by the host, in the round's own record.
proof fn lemma_output_read(r: Run, k: nat)
    requires
        run_like(r),
        k == 2 || k == 3,
    ensures
        output_read(r, run_emission(k)),
{
    let i = event_at(k, 2);
    lemma_op_event(i);
    assert(op_ref(r.trace.ops[i as int]) == run_emission(k).read);
}

/// The first round's block is not settled and the second's is, with place 1 the same in both.
proof fn lemma_blocks()
    ensures
        run_emission(2).out == seq![2real, 1real] && !settled(run_emission(2).out),
        run_emission(3).out == seq![0real, 1real] && settled(run_emission(3).out),
{
    assert(run_emission(2).out[0] == 2real);
}

/// Record `k` of a run like the example's has its plan and runs step `k` alone.
proof fn lemma_record_there(r: Run, k: nat)
    requires
        steps_like(r) && k < 4,
    ensures
        r.invocations.len() == 4 && r.invocations[k as int].plan == plan_of(k)
            && r.invocations[k as int].steps == seq![StepId(k)],
{
    assert(r.invocations[k as int] == run_invocation(k));
}

/// **Every run like the example's that wrote down its two outputs does.**
pub proof fn lemma_real(r: Run)
    requires
        run_like(r),
        r.emitted == seq![run_emission(2), run_emission(3)],
    ensures
        serves_rounds(one_d(), r),
{
    let d = one_d();
    lemma_runs_on();
    lemma_record_there(r, 0);
    lemma_record_there(r, 1);
    lemma_record_there(r, 2);
    lemma_record_there(r, 3);
    lemma_complete(d, r);
    lemma_submitted(d, r);
    lemma_output_read(r, 2);
    lemma_output_read(r, 3);
    lemma_blocks();
    assert(r.emitted[0] == run_emission(2) && r.emitted[1] == run_emission(3));
}

// ---------------------------------------------------------------- One run, all of it
/// **`x` is a session that served the example's request**, opened by `o`. The first line is of the
/// engine's own invariant, which it keeps for every session: the path's part, and that of its
/// steps. Each other line is a value: what an ensures of the session's calls gives, or what a check
/// in running code can compare. No line says what a log is, how its entries are numbered, or which
/// completions a call held.
pub open spec fn parts_hold<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend, W>(
    x: OneParts<P, B, W>,
    c: OpenCtx,
    o: Opens<'a, F, B>,
) -> bool {
    &&& path_state(x.path, one_d())
        && x.engine_right()
    // Verified startup is one of this deployment.
    &&& opened_by(x, o)
    &&& c.deployment == one_d() && opened_ok::<B, FillKernel>(
        x.path.opened.0,
        c,
        x.path.host.0,
    )
    // It submitted the four records, on the example's rows, and the host read the two outputs'
    // bytes.
    &&& x.path.lists.2 == run_subs() && logs_values(
        x,
    )
    // It wrote both outputs down.
    &&& x.own.ghost_readouts().emitted == seq![run_emission(2), run_emission(3)]
}

/// **`w` is a run of the state `x` of which everything holds that the claim assumes**, and it
/// serves.
pub open spec fn all_of_one<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    w: Served,
) -> bool {
    let more = true;
    &&& x.is_run(w) && w.d == one_d() && w.sem == one_semantics()
    &&& rows_hold(x.producer_session_parts(), w.d, w.r) && device_ok(w.sem, w.d, w.r)
    &&& conditions_met(w.d, w.r, x.path.sides.ran())
        && more
    // Each unit runs a declared contract: the claim asks the rows about devices and kernels under
    // this condition, and with it false they would say nothing.
    &&& contracts_declared(
        w.d,
        x.startup.declared.0,
    )
    // No value faulted or missed: so the claim speaks of the words. The ten rows alone do not say
    // it.
    &&& run_taint(w.sem, w.d, w.r) == ISet::<ValueId>::empty()
    &&& serves_rounds(w.d, w.r)
}

/// **Every session that served the example's request has a run of which all the claim's assumptions
/// hold**, and in it one block was filled over two rounds.
pub proof fn lemma_one_run<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend, W>(
    x: OneParts<P, B, W>,
    c: OpenCtx,
    o: Opens<'a, F, B>,
) -> (w: Served)
    requires
        parts_hold(x, c, o),
    ensures
        all_of_one(x, w),
{
    let r = session_run(x);
    let s = x.path.sides;
    lemma_runs_on();
    lemma_path_facts(x.path, r);
    assert(s.inv()) by {
        reveal(path_facts);
    }
    lemma_session_fits(x);
    lemma_session_run(x, c);
    x.lemma_producer_session_parts();
    lemma_rows(x.producer_session_parts(), r);
    lemma_kernel_computes();
    lemma_units_met(one_semantics(), r, 3);
    lemma_real(r);
    lemma_lines_of_session(x);
    lemma_conditions(x, o, session_served(x));
    lemma_contracts_declared::<OneLinked>(o.served().raw());
    session_served(x)
}

} // verus!
