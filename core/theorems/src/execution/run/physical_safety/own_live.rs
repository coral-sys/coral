//! **Ownership over a live run** (`lemma_ownership_live`): `unordered_invocations_disjoint` and
//! every op's integer precondition for a run observed while its last invocation may still be in
//! flight, with no `invocations_complete`. The induction is `past_induction`'s, over the past run;
//! the live facts (`complete_or_live`'s second case) stand where complete invocations would.
//!
//! `device_safe` and `host_built_given` are conditional on the entry facts of the ops below `n`
//! (`entry_facts_hold_below` of the past run), so ensuring those of every op is no circle: the
//! induction has them below `n` before it reads an assumption at `n`. The integer carry is a
//! premise, `int_carry_next`.
#![allow(unused_imports)]
use coral_spec::execution::plan_verifier::*;
use crate::execution::run::host_static::*;
use coral_spec::execution::run::host_static::*;
use crate::execution::run::past_run::*;
use coral_spec::execution::run::past_run::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use crate::execution::run::plan_edges::*;
use vstd::prelude::*;
use super::int_pre_step::*;
use super::ownership::*;
use coral_spec::execution::run::physical_safety::ownership::*;
use super::holds::*;
use coral_spec::execution::run::physical_safety::holds::*;

verus! {

/// The walk's context and the live facts, from the trusted assumptions, the rules and the premises
/// about a live run.
pub(crate) proof fn lemma_live_facts(d: Deployment, r: Run)
    requires
        submission_prefix_rules(d, r),
        invocations_args_ok(d, r),
        seal_physical(d),
        device_trace_wf_ok(d, r),
        device_respects_waits(d, r),
        completion_reports_truthful(d, r),
        device_ran_logged_calls(d, r),
        invocations_logged(d, r),
        exit_facts_single_launch(d),
    ensures
        complete_or_live(d, r),
{
    reveal(walk_ctx);
    reveal(live_ok);
    reveal(complete_or_live);
    assert(walk_ctx(d, r) && live_ok(d, r));
}

/// The staged half of `device_ran_logged_calls` at the end of the trace, once every op met its
/// entry facts on its own past: an op with no host launch has a part on some device, and `n == len`
/// asks no order of it.
proof fn lemma_staged_ops(d: Deployment, r: Run)
    requires
        engine_duties(d, r) && contracts_apart(d, past_run(d, r)),
        device_ran_logged_calls(d, r),
        device_trace_ops_wf(d, r.trace),
        entry_facts_hold_below(d, past_run(d, r), r.trace.ops.len() as int),
    ensures
        staged_ops_ok(d, r),
{
    reveal(staged_ops_ok);
    lemma_unordered_ops_apart_before(d, past_run(d, r));
    lemma_ops_name_events(d, r);
    assert forall|i: int|
        0 <= i < r.trace.ops.len() && !op_on_host(
            d,
            #[trigger] r.trace.ops[i],
        ) implies staged_op_ok(r.trace.ops[i]) by {
        let o = r.trace.ops[i];
        let e = event_of(d, r, op_ref(o));
        assert(op_in_plan(d, o));
        lemma_event_launched(d, o.plan as int, o.unit as int, o.local as int);
        let dev = e.launches[0].device;
        assert(launched_on(e, dev));
        assert(parts(d, r, op_ref(o)).contains(dev));
        assert(part_before(d, r, i, dev, r.trace.ops.len() as int));
    }
}

/// **Ownership over a live run, and what every assumption says of the trace once every entry fact
/// is shown.** No invocation need have run to the end. The live facts stand in for complete
/// invocations: every invocation but the last logged on its devices, one stream a GPU for the facts
/// that pass from op to op (`facts_in_line`), and one launch for an event that states integer facts
/// at its end (the plan verifier's `exit_facts_single_launch`). The plan's order in the logs, and
/// the order and the log of host work, are among the submission rules.
///
/// The order of the proof has no circle. The induction reads each assumption at the ops ordered
/// before the one it stands at and gives `in_order_before` of the whole past run; only then do the
/// assumptions speak of the trace's own memory (`back_to_back`, `host_back_to_back`), and what each
/// op met on its own past is carried there.
pub proof fn lemma_ownership_live(d: Deployment, r: Run)
    requires
        seal_physical(d),
        run_wf(d, r),
        device_trace_wf_ok(d, r),
        // Giver: the host assumption (`host_memory_truthful`), whose word on the trace's memory
        // waits for the same condition.
        in_order_before(d, r, r.trace.ops.len() as int) ==> host_back_to_back(d, r),
        device_ran_logged_calls(d, r),
        device_respects_waits(d, r),
        completion_reports_truthful(d, r),
        submission_prefix_rules(d, r),
        invocations_logged(d, r),
        facts_in_line(d, r),
        exit_facts_single_launch(d),
        device_safe(d, r),
        host_built_given(d, r),
        built_launch_once(d, r),
        startup_ints_ok(d, r),
        invocations_args_ok(d, r),
        int_carry_next(d, r),
        apart_ctx(d, r),
        at_most_two_streams(d, r),
        buffer_writers_ordered(d),
        cross_stream_conflict_free(d, r),
        copy_peers_host(d),
        no_host_word_facts(d),
        entry_facts_read_words(d),
        int_facts_defined(d),
    ensures
        entry_facts_hold_below(d, past_run(d, r), r.trace.ops.len() as int),
        contracts_apart(d, past_run(d, r)),
        contracts_apart(d, r),
        unordered_invocations_disjoint(d, r),
        forall|i: int| 0 <= i < r.trace.ops.len() ==> #[trigger] op_entry_facts_hold(d, r, i),
        ops_in_events(d, r),
        host_built_physical_ok(d, r),
        back_to_back(d, r),
        host_back_to_back(d, r),
        staged_ops_ok(d, r),
{
    lemma_param_facts(d, r);
    lemma_live_facts(d, r);
    super::trace_live::lemma_device_trace_facts_live(d, r);
    if in_order_before(d, r, r.trace.ops.len() as int) {
        lemma_device_trace_wf(d, r);
    }
    super::past_induction::lemma_past_ownership(d, r);
    lemma_staged_ops(d, r);
}

} // verus!
