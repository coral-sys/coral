//! **The induction over the past run.** `past_run(d, r)` is the run read op by op, op `n` starting
//! in `past_mem(n)`: the stores of the ops ordered before `n`, and no others (`past_run.rs`). The
//! induction goes over the ops in trace order. Its one invariant is `in_order_before(d, r, n)`:
//! every op below `n` met its integer facts on its own past, and no two calls race that may have
//! started before `n`.
//!
//! The step for op `n` ([`lemma_past_step`]) proves each integer fact of `n` in `past_mem(n)` from
//! the fact's source in the plan:
//! - an op of the same invocation ([`lemma_past_same_invocation`]);
//! - an entry fact of the first invocation ([`lemma_past_first_invocation`]);
//! - an entry fact of a later invocation ([`lemma_past_carried`]);
//! - the arguments alone (`args_fact`).
//!
//! Every op that stored something in `past_mem(n)` is ordered before `n`, so the two assumptions
//! (`device_safe`, `host_built_given`) say at `n` that it stayed in its contract on the devices
//! where `n` has a part, and an integer fact of `n` reads bytes there and nowhere else. So the step
//! needs no word on ops that nothing orders before `n`, no memory of the trace and no
//! `back_to_back`.
//!
//! At the end of the trace ([`lemma_past_end`]) the same facts hold in the trace's own memory, in
//! the words the callers read: `unordered_invocations_disjoint`, `op_entry_facts_hold` and
//! `op_event_ok` of every op.
#![allow(
    unused_imports,
    reason = "statements and proofs only: every item here is erased by plain cargo"
)]
use super::ownership::*;
use coral_spec::execution::run::physical_safety::ownership::*;
use super::holds::*;
use coral_spec::execution::run::physical_safety::holds::*;
use crate::execution::plan_verifier::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use crate::execution::memory::*;
use coral_spec::execution::memory::*;
use crate::execution::run::host_static::*;
use coral_spec::execution::run::host_static::*;
use crate::execution::run::past_run::*;
use coral_spec::execution::run::past_run::*;
use crate::execution::run::plan_edges::*;
use coral_spec::execution::run::plan_edges::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

mod carried;
mod carried_source;
mod end;
mod first_record;
mod frame;
mod same_record;
mod step;

#[cfg(verus_keep_ghost)]
use end::lemma_past_end;
#[cfg(verus_keep_ghost)]
use step::lemma_past_step;

verus! {

/// What the step reads: no fact about the trace's memory but where it starts. The givers stand at
/// [`lemma_past_ownership`].
#[verifier::opaque]
pub open spec fn past_ctx(d: Deployment, r: Run) -> bool {
    &&& seal_physical(d)
    &&& joints_plain(d)
    &&& copy_peers_host(d)
    &&& no_host_word_facts(d)
    &&& entry_facts_read_words(d)
    &&& int_facts_defined(d)
    &&& run_wf(d, r)
    &&& invocations_args_ok(d, r)
    &&& startup_ints_ok(d, r)
    &&& int_carry_next(d, r)
    &&& submission_prefix_rules(d, r)
    &&& complete_or_live(d, r)
    &&& device_trace_linearizes_hb(d, r)
    &&& device_trace_ops_wf(d, r.trace)
    &&& parts_ordered(d, r) && facts_in_line(d, r)
    &&& apart_ctx(d, r) && buffer_writers_ordered(d) && cross_stream_conflict_free(d, r)
        && at_most_two_streams(d, r)
    &&& device_safe(d, r)
    &&& host_built_given(d, r)
    &&& built_launch_once(d, r)
}

/// The contract event op `n` runs has fact `f` among its entry facts.
pub open spec fn has_fact(d: Deployment, r: Run, n: int, f: int) -> bool {
    0 <= n < r.trace.ops.len() && 0 <= f < ev_of(d, r, n).int_pre.len()
}

/// What `past_ctx` says at op `n`: its plan, event and arguments are in range.
pub(crate) proof fn lemma_past_parts(d: Deployment, r: Run, n: int)
    requires
        past_ctx(d, r),
        0 <= n < r.trace.ops.len(),
    ensures
        int_facts_sourced(d),
        invocation_args_ok(d, r.invocations[r.trace.ops[n].step as int]),
        invocation_shape_ok(d, r.invocations[r.trace.ops[n].step as int]),
        args_ok(d, r.trace.ops[n].plan, r.invocations[r.trace.ops[n].step as int].args),
        r.trace.ops[n].plan == r.invocations[r.trace.ops[n].step as int].plan,
        r.trace.ops[n].step < r.invocations.len(),
        r.trace.ops[n].plan < d.plans.len(),
        op_in_plan(d, r.trace.ops[n]),
        plan_event(d, r.trace.ops[n].plan, r.trace.ops[n].unit as int, r.trace.ops[n].local as int),
{
    reveal(past_ctx);
    lemma_ops_name_events(d, r);
    let k = r.trace.ops[n].step as int;
    assert(op_in_plan(d, r.trace.ops[n]));
    assert(invocations_ok(d, r));
    assert(invocation_shape_ok(d, r.invocations[k]));
    assert(invocation_args_ok(d, r.invocations[k]));
    assert(reaching_defs_ok(d));
}

/// **The induction**: op `n` met its facts since no two calls race before it, and it races with
/// none since it met them.
proof fn lemma_past_induction(d: Deployment, r: Run, n: int)
    requires
        past_ctx(d, r),
        0 <= n <= r.trace.ops.len(),
    ensures
        in_order_before(d, r, n),
    decreases n,
{
    assert(apart_ctx(d, r) && buffer_writers_ordered(d) && cross_stream_conflict_free(d, r)
        && graphs_apart(d, r)) by {
        reveal(past_ctx);
        lemma_graphs_apart(d, r);
    }
    if n == 0 {
        reveal(entry_facts_hold_below);
        lemma_apart_none(d, r);
    } else {
        lemma_past_induction(d, r, n - 1);
        lemma_past_step(d, r, n - 1);
        lemma_apart_next(d, r, n - 1);
    }
}

/// **The device assumptions of the past run give ownership and every op's contract in the trace's
/// memory.**
pub proof fn lemma_past_ownership(d: Deployment, r: Run)
    requires
// Giver of these static facts: the plan verifier's startup check.

        seal_physical(d),
        joints_plain(d),
        copy_peers_host(d),
        no_host_word_facts(d),
        entry_facts_read_words(d),
        int_facts_defined(d),
        // Givers: the session's invocations (`lemma_ownership_live`).
        run_wf(d, r),
        invocations_args_ok(d, r),
        startup_ints_ok(d, r),
        int_carry_next(d, r),
        // Givers: the runner's logs and the order assumptions; none reads a byte of the trace's
        // memory.
        submission_prefix_rules(d, r),
        complete_or_live(d, r),
        device_trace_linearizes_hb(d, r),
        device_trace_ops_wf(d, r.trace),
        apart_ctx(d, r),
        at_most_two_streams(d, r),
        facts_in_line(d, r),
        // Giver: the plan verifier's startup check.
        buffer_writers_ordered(d),
        // Giver: the session's pages (what a copy concurrent with a step may name).
        cross_stream_conflict_free(d, r),
        // The vendor's assumption.
        device_safe(d, r),
        // Giver: the session's `lemma_session_host_built`, from the host assumption and the staged
        // half of `device_ran_logged_calls`.
        host_built_given(d, r),
        // Giver: the startup check of the host units; for a staged op, `is_upload`.
        built_launch_once(d, r),
        // Giver: `device_trace_wf_ok` and the host assumption, whose words on the trace's memory
        // wait for both of the whole past run.
        in_order_before(d, r, r.trace.ops.len() as int) ==> device_trace_wf(r.trace),
    ensures
        in_order_before(d, r, r.trace.ops.len() as int),
        contracts_apart(d, past_run(d, r)),
        contracts_apart(d, r),
        unordered_invocations_disjoint(d, r),
        forall|i: int| 0 <= i < r.trace.ops.len() ==> #[trigger] op_entry_facts_hold(d, r, i),
        ops_in_events(d, r),
        host_built_physical_ok(d, r),
{
    assert(past_ctx(d, r)) by {
        reveal(past_ctx);
        reveal(apart_ctx);
    }
    lemma_past_induction(d, r, r.trace.ops.len() as int);
    lemma_apart_whole(d, past_run(d, r));
    lemma_past_end(d, r);
}

} // verus!
