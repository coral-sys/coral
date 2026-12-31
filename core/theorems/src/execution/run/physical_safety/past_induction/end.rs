//! **The end of the trace** ([`lemma_past_end`]). Every op stayed in its contract on its own past
//! (`lemma_whole_ops`), so `past_mem(i)` and the trace's memory agree on what op `i` consults
//! (`lemma_past_is_device_trace`), and the facts and contracts move to the trace's memory
//! (`lemma_event_at_device_trace`). So no two calls race there either, and that is ownership.
#![allow(
    unused_imports,
    reason = "statements and proofs only: every item here is erased by plain cargo"
)]
use super::super::ownership::*;
use coral_spec::execution::run::physical_safety::ownership::*;
use super::super::holds::*;
use coral_spec::execution::run::physical_safety::holds::*;
use crate::execution::run::physical_safety::past_induction::*;
use coral_spec::execution::plan_verifier::*;
use crate::execution::run::past_run::*;
use coral_spec::execution::run::past_run::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

use super::frame::*;

verus! {

/// Every op stayed in its contract and met its entry facts on its own past, so it stored only
/// inside its contract there.
proof fn lemma_past_op(d: Deployment, r: Run, w: int)
    requires
        past_ctx(d, r),
        in_order_before(d, r, r.trace.ops.len() as int),
        0 <= w < r.trace.ops.len(),
    ensures
        op_event_ok(d, past_run(d, r), w),
        op_entry_facts_hold(d, past_run(d, r), w),
        op_writes(d, r, w).subset_of(contract_writes(d, past_run(d, r), w)),
{
    let (p, len) = (past_run(d, r), r.trace.ops.len() as int);
    lemma_past_parts(d, r, w);
    lemma_past_launches(d, r, w);
    assert(op_entry_facts_hold(d, p, w)) by {
        reveal(entry_facts_hold_below);
    }
    if op_engine_built(d, r.trace.ops[w]) {
        let e = ev_of(d, r, w);
        let dev = e.launches[0].device;
        assert(launched_on(e, dev));
        assert(part_before(d, r, w, dev, len));
        lemma_ended_part(d, r, w, dev, len);
        assert(part_run(d, p, w, dev).trace.ops[w].event == p.trace.ops[w].event);
    } else {
        lemma_past_assumption(d, r);
        lemma_apart_whole(d, past_run(d, r));
        lemma_whole_ops(d, r, w);
    }
}

/// One op, from its past to the trace: the two memories agree on what its contract consults.
proof fn lemma_device_trace_op(d: Deployment, r: Run, i: int)
    requires
        past_ctx(d, r),
        in_order_before(d, r, r.trace.ops.len() as int),
        device_trace_wf(r.trace),
        0 <= i < r.trace.ops.len(),
    ensures
        op_event_ok(d, r, i),
        op_entry_facts_hold(d, r, i),
        op_writes(d, r, i).subset_of(contract_writes(d, r, i)),
        op_consults(d, r, i).subset_of(contract_consults(d, r, i)),
        contract_writes(d, r, i).subset_of(contract_writes(d, past_run(d, r), i)),
        contract_consults(d, r, i).subset_of(contract_consults(d, past_run(d, r), i)),
{
    assert forall|w: int| 0 <= w < i implies #[trigger] op_writes(d, r, w).subset_of(
        contract_writes(d, past_run(d, r), w),
    ) by {
        lemma_past_op(d, r, w);
    }
    assert forall|b: int| #[trigger] hb(d, run_fences(r), r.trace, i, b) implies i < b by {
        lemma_past_order(d, r, i, b);
    }
    lemma_apart_less(d, past_run(d, r), r.trace.ops.len() as int, i + 1);
    lemma_past_is_device_trace(d, r, i, i);
    lemma_past_op(d, r, i);
    lemma_event_at_device_trace(d, r, i);
    lemma_contract_at_device_trace(d, r, i);
    lemma_op_partial(d, r, i);
    lemma_op_in_contract(d, r, i);
}

/// No two calls race in the trace's memory: there each contract names what it names on its op's own
/// past.
proof fn lemma_past_end_apart(d: Deployment, r: Run)
    requires
        past_ctx(d, r),
        in_order_before(d, r, r.trace.ops.len() as int),
        device_trace_wf(r.trace),
    ensures
        contracts_apart(d, r),
{
    let p = past_run(d, r);
    lemma_apart_whole(d, p);
    reveal(contracts_apart);
    assert forall|i: int, i2: int|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] ops_unordered(
            d,
            r,
            i,
            i2,
        ) implies contract_writes(d, r, i).disjoint(contract_consults(d, r, i2)) by {
        lemma_past_hb(d, r, i, i2);
        lemma_past_hb(d, r, i2, i);
        assert(ops_unordered(d, p, i, i2));
        lemma_device_trace_op(d, r, i);
        lemma_device_trace_op(d, r, i2);
    }
}

/// The past run's facts at the end of the trace, in the words the callers read.
pub(crate) proof fn lemma_past_end(d: Deployment, r: Run)
    requires
        past_ctx(d, r),
        in_order_before(d, r, r.trace.ops.len() as int),
        device_trace_wf(r.trace),
    ensures
        contracts_apart(d, r),
        unordered_invocations_disjoint(d, r),
        forall|i: int| 0 <= i < r.trace.ops.len() ==> #[trigger] op_entry_facts_hold(d, r, i),
        ops_in_events(d, r),
        host_built_physical_ok(d, r),
{
    reveal(ops_in_events);
    lemma_past_end_apart(d, r);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies #[trigger] op_entry_facts_hold(
        d,
        r,
        i,
    ) by {
        lemma_device_trace_op(d, r, i);
    }
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies #[trigger] op_event_ok(d, r, i) by {
        lemma_device_trace_op(d, r, i);
    }
    assert forall|i: int, i2: int|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] unordered(
            d,
            r,
            i,
            i2,
        ) implies op_writes(d, r, i).disjoint(op_consults(d, r, i2)) by {
        lemma_device_trace_op(d, r, i);
        lemma_device_trace_op(d, r, i2);
        assert(ops_unordered(d, r, i, i2));
        reveal(contracts_apart);
    }
}

} // verus!
