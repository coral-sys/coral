//! **What host work did in the trace's memory, it did on its own past**
//! (`lemma_host_row_from_device_trace`): a run whose every op stayed in its event, and whose host
//! ops did in the trace what `host_work_did` says, meets the trusted row `host_memory_truthful`,
//! which speaks of each host op on its own past. It names no run: it is for any that a test makes
//! up.
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::on_past::{did_in_device_trace, lemma_host_work_on_past};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    host_entries_own, host_memory_truthful, host_work_did, host_works_in_views, names_honest,
    source_contract_unwritten, sources_apart, HostWorkEntry,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::{ev_of, part_before, past_run};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::lemma_past_at_cut;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

/// An op that stayed in its event kept to the event's bytes.
proof fn lemma_kept_to_event(d: Deployment, r: Run, i: int)
    requires
        ops_in_events(d, r) && 0 <= i < r.trace.ops.len(),
    ensures
        event_partial_ok(
            ev_of(d, r, i),
            r.invocations[r.trace.ops[i].step as int].args,
            r.trace.ops[i].event,
        ),
{
    reveal(ops_in_events);
    assert(op_event_ok(d, r, i));
}

/// **The memory half of the host row, from what the host ops did in the trace.**
pub proof fn lemma_host_row_from_device_trace(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
)
    requires
        device_trace_wf(r.trace),
        device_trace_linearizes_hb(d, r),
        ops_in_events(d, r),
        host_back_to_back(d, r),
        forall|h: DeviceId, e: int, i: int|
            is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
                r.logs,
                h,
                e,
                op_ref(r.trace.ops[i]),
            ) && ran.contains_key((h, e)) ==> did_in_device_trace(r, ran, (h, e), i),
    ensures
        host_memory_truthful(d, r, ran),
{
    reveal(host_memory_truthful);
    if engine_duties(d, r) && host_entries_own(d, r) && host_works_in_views(d, r, ran) {
        assert forall|h: DeviceId, e: int, i: int, n: int|
            is_host(d.devices, h) && #[trigger] part_before(d, r, i, h, n)
                && entry_facts_hold_below(d, past_run(d, r), n) && unordered_ops_apart_before(
                d,
                past_run(d, r),
                n,
            ) && #[trigger] logged(r.logs, h, e, op_ref(r.trace.ops[i])) && ran.contains_key(
                (h, e),
            ) implies host_work_did(
            ran[(h, e)],
            past_run(d, r).trace.ops[i],
            names_honest(ran) && source_contract_unwritten(d, r, ran[(h, e)], i) && sources_apart(
                ran,
            ),
        ) by {
            assert(did_in_device_trace(r, ran, (h, e), i));
            lemma_past_at_cut(d, r, i, n);
            lemma_kept_to_event(d, r, i);
            lemma_host_work_on_past(d, r, ran, (h, e), i);
        }
    }
}

} // verus!
