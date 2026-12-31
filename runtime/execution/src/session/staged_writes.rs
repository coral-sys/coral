//! **The staged bytes of an upload are its event's write bytes** (`lemma_staged_writes_fit`, for
//! `host_physical::staged_writes_fit`). A staged op of a unit that is not host-built ran an `Op`
//! entry of its device's log, with the same staged bytes (`device_ran_logged_calls`). That entry is
//! an upload (`submitted_launches_ok`) whose bytes cover the event's write bytes at the record's
//! memory (`uploads_staged`). An upload is a copy, and the write views of a copy read no word (the
//! copy check), so they are the same bytes at the op's own memory.
#[cfg(verus_keep_ghost)]
use crate::session::host_physical::*;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::fixed::lemma_peer_writes_fixed;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

/// If the log of device `x` holds an occurrence, it is an event of the run, and `x` takes part in
/// it.
proof fn lemma_logged_part(d: Deployment, r: Run, x: DeviceId, n: int, e: EventRef)
    requires
        submitted_launches_ok(d, r),
        logged(r.logs, x, n, e),
    ensures
        is_event(d, r, e),
        parts(d, r, e).contains(x),
{
    reveal(entry_has);
    match r.logs[x][n] {
        Submission::Op { at, .. } => {
            assert(at == e);
        },
        Submission::Replay { launches: at, .. } => {
            let j = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == e;
            assert(event_of(d, r, e).launches[at[j].1 as int].device == x);
        },
        Submission::Saw { .. } => {},
    }
}

/// Trace op `i` of a unit that is not host-built has a part on a device that is not a host.
proof fn lemma_device_part(d: Deployment, r: Run, i: int) -> (x: DeviceId)
    requires
        0 <= i < r.trace.ops.len(),
        !unit_host_built(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int),
        submitted_launches_ok(d, r),
        device_trace_logged(d, r),
        r.trace.ops[i].plan == r.invocations[r.trace.ops[i].step as int].plan,
    ensures
        parts(d, r, op_ref(r.trace.ops[i])).contains(x) && !is_host(d.devices, x),
{
    let e = op_ref(r.trace.ops[i]);
    reveal(device_trace_logged);
    assert(op_logged(r, i));
    assert(exists|x: DeviceId, n: int| #[trigger] logged(r.logs, x, n, e)) by {
        reveal(op_logged);
    }
    let (x, n) = choose|x: DeviceId, n: int| #[trigger] logged(r.logs, x, n, e);
    assert(logged(r.logs, x, n, e));
    lemma_logged_part(d, r, x, n, e);
    if is_host(d.devices, x) {
        let l = choose|l: int|
            0 <= l < event_of(d, r, e).launches.len() && (#[trigger] event_of(
                d,
                r,
                e,
            ).launches[l]).device == x;
        let k = contract_of(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int);
        assert(is_host(d.devices, k.events[e.local as int].launches[l].device));
        assert(host_built(k, d.devices));
    }
    x
}

/// A staged op of a unit that is not host-built is an upload, and its bytes cover its event's write
/// bytes at its record's memory.
proof fn lemma_staged_upload(d: Deployment, r: Run, i: int)
    requires
        0 <= i < r.trace.ops.len(),
        r.trace.ops[i].staged is Some,
        !unit_host_built(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int),
        submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d),
        device_ran_logged_calls(d, r),
        device_trace_logged(d, r),
        r.trace.ops[i].plan == r.invocations[r.trace.ops[i].step as int].plan,
    ensures
        is_event(d, r, op_ref(r.trace.ops[i])),
        is_upload(d, r, op_ref(r.trace.ops[i])),
        d.contracts.contains_key(
            plan_unit(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int).contract,
        ),
        r.trace.ops[i].staged->Some_0.bytes.dom() == event_write_bytes(
            d,
            r,
            op_ref(r.trace.ops[i]),
        ),
{
    let o = r.trace.ops[i];
    let e = op_ref(o);
    lemma_submission_prefix_rules(d, r);
    let x = lemma_device_part(d, r, i);
    let n = choose|n: int| #[trigger] logged(r.logs, x, n, e) && entry_ran(d, r, x, n, o);
    reveal(entry_ran);
    reveal(uploads_staged);
    assert(r.logs.contains_key(x) && 0 <= n < r.logs[x].len());
    match r.logs[x][n] {
        Submission::Op { at, staged, .. } => {
            assert(at == e && staged == o.staged);
        },
        _ => {},
    }
}

/// **Every staged op of a unit that is not host-built holds exactly its event's write bytes** at
/// every memory (its write views read no word).
pub proof fn lemma_staged_writes_fit(dd: DeploymentData, r: Run)
    requires
        copies_ok(dd),
        submission_prefix_rules(dd.den(), r) && invocations_args_ok(dd.den(), r) && seal_physical(
            dd.den(),
        ),
        device_ran_logged_calls(dd.den(), r),
        device_trace_logged(dd.den(), r),
    ensures
        staged_writes_fit(dd.den(), r),
{
    let d = dd.den();
    reveal(staged_writes_fit);
    lemma_submission_prefix_rules(d, r);
    assert forall|i: int, m0: Mem|
        0 <= i < r.trace.ops.len() && r.trace.ops[i].staged is Some && !unit_host_built(
            d,
            r.trace.ops[i].plan,
            r.trace.ops[i].unit as int,
        ) implies r.trace.ops[i].staged->Some_0.bytes.dom() == #[trigger] views_write_bytes(
        m0,
        op_args(r, i),
        op_event(d, r, i).writes,
    ) by {
        let o = r.trace.ops[i];
        let e = op_ref(o);
        lemma_staged_upload(d, r, i);
        let ev = op_event(d, r, i);
        assert(ev == event_of(d, r, e));
        reveal(is_upload);
        assert(ev.launches[0].peer is Some);
        let m = r.invocations[o.step as int].units[o.unit as int].events[o.local as int].m0;
        assert(event_write_bytes(d, r, e) =~= views_write_bytes(m, op_args(r, i), ev.writes)) by {
            reveal(event_write_bytes);
        }
        lemma_peer_writes_fixed(
            dd,
            plan_unit(d, o.plan, o.unit as int).contract,
            (o.local as int, 0),
            op_args(r, i),
            (m, m0),
        );
    }
}

} // verus!
