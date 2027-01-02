//! **Device wait prefixes and the all-before-good completion duty**: `device_waits_ran`,
//! `device_prefix_link`, `device_prefix_path`, and `completion_prefix_good`.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "spec and proof items, erased by plain cargo")
)]
use crate::execution::memory::*;
use crate::execution::plan_verifier::*;
use crate::execution::run::submit::*;
use crate::execution::run::*;
use vstd::prelude::*;

verus! {

/// A part that an op of the trace waits on through the device is in the trace before it, finished
/// on its device: the stream, the graph's edge or the event lets the op start only once that part
/// has finished, and a part that finished has started. For a joint event (a synchronizing
/// collective of at least one element; in the trace only once every part has started) this rests on
/// the vendor sentence that no part of a joint event finishes before all have started, unless an
/// abort ends it, and then what stands after it is in no trace (assumption `device-runs`). The
/// entry tried just before a vendor error is waited on by nothing: its handle is dead and takes no
/// later entry, and a wait from another device needs its ticket, which was never given. (Control: a
/// stream's second op in the trace without the first is refused.)
#[verifier::opaque]
pub open spec fn device_waits_ran(d: Deployment, r: Run) -> bool {
    forall|i2: int, e: EventRef, d1: DeviceId, d2: DeviceId|
        0 <= i2 < r.trace.ops.len() && !is_host(d.devices, d1) && !is_host(d.devices, d2)
            && #[trigger] device_order_wait(r.logs, (e, d1), (op_ref(r.trace.ops[i2]), d2))
            ==> exists|i: int|
            0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
                && !r.trace.ops[i].unfinished.contains(d1)
}

/// Step `k` of a device dependency prefix `path`: a non-host device wait (`stream_wait`,
/// `captured_wait`, or `device_wait`) from `path[k]` to `path[k + 1]`.
pub open spec fn device_prefix_link(
    d: Deployment,
    logs: IMap<DeviceId, SubmitLog>,
    path: Seq<Part>,
    k: int,
) -> bool {
    !is_host(d.devices, path[k].1) && !is_host(d.devices, path[k + 1].1) && device_order_wait(
        logs,
        path[k],
        path[k + 1],
    )
}

/// Part `a` lies in part `b`'s device/stream dependency prefix: `a == b`, or a chain of device
/// order waits (`stream_wait`, `captured_wait`, `device_wait`) over non-host devices leads from
/// `a` to `b`.
#[verifier::opaque]
pub open spec fn device_prefix_path(
    d: Deployment,
    logs: IMap<DeviceId, SubmitLog>,
    a: Part,
    b: Part,
) -> bool {
    a == b || exists|path: Seq<Part>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == a && path.last() == b && forall|k: int|
            0 <= k < path.len() - 1 ==> #[trigger] device_prefix_link(d, logs, path, k)
}

/// **The all-before-good completion duty**, shared by GPU and compiled backends: conditional on
/// our duties (`submission_prefix_rules`, `invocations_args_ok`, `seal_physical`), whenever an
/// entry of device `dev`'s log holds completion evidence (`Done`) for a device part `b`, both `b`
/// and every earlier device part `a` in `b`'s device/stream dependency prefix
/// (`device_prefix_path`) ran in `r.trace.ops` and finished good (`!unfinished.contains`), with
/// `a` before `b` when `a != b`, and with `b` (hence `a`) before every op logged on `dev` at or
/// after that entry when `b` covers `dev`.
///
/// Nothing new is assumed: this follows directly from `completion_reports_truthful` and
/// `device_respects_waits` over any prefix run, without assuming `invocations_complete`. A backend
/// that reports completion of a later step after an earlier step in its stream or dependency
/// prefix failed or never ran violates this duty.
#[verifier::opaque]
pub open spec fn completion_prefix_good(d: Deployment, r: Run) -> bool {
    submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d) ==> forall|
        dev: DeviceId,
        n: int,
        a: Part,
        b: Part,
    | #[trigger]
        knew_done(r, dev, n, b.0, b.1) && !is_host(d.devices, b.1) && #[trigger] device_prefix_path(
            d,
            r.logs,
            a,
            b,
        ) ==> exists|ia: int, ib: int|
            0 <= ia <= ib < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[ia]) == a.0
                && !r.trace.ops[ia].unfinished.contains(a.1) && op_ref(#[trigger] r.trace.ops[ib])
                == b.0 && !r.trace.ops[ib].unfinished.contains(b.1) && (a == b || ia < ib)
                && forall|n2: int, i2: int|
                (b.1 == dev || complete(d, r, r.sid, done_at(r, dev, n), b.0)) && n <= n2 && 0 <= i2
                    < r.trace.ops.len() && #[trigger] logged(
                    r.logs,
                    dev,
                    n2,
                    op_ref(r.trace.ops[i2]),
                ) ==> ib < i2
}

} // verus!
