//! Proofs about what `coral_spec::execution::run::submit::slots` defines, and what only they name.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
use coral_spec::execution::run::submit::slots::*;
use crate::execution::run::submit::*;
use coral_spec::execution::run::submit::*;

verus! {

/// Two entries of one log on one stream, the first earlier: the later part waits on the earlier
/// through the device.
proof fn lemma_stream_order(r: Run, a: Part, b: Part, n: int, n1: int)
    requires
        a.1 == b.1,
        n < n1,
        logged(r.logs, a.1, n, a.0),
        logged(r.logs, b.1, n1, b.0),
        entry_stream(r.logs[a.1][n]) == entry_stream(r.logs[a.1][n1]),
    ensures
        device_order_wait(r.logs, a, b),
{
    reveal(stream_wait);
    assert(logged(r.logs, a.1, n, a.0) && logged(r.logs, b.1, n1, b.0));
    assert(stream_wait(r.logs, a, b));
}

/// **What `knew_or_later` means**: when entry `at2.1` of log `at2.0` holds it for part `(e, dev)`,
/// then `e`'s op `ops.0` finished on `dev` before every op `ops.1` whose part that log hands over
/// at entry `at2.2 >= at2.1`. A later entry's completion covers `e`'s: one stream runs in log order
/// (`device_respects_waits`), a host log likewise (`host_order_ok`), and a `Done` held is true
/// (`completion_reports_truthful`, `host_order_ok`). Across logs `e` must have no other participant
/// than `dev`, as a staged upload has.
pub proof fn lemma_knew_or_later_finished(
    d: Deployment,
    r: Run,
    at2: (DeviceId, int, int),
    e: EventRef,
    dev: DeviceId,
    ops: (int, int),
)
    requires
        submission_prefix_rules(d, r),
        invocations_args_ok(d, r),
        seal_physical(d),
        completion_reports_truthful(d, r),
        host_order_ok(d, r),
        device_respects_waits(d, r),
        knew_or_later(d, r, at2.0, at2.1, e, dev),
        at2.0 == dev || (is_event(d, r, e) && event_of(d, r, e).launches.len() > 0 && forall|
            y: DeviceId,
        | #[trigger]
            parts(d, r, e).contains(y) ==> y == dev),
        0 <= ops.0 < r.trace.ops.len(),
        op_ref(r.trace.ops[ops.0]) == e,
        0 <= ops.1 < r.trace.ops.len(),
        at2.1 <= at2.2,
        logged(r.logs, at2.0, at2.2, op_ref(r.trace.ops[ops.1])),
    ensures
        ops.0 < ops.1,
        !r.trace.ops[ops.0].unfinished.contains(dev),
{
    reveal(knew_or_later);
    let (x, n2, n3) = at2;
    let (i, i2) = ops;
    reveal(completion_reports_truthful);
    reveal(host_order_ok);
    if knew_done(r, x, n2, e, dev) {
        if x != dev {
            reveal(complete);
            assert forall|y: DeviceId| #[trigger] parts(d, r, e).contains(y) implies done_at(
                r,
                x,
                n2,
            ).contains((r.sid, e, y)) by {
                assert(y == dev);
            }
            assert(complete(d, r, r.sid, done_at(r, x, n2), e));
        }
        if is_host(d.devices, dev) {
            assert(host_order_ok(d, r));
        } else {
            assert(completion_reports_truthful(d, r));
        }
    } else {
        let (n, n1, e1) = choose|n: int, n1: int, e1: EventRef|
            n < n1 && #[trigger] logged(r.logs, dev, n, e) && #[trigger] logged(r.logs, dev, n1, e1)
                && entry_stream(r.logs[dev][n]) is Some && entry_stream(r.logs[dev][n1])
                == entry_stream(r.logs[dev][n]) && #[trigger] knew_done(r, x, n2, e1, dev) && (x
                == dev || complete(d, r, r.sid, done_at(r, x, n2), e1));
        // The stand-in's op finished before ops.1, and e's op before the stand-in's.
        assert(knew_done(r, x, n2, e1, dev));
        if is_host(d.devices, dev) {
            assert(host_order_ok(d, r));
        } else {
            assert(completion_reports_truthful(d, r));
        }
        assert(exists|i1: int|
            0 <= i1 < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i1]) == e1);
        let i1 = choose|i1: int|
            0 <= i1 < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i1]) == e1;
        assert(i1 < i2 && !r.trace.ops[i1].unfinished.contains(dev));
        if is_host(d.devices, dev) {
            assert(logged(r.logs, dev, n, op_ref(r.trace.ops[i])) && logged(
                r.logs,
                dev,
                n1,
                op_ref(r.trace.ops[i1]),
            ));
        } else {
            lemma_stream_order(
                r,
                (op_ref(r.trace.ops[i]), dev),
                (op_ref(r.trace.ops[i1]), dev),
                n,
                n1,
            );
        }
    }
}

} // verus!
