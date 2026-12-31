//! The device assumptions hold of the cut: each kept op ran its logged call, the device's order,
//! and the tokens are true. Each assumption's duties hold of `r`, so its facts do; a fact about
//! kept ops and kept entries reads the same in the cut (the cut's entries are `r`'s, numbered
//! alike; its waits and tokens are `r`'s into invocations `0..=k`), and the kept ops keep `r`'s
//! order. (`device_trace_wf_ok` is in `trace`.)
#[cfg(verus_keep_ghost)]
use super::logs::*;
#[cfg(verus_keep_ghost)]
use super::trace::{kept_at, lemma_cut_op, lemma_kept_at, lemma_kept_order};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::trace::kept;
#[cfg(verus_keep_ghost)]
use crate::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Kept op `t` has a host launch in the cut exactly when `r`'s op has one.
proof fn lemma_cut_on_host(d: Deployment, r: Run, k: nat, t: int)
    requires
        0 <= t < cut_device_trace(r, k).ops.len(),
    ensures
        op_on_host(d, cut_device_trace(r, k).ops[t]) == op_on_host(d, r.trace.ops[kept(r, k)[t]]),
{
    lemma_cut_op(r, k, t);
    reveal(op_on_host);
}

/// A kept staged op stores its staged bytes in the cut when it does in `r`, and stays inside them
/// so far when it does in `r`: the cut keeps `r`'s op.
proof fn lemma_cut_staged_ok(r: Run, k: nat, t: int)
    requires
        0 <= t < cut_device_trace(r, k).ops.len(),
    ensures
        staged_ok(r.trace.ops[kept(r, k)[t]]) ==> staged_ok(cut_device_trace(r, k).ops[t]),
        staged_partial_ok(r.trace.ops[kept(r, k)[t]]) ==> staged_partial_ok(
            cut_device_trace(r, k).ops[t],
        ),
{
    reveal(staged_partial_ok);
    lemma_cut_op(r, k, t);
    reveal(staged_ok);
}

/// Two entries hand over the same calls: the same kind, occurrence, calls and staged bytes for an
/// `Op`, the same launches, graph and read-back nodes for a replay.
pub open spec fn same_calls(s: Submission, s2: Submission) -> bool {
    match (s, s2) {
        (
            Submission::Op { at, sent, staged, .. },
            Submission::Op { at: at2, sent: sent2, staged: staged2, .. },
        ) => at == at2 && sent == sent2 && staged == staged2,
        (
            Submission::Replay { launches, graph, node_of, .. },
            Submission::Replay { launches: l2, graph: g2, node_of: n2, .. },
        ) => launches == l2 && graph == g2 && node_of == n2,
        (Submission::Saw { .. }, Submission::Saw { .. }) => true,
        _ => false,
    }
}

/// An entry that ran an op still runs it as an entry handing over the same calls, in a run with the
/// same event and read-back graphs, for an op with the same names, calls and staged bytes.
proof fn lemma_entry_ran_same(
    d: Deployment,
    r: Run,
    r2: Run,
    dev: DeviceId,
    n: int,
    o: DeviceOp,
    o2: DeviceOp,
)
    requires
        r.logs.contains_key(dev),
        0 <= n < r.logs[dev].len(),
        r2.logs.contains_key(dev),
        0 <= n < r2.logs[dev].len(),
        same_calls(r.logs[dev][n], r2.logs[dev][n]),
        op_ref(o2) == op_ref(o),
        event_of(d, r2, op_ref(o)) == event_of(d, r, op_ref(o)),
        o2.sent == o.sent,
        o2.staged == o.staged,
        r2.captured == r.captured,
        entry_ran(d, r, dev, n, o),
    ensures
        entry_ran(d, r2, dev, n, o2),
{
    reveal(entry_ran);
    let idx = launches_on(event_of(d, r, op_ref(o)).launches, dev);
    assert(launches_on(event_of(d, r2, op_ref(o2)).launches, dev) == idx);
    let s = r.logs[dev][n];
    let s2 = r2.logs[dev][n];
    if s is Op {
        assert(s2 is Op && s2->Op_at == s->Op_at && s2->Op_sent == s->Op_sent && s2->Op_staged
            == s->Op_staged);
        lemma_sents_same(o, o2, s->Op_sent, idx);
    } else if s is Replay {
        assert(s2 is Replay && s2->Replay_launches == s->Replay_launches && s2->Replay_graph
            == s->Replay_graph && s2->Replay_node_of == s->Replay_node_of);
        lemma_replay_same(r, r2, dev, s, o, o2);
    }
}

/// An op with the same calls received what `sent` lists.
proof fn lemma_sents_same(o: DeviceOp, o2: DeviceOp, sent: Seq<Sent>, idx: Seq<int>)
    requires
        o2.sent == o.sent,
        calls_received(o, sent, idx),
    ensures
        calls_received(o2, sent, idx),
{
    assert forall|t: int| 0 <= t < sent.len() implies o2.sent.contains_key(idx[t] as nat)
        && #[trigger] sent[t] == o2.sent[idx[t] as nat] by {
        reveal(calls_received);
        let st = sent[t];
    }
    reveal(calls_received);
}

/// An op with the same names and calls received, in a run with the same read-back graphs, what
/// replay `s` lists.
proof fn lemma_replay_same(r: Run, r2: Run, dev: DeviceId, s: Submission, o: DeviceOp, o2: DeviceOp)
    requires
        s is Replay,
        r2.captured == r.captured,
        op_ref(o2) == op_ref(o),
        o2.sent == o.sent,
        replay_received(r, dev, s->Replay_graph, s->Replay_node_of, s->Replay_launches, o),
    ensures
        replay_received(r2, dev, s->Replay_graph, s->Replay_node_of, s->Replay_launches, o2),
{
    let (graph, node_of, at) = (s->Replay_graph, s->Replay_node_of, s->Replay_launches);
    assert forall|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == op_ref(o2) implies j
        < node_of.len() && node_of[j] < r2.captured[(dev, graph)].nodes.len()
        && o2.sent.contains_key(at[j].1) && o2.sent[at[j].1] == r2.captured[(
        dev,
        graph,
    )].nodes[node_of[j] as int] by {
        reveal(replay_received);
        let aj = at[j];
    }
    reveal(replay_received);
}

/// Kept op `t` ran, in the cut, the entry its part ran in `r`.
proof fn lemma_cut_entry_ran(d: Deployment, r: Run, k: nat, t: int, dev: DeviceId, n: int)
    requires
        k < r.invocations.len(),
        0 <= t < cut_device_trace(r, k).ops.len(),
        r.logs.contains_key(dev),
        0 <= n < lead(r, k, dev),
        entry_ran(d, r, dev, n, r.trace.ops[kept(r, k)[t]]),
    ensures
        entry_ran(d, cut(r, k), dev, n, cut_device_trace(r, k).ops[t]),
{
    lemma_cut_op(r, k, t);
    lemma_cut_parts(r, k);
    lemma_cut_logs(r, k, dev);
    assert(cut_logs(r, k)[dev][n] == entry_through(r.logs[dev][n], k));
    let o = r.trace.ops[kept(r, k)[t]];
    assert(op_ref(cut_device_trace(r, k).ops[t]) == op_ref(o));
    lemma_cut_events(d, r, k, op_ref(o));
    reveal(entry_through);
    assert(same_calls(r.logs[dev][n], entry_through(r.logs[dev][n], k)));
    lemma_entry_ran_same(d, r, cut(r, k), dev, n, o, cut_device_trace(r, k).ops[t]);
}

/// Kept op `t` keeps `device_ran_logged_calls`'s two facts in the cut.
proof fn lemma_cut_launches_at(d: Deployment, r: Run, k: nat, t: int)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        invocations_args_ok(d, r),
        seal_physical(d),
        device_ran_logged_calls(d, r),
        staged_ops_ok(d, r),
        0 <= t < cut_device_trace(r, k).ops.len(),
    ensures
        ({
            let c = cut(r, k);
            &&& !op_on_host(d, c.trace.ops[t]) ==> staged_op_ok(c.trace.ops[t])
            &&& forall|dev: DeviceId| #[trigger]
                parts(d, c, op_ref(c.trace.ops[t])).contains(dev) && !is_host(d.devices, dev)
                    ==> exists|n: int| #[trigger]
                    logged(c.logs, dev, n, op_ref(c.trace.ops[t])) && entry_ran(
                        d,
                        c,
                        dev,
                        n,
                        c.trace.ops[t],
                    )
        }),
{
    reveal(staged_ops_ok);
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    lemma_cut_op(r, k, t);
    let i = kept(r, k)[t];
    let o = r.trace.ops[i];
    assert(op_ref(c.trace.ops[t]) == op_ref(o));
    lemma_cut_events(d, r, k, op_ref(o));
    lemma_cut_on_host(d, r, k, t);
    lemma_cut_staged_ok(r, k, t);
    if !op_on_host(d, c.trace.ops[t]) && finished(c.trace.ops[t]) {
        assert(finished(o));
    }
    assert forall|dev: DeviceId| #[trigger]
        parts(d, c, op_ref(c.trace.ops[t])).contains(dev) && !is_host(
            d.devices,
            dev,
        ) implies exists|n: int| #[trigger]
        logged(c.logs, dev, n, op_ref(c.trace.ops[t])) && entry_ran(
            d,
            c,
            dev,
            n,
            c.trace.ops[t],
        ) by {
        assert(parts(d, r, op_ref(o)).contains(dev));
        let n = choose|n: int| #[trigger]
            logged(r.logs, dev, n, op_ref(o)) && entry_ran(d, r, dev, n, o);
        lemma_logged_kept(d, r, k, dev, n, op_ref(o));
        lemma_cut_logged(r, k, dev, n, op_ref(o));
        lemma_cut_entry_ran(d, r, k, t, dev, n);
        assert(logged(c.logs, dev, n, op_ref(c.trace.ops[t])));
    }
}

/// **Each kept op ran its logged calls in the cut, and a finished staged op stored its bytes**
/// (`device_ran_logged_calls`).
proof fn lemma_cut_launches(d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
    ensures
        device_ran_logged_calls(d, cut(r, k)),
        staged_ops_ok(d, cut(r, k)),
{
    reveal(staged_ops_ok);
    lemma_unfinished(d, r, k);
    lemma_cut_parts(r, k);
    let c = cut(r, k);
    assert forall|t: int| #![trigger c.trace.ops[t]] 0 <= t < c.trace.ops.len() implies (
    !op_on_host(d, c.trace.ops[t]) ==> staged_op_ok(c.trace.ops[t])) && forall|dev: DeviceId|
     #[trigger]
        parts(d, c, op_ref(c.trace.ops[t])).contains(dev) && !is_host(d.devices, dev) ==> exists|
            n: int,
        | #[trigger]
            logged(c.logs, dev, n, op_ref(c.trace.ops[t])) && entry_ran(
                d,
                c,
                dev,
                n,
                c.trace.ops[t],
            ) by {
        lemma_cut_launches_at(d, r, k, t);
    }
}

/// A device-only wait in the cut is one in `r`.
proof fn lemma_cut_device_order_wait(d: Deployment, r: Run, k: nat, a: Part, b: Part)
    requires
        submission_prefix_rules(d, r),
        device_order_wait(cut_logs(r, k), a, b),
    ensures
        device_order_wait(r.logs, a, b),
{
    lemma_cut_stream_wait(d, r, k, a, b);
    lemma_cut_captured_wait(d, r, k, a, b);
    lemma_cut_device_wait(d, r, k, a, b);
}

/// **The device honoured the cut's device-side waits** (`device_respects_waits`): they are `r`'s,
/// and the kept ops keep `r`'s order.
proof fn lemma_cut_orders(d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
    ensures
        device_respects_waits(d, cut(r, k)),
{
    lemma_unfinished(d, r, k);
    lemma_cut_parts(r, k);
    let c = cut(r, k);
    assert forall|t: int, t2: int, d1: DeviceId, d2: DeviceId|
        0 <= t < c.trace.ops.len() && 0 <= t2 < c.trace.ops.len() && !is_host(d.devices, d1)
            && !is_host(d.devices, d2) && #[trigger] device_order_wait(
            c.logs,
            (op_ref(c.trace.ops[t]), d1),
            (op_ref(c.trace.ops[t2]), d2),
        ) implies t < t2 && !c.trace.ops[t].unfinished.contains(d1) by {
        lemma_cut_op(r, k, t);
        lemma_cut_op(r, k, t2);
        let i = kept(r, k)[t];
        let i2 = kept(r, k)[t2];
        assert(op_ref(c.trace.ops[t]) == op_ref(r.trace.ops[i]));
        assert(op_ref(c.trace.ops[t2]) == op_ref(r.trace.ops[i2]));
        lemma_cut_device_order_wait(
            d,
            r,
            k,
            (op_ref(r.trace.ops[i]), d1),
            (op_ref(r.trace.ops[i2]), d2),
        );
        assert(device_order_wait(
            r.logs,
            (op_ref(r.trace.ops[i]), d1),
            (op_ref(r.trace.ops[i2]), d2),
        ));
        lemma_kept_order(r, k, t, t2);
    }
    if submission_prefix_rules(d, c) && invocations_args_ok(d, c) && seal_physical(d) {
        lemma_cut_waits_ran(d, r, k);
    }
}

/// A part a kept op waits on through the device ran in `r` before it, so it is of an invocation in
/// `0..=k`, kept, and before it in the cut too.
proof fn lemma_cut_waits_ran(d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
        submission_prefix_rules(d, cut(r, k)),
    ensures
        device_waits_ran(d, cut(r, k)),
{
    lemma_unfinished(d, r, k);
    lemma_cut_parts(r, k);
    let c = cut(r, k);
    lemma_submission_prefix_rules(d, c);
    reveal(device_waits_ran);
    assert forall|t2: int, e: EventRef, d1: DeviceId, d2: DeviceId|
        0 <= t2 < c.trace.ops.len() && !is_host(d.devices, d1) && !is_host(d.devices, d2)
            && #[trigger] device_order_wait(
            c.logs,
            (e, d1),
            (op_ref(c.trace.ops[t2]), d2),
        ) implies exists|t: int|
        0 <= t < t2 && #[trigger] op_ref(c.trace.ops[t]) == e
            && !c.trace.ops[t].unfinished.contains(d1) by {
        lemma_cut_op(r, k, t2);
        let i2 = kept(r, k)[t2];
        assert(op_ref(c.trace.ops[t2]) == op_ref(r.trace.ops[i2]));
        let n = lemma_wait_logged(d, c, (e, d1), (op_ref(c.trace.ops[t2]), d2));
        lemma_cut_logged(r, k, d1, n, e);
        lemma_cut_device_order_wait(d, r, k, (e, d1), (op_ref(r.trace.ops[i2]), d2));
        assert(device_order_wait(r.logs, (e, d1), (op_ref(r.trace.ops[i2]), d2)));
        let i = choose|i: int|
            0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
                && !r.trace.ops[i].unfinished.contains(d1);
        lemma_kept_at(r, k, i);
        let t = kept_at(r, k, i);
        lemma_cut_op(r, k, t);
        lemma_kept_order(r, k, t, t2);
        assert(op_ref(c.trace.ops[t]) == e);
    }
}

/// **The cut's tokens are true** (`completion_reports_truthful`): a token held in the cut is held
/// in `r`, about an invocation in `0..=k`, so its op is kept and keeps `r`'s order.
proof fn lemma_cut_known(d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
    ensures
        completion_reports_truthful(d, cut(r, k)),
{
    lemma_unfinished(d, r, k);
    lemma_cut_parts(r, k);
    reveal(completion_reports_truthful);
    let c = cut(r, k);
    assert forall|dev: DeviceId, n: int, n2: int, e: EventRef, x: DeviceId, t: int, t2: int|
     #[trigger]
        knew_done(c, dev, n, e, x) && !is_host(d.devices, x) && (x == dev || complete(
            d,
            c,
            c.sid,
            done_at(c, dev, n),
            e,
        )) && 0 <= t < c.trace.ops.len() && 0 <= t2 < c.trace.ops.len() && op_ref(
            #[trigger] c.trace.ops[t],
        ) == e && n <= n2 && #[trigger] logged(c.logs, dev, n2, op_ref(c.trace.ops[t2])) implies t
        < t2 && !c.trace.ops[t].unfinished.contains(x) by {
        lemma_cut_op(r, k, t);
        lemma_cut_op(r, k, t2);
        let i = kept(r, k)[t];
        let i2 = kept(r, k)[t2];
        assert(op_ref(c.trace.ops[t2]) == op_ref(r.trace.ops[i2]));
        lemma_cut_knew_done(r, k, dev, n, e, x);
        lemma_cut_logged(r, k, dev, n2, op_ref(r.trace.ops[i2]));
        if x != dev {
            lemma_cut_complete(d, r, k, dev, n, e);
        }
        assert(op_ref(r.trace.ops[i]) == e);
        assert(logged(r.logs, dev, n2, op_ref(r.trace.ops[i2])));
        assert(i < i2 && !r.trace.ops[i].unfinished.contains(x));
        lemma_kept_order(r, k, t, t2);
    }
    assert forall|dev: DeviceId, n: int, e: EventRef, x: DeviceId| #[trigger]
        knew_done(c, dev, n, e, x) && !is_host(d.devices, x) implies exists|t: int|
        0 <= t < c.trace.ops.len() && op_ref(#[trigger] c.trace.ops[t]) == e
            && !c.trace.ops[t].unfinished.contains(x) by {
        lemma_cut_knew_done(r, k, dev, n, e, x);
        let i = choose|i: int|
            0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e
                && !r.trace.ops[i].unfinished.contains(x);
        lemma_kept_at(r, k, i);
        let t = super::trace::kept_at(r, k, i);
        lemma_cut_op(r, k, t);
        assert(op_ref(c.trace.ops[t]) == e);
    }
}

/// **The device assumptions hold of the cut.**
pub proof fn lemma_cut_device_assumptions(d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
    ensures
        device_ran_logged_calls(d, cut(r, k)),
        staged_ops_ok(d, cut(r, k)),
        device_respects_waits(d, cut(r, k)),
        completion_reports_truthful(d, cut(r, k)),
{
    lemma_cut_launches(d, r, k);
    lemma_cut_orders(d, r, k);
    lemma_cut_known(d, r, k);
}

} // verus!
