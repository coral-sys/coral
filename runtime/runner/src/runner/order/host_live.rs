//! **Row 30: the host chain rule over whole buffers on a live run** (`host_buffers_ordered`), from
//! row 6's host half (`host_parts_ordered`). Two trace ops of different records that touch host
//! buffers sharing a byte, one of them writing, have parts that meet through that host. Row 6's
//! host half joins these parts by a part path, whether they are in one log or in two. A path from
//! the later record to the earlier one is impossible, since every wait points forward
//! (`fences_forward`). A path from the earlier to the later is a fence chain, whose walk back
//! (`lemma_chain_ran`) finds the earlier op before the later one.
//!
//! It reads the assumptions about the devices through `walk_ctx` (row 30 is no member of the
//! submission rules), so it lives here and not in `session/rules`. It does not ask that a record is
//! complete: it speaks of the live run.
#![allow(
    unused_imports,
    reason = "statements only: every item here is erased by plain cargo"
)]
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::plan_edges::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

/// Parts `a` and `b` touch a common GPU (`meet`'s first case).
// verus-lint: allow(no-new-open-spec): opaque: one existential, meet's first case; a proof reveals it
#[verifier::opaque]
pub open spec fn gpu_meet(d: Deployment, r: Run, a: Part, b: Part) -> bool {
    exists|x: DeviceId|
        !is_host(d.devices, x) && #[trigger] touches(d, r, a.0, a.1).contains(x) && touches(
            d,
            r,
            b.0,
            b.1,
        ).contains(x)
}

/// **Row 6's host half: two logged parts of different records that meet and share a byte of a
/// host's memory are joined by a part path**, one way or the other. This holds of two parts of one
/// GPU too: their queue orders them only where they are on one queue, and otherwise the runner's
/// waits on that byte do.
// verus-lint: allow(no-new-open-spec): opaque: the producer's premise; a proof reveals it
#[verifier::opaque]
pub open spec fn host_parts_ordered(d: Deployment, r: Run) -> bool {
    forall|a: Part, b: Part| #[trigger]
        part_logged(r.logs, a) && #[trigger] part_logged(r.logs, b) && a.0.step != b.0.step && meet(
            d,
            r,
            a,
            b,
        ) && !host_bytes(d, r, a.0).disjoint(host_bytes(d, r, b.0)) ==> part_path(r.logs, a, b)
            || part_path(r.logs, b, a)
}

/// A host buffer that an op touches or states a fact about is one that it touches
/// (`host_buffers_have_one_use`). The op has a logged part whose `touches` holds the buffer's host,
/// with the byte among its `host_bytes`.
proof fn lemma_host_part(d: Deployment, r: Run, i: int, bw: (BufferId, bool), x: Addr) -> (dev:
    DeviceId)
    requires
        walk_ctx(d, r),
        device_trace_ops_wf(d, r.trace),
        host_buffers_have_one_use(d),
        0 <= i < r.trace.ops.len(),
        op_host_buffer(d, r, i, bw.0, bw.1, x),
    ensures
        parts(d, r, op_ref(r.trace.ops[i])).contains(dev),
        is_host(d.devices, x.device),
        touches(d, r, op_ref(r.trace.ops[i]), dev).contains(x.device),
        host_bytes(d, r, op_ref(r.trace.ops[i])).contains(x),
        part_logged(r.logs, (op_ref(r.trace.ops[i]), dev)),
{
    reveal(walk_ctx);
    lemma_submission_prefix_rules(d, r);
    let b = bw.0;
    let o = r.trace.ops[i];
    let e = op_ref(o);
    let k = o.step as int;
    let q = o.plan;
    let qi = q as int;
    let f = d.plans[qi].frame;
    let args = r.invocations[k].args;
    assert(o.step < r.invocations.len() && q == r.invocations[k].plan);
    let ae = contract_of(d, q, o.unit as int).events[o.local as int];
    assert(event_of(d, r, e) == ae);
    assert(invocation_args_ok(d, r.invocations[k]));
    assert(args_ok(d, q, args));
    assert(op_in_plan(d, r.trace.ops[i]));
    // The buffer is touched, not only stated (host_buffer_users: an event that names a host buffer
    // touches it).
    assert(event_touches(ae, b)) by {
        reveal(host_buffers_have_one_use);
        assert(host_buffer_users(d, q, b));
        reveal(host_buffer_users);
        assert(names_host_buffer(d, q, o.unit as int, o.local as int, b)) by {
            reveal(names_host_buffer);
            reveal(plan_event);
        }
    }
    let h = buffer_device(f, b);
    assert(event_on_devices(f, contract_of(d, qi as nat, o.unit as int).events[o.local as int]));
    assert(may_touch(ae, h));
    assert(x.device == h) by {
        assert(args.base[b].device == h);
    }
    assert(host_bytes(d, r, e).contains(x)) by {
        reveal(host_bytes);
    }
    let dev = if launched_on(ae, h) {
        h
    } else {
        ae.launches[0].device
    };
    assert(launched_on(ae, dev)) by {
        if !launched_on(ae, h) {
            assert(ae.launches[0].device == dev);
        }
    }
    assert(touches(d, r, e, dev).contains(h)) by {
        if !launched_on(ae, h) {
            assert(event_of(d, r, e).launches[0].device == dev && event_of(d, r, e).launches[0].peer
                == Some(h));
        }
    }
    assert(parts(d, r, e).contains(dev));
    assert(part_logged(r.logs, (e, dev))) by {
        assert(parts(d, r, op_ref(r.trace.ops[i])).contains(dev));
        let n = if !is_host(d.devices, dev) {
            assert(device_ran_logged_calls(d, r));
            choose|n: int| #[trigger]
                logged(r.logs, dev, n, op_ref(r.trace.ops[i])) && entry_ran(
                    d,
                    r,
                    dev,
                    n,
                    r.trace.ops[i],
                )
        } else {
            reveal(host_parts_logged);
            choose|n: int| #[trigger] logged(r.logs, dev, n, op_ref(r.trace.ops[i]))
        };
        assert(logged(r.logs, dev, n, e));
        let pp = (e, dev);
        assert(logged(r.logs, pp.1, n, pp.0));
        reveal(part_logged);
    }
    dev
}

/// One wait is a run fence.
proof fn lemma_link_fence(r: Run, a: Part, b: Part)
    requires
        waits_for(r.logs, a, b),
    ensures
        run_fences(r).contains((a.0, b.0)),
{
    reveal(run_fences);
    reveal(submitted_waits);
    let p = (a.0, b.0);
    assert(waits_for(r.logs, (p.0, a.1), (p.1, b.1)));
}

/// Every wait points forward, so a part path goes forward in occurrence order.
pub(super) proof fn lemma_path_forward(r: Run, p: Seq<Part>)
    requires
        fences_forward(r),
        p.len() >= 2,
        forall|k: int| 0 <= k < p.len() - 1 ==> #[trigger] part_link(r.logs, p, k),
    ensures
        ref_lt(p[0].0, p.last().0),
    decreases p.len(),
{
    assert(part_link(r.logs, p, 0));
    lemma_link_fence(r, p[0], p[1]);
    if p.len() > 2 {
        let q = p.drop_first();
        assert forall|k: int| 0 <= k < q.len() - 1 implies #[trigger] part_link(r.logs, q, k) by {
            assert(part_link(r.logs, p, k + 1));
            assert(q[k] == p[k + 1] && q[k + 1] == p[k + 2]);
        }
        lemma_path_forward(r, q);
        assert(q[0] == p[1] && q.last() == p.last());
    }
}

/// A fence path between two trace ops is a happens-before path.
proof fn lemma_fence_path_hb(d: Deployment, r: Run, i: int, i2: int)
    requires
        fence_path(r, run_fences(r), i, i2),
    ensures
        hb(d, run_fences(r), r.trace, i, i2),
{
    reveal(fence_path);
    let path = choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
            0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len()) && (forall|k: int|
            0 <= k < path.len() - 1 ==> #[trigger] fence_link(r, run_fences(r), path, k));
    assert forall|k: int| #![trigger path[k]] 0 <= k < path.len() - 1 implies hb_edge(
        d,
        run_fences(r),
        r.trace.ops[path[k]],
        r.trace.ops[path[k + 1]],
    ) by {
        assert(fence_link(r, run_fences(r), path, k));
    }
}

/// A part path from an earlier occurrence to a trace op's occurrence: the walk back finds the
/// earlier op before it.
pub proof fn lemma_path_hb(d: Deployment, r: Run, i: int, i2: int, p: Seq<Part>)
    requires
        walk_ctx(d, r),
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        p.len() >= 2,
        p[0].0 == op_ref(r.trace.ops[i]),
        p.last().0 == op_ref(r.trace.ops[i2]),
        forall|k: int| 0 <= k < p.len() - 1 ==> #[trigger] part_link(r.logs, p, k),
    ensures
        hb(d, run_fences(r), r.trace, i, i2),
{
    let c = Seq::new(p.len(), |k: int| p[k].0);
    assert forall|k: int| 0 <= k < c.len() - 1 implies #[trigger] run_fences(r).contains(
        (c[k], c[k + 1]),
    ) by {
        assert(part_link(r.logs, p, k));
        lemma_link_fence(r, p[k], p[k + 1]);
    }
    let j = lemma_chain_ran(d, r, c, i2);
    assert(op_ref(r.trace.ops[j]) == op_ref(r.trace.ops[i]));
    assert(j == i) by {
        reveal(walk_ctx);
        lemma_submission_prefix_rules(d, r);
        if j < i {
            assert(r.trace.ops[j].step != r.trace.ops[i].step || r.trace.ops[j].unit
                != r.trace.ops[i].unit || r.trace.ops[j].local != r.trace.ops[i].local);
        } else if i < j {
            assert(r.trace.ops[i].step != r.trace.ops[j].step || r.trace.ops[i].unit
                != r.trace.ops[j].unit || r.trace.ops[i].local != r.trace.ops[j].local);
        }
    }
    lemma_fence_path_hb(d, r, i, i2);
}

/// One pair of the host chain rule.
proof fn lemma_host_pair(
    d: Deployment,
    r: Run,
    i: int,
    i2: int,
    bw: (BufferId, bool),
    bw2: (BufferId, bool),
    x: Addr,
)
    requires
        walk_ctx(d, r),
        device_trace_ops_wf(d, r.trace),
        host_parts_ordered(d, r),
        host_buffers_have_one_use(d),
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        r.trace.ops[i].step < r.trace.ops[i2].step,
        op_host_buffer(d, r, i, bw.0, bw.1, x),
        op_host_buffer(d, r, i2, bw2.0, bw2.1, x),
    ensures
        hb(d, run_fences(r), r.trace, i, i2),
{
    let e1 = op_ref(r.trace.ops[i]);
    let e2 = op_ref(r.trace.ops[i2]);
    let da = lemma_host_part(d, r, i, bw, x);
    let db = lemma_host_part(d, r, i2, bw2, x);
    let a = (e1, da);
    let b = (e2, db);
    let h = x.device;
    assert(meet(d, r, a, b)) by {
        reveal(meet);
        assert(host_bytes(d, r, a.0).contains(x) && host_bytes(d, r, b.0).contains(x));
        assert(is_host(d.devices, h) && touches(d, r, a.0, a.1).contains(h) && touches(
            d,
            r,
            b.0,
            b.1,
        ).contains(h));
    }
    assert(!host_bytes(d, r, a.0).disjoint(host_bytes(d, r, b.0))) by {
        assert(host_bytes(d, r, a.0).contains(x) && host_bytes(d, r, b.0).contains(x));
    }
    reveal(host_parts_ordered);
    assert(part_logged(r.logs, a) && part_logged(r.logs, b));
    assert(part_path(r.logs, a, b) || part_path(r.logs, b, a));
    reveal(walk_ctx);
    lemma_submission_prefix_rules(d, r);
    if part_path(r.logs, a, b) {
        let p = choose|p: Seq<Part>|
            #![trigger p.len(), p[0]]
            p.len() >= 2 && p[0] == a && p.last() == b && forall|k: int|
                0 <= k < p.len() - 1 ==> #[trigger] part_link(r.logs, p, k);
        assert(walk_ctx(d, r)) by {
            reveal(walk_ctx);
        }
        lemma_path_hb(d, r, i, i2, p);
    } else {
        let p = choose|p: Seq<Part>|
            #![trigger p.len(), p[0]]
            p.len() >= 2 && p[0] == b && p.last() == a && forall|k: int|
                0 <= k < p.len() - 1 ==> #[trigger] part_link(r.logs, p, k);
        lemma_path_forward(r, p);
        assert(ref_lt(e2, e1));
    }
}

/// **Row 30 on a live run**: the host chain rule over whole buffers, from row 6's host half, the
/// walk's context and one static fact.
pub proof fn lemma_host_buffers_live(d: Deployment, r: Run)
    requires
        walk_ctx(d, r),
        device_trace_ops_wf(d, r.trace),
        host_parts_ordered(d, r),
        host_buffers_have_one_use(d),
    ensures
        host_buffers_ordered(d, r),
{
    reveal(host_buffers_ordered);
    assert forall|i: int, i2: int, b: BufferId, b2: BufferId, w: bool, w2: bool, x: Addr|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && r.trace.ops[i].step
            < r.trace.ops[i2].step && (w || w2) && #[trigger] op_host_buffer(d, r, i, b, w, x)
            && #[trigger] op_host_buffer(d, r, i2, b2, w2, x) implies hb(
        d,
        run_fences(r),
        r.trace,
        i,
        i2,
    ) by {
        lemma_host_pair(d, r, i, i2, (b, w), (b2, w2), x);
    }
}

} // verus!
