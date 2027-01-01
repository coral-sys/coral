//! **What the log says of the GPU's memory is there when an upload starts on its own past**
//! (`lemma_log_there`).
//!
//! `log_left` names a byte `x` of GPU `g` if some entry on the steps' queue of `g` staged it and no
//! later entry on that queue may have stored to it. Take the last entry that staged `x`, with op
//! `w`, and the upload `i`, which is on that queue too. The GPU runs a queue in order, so `w`
//! finished before `i` started (`device_respects_waits`). It is ordered before `i`
//! (`parts_ordered`), and it left `x` as it was staged (the staged half of
//! `device_ran_logged_calls`).
//!
//! Suppose an op between them that is ordered before `i` stored `x`. It has a part on `g`
//! (`copy_peers_host`: no copy that another device runs reaches into `g`), so its entry stands
//! between the two in `g`'s log. It stored `x` within its write views, from a memory that met its
//! integer facts, so `x` is among the bytes that its entry may store to, or the entry staged `x`
//! itself. By the choice of `w` neither is possible.
//!
//! **The reader may be any op with an entry on the steps' queue** (`lemma_byte_there`), not only an
//! upload: a kernel that reads a table finds it as the log left it. The reader's entry may be a
//! replay, whose earlier launches ran before it. So nothing is said of a byte that the replay may
//! store to.
//!
//! The log does not order an op on the copy stream with either of the two. Such an op never stored
//! `x`: a copy on the copy stream stores into no byte that was staged for a step
//! (`copies_off_staged`). Nothing here is about an op at `i` or later, or about which plan writes a
//! table.
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::buffers::{Touches, SlotUses};
#[cfg(verus_keep_ghost)]
use super::cut::{
    ended_below, lemma_byte_replayed, lemma_host_part, lemma_host_store, lemma_staged_store,
    lemma_upload_left, lemma_vendor_store, stores_ctx,
};
#[cfg(verus_keep_ghost)]
use super::lemma_entry_staged;
#[cfg(verus_keep_ghost)]
use crate::session::host_physical::{op_args, op_event};
#[cfg(verus_keep_ghost)]
use crate::session::slot_order::{slot_order_ctx, upload_entry};
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::log::last_stager::{
    leaves, lemma_last_stager, lemma_part_there, stages,
};
#[cfg(verus_keep_ghost)]
use crate::session::concurrent_copies::copies_off_staged;
#[cfg(verus_keep_ghost)]
use crate::session::upload_checks::has_bytes;
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::channel::{channel, content, lemma_left, Patch, StagedRegion};
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::log::{
    entry_stores, lemma_entry_stores, lemma_may_store, log_left, may_store,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::copy_peers_host;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::two_queues::off_step_stream;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::lemma_apart_less;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
#[cfg(verus_keep_ghost)]
use crate::session::concurrent_copies::pre_and_apart;
use vstd::prelude::*;

verus! {

/// **What puts the ops of one GPU in the order of its log**: parts that a device runs in line are
/// ordered, a copy on the copy stream stores into no byte that was staged for a step, no copy that
/// another device runs reaches into a GPU, and whatever is unfinished of an op is one of its parts.
#[verifier::opaque]
pub(super) open spec fn gpu_order_ctx(d: Deployment, r: Run) -> bool {
    &&& parts_ordered(d, r)
    &&& copies_off_staged(d, r)
    &&& copy_peers_host(d)
    &&& unfinished_in_parts(d, r)
}

/// **The steps' queue of a GPU follows the order of the trace**: of two of its entries, the op of
/// the earlier one comes first, and its part on the GPU had finished.
proof fn lemma_log_order(
    d: Deployment,
    r: Run,
    side: (Touches, SlotUses),
    g: DeviceId,
    n: (int, int),
    j: (int, int),
)
    requires
        slot_order_ctx(d, r, side.0, side.1),
        gpu_order_ctx(d, r),
        !is_host(d.devices, g),
        n.0 < n.1,
        0 <= j.0 < r.trace.ops.len(),
        0 <= j.1 < r.trace.ops.len(),
        logged(r.logs, g, n.0, op_ref(r.trace.ops[j.0])),
        logged(r.logs, g, n.1, op_ref(r.trace.ops[j.1])),
        !off_step_stream(r.logs[g][n.0]) && !off_step_stream(r.logs[g][n.1]),
    ensures
        j.0 < j.1,
{
    lemma_log_waits(d, r, g, n, (op_ref(r.trace.ops[j.0]), op_ref(r.trace.ops[j.1])));
    assert(device_order_wait(r.logs, (op_ref(r.trace.ops[j.0]), g), (op_ref(r.trace.ops[j.1]), g)));
    reveal(slot_order_ctx);
}

/// Of two entries on the steps' queue of a GPU, the part of the later one waits on that of the
/// earlier one, through their stream.
proof fn lemma_log_waits(d: Deployment, r: Run, g: DeviceId, n: (int, int), e: (EventRef, EventRef))
    requires
        !is_host(d.devices, g),
        n.0 < n.1,
        logged(r.logs, g, n.0, e.0),
        logged(r.logs, g, n.1, e.1),
        !off_step_stream(r.logs[g][n.0]) && !off_step_stream(r.logs[g][n.1]),
    ensures
        entry_stream(r.logs[g][n.0]) == entry_stream(r.logs[g][n.1]),
        device_order_wait(r.logs, (e.0, g), (e.1, g)),
{
    reveal(entry_has);
    assert(!(r.logs[g][n.0] is Saw) && !(r.logs[g][n.1] is Saw));
    reveal(stream_wait);
    let (a, b) = ((e.0, g), (e.1, g));
    assert(logged(r.logs, a.1, n.0, a.0) && logged(r.logs, b.1, n.1, b.0));
    assert(stream_wait(r.logs, a, b));
}

/// **If the write views of an op name a byte of a GPU, at some memory, the op has a part there**
/// (`last_stager::lemma_part_there`).
proof fn lemma_op_there(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    j: int,
    m: Mem,
    x: Addr,
)
    requires
        stores_ctx(d, r, ran),
        gpu_order_ctx(d, r),
        0 <= j < r.trace.ops.len(),
        !is_host(d.devices, x.device),
        views_write_bytes(m, op_args(r, j), op_event(d, r, j).writes).contains(x),
    ensures
        parts(d, r, op_ref(r.trace.ops[j])).contains(x.device),
{
    let e = op_ref(r.trace.ops[j]);
    assert(submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
        && device_trace_ops_wf(d, r.trace)) by {
        reveal(stores_ctx);
    }
    lemma_ops_name_events(d, r);
    assert(op_in_plan(d, r.trace.ops[j]));
    assert(invocation_args_ok(d, r.invocations[e.step as int]));
    assert(op_event(d, r, j) == event_of(d, r, e));
    assert(copy_peers_host(d)) by {
        reveal(gpu_order_ctx);
    }
    lemma_part_there(d, r, e, m, x);
}

/// The write bytes of op `j` at a memory `m` where its integer facts hold are bytes that its
/// occurrence may store to.
proof fn lemma_op_may_store(d: Deployment, r: Run, j: int, m: Mem, x: Addr)
    requires
        submission_prefix_rules(d, r),
        0 <= j < r.trace.ops.len(),
        ints_hold(op_event(d, r, j).int_pre, m, op_args(r, j)),
        views_write_bytes(m, op_args(r, j), op_event(d, r, j).writes).contains(x),
    ensures
        may_store(d, r, op_ref(r.trace.ops[j])).contains(x),
{
    lemma_ops_name_events(d, r);
    let e = op_ref(r.trace.ops[j]);
    assert(op_event(d, r, j) == event_of(d, r, e));
    lemma_may_store(d, r, e, m, x);
}

/// If a staged upload stored a byte of the GPU, it has a part there, and it staged the byte.
proof fn lemma_staged_in_log(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    j: int,
    i: int,
    x: Addr,
)
    requires
        stores_ctx(d, r, ran),
        gpu_order_ctx(d, r),
        ended_below(d, r, j, i),
        !is_host(d.devices, x.device),
        r.trace.ops[j].staged is Some,
        !unit_host_built(d, r.trace.ops[j].plan, r.trace.ops[j].unit as int),
        r.trace.ops[j].event.stores.contains(x),
    ensures
        parts(d, r, op_ref(r.trace.ops[j])).contains(x.device),
        r.trace.ops[j].staged->Some_0.bytes.contains_key(x),
{
    lemma_staged_store(d, r, ran, j, i, x);
    assert(submission_prefix_rules(d, r)) by {
        reveal(stores_ctx);
    }
    lemma_ops_name_events(d, r);
    let e = op_ref(r.trace.ops[j]);
    let mr = r.invocations[e.step as int].units[e.unit as int].events[e.local as int].m0;
    assert(op_event(d, r, j) == event_of(d, r, e));
    assert(views_write_bytes(mr, op_args(r, j), op_event(d, r, j).writes).contains(x)) by {
        reveal(event_write_bytes);
    }
    lemma_op_there(d, r, ran, j, mr, x);
}

/// **If an op ordered before the upload stored a byte of the upload's GPU, it has a part there, and
/// it staged the byte or may store to it.**
proof fn lemma_store_in_log(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    j: int,
    i: int,
    x: Addr,
)
    requires
        stores_ctx(d, r, ran),
        gpu_order_ctx(d, r),
        ended_below(d, r, j, i),
        !is_host(d.devices, x.device),
        parts(d, r, op_ref(r.trace.ops[i])).contains(x.device),
        r.trace.ops[j].event.stores.contains(x),
    ensures
        parts(d, r, op_ref(r.trace.ops[j])).contains(x.device),
        match r.trace.ops[j].staged {
            Some(b) => b.bytes.contains_key(x),
            None => may_store(d, r, op_ref(r.trace.ops[j])).contains(x),
        },
{
    let o = r.trace.ops[j];
    if unit_host_built(d, o.plan, o.unit as int) {
        // Host work stores only on hosts.
        lemma_host_store(d, r, ran, j, i, x);
        lemma_op_there(d, r, ran, j, past_mem(d, r, j), x);
        lemma_host_part(d, r, ran, j, x.device);
    } else if o.staged is Some {
        lemma_staged_in_log(d, r, ran, j, i, x);
    } else {
        lemma_vendor_store(d, r, ran, j, i, x);
        lemma_op_there(d, r, ran, j, past_mem(d, r, j), x);
        lemma_entry_facts_hold_at(d, past_run(d, r), i, j);
        assert(past_run(d, r).trace.ops[j] == past_op(d, r, j));
        assert(submission_prefix_rules(d, r)) by {
            reveal(stores_ctx);
        }
        lemma_op_may_store(d, r, j, past_mem(d, r, j), x);
    }
}

/// **A copy on the copy stream stored no byte that was staged for a step.** `at` is the GPU, the
/// entry of the copy (op `j`), and the entry that staged byte `x`.
proof fn lemma_copy_missed(d: Deployment, r: Run, at: (DeviceId, int, int), j: int, x: Addr)
    requires
        gpu_order_ctx(d, r),
        !is_host(d.devices, at.0),
        0 <= at.2 < r.logs[at.0].len() && stages(r.logs[at.0][at.2], x) && !off_step_stream(
            r.logs[at.0][at.2],
        ),
        0 <= j < r.trace.ops.len() && logged(r.logs, at.0, at.1, op_ref(r.trace.ops[j]))
            && entry_ran(d, r, at.0, at.1, r.trace.ops[j]),
        off_step_stream(r.logs[at.0][at.1]),
        match r.trace.ops[j].staged {
            Some(b) => b.bytes.contains_key(x),
            None => may_store(d, r, op_ref(r.trace.ops[j])).contains(x),
        },
    ensures
        false,
{
    let s = r.logs[at.0][at.1];
    assert(!entry_stores(d, r, s).contains(x) && (s->Op_staged is Some
        ==> !s->Op_staged->Some_0.bytes.contains_key(x))) by {
        reveal(gpu_order_ctx);
        reveal(copies_off_staged);
        assert(!entry_stores(d, r, r.logs[at.0][at.1]).contains(x));
    }
    if r.trace.ops[j].staged is None {
        lemma_entry_stores(d, r, s, op_ref(r.trace.ops[j]), x);
    } else {
        reveal(entry_ran);
    }
}

/// **No op between the last op that staged the byte and the upload stored it.** `ops` is `(w, i,
/// j)`. `at` is the GPU and the numbers of the two entries in its log.
proof fn lemma_none_between(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    side: (Touches, SlotUses),
    at: (DeviceId, int, int),
    ops: (int, int, int),
    x: Addr,
)
    requires
        stores_ctx(d, r, ran),
        slot_order_ctx(d, r, side.0, side.1),
        gpu_order_ctx(d, r),
        !is_host(d.devices, at.0),
        x.device == at.0,
        ended_below(d, r, ops.2, ops.1),
        0 <= ops.0 < ops.2,
        logged(r.logs, at.0, at.1, op_ref(r.trace.ops[ops.0])),
        logged(r.logs, at.0, at.2, op_ref(r.trace.ops[ops.1])),
        r.logs[at.0][at.1] is Op,
        r.logs[at.0][at.2] is Op || leaves(d, r, r.logs[at.0][at.2], x),
        stages(r.logs[at.0][at.1], x) && !off_step_stream(r.logs[at.0][at.1]) && !off_step_stream(
            r.logs[at.0][at.2],
        ),
        parts(d, r, op_ref(r.trace.ops[ops.1])).contains(at.0),
        forall|m: int| at.1 < m < at.2 ==> leaves(d, r, #[trigger] r.logs[at.0][m], x),
    ensures
        !r.trace.ops[ops.2].event.stores.contains(x),
{
    let (w, i, j) = ops;
    let (g, n) = (at.0, (at.1, at.2));
    if r.trace.ops[j].event.stores.contains(x) {
        let e = op_ref(r.trace.ops[j]);
        lemma_store_in_log(d, r, ran, j, i, x);
        assert(submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
            && device_ran_logged_calls(d, r)) by {
            reveal(stores_ctx);
        }
        let t = choose|t: int| #[trigger]
            logged(r.logs, g, t, op_ref(r.trace.ops[j])) && entry_ran(d, r, g, t, r.trace.ops[j]);
        lemma_ops_name_events(d, r);
        reveal(entry_has);
        assert(op_ref(r.trace.ops[w]) != e && op_ref(r.trace.ops[i]) != e) by {
            assert(r.trace.ops[w].step != r.trace.ops[j].step || r.trace.ops[w].unit
                != r.trace.ops[j].unit || r.trace.ops[w].local != r.trace.ops[j].local);
            assert(r.trace.ops[j].step != r.trace.ops[i].step || r.trace.ops[j].unit
                != r.trace.ops[i].unit || r.trace.ops[j].local != r.trace.ops[i].local);
        }
        if off_step_stream(r.logs[g][t]) {
            lemma_copy_missed(d, r, (g, t, n.0), j, x);
        } else if t < n.0 {
            lemma_log_order(d, r, side, g, (t, n.0), (j, w));
        } else if t > n.1 {
            lemma_log_order(d, r, side, g, (n.1, t), (i, j));
        } else {
            assert(t != n.0 && (r.logs[g][n.1] is Op ==> t != n.1));
            assert(leaves(d, r, r.logs[g][t], x));
            reveal(entry_ran);
            if r.trace.ops[j].staged is None {
                lemma_entry_stores(d, r, r.logs[g][t], e, x);
            }
        }
    }
}

/// **The op of an earlier upload in the GPU's log** ran before the op `i` of a later entry, and is
/// ordered before it. `at` is the GPU and the numbers of the earlier and the later entry.
proof fn lemma_stager_op(
    d: Deployment,
    r: Run,
    side: (Touches, SlotUses),
    at: (DeviceId, int, int),
    i: int,
) -> (w: int)
    requires
        slot_order_ctx(d, r, side.0, side.1),
        gpu_order_ctx(d, r),
        0 <= i < r.trace.ops.len(),
        logged(r.logs, at.0, at.2, op_ref(r.trace.ops[i])),
        0 <= at.1 < at.2,
        r.logs[at.0][at.1] is Op,
        r.logs[at.0][at.1]->Op_staged is Some,
        !off_step_stream(r.logs[at.0][at.1]) && !off_step_stream(r.logs[at.0][at.2]),
    ensures
        0 <= w < i,
        hb(d, run_fences(r), r.trace, w, i),
        upload_entry(r, w, (at.0, at.1)),
        !is_host(d.devices, at.0),
        parts(d, r, op_ref(r.trace.ops[w])).contains(at.0),
        parts(d, r, op_ref(r.trace.ops[i])).contains(at.0),
{
    let (g, n1, n2) = at;
    let (ew, ei) = (r.logs[g][n1]->Op_at, op_ref(r.trace.ops[i]));
    assert(submission_prefix_rules(d, r)) by {
        reveal(slot_order_ctx);
    }
    lemma_upload_part(d, r, (g, n1));
    lemma_reader_part(d, r, (g, n2), ei);
    assert(logged(r.logs, g, n1, ew)) by {
        reveal(entry_has);
    }
    lemma_log_waits(d, r, g, (n1, n2), (ew, ei));
    let w = lemma_waited_op(d, r, side, (ew, g), i);
    assert(ref_lt(ew, ei)) by {
        reveal(submission_prefix_rules);
        reveal(logs_ordered);
    }
    assert(hb(d, run_fences(r), r.trace, w, i)) by {
        reveal(gpu_order_ctx);
        reveal(parts_ordered);
        assert(logged(r.logs, g, n1, ew) && logged(r.logs, g, n2, ei));
        assert(one_line(r, g, ew, ei)) by {
            reveal(one_line);
        }
        assert(!two_lines(d, r, w, i, g));
        // The upload is an `Op`, so its entry holds it alone, and it stands in no other.
        assert(!side_by_side(d, r, g, ew, ei)) by {
            reveal(side_by_side);
            if exists|n: int| #[trigger] logged(r.logs, g, n, ew) && logged(r.logs, g, n, ei) {
                let n = choose|n: int| #[trigger]
                    logged(r.logs, g, n, ew) && logged(r.logs, g, n, ei);
                assert(n == n1) by {
                    reveal(submission_prefix_rules);
                    reveal(submissions_at_most_once);
                }
                reveal(entry_has);
            }
        }
    }
    w
}

/// The op of an earlier upload stored what its entry staged, and left it there.
proof fn lemma_stager_left(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    side: (Touches, SlotUses),
    at: (DeviceId, int, int),
    ops: (int, int),
    x: Addr,
)
    requires
        stores_ctx(d, r, ran),
        slot_order_ctx(d, r, side.0, side.1),
        gpu_order_ctx(d, r),
        ended_below(d, r, ops.0, ops.1),
        !is_host(d.devices, at.0),
        at.1 < at.2,
        upload_entry(r, ops.0, (at.0, at.1)),
        logged(r.logs, at.0, at.2, op_ref(r.trace.ops[ops.1])),
        parts(d, r, op_ref(r.trace.ops[ops.0])).contains(at.0),
        stages(r.logs[at.0][at.1], x),
        !off_step_stream(r.logs[at.0][at.1]) && !off_step_stream(r.logs[at.0][at.2]),
    ensures
        r.trace.ops[ops.0].event.stores.contains(x),
        r.trace.ops[ops.0].event.m1.bytes.contains_key(x),
        r.trace.ops[ops.0].event.m1.bytes[x] == r.logs[at.0][at.1]->Op_staged->Some_0.bytes[x],
{
    let (g, n1, n2) = at;
    let (w, i) = ops;
    assert(submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
        && device_ran_logged_calls(d, r)) by {
        reveal(stores_ctx);
    }
    lemma_entry_staged(d, r, w, (g, n1));
    lemma_log_waits(d, r, g, (n1, n2), (op_ref(r.trace.ops[w]), op_ref(r.trace.ops[i])));
    assert(unfinished_in_parts(d, r)) by {
        reveal(gpu_order_ctx);
    }
    lemma_upload_left(d, r, ran, side, ops, g, (n1, n2));
    reveal(staged_ok);
}

/// **A byte that the log names is there** when op `i` of entry `u` starts, as the last upload to it
/// left it. If the entry is a replay, the entry must not store to the byte, because its earlier
/// launches ran before `i`.
proof fn lemma_byte_there(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    side: (Touches, SlotUses),
    i: int,
    u: (DeviceId, int),
    x: Addr,
)
    requires
        stores_ctx(d, r, ran),
        slot_order_ctx(d, r, side.0, side.1),
        gpu_order_ctx(d, r),
        0 <= i < r.trace.ops.len(),
        logged(r.logs, u.0, u.1, op_ref(r.trace.ops[i])) && !off_step_stream(r.logs[u.0][u.1]),
        r.logs[u.0][u.1] is Op || leaves(d, r, r.logs[u.0][u.1], x),
        in_order_before(d, r, i),
        log_left(d, r, u.0, u.1).bytes.contains_key(x),
    ensures
        past_mem(d, r, i).bytes.contains_key(x),
        past_mem(d, r, i).bytes[x] == log_left(d, r, u.0, u.1).bytes[x],
{
    let n = lemma_last_stager(d, r, u.0, u.1, x);
    let at = (u.0, n, u.1);
    let w = lemma_stager_op(d, r, side, at, i);
    lemma_stager_left(d, r, ran, side, at, (w, i), x);
    assert forall|j: int| w < j < i && hb(d, run_fences(r), r.trace, j, i) implies !(
    #[trigger] r.trace.ops[j]).event.stores.contains(x) by {
        lemma_none_between(d, r, ran, side, at, (w, i, j), x);
    }
    lemma_byte_replayed(d, r, w, i, i, x);
}

/// An entry with staged bytes is an upload whose one part is on its log's device, a GPU
/// (`submitted_launches_ok`).
proof fn lemma_upload_part(d: Deployment, r: Run, u: (DeviceId, int))
    requires
        submission_prefix_rules(d, r),
        r.logs.contains_key(u.0) && 0 <= u.1 < r.logs[u.0].len(),
        r.logs[u.0][u.1] is Op,
        r.logs[u.0][u.1]->Op_staged is Some,
    ensures
        !is_host(d.devices, u.0),
        parts(d, r, r.logs[u.0][u.1]->Op_at).contains(u.0),
{
    lemma_submission_prefix_rules(d, r);
    let e = r.logs[u.0][u.1]->Op_at;
    assert(is_upload(d, r, e) && parts(d, r, e).contains(u.0));
    reveal(is_upload);
    assert(launched_on(event_of(d, r, e), u.0));
}

/// The device of a log has a part of each occurrence that an entry of the log holds
/// (`submitted_launches_ok`).
proof fn lemma_reader_part(d: Deployment, r: Run, u: (DeviceId, int), e: EventRef)
    requires
        submission_prefix_rules(d, r),
        logged(r.logs, u.0, u.1, e),
    ensures
        parts(d, r, e).contains(u.0),
{
    lemma_submission_prefix_rules(d, r);
    reveal(entry_has);
    let s = r.logs[u.0][u.1];
    if s is Replay {
        let at = s->Replay_launches;
        let j = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == e;
        assert(event_of(d, r, at[j].0).launches[at[j].1 as int].device == u.0);
        assert(launched_on(event_of(d, r, e), u.0));
    }
}

/// If op `i` waits on a part through the device, the op of that part comes before `i` in the trace
/// (`device_waits_ran`).
proof fn lemma_waited_op(d: Deployment, r: Run, side: (Touches, SlotUses), a: Part, i: int) -> (w:
    int)
    requires
        slot_order_ctx(d, r, side.0, side.1),
        !is_host(d.devices, a.1),
        0 <= i < r.trace.ops.len(),
        device_order_wait(r.logs, a, (op_ref(r.trace.ops[i]), a.1)),
    ensures
        0 <= w < i,
        op_ref(r.trace.ops[w]) == a.0,
{
    reveal(slot_order_ctx);
    reveal(device_waits_ran);
    assert(device_order_wait(r.logs, (a.0, a.1), (op_ref(r.trace.ops[i]), a.1)));
    choose|w: int|
        0 <= w < i && #[trigger] op_ref(r.trace.ops[w]) == a.0
            && !r.trace.ops[w].unfinished.contains(a.1)
}

/// **What the log says of the GPU's memory is there when a step's upload `i` starts on its own
/// past**: every byte that `log_left` has at its entry `u`.
pub(super) proof fn lemma_log_there(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    side: (Touches, SlotUses),
    i: int,
    u: (DeviceId, int),
)
    requires
        stores_ctx(d, r, ran),
        slot_order_ctx(d, r, side.0, side.1),
        gpu_order_ctx(d, r),
        0 <= i < r.trace.ops.len(),
        upload_entry(r, i, u) && !off_step_stream(r.logs[u.0][u.1]),
        in_order_before(d, r, i),
    ensures
        has_bytes(past_mem(d, r, i), log_left(d, r, u.0, u.1)),
{
    let held = log_left(d, r, u.0, u.1);
    reveal(has_bytes);
    assert forall|x: Addr| #[trigger] held.bytes.dom().contains(x) implies (held.bytes.contains_key(
        x,
    ) <==> past_mem(d, r, i).bytes.contains_key(x)) && (held.bytes.contains_key(x) ==> held.bytes[x]
        == past_mem(d, r, i).bytes[x]) by {
        lemma_byte_there(d, r, ran, side, i, u, x);
    }
}

// ---------------------------------------------------------------- For a reader outside this proof
/// **What makes the logs of a run's GPUs readable as memory**: what bounds the stores of its ops,
/// and what puts the ops of one GPU in the order of its log. None of it says that no two calls
/// race, so it may be used to prove that.
pub closed spec fn log_readable(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    side: (Touches, SlotUses),
) -> bool {
    stores_ctx(d, r, ran) && slot_order_ctx(d, r, side.0, side.1) && gpu_order_ctx(d, r)
}

/// `log_readable`, from the premises of `lemma_upload_ends_fit` that are not about the uploads
/// themselves.
pub(in crate::session) proof fn lemma_log_readable(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    side: (Touches, SlotUses),
)
    requires
        slot_order_ctx(d, r, side.0, side.1) && stores_ctx(d, r, ran),
        parts_ordered(d, r) && copies_off_staged(d, r) && copy_peers_host(d) && unfinished_in_parts(
            d,
            r,
        ),
    ensures
        log_readable(d, r, ran, side),
{
    reveal(gpu_order_ctx);
}

/// **When op `i` starts on its own past, a byte that the log of its GPU had left there is there.**
/// `at` is `(i, n)`, and `u` is an entry of `i` in the log. It is asked at op `n`, up to which each
/// op met its integer facts and no two race. `i` may be `n`.
pub proof fn lemma_left_on_past(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    side: (Touches, SlotUses),
    at: (int, int),
    u: (DeviceId, int),
    x: Addr,
)
    requires
        log_readable(d, r, ran, side) && !is_host(d.devices, u.0),
        0 <= at.0 <= at.1 < r.trace.ops.len() && pre_and_apart(d, r, at.1),
        logged(r.logs, u.0, u.1, op_ref(r.trace.ops[at.0])) && !off_step_stream(r.logs[u.0][u.1]),
        r.logs[u.0][u.1] is Op || leaves(d, r, r.logs[u.0][u.1], x),
        log_left(d, r, u.0, u.1).bytes.contains_key(x),
    ensures
        past_mem(d, r, at.0).bytes.contains_key(x),
        past_mem(d, r, at.0).bytes[x] == log_left(d, r, u.0, u.1).bytes[x],
{
    let p = past_run(d, r);
    lemma_entry_facts_hold_below_smaller(d, p, at.1 + 1, at.0);
    lemma_apart_less(d, p, at.1, at.0);
    lemma_byte_there(d, r, ran, side, at.0, u, x);
}

/// **When op `i` starts on its own past, a region that a channel delivered holds the channel's
/// content** (`lemma_left` and then `lemma_left_on_past` for each byte). The channel runs up to
/// `u`, the op's entry on the region's GPU, and that entry stages or leaves the region. Nothing
/// here asks that a record ended. `seen`: what the host's threads ran and the uses of the slots.
pub proof fn lemma_on_past(
    d: Deployment,
    r: Run,
    seen: (IMap<(DeviceId, int), HostWorkEntry>, (Touches, SlotUses)),
    at: (int, int),
    u: (DeviceId, int),
    g: StagedRegion,
    ps: Seq<Patch>,
)
    requires
        log_readable(d, r, seen.0, seen.1) && !is_host(d.devices, u.0),
        0 <= at.0 <= at.1 < r.trace.ops.len() && pre_and_apart(d, r, at.1),
        logged(r.logs, u.0, u.1, op_ref(r.trace.ops[at.0])) && !off_step_stream(r.logs[u.0][u.1]),
        g.gpu == u.0 && channel(d, r, g, u.1, ps) && content(ps, g.len) is Some,
        r.logs[u.0][u.1] is Op || forall|k: int|
            0 <= k < g.len ==> leaves(d, r, r.logs[u.0][u.1], #[trigger] addr_plus(g.at, k)),
    ensures
        read_bytes(past_mem(d, r, at.0), g.at, g.len) == content(ps, g.len),
{
    let (m, h) = (past_mem(d, r, at.0), log_left(d, r, u.0, u.1));
    lemma_left(d, r, g, u.1, ps);
    assert forall|k: int| 0 <= k < g.len implies #[trigger] m.bytes.contains_key(addr_plus(g.at, k))
        && m.bytes[addr_plus(g.at, k)] == h.bytes[addr_plus(g.at, k)] by {
        lemma_left_on_past(d, r, seen.0, seen.1, at, u, addr_plus(g.at, k));
    }
    let (b, hb) = (
        Seq::new(g.len, |k: int| m.bytes[addr_plus(g.at, k)]),
        Seq::new(g.len, |k: int| h.bytes[addr_plus(g.at, k)]),
    );
    assert(read_bytes(m, g.at, g.len) == Some(b));
    assert(read_bytes(h, g.at, g.len) == Some(hb));
    assert forall|k: int| 0 <= k < g.len implies #[trigger] b[k] == hb[k] by {
        assert(m.bytes.contains_key(addr_plus(g.at, k)));
    }
    assert(b =~= hb);
}

/// **A kernel that writes the table before its reader is not passed over**: its entry does not
/// leave the byte (`leaves`), so the search towards the reader stops there.
proof fn lemma_writer_between_seen(
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    e: EventRef,
    m: Mem,
    x: Addr,
)
    requires
        entry_has(r.logs[at.0][at.1], e) && !off_step_stream(r.logs[at.0][at.1]) && !(
        r.logs[at.0][at.1] is Op && r.logs[at.0][at.1]->Op_staged is Some),
        ints_hold(event_of(d, r, e).int_pre, m, r.invocations[e.step as int].args)
            && views_write_bytes(
            m,
            r.invocations[e.step as int].args,
            event_of(d, r, e).writes,
        ).contains(x),
    ensures
        !leaves(d, r, r.logs[at.0][at.1], x),
{
    lemma_may_store(d, r, e, m, x);
    lemma_entry_stores(d, r, r.logs[at.0][at.1], e, x);
}

} // verus!
