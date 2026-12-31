//! **The order that the run's logs give.** No entry waits for everything before it; an entry holds
//! only what the runner's call holds (`run_log`). Two parts are joined by waits when they are on
//! one device, whose log is one stream, or one of these:
//!
//! - a host fill and any later event of a GPU, through the last fill of that event's record before
//!   it;
//! - a copy of record 1 and a later host fill, from the fill of the copy's slot on;
//! - any event of GPU 0 and a later read by the host, through that read's readback;
//! - the host's read of record 1 and the readback of record 2.
//!
//! `linked` is that list, and `lemma_linked_path` the waits. It is enough: two events that share a
//! buffer which one of them writes have linked parts (`lemma_shared_linked`), so no two that share
//! memory are unordered.
#[cfg(verus_keep_ghost)]
use crate::block::{whole_of, word_of};
#[cfg(verus_keep_ghost)]
use crate::copy::copy_contract;
#[cfg(verus_keep_ghost)]
use crate::deploy::buffer_device;
use crate::deploy::*;
use crate::full::WeightCuts;
#[cfg(verus_keep_ghost)]
use crate::ingress_copy::*;
#[cfg(verus_keep_ghost)]
use crate::launches::{
    event_home, home, lemma_block_on, lemma_home_frame, lemma_local_event, lemma_on_touches,
    lemma_tile_on, lemma_unit_home, stores_on, view_on,
};
#[cfg(verus_keep_ghost)]
use crate::local::{lemma_local_contract, local_contract};
#[cfg(verus_keep_ghost)]
use crate::log_entries::{lemma_log_upload_staged, lemma_witness_tail_contracts};
#[cfg(verus_keep_ghost)]
use crate::meet_table::{lemma_tab_launches, launches_by_table, tab_coll, tab_may, tab_on};
#[cfg(verus_keep_ghost)]
use crate::serve_args::{lemma_run_frames, lemma_run_slot_bytes};
#[cfg(verus_keep_ghost)]
use crate::serve_meets_ingress::run_codecs;
use crate::serve_run::*;
use crate::serve_trace::*;
#[cfg(verus_keep_ghost)]
use crate::serve_witness::*;
#[cfg(verus_keep_ghost)]
use crate::startup_conflicts::{
    lemma_split_placed, lemma_unit_bytes, lemma_unit_writes, placed, touch_buf, touched, writes_buf,
};
#[cfg(verus_keep_ghost)]
use crate::startup_frames::SplitRun;
#[cfg(verus_keep_ghost)]
use crate::uploads::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{
    copies_fit, copies_only, driver_copy, kept_source, names_host_buffer, ReadbackBuffer,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::plan_edges::fence_chain;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Where each event runs
/// Event `j`'s plan.
pub open spec fn plan_at(j: nat) -> nat {
    if j < 8 {
        0
    } else {
        1
    }
}

/// Event `j` as its contract states it.
pub open spec fn op_event(j: nat) -> AtomicEvent {
    wit_contract(plan_at(j), op_unit(j)).events[op_local(j) as int]
}

/// Event `j` runs on the devices of the table, and its launch names the table's peer.
pub proof fn lemma_op_tab(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        j < 64,
    ensures
        op_event(j).launches == op_launches(j),
        launches_by_table(plan_at(j), op_unit(j) as int, op_local(j) as int, op_event(j)),
        forall|x: DeviceId| #[trigger]
            on_dev(j, x) <==> tab_on(plan_at(j), op_unit(j) as int, op_local(j) as int, x.0),
        forall|x: DeviceId| #[trigger]
            may_touch(op_event(j), x) ==> tab_may(
                plan_at(j),
                op_unit(j) as int,
                op_local(j) as int,
                x.0,
            ),
{
    let (q, u, l) = (plan_at(j), op_unit(j) as int, op_local(j) as int);
    lemma_op_pos(j);
    lemma_witness_unit_in(g1, p, j);
    lemma_witness_contract_of(g1, p, q, op_unit(j));
    lemma_tab_launches(
        SplitRun { reference_graph: g1, p, z: run_shape(), codec: wit_codec() },
        q,
        u,
        l,
    );
    assert(crate::startup_conflicts::event_of(wit_d(g1, p), q, u, l) == op_event(j));
    let ls = op_launches(j);
    assert forall|x: DeviceId| #[trigger] on_dev(j, x) <==> tab_on(q, u, l, x.0) by {
        if tab_on(q, u, l, x.0) {
            if tab_coll(q, u) {
                assert(ls[x.0 as int].device == x);
            } else {
                assert(ls[0].device == x);
            }
        }
    }
    assert forall|x: DeviceId| #[trigger] may_touch(op_event(j), x) implies tab_may(
        q,
        u,
        l,
        x.0,
    ) by {
        if launched_on(op_event(j), x) {
            let i = choose|i: int|
                0 <= i < op_event(j).launches.len() && (#[trigger] op_event(j).launches[i]).device
                    == x;
            assert(ls[i].device == x);
        }
    }
}

/// Each device's last event, and none after it.
pub proof fn lemma_last_on(g1: OperatorGraph, p: WeightCuts, j: nat, x: DeviceId)
    requires
        j < 64,
        on_dev(j, x),
    ensures
        x.0 < 4,
        j <= last_on(x) < 64,
        on_dev(last_on(x), x),
{
    lemma_op_tab(g1, p, j);
    lemma_op_tab(g1, p, last_on(x));
    lemma_op_pos(j);
    lemma_op_pos(last_on(x));
}

/// The host's fills run on row 2 and nothing else does, its reads are 35 and 63 on row 3; readbacks
/// 34 and 62 run on GPU 0.
pub proof fn lemma_host_events(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        j < 64,
    ensures
        on_dev(j, DeviceId(2)) <==> is_fill(j),
        on_dev(j, DeviceId(3)) <==> j == 35 || j == 63,
        j == 34 || j == 62 ==> on_dev(j, DeviceId(0)),
        on_dev(j, DeviceId(0)) || on_dev(j, DeviceId(1)) ==> !on_dev(j, DeviceId(2)) && !on_dev(
            j,
            DeviceId(3),
        ),
{
    lemma_op_tab(g1, p, j);
    lemma_op_pos(j);
}

// ---------------------------------------------------------------- Joined by waits
/// Two parts of the run, the first of an earlier event, that the logs join.
pub open spec fn linked(i: nat, x: DeviceId, i2: nat, y: DeviceId) -> bool {
    ||| x == y
    ||| x.0 == 2 && y.0 < 2
    ||| x.0 < 2 && y.0 == 2 && is_staged(i) && 8 <= i < 36 && i + 26 <= i2
    ||| x.0 == 0 && y.0 == 3
    ||| x.0 == 3 && y.0 == 0 && i == 35 && i2 == 62
}

/// Two entries of one log: the later comes after the earlier on their stream.
proof fn lemma_stream_link(i: nat, i2: nat, x: DeviceId)
    requires
        i < i2 < 64,
        on_dev(i, x),
        on_dev(i2, x),
    ensures
        waits_for(wit_run().logs, (op_ref(wit_op(i)), x), (op_ref(wit_op(i2)), x)),
{
    let logs = wit_run().logs;
    lemma_wit_run();
    lemma_dev_log(x, i);
    lemma_dev_log(x, i2);
    let (a, b): (Part, Part) = ((op_ref(wit_op(i)), x), (op_ref(wit_op(i2)), x));
    assert(logged(logs, a.1, i as int, a.0) && logged(logs, b.1, i2 as int, b.0)) by {
        reveal(entry_has);
    }
    assert(entry_stream(logs[a.1][i as int]) == entry_stream(logs[a.1][i2 as int]));
    assert(stream_wait(logs, a, b)) by {
        reveal(stream_wait);
    }
    reveal(wait_kind);
    reveal(waits_for);
}

/// An entry waits for each part whose completion its call held.
proof fn lemma_held_link(i: nat, x: DeviceId, i2: nat, y: DeviceId)
    requires
        i < i2 < 64,
        on_dev(i, x),
        on_dev(i2, y),
        call_held(i2, y, i, x),
    ensures
        waits_for(wit_run().logs, (op_ref(wit_op(i)), x), (op_ref(wit_op(i2)), y)),
{
    let logs = wit_run().logs;
    lemma_wit_run();
    lemma_dev_log(y, i2);
    lemma_op_pos(i);
    let (a, b): (Part, Part) = ((op_ref(wit_op(i)), x), (op_ref(wit_op(i2)), y));
    assert(run_part(a.0, x) && ref_index(a.0) == i);
    assert(waits_of(i2, y).contains(Wait::HostObserved(a.0, a.1)));
    assert(logged(logs, b.1, i2 as int, b.0)) by {
        reveal(entry_has);
    }
    assert(entry_waits(logs[b.1][i2 as int]).contains(Wait::HostObserved(a.0, a.1)));
    assert(host_seen_wait(logs, a, b)) by {
        reveal(host_seen_wait);
    }
    reveal(wait_kind);
    reveal(waits_for);
}

/// One wait is a path.
proof fn lemma_one_step(logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part)
    requires
        waits_for(logs, a, b),
    ensures
        part_path(logs, a, b),
{
    let path = seq![a, b];
    assert(path.len() == 2 && path[0] == a && path.last() == b);
    assert(part_link(logs, path, 0));
    assert(forall|k: int| 0 <= k < path.len() - 1 ==> #[trigger] part_link(logs, path, k));
}

/// Two waits, one after the other, are a path.
proof fn lemma_two_steps(logs: IMap<DeviceId, SubmitLog>, a: Part, m: Part, b: Part)
    requires
        waits_for(logs, a, m),
        waits_for(logs, m, b),
    ensures
        part_path(logs, a, b),
{
    let path = seq![a, m, b];
    assert(path.len() == 3 && path[0] == a && path[1] == m && path.last() == b);
    assert(part_link(logs, path, 0) && part_link(logs, path, 1));
    assert(forall|k: int| 0 <= k < path.len() - 1 ==> #[trigger] part_link(logs, path, k));
}

/// The last fill before a GPU's event, or the readback before a read, joins an earlier part of its
/// own log to that event.
proof fn lemma_first_waits(
    g1: OperatorGraph,
    p: WeightCuts,
    i: nat,
    x: DeviceId,
    i2: nat,
    y: DeviceId,
) -> (at: (nat, DeviceId))
    requires
        i < i2 < 64,
        on_dev(i, x),
        on_dev(i2, y),
        linked(i, x, i2, y),
        x != y,
        x.0 == 2 || y.0 == 3,
        x == DeviceId(x.0) && y == DeviceId(y.0),
    ensures
        i <= at.0 < i2,
        at.0 == i ==> waits_for(wit_run().logs, (op_ref(wit_op(i)), x), (op_ref(wit_op(i2)), y)),
        at.0 != i ==> waits_for(
            wit_run().logs,
            (op_ref(wit_op(i)), x),
            (op_ref(wit_op(at.0)), at.1),
        ) && waits_for(wit_run().logs, (op_ref(wit_op(at.0)), at.1), (op_ref(wit_op(i2)), y)),
{
    let m = if x.0 == 2 {
        last_fill(i2)
    } else {
        (i2 - 1) as nat
    };
    lemma_host_events(g1, p, i);
    lemma_host_events(g1, p, i2);
    lemma_host_events(g1, p, m);
    lemma_held_link(m, x, i2, y);
    if m != i {
        lemma_stream_link(i, m, x);
    }
    (m, x)
}

/// The waits of linked parts: one, or two through event `m`'s part on `at.1`. `m == i`: there is
/// one.
proof fn lemma_linked_waits(
    g1: OperatorGraph,
    p: WeightCuts,
    i: nat,
    x: DeviceId,
    i2: nat,
    y: DeviceId,
) -> (at: (nat, DeviceId))
    requires
        i < i2 < 64,
        on_dev(i, x),
        on_dev(i2, y),
        linked(i, x, i2, y),
    ensures
        i <= at.0 < i2,
        at.0 == i ==> waits_for(wit_run().logs, (op_ref(wit_op(i)), x), (op_ref(wit_op(i2)), y)),
        at.0 != i ==> waits_for(
            wit_run().logs,
            (op_ref(wit_op(i)), x),
            (op_ref(wit_op(at.0)), at.1),
        ) && waits_for(wit_run().logs, (op_ref(wit_op(at.0)), at.1), (op_ref(wit_op(i2)), y)),
{
    lemma_host_events(g1, p, i);
    lemma_host_events(g1, p, i2);
    assert(x == DeviceId(x.0) && y == DeviceId(y.0));
    if x == y {
        lemma_stream_link(i, i2, x);
        (i, x)
    } else if x.0 == 2 || y.0 == 3 {
        lemma_first_waits(g1, p, i, x, i2, y)
    } else {
        // The fill of the copy's slot, or the readback after the read.
        let m = if y.0 == 2 {
            (i + 26) as nat
        } else {
            i2
        };
        lemma_host_events(g1, p, m);
        lemma_held_link(i, x, m, y);
        if m == i2 {
            (i, x)
        } else {
            lemma_stream_link(m, i2, y);
            (m, y)
        }
    }
}

/// **Linked parts are joined by a path of waits.**
pub proof fn lemma_linked_path(
    g1: OperatorGraph,
    p: WeightCuts,
    i: nat,
    x: DeviceId,
    i2: nat,
    y: DeviceId,
)
    requires
        i < i2 < 64,
        on_dev(i, x),
        on_dev(i2, y),
        linked(i, x, i2, y),
    ensures
        part_path(wit_run().logs, (op_ref(wit_op(i)), x), (op_ref(wit_op(i2)), y)),
{
    let at = lemma_linked_waits(g1, p, i, x, i2, y);
    let (a, b): (Part, Part) = ((op_ref(wit_op(i)), x), (op_ref(wit_op(i2)), y));
    if at.0 == i {
        lemma_one_step(wit_run().logs, a, b);
    } else {
        lemma_two_steps(wit_run().logs, a, (op_ref(wit_op(at.0)), at.1), b);
    }
}

/// A wait between the parts of two ops is a fence between the ops.
proof fn lemma_wait_edge(i: nat, x: DeviceId, i2: nat, y: DeviceId)
    requires
        waits_for(wit_run().logs, (op_ref(wit_op(i)), x), (op_ref(wit_op(i2)), y)),
    ensures
        run_fences(wit_run()).contains((op_ref(wit_op(i)), op_ref(wit_op(i2)))),
{
    reveal(run_fences);
    reveal(submitted_waits);
    let pair = (op_ref(wit_op(i)), op_ref(wit_op(i2)));
    assert(waits_for(wit_run().logs, (pair.0, x), (pair.1, y)));
}

/// A fence between two events is an edge between their ops.
proof fn lemma_run_edge(g1: OperatorGraph, p: WeightCuts, i: nat, i2: nat)
    requires
        i < 64 && i2 < 64,
        run_fences(wit_run()).contains((op_ref(wit_op(i)), op_ref(wit_op(i2)))),
    ensures
        hb_edge(
            wit_d(g1, p),
            run_fences(wit_run()),
            wit_run().trace.ops[i as int],
            wit_run().trace.ops[i2 as int],
        ),
{
    lemma_wit_run();
}

/// A chain of one or two edges is happens-before.
proof fn lemma_chain_path(g1: OperatorGraph, p: WeightCuts, i: nat, m: nat, i2: nat)
    requires
        i <= m < i2 < 64,
        ({
            let (f, t) = (
                run_fences(wit_run()),
                |a: nat, b: nat| (op_ref(wit_op(a)), op_ref(wit_op(b))),
            );
            m != i ==> f.contains(t(i, m))
        }),
        run_fences(wit_run()).contains((op_ref(wit_op(m)), op_ref(wit_op(i2)))),
    ensures
        hb(wit_d(g1, p), run_fences(wit_run()), wit_run().trace, i as int, i2 as int),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    let (f, t) = (run_fences(r), r.trace);
    lemma_wit_run();
    let path = if m == i {
        seq![i as int, i2 as int]
    } else {
        seq![i as int, m as int, i2 as int]
    };
    let chain = Seq::new(path.len(), |k: int| op_ref(wit_op(path[k] as nat)));
    assert(path.len() >= 2 && path[0] == i && path.last() == i2);
    assert forall|k: int| 0 <= k < chain.len() - 1 implies #[trigger] f.contains(
        (chain[k], chain[k + 1]),
    ) by {
        assert(k == 0 || k == 1);
    }
    assert forall|k: int| 0 <= k < path.len() implies 0 <= #[trigger] path[k] < t.ops.len() by {
        assert(k == 0 || k == 1 || k == 2);
    }
    assert forall|k: int| #![trigger path[k]] 0 <= k < path.len() - 1 implies hb_edge(
        d,
        f,
        t.ops[path[k]],
        t.ops[path[k + 1]],
    ) by {
        assert(f.contains((chain[k], chain[k + 1])));
        lemma_run_edge(g1, p, path[k] as nat, path[k + 1] as nat);
    }
    assert(hb(d, f, t, i as int, i2 as int));
}

/// The same chain of one or two edges is a chain of fences.
proof fn lemma_chain_fences(i: nat, m: nat, i2: nat)
    requires
        i <= m < i2 < 64,
        ({
            let (f, t) = (
                run_fences(wit_run()),
                |a: nat, b: nat| (op_ref(wit_op(a)), op_ref(wit_op(b))),
            );
            m != i ==> f.contains(t(i, m))
        }),
        run_fences(wit_run()).contains((op_ref(wit_op(m)), op_ref(wit_op(i2)))),
    ensures
        fence_chain(run_fences(wit_run()), op_ref(wit_op(i)), op_ref(wit_op(i2))),
{
    let f = run_fences(wit_run());
    let path = if m == i {
        seq![i as int, i2 as int]
    } else {
        seq![i as int, m as int, i2 as int]
    };
    let chain = Seq::new(path.len(), |k: int| op_ref(wit_op(path[k] as nat)));
    assert(path.len() >= 2 && path[0] == i && path.last() == i2);
    assert forall|k: int| 0 <= k < chain.len() - 1 implies #[trigger] f.contains(
        (chain[k], chain[k + 1]),
    ) by {
        assert(k == 0 || k == 1);
    }
    assert(chain.len() >= 2 && chain[0] == op_ref(wit_op(i)) && chain.last() == op_ref(wit_op(i2)));
    reveal(fence_chain);
}

/// A chain of one or two edges is happens-before, and a chain of fences.
proof fn lemma_chain_hb(g1: OperatorGraph, p: WeightCuts, i: nat, m: nat, i2: nat)
    requires
        i <= m < i2 < 64,
        ({
            let (f, t) = (
                run_fences(wit_run()),
                |a: nat, b: nat| (op_ref(wit_op(a)), op_ref(wit_op(b))),
            );
            m != i ==> f.contains(t(i, m))
        }),
        run_fences(wit_run()).contains((op_ref(wit_op(m)), op_ref(wit_op(i2)))),
    ensures
        hb(wit_d(g1, p), run_fences(wit_run()), wit_run().trace, i as int, i2 as int),
        fence_chain(run_fences(wit_run()), op_ref(wit_op(i)), op_ref(wit_op(i2))),
{
    lemma_chain_path(g1, p, i, m, i2);
    lemma_chain_fences(i, m, i2);
}

/// **An event with a linked part happens before the later one**, by a chain of fences.
pub proof fn lemma_linked_hb(
    g1: OperatorGraph,
    p: WeightCuts,
    i: nat,
    x: DeviceId,
    i2: nat,
    y: DeviceId,
)
    requires
        i < i2 < 64,
        on_dev(i, x),
        on_dev(i2, y),
        linked(i, x, i2, y),
    ensures
        hb(wit_d(g1, p), run_fences(wit_run()), wit_run().trace, i as int, i2 as int),
        fence_chain(run_fences(wit_run()), op_ref(wit_op(i)), op_ref(wit_op(i2))),
{
    let at = lemma_linked_waits(g1, p, i, x, i2, y);
    if at.0 == i {
        lemma_wait_edge(i, x, i2, y);
    } else {
        lemma_wait_edge(i, x, at.0, at.1);
        lemma_wait_edge(at.0, at.1, i2, y);
    }
    lemma_chain_hb(g1, p, i, at.0, i2);
}

// ---------------------------------------------------------------- Shared buffers
/// The events that touch the host's slot `k`, of those that some event writes: a fill and its copy
/// in the load; a fill and its copy in each serving record; the readback and the host's read in
/// each.
pub open spec fn uses_host_slot(j: nat, k: nat) -> bool {
    if k < 74 {
        j < 8 && k == 70 + lane(j as int)
    } else if k < 80 {
        j >= 8 && op_place(j) < 12 && k == 74 + lane(op_place(j) as int)
    } else {
        j == 34 || j == 35 || j == 62 || j == 63
    }
}

/// A buffer that some event writes: a GPU's, a host slot, or the outbox.
pub open spec fn is_written(k: nat) -> bool {
    k < 87 && (buffer_device(k).0 < 2 || 70 <= k < 80 || k == 86)
}

/// Where the events that touch a written buffer run, by the tables.
pub proof fn lemma_toucher(g1: OperatorGraph, p: WeightCuts, j: nat, k: nat)
    requires
        j < 64,
        touch_buf(plan_at(j), op_unit(j) as int, op_local(j) as int, k),
    ensures
        writes_buf(plan_at(j), op_unit(j) as int, op_local(j) as int, k) ==> is_written(k),
        buffer_device(k).0 < 2 ==> on_dev(j, buffer_device(k)),
        is_written(k) && buffer_device(k).0 >= 2 ==> uses_host_slot(j, k),
{
    lemma_op_tab(g1, p, j);
    lemma_op_pos(j);
}

/// **Two events that share a written buffer have linked parts.**
pub proof fn lemma_shared_linked(g1: OperatorGraph, p: WeightCuts, i: nat, i2: nat, k: nat) -> (at:
    (DeviceId, DeviceId))
    requires
        i < i2 < 64,
        is_written(k),
        touch_buf(plan_at(i), op_unit(i) as int, op_local(i) as int, k),
        touch_buf(plan_at(i2), op_unit(i2) as int, op_local(i2) as int, k),
    ensures
        on_dev(i, at.0),
        on_dev(i2, at.1),
        linked(i, at.0, i2, at.1),
{
    lemma_toucher(g1, p, i, k);
    lemma_toucher(g1, p, i2, k);
    lemma_host_events(g1, p, i);
    lemma_host_events(g1, p, i2);
    if buffer_device(k).0 < 2 {
        (buffer_device(k), buffer_device(k))
    } else {
        lemma_witness_has_part(g1, p, i);
        lemma_witness_has_part(g1, p, i2);
        lemma_slot_users(g1, p, i, k);
        lemma_slot_users(g1, p, i2, k);
        let at = (op_launches(i)[0].device, op_launches(i2)[0].device);
        assert(at.0 == DeviceId(at.0.0) && at.1 == DeviceId(at.1.0));
        at
    }
}

/// The device of each event that uses a host slot; a copy runs on the GPU of its slot's parity.
proof fn lemma_slot_users(g1: OperatorGraph, p: WeightCuts, j: nat, k: nat)
    requires
        j < 64,
        70 <= k < 80 || k == 86,
        uses_host_slot(j, k),
    ensures
        op_launches(j).len() == 1,
        op_launches(j)[0].device == DeviceId(
            if is_fill(j) {
                2
            } else if j == 35 || j == 63 {
                3
            } else {
                k % 2
            },
        ),
{
    lemma_op_tab(g1, p, j);
    lemma_op_pos(j);
}

// ---------------------------------------------------------------- The host buffers of each event
/// Event `e` reads through a view of buffer `a`, writes through one of `b` or not at all, and
/// states facts of those two alone.
pub open spec fn moves(e: AtomicEvent, a: BufferId, b: Option<BufferId>) -> bool {
    &&& e.reads.len() == 1 && view_on(e.reads[0], a)
    &&& match b {
        Some(t) => e.writes.len() == 1 && stores_on(e.writes[0], t),
        None => e.writes.len() == 0,
    }
    &&& forall|x: BufferId| #[trigger] event_states(e, x) ==> x == a || b == Some(x)
}

/// Such an event touches those buffers alone, and writes the second alone.
proof fn lemma_moves(e: AtomicEvent, a: BufferId, b: Option<BufferId>, x: BufferId)
    requires
        moves(e, a, b),
    ensures
        event_touches(e, x) || event_accesses(e, x) ==> x == a || b == Some(x),
        event_writes_buffer(e, x) ==> b == Some(x),
{
    if view_touches(e.reads[0], x) {
        lemma_on_touches(e.reads[0], a, x);
    }
    if b is Some && view_touches(e.writes[0], x) {
        lemma_on_touches(e.writes[0], b->0, x);
    }
    lemma_accesses_touch(e, x);
}

/// What an event accesses it touches or states a fact about, and what it writes it touches.
proof fn lemma_accesses_touch(e: AtomicEvent, x: BufferId)
    ensures
        event_accesses(e, x) ==> event_touches(e, x) || event_states(e, x),
        event_writes_buffer(e, x) ==> event_touches(e, x) && exists|k: int|
            0 <= k < e.writes.len() && #[trigger] view_touches(e.writes[k], x),
{
    if event_writes_buffer(e, x) {
        reveal(event_writes_buffer);
        let k = choose|k: int|
            0 <= k < e.writes.len() && cells_in(#[trigger] e.writes[k].write_units, x);
        assert(cells_touch(e.writes[k].write_units, x));
        assert(view_touches(e.writes[k], x));
    }
    if event_accesses(e, x) && !event_states(e, x) {
        reveal(event_accesses);
        if exists|k: int|
            0 <= k < e.reads.len() && (cells_in((#[trigger] e.reads[k]).cells, x) || view_loads(
                e.reads[k],
                x,
            )) {
            let k = choose|k: int|
                0 <= k < e.reads.len() && (cells_in((#[trigger] e.reads[k]).cells, x) || view_loads(
                    e.reads[k],
                    x,
                ));
            lemma_loads_touch(e.reads[k], x);
        } else {
            let k = choose|k: int|
                0 <= k < e.writes.len() && (cells_in((#[trigger] e.writes[k]).write_units, x)
                    || view_loads(e.writes[k], x));
            lemma_loads_touch(e.writes[k], x);
        }
    }
}

proof fn lemma_loads_touch(v: View, x: BufferId)
    ensures
        cells_in(v.cells, x) || cells_in(v.write_units, x) || view_loads(v, x) ==> view_touches(
            v,
            x,
        ),
{
    if cells_in(v.cells, x) {
        assert(cells_touch(v.cells, x));
    }
    if cells_in(v.write_units, x) {
        assert(cells_touch(v.write_units, x));
    }
    if view_loads(v, x) {
        if exists|k: int|
            0 <= k < v.cells.len() && affine_uses_buffer((#[trigger] v.cells[k]).offset, x) {
            assert(cells_touch(v.cells, x));
        }
        if exists|k: int|
            0 <= k < v.write_units.len() && affine_uses_buffer(
                (#[trigger] v.write_units[k]).offset,
                x,
            ) {
            assert(cells_touch(v.write_units, x));
        }
    }
}

/// A position's fact loads its own table alone.
proof fn lemma_long_loads(b: BufferId, x: BufferId)
    ensures
        fact_loads(long_fact(b), x) ==> x == b,
{
}

/// The host's cut of shard `s`: from the weight to the slot.
proof fn lemma_cut_moves(s: Shard)
    ensures
        moves(
            local_contract(shard_local(s, wit_codec())).events[0],
            s.src.buffer,
            Some(s.cut.buffer),
        ),
        local_contract(shard_local(s, wit_codec())).events[0].int_pre.len() == 0,
        local_contract(shard_local(s, wit_codec())).events[0].int_post.len() == 0,
{
    let (c, l) = (wit_codec(), shard_local(s, wit_codec()));
    let e = local_contract(l).events[0];
    lemma_tile_on(s.src, c);
    lemma_tile_on(s.cut, c);
    lemma_local_contract(l);
    lemma_local_event(l);
    assert(e.reads =~= l.ins && e.writes =~= seq![l.out]);
}

/// The copy of shard `s`: from the slot to the GPU.
proof fn lemma_shard_moves(s: Shard)
    ensures
        moves(
            copy_contract(shard_copy(s, wit_codec())).events[0],
            s.cut.buffer,
            Some(s.dst.buffer),
        ),
        copy_contract(shard_copy(s, wit_codec())).events[0].int_pre.len() == 0,
        copy_contract(shard_copy(s, wit_codec())).events[0].int_post.len() == 0,
{
    lemma_block_on(whole_of(s.cut.buffer, s.bytes));
    lemma_block_on(whole_of(s.dst.buffer, s.bytes));
    reveal(copy_contract);
}

/// The load's fills and copies: from the weight to the slot, and from the slot to the GPU.
pub proof fn lemma_load_moves(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        j < 8,
    ensures
        host_place(j as int) ==> moves(
            op_event(j),
            BufferId(
                if j < 4 {
                    26
                } else {
                    32
                },
            ),
            Some(BufferId((70 + lane(j as int)) as nat)),
        ),
        !host_place(j as int) ==> moves(
            op_event(j),
            BufferId((70 + lane(j as int)) as nat),
            Some(BufferId(copy_lands(j))),
        ),
        op_event(j).int_pre.len() == 0 && op_event(j).int_post.len() == 0,
{
    lemma_op_pos(j);
    lemma_witness_load_shard(g1, p, j as int);
    lemma_witness_contract_of(g1, p, 0, j);
    crate::load_table::lemma_load_lane(j as int);
    crate::load_table::lemma_shard_buffers(lane(j as int));
    let s = crate::load_table::up_shard(lane(j as int));
    if host_place(j as int) {
        lemma_cut_moves(s);
    } else {
        lemma_shard_moves(s);
    }
}

/// The host's copy of client value `v` for rank `r`: from the inbox to the slot.
proof fn lemma_inbox_moves(v: Client, r: nat)
    ensures
        moves(inbox_contract(v, r, 0, run_codecs()).events[0], b_inbox(v), Some(b_stage(v, r))),
{
    let (cx, from) = (run_codecs(), b_stage(v, r));
    let e = inbox_contract(v, r, 0, cx).events[0];
    reveal(copy_contract);
    lemma_block_on(whole_of(b_inbox(v), feed_bytes(v)));
    lemma_block_on(whole_of(from, feed_bytes(v)));
}

/// Rank `r`'s copy of client value `v`: from the slot to the GPU.
proof fn lemma_stage_moves(v: Client, r: nat)
    ensures
        moves(stage_contract(v, r, 0, run_codecs()).events[0], b_stage(v, r), Some(b_rank(v, r))),
{
    let (cx, from, to) = (run_codecs(), b_stage(v, r), b_rank(v, r));
    let e = stage_contract(v, r, 0, cx).events[0];
    lemma_fact_copy(stage_copy(feed(v, 0, cx), r), feed_facts(v, to));
    lemma_block_on(whole_of(from, feed_bytes(v)));
    lemma_block_on(whole_of(to, feed_bytes(v)));
    assert forall|x: BufferId| #[trigger] event_states(e, x) implies x == to by {
        lemma_long_loads(to, x);
    }
}

/// A serving record's twelve client copies: from the inbox to the slot, and from the slot to the
/// GPU.
pub proof fn lemma_client_moves(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        8 <= j < 64,
        op_place(j) < 12,
    ensures
        host_place(op_place(j) as int) ==> moves(
            op_event(j),
            BufferId(80 + op_place(j) / 4),
            Some(BufferId((74 + lane(op_place(j) as int)) as nat)),
        ),
        !host_place(op_place(j) as int) ==> moves(
            op_event(j),
            BufferId((74 + lane(op_place(j) as int)) as nat),
            Some(BufferId(copy_lands(j))),
        ),
{
    let u = op_unit(j);
    lemma_op_pos(j);
    lemma_witness_contract_copy(g1, p, u);
    lemma_witness_contract_of(g1, p, 1, u);
    if host_place(u as int) {
        lemma_inbox_moves(client_of(u / 4), u % 2);
    } else {
        lemma_stage_moves(client_of(u / 4), u % 2);
    }
}

/// The readback, from the token to the outbox, and the host's read of the outbox.
proof fn lemma_token_moves(j: nat)
    requires
        8 <= j < 64,
        op_place(j) >= 26,
    ensures
        op_place(j) == 26 ==> moves(op_event(j), BufferId(42), Some(BufferId(86))),
        op_place(j) == 27 ==> moves(op_event(j), BufferId(86), None),
{
    lemma_op_pos(j);
    lemma_witness_tail_contracts();
    lemma_block_on(word_of(b_readback()));
    if op_place(j) == 26 {
        lemma_block_on(word_of(crate::token::b_token(0)));
        reveal(copy_contract);
    }
}

/// **The host buffers of each event are the table's**: one that it touches, accesses or states a
/// fact about is in `touch_buf`, and one that it writes in `writes_buf`.
pub proof fn lemma_host_buffer(g1: OperatorGraph, p: WeightCuts, j: nat, b: BufferId)
    requires
        j < 64,
        buffer_device(b.0).0 >= 2,
        event_touches(op_event(j), b) || event_accesses(op_event(j), b) || event_writes_buffer(
            op_event(j),
            b,
        ),
    ensures
        touch_buf(plan_at(j), op_unit(j) as int, op_local(j) as int, b.0),
        event_writes_buffer(op_event(j), b) ==> writes_buf(
            plan_at(j),
            op_unit(j) as int,
            op_local(j) as int,
            b.0,
        ),
{
    let e = op_event(j);
    lemma_op_pos(j);
    lemma_op_tab(g1, p, j);
    lemma_event_home(g1, p, j, b);
    assert(may_touch(e, buffer_device(b.0)));
    if j < 8 {
        lemma_load_moves(g1, p, j);
        let slot = BufferId((70 + lane(j as int)) as nat);
        if host_place(j as int) {
            lemma_moves(
                e,
                BufferId(
                    if j < 4 {
                        26
                    } else {
                        32
                    },
                ),
                Some(slot),
                b,
            );
        } else {
            lemma_moves(e, slot, Some(BufferId(copy_lands(j))), b);
        }
    } else if op_place(j) < 12 {
        lemma_client_moves(g1, p, j);
        let slot = BufferId((74 + lane(op_place(j) as int)) as nat);
        if host_place(op_place(j) as int) {
            lemma_moves(e, BufferId(80 + op_place(j) / 4), Some(slot), b);
        } else {
            lemma_moves(e, slot, Some(BufferId(copy_lands(j))), b);
        }
    } else if op_place(j) >= 26 {
        lemma_token_moves(j);
        if op_place(j) == 26 {
            lemma_moves(e, BufferId(42), Some(BufferId(86)), b);
        } else {
            lemma_moves(e, BufferId(86), None, b);
        }
    }
}

/// The host buffers that some event of a record writes have their own slots there, and no other
/// buffer has one of those slots.
pub proof fn lemma_written_slot(k: nat, b: nat)
    requires
        k < 3,
        b < 87,
    ensures
        is_written(rec_slot(k, b)) ==> rec_slot(k, b) == b,
        buffer_device(b).0 < 2 ==> rec_slot(k, b) == b,
        k == 0 && 70 <= b < 74 ==> rec_slot(k, b) == b,
        k > 0 && (74 <= b < 80 || b == 86) ==> rec_slot(k, b) == b,
{
}

/// Event `j` is one of the host's fills.
pub open spec fn is_fill(j: nat) -> bool {
    if j < 8 {
        host_place(j as int)
    } else {
        op_place(j) < 12 && host_place(op_place(j) as int)
    }
}

/// Event `j` may touch the host's slot `k`: one that some event writes, if the event is one of its
/// users; a source's, if it is a fill.
pub open spec fn host_user(j: nat, k: nat) -> bool {
    if 70 <= k < 80 || k == 86 {
        uses_host_slot(j, k)
    } else {
        is_fill(j)
    }
}

/// The host buffer of an event that has byte `a` among the event's host bytes.
pub proof fn lemma_host_byte_buffer(g1: OperatorGraph, p: WeightCuts, j: nat, a: Addr) -> (b:
    BufferId)
    requires
        j < 64,
        host_bytes(wit_d(g1, p), wit_run(), op_ref(wit_op(j))).contains(a) || host_access_bytes(
            wit_d(g1, p),
            wit_run(),
            op_ref(wit_op(j)),
        ).contains(a) || host_write_bytes(wit_d(g1, p), wit_run(), op_ref(wit_op(j))).contains(a),
    ensures
        event_touches(op_event(j), b) || event_accesses(op_event(j), b) || event_writes_buffer(
            op_event(j),
            b,
        ),
        buffer_bytes(
            run_args(op_record(j)),
            wit_d(g1, p).plans[if op_record(j) == 0 {
                0int
            } else {
                1int
            }].frame,
            b,
        ).contains(a),
        is_host(wit_d(g1, p).devices, a.device),
        op_record(j) < 3,
{
    let (d, r, e) = (wit_d(g1, p), wit_run(), op_ref(wit_op(j)));
    let k = op_record(j);
    lemma_op_event(g1, p, j);
    lemma_wit_run();
    lemma_op_pos(j);
    let f = d.plans[r.invocations[k as int].plan as int].frame;
    assert(r.invocations[k as int] == wit_invocation(k));
    if host_write_bytes(d, r, e).contains(a) {
        reveal(host_write_bytes);
        choose|b: BufferId| #[trigger]
            event_writes_buffer(event_of(d, r, e), b) && buffer_bytes(
                r.invocations[k as int].args,
                f,
                b,
            ).contains(a)
    } else if host_access_bytes(d, r, e).contains(a) {
        reveal(host_access_bytes);
        choose|b: BufferId| #[trigger]
            event_accesses(event_of(d, r, e), b) && buffer_bytes(
                r.invocations[k as int].args,
                f,
                b,
            ).contains(a)
    } else {
        reveal(host_bytes);
        choose|b: BufferId| #[trigger]
            event_touches(event_of(d, r, e), b) && buffer_bytes(
                r.invocations[k as int].args,
                f,
                b,
            ).contains(a)
    }
}

/// A buffer that an event touches is in its record's frame.
pub proof fn lemma_event_frame(g1: OperatorGraph, p: WeightCuts, j: nat, b: BufferId)
    requires
        j < 64,
        event_touches(op_event(j), b) || event_accesses(op_event(j), b) || event_writes_buffer(
            op_event(j),
            b,
        ),
    ensures
        b.0 < 87,
        op_record(j) < 3,
        wit_d(g1, p).plans[if op_record(j) == 0 {
            0int
        } else {
            1int
        }].frame.buffers.contains_key(b),
{
    lemma_op_pos(j);
    lemma_event_home(g1, p, j, b);
    lemma_home_frame(g1, p, run_shape(), wit_codec(), plan_at(j) as int, b);
}

/// A host buffer in an event's table is at a slot that the event may touch, by the numbers of the
/// events alone.
proof fn lemma_host_user(j: nat, b: nat)
    requires
        j < 64,
        b < 87,
        buffer_device(b).0 >= 2,
        touch_buf(plan_at(j), op_unit(j) as int, op_local(j) as int, b),
    ensures
        host_user(j, rec_slot(op_record(j), b)),
{
    lemma_op_pos(j);
}

/// **A host byte of event `j` lies in a slot that the event may touch.**
pub proof fn lemma_host_slot(g1: OperatorGraph, p: WeightCuts, j: nat, a: Addr) -> (k: nat)
    requires
        j < 64,
        host_bytes(wit_d(g1, p), wit_run(), op_ref(wit_op(j))).contains(a) || host_access_bytes(
            wit_d(g1, p),
            wit_run(),
            op_ref(wit_op(j)),
        ).contains(a) || host_write_bytes(wit_d(g1, p), wit_run(), op_ref(wit_op(j))).contains(a),
    ensures
        in_slot(a, k),
        host_user(j, k),
{
    let b = lemma_host_byte_buffer(g1, p, j, a);
    lemma_event_home(g1, p, j, b);
    lemma_run_slot_bytes(g1, p, op_record(j), b, a);
    lemma_slot_device(op_record(j), b.0);
    lemma_host_buffer(g1, p, j, b);
    lemma_host_user(j, b.0);
    rec_slot(op_record(j), b.0)
}

/// A buffer's slot is on the buffer's device in every record.
pub proof fn lemma_slot_device(k: nat, b: nat)
    requires
        k < 3,
        b < 87,
    ensures
        run_device(rec_slot(k, b)) == buffer_device(b),
{
}

/// Every buffer that an event touches, accesses or writes is its plan's, on a device that the event
/// may touch.
proof fn lemma_event_home(g1: OperatorGraph, p: WeightCuts, j: nat, b: BufferId)
    requires
        j < 64,
        event_touches(op_event(j), b) || event_accesses(op_event(j), b) || event_writes_buffer(
            op_event(j),
            b,
        ),
    ensures
        home(plan_at(j), op_event(j), b),
        b.0 < 87,
{
    lemma_accesses_touch(op_event(j), b);
    lemma_op_pos(j);
    lemma_witness_unit_in(g1, p, j);
    lemma_witness_contract_events(g1, p, j);
    lemma_witness_contract_of(g1, p, plan_at(j), op_unit(j));
    lemma_unit_home(g1, p, run_shape(), wit_codec(), plan_at(j) as int, op_unit(j) as int);
    reveal(crate::launches::contract_home);
    reveal(event_home);
}

/// The records' event `j` is the contract's.
pub proof fn lemma_op_event(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        j < 64,
    ensures
        event_of(wit_d(g1, p), wit_run(), op_ref(wit_op(j))) == op_event(j),
        contract_of(wit_d(g1, p), wit_op(j).plan, wit_op(j).unit as int).events[wit_op(
            j,
        ).local as int] == op_event(j),
{
    lemma_wit_run();
    lemma_op_pos(j);
    lemma_witness_contract_of(g1, p, plan_at(j), op_unit(j));
    assert(wit_run().invocations[op_record(j) as int] == wit_invocation(op_record(j)));
}

/// Byte `a` is among the host bytes of event `j`.
#[verifier::opaque]
spec fn host_touches(g1: OperatorGraph, p: WeightCuts, j: nat, a: Addr) -> bool {
    let (d, r, e) = (wit_d(g1, p), wit_run(), op_ref(wit_op(j)));
    host_bytes(d, r, e).contains(a) || host_access_bytes(d, r, e).contains(a) || host_write_bytes(
        d,
        r,
        e,
    ).contains(a)
}

/// The slot of a host byte of event `j`, and the one device that the event's part on it runs on.
proof fn lemma_host_part_row(g1: OperatorGraph, p: WeightCuts, j: nat, x: DeviceId, a: Addr) -> (k:
    nat)
    requires
        j < 64,
        on_dev(j, x),
        host_touches(g1, p, j, a),
    ensures
        in_slot(a, k) && host_user(j, k),
        x.0 == user_row(j, k),
{
    reveal(host_touches);
    let k = lemma_host_slot(g1, p, j, a);
    lemma_user_device(g1, p, j, k, x);
    k
}

/// The row that event `j` runs on where it touches the host's slot `k`.
spec fn user_row(j: nat, k: nat) -> nat {
    if is_fill(j) {
        2
    } else if j == 35 || j == 63 {
        3
    } else {
        k % 2
    }
}

/// Two units that move the same value are one unit, or its fill and the copy two after it.
proof fn lemma_one_lane(u: int, v: int)
    requires
        0 <= u < 12 && 0 <= v < 12,
        lane(u) == lane(v),
    ensures
        u == v || (host_place(u) && !host_place(v) && v == u + 2) || (host_place(v) && !host_place(
            u,
        ) && u == v + 2),
{
}

/// Two events that may touch one of the load's slots: a fill and its copy.
proof fn lemma_loaded_meet(i: nat, i2: nat, k: nat)
    requires
        i < i2 < 64,
        70 <= k < 74,
        uses_host_slot(i, k) && uses_host_slot(i2, k),
    ensures
        is_fill(i) && !is_fill(i2) && i2 < 8,
{
    lemma_one_lane(i as int, i2 as int);
}

/// Two events that may touch one staging slot, of one record or of two: the earlier is a fill, or
/// both are fills or both are copies, or the earlier is a copy of record 1 and the later a fill of
/// record 2.
proof fn lemma_staged_meet(i: nat, i2: nat, k: nat)
    requires
        i < i2 < 64,
        74 <= k < 80,
        uses_host_slot(i, k) && uses_host_slot(i2, k),
    ensures
        is_fill(i) || !is_fill(i2) || (is_staged(i) && 8 <= i < 36 && i + 26 <= i2),
        i != 35 && i != 63 && i2 != 35 && i2 != 63,
{
    lemma_one_lane(op_place(i) as int, op_place(i2) as int);
}

/// Two events that may touch one host slot have linked parts, by their numbers alone.
proof fn lemma_users_meet(i: nat, x: DeviceId, i2: nat, y: DeviceId, k: nat)
    requires
        i < i2 < 64,
        host_user(i, k) && host_user(i2, k),
        x.0 == user_row(i, k) && y.0 == user_row(i2, k),
    ensures
        linked(i, x, i2, y),
{
    assert(x == DeviceId(x.0) && y == DeviceId(y.0));
    if 70 <= k < 74 {
        lemma_loaded_meet(i, i2, k);
    } else if 74 <= k < 80 {
        lemma_staged_meet(i, i2, k);
    }
}

/// **Two events with a common host byte have linked parts, whichever parts these are.** Where
/// neither writes the byte, both are fills.
pub proof fn lemma_host_meet_linked(
    g1: OperatorGraph,
    p: WeightCuts,
    i: nat,
    x: DeviceId,
    i2: nat,
    y: DeviceId,
    a: Addr,
)
    requires
        i < i2 < 64,
        on_dev(i, x),
        on_dev(i2, y),
        ({
            let (d, r, e, e2) = (wit_d(g1, p), wit_run(), op_ref(wit_op(i)), op_ref(wit_op(i2)));
            &&& host_bytes(d, r, e).contains(a) || host_access_bytes(d, r, e).contains(a)
                || host_write_bytes(d, r, e).contains(a)
            &&& host_bytes(d, r, e2).contains(a) || host_access_bytes(d, r, e2).contains(a)
                || host_write_bytes(d, r, e2).contains(a)
        }),
    ensures
        linked(i, x, i2, y),
{
    assert(host_touches(g1, p, i, a) && host_touches(g1, p, i2, a)) by {
        reveal(host_touches);
    }
    let k = lemma_host_part_row(g1, p, i, x, a);
    let k2 = lemma_host_part_row(g1, p, i2, y, a);
    assert(k == k2);
    lemma_users_meet(i, x, i2, y, k);
}

/// The one device of an event that may touch a host slot: the filling row, the reading row, or the
/// GPU of the slot's parity.
pub proof fn lemma_user_device(g1: OperatorGraph, p: WeightCuts, j: nat, k: nat, x: DeviceId)
    requires
        j < 64,
        host_user(j, k),
        on_dev(j, x),
    ensures
        x.0 == (if is_fill(j) {
            2
        } else if j == 35 || j == 63 {
            3
        } else {
            k % 2
        }),
{
    if 70 <= k < 80 || k == 86 {
        lemma_slot_users(g1, p, j, k);
    } else {
        lemma_host_events(g1, p, j);
        lemma_fill_alone(g1, p, j, x);
    }
}

/// A fill runs on the filling row alone.
pub proof fn lemma_fill_alone(g1: OperatorGraph, p: WeightCuts, j: nat, x: DeviceId)
    requires
        j < 64,
        is_fill(j),
        on_dev(j, x),
    ensures
        x.0 == 2,
{
    lemma_op_tab(g1, p, j);
    lemma_op_pos(j);
}

/// The staged copies: two after each two fills.
pub proof fn lemma_staged_events(j: nat)
    requires
        j < 64,
    ensures
        is_staged(j) <==> 2 <= j < 4 || 6 <= j < 8 || 10 <= j < 12 || 14 <= j < 16 || 18 <= j < 20
            || 38 <= j < 40 || 42 <= j < 44 || 46 <= j < 48,
{
}

/// **Parts that need an order are linked.**
pub proof fn lemma_meet_linked(
    g1: OperatorGraph,
    p: WeightCuts,
    i: nat,
    x: DeviceId,
    i2: nat,
    y: DeviceId,
)
    requires
        i < i2 < 64,
        on_dev(i, x),
        on_dev(i2, y),
        order_meet(wit_d(g1, p), wit_run(), (op_ref(wit_op(i)), x), (op_ref(wit_op(i2)), y))
            || meet(wit_d(g1, p), wit_run(), (op_ref(wit_op(i)), x), (op_ref(wit_op(i2)), y)),
    ensures
        linked(i, x, i2, y),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    let (e, e2) = (op_ref(wit_op(i)), op_ref(wit_op(i2)));
    reveal(order_meet);
    reveal(meet);
    if exists|z: DeviceId|
        !is_host(d.devices, z) && #[trigger] touches(d, r, e, x).contains(z) && touches(
            d,
            r,
            e2,
            y,
        ).contains(z) {
        let z = choose|z: DeviceId|
            !is_host(d.devices, z) && #[trigger] touches(d, r, e, x).contains(z) && touches(
                d,
                r,
                e2,
                y,
            ).contains(z);
        lemma_touches_gpu(g1, p, i, x, z);
        lemma_touches_gpu(g1, p, i2, y, z);
    } else if !host_write_bytes(d, r, e).disjoint(host_access_bytes(d, r, e2)) {
        let a = choose|a: Addr|
            host_write_bytes(d, r, e).contains(a) && host_access_bytes(d, r, e2).contains(a);
        lemma_host_meet_linked(g1, p, i, x, i2, y, a);
    } else if !host_write_bytes(d, r, e2).disjoint(host_access_bytes(d, r, e)) {
        let a = choose|a: Addr|
            host_write_bytes(d, r, e2).contains(a) && host_access_bytes(d, r, e).contains(a);
        lemma_host_meet_linked(g1, p, i, x, i2, y, a);
    } else {
        let a = choose|a: Addr| host_bytes(d, r, e).contains(a) && host_bytes(d, r, e2).contains(a);
        lemma_host_meet_linked(g1, p, i, x, i2, y, a);
    }
}

/// A launch names no peer but a host row, and a collective's names none: copies to a GPU name the
/// filling row, readbacks the reading one.
proof fn lemma_peer(g1: OperatorGraph, p: WeightCuts, j: nat, l: int)
    requires
        j < 64,
        0 <= l < op_event(j).launches.len(),
        op_event(j).launches[l].peer is Some,
    ensures
        op_event(j).launches[l].peer == Some(
            DeviceId(
                if is_staged(j) {
                    2
                } else {
                    3
                },
            ),
        ),
        !is_staged(j) ==> j == 34 || j == 62,
        op_event(j).launches.len() == 1,
{
    lemma_op_tab(g1, p, j);
    lemma_op_pos(j);
    if op_event(j).launches.len() != 1 {
        lemma_witness_unit_in(g1, p, j);
        lemma_witness_contract_events(g1, p, j);
        lemma_witness_contract_of(g1, p, plan_at(j), op_unit(j));
        lemma_unit_home(g1, p, run_shape(), wit_codec(), plan_at(j) as int, op_unit(j) as int);
        reveal(crate::launches::contract_home);
        reveal(crate::launches::launches_fit);
        assert(l == 0 || l == 1);
        assert(false);
    }
}

/// A part touches no GPU but its own: no copy names a GPU as its peer.
proof fn lemma_touches_gpu(g1: OperatorGraph, p: WeightCuts, j: nat, x: DeviceId, z: DeviceId)
    requires
        j < 64,
        on_dev(j, x),
        touches(wit_d(g1, p), wit_run(), op_ref(wit_op(j)), x).contains(z),
        !is_host(wit_d(g1, p).devices, z),
    ensures
        z == x,
{
    let (d, r, e) = (wit_d(g1, p), wit_run(), op_ref(wit_op(j)));
    lemma_op_event(g1, p, j);
    if z != x {
        let l = choose|l: int|
            0 <= l < event_of(d, r, e).launches.len() && (#[trigger] event_of(
                d,
                r,
                e,
            ).launches[l]).device == x && event_of(d, r, e).launches[l].peer == Some(z);
        lemma_peer(g1, p, j, l);
        assert(d.devices[2].kind is Host && d.devices[3].kind is Host);
    }
}

/// A device that an event may touch and does not run on is its copy's peer.
proof fn lemma_only_peer(g1: OperatorGraph, p: WeightCuts, j: nat, z: DeviceId)
    requires
        j < 64,
        may_touch(op_event(j), z),
        !launched_on(op_event(j), z),
    ensures
        z.0 == (if is_staged(j) {
            2nat
        } else {
            3nat
        }),
        !is_staged(j) ==> j == 34 || j == 62,
{
    lemma_peer(g1, p, j, 0);
}

/// An event runs on the devices of its launches.
proof fn lemma_launched_dev(g1: OperatorGraph, p: WeightCuts, j: nat, z: DeviceId)
    requires
        j < 64,
        launched_on(op_event(j), z),
    ensures
        on_dev(j, z),
{
    let l = choose|l: int|
        0 <= l < op_event(j).launches.len() && (#[trigger] op_event(j).launches[l]).device == z;
    lemma_witness_launch_listed(g1, p, j, l);
    assert(op_launches(j)[l].device == z);
}

/// The plan of events `i` and `i2`, two of one record, orders their units.
pub open spec fn plan_orders(i: nat, i2: nat) -> bool {
    (if plan_at(i) == 0 {
        load_sync()
    } else {
        serve_sync()
    }).contains((op_unit(i), op_unit(i2)))
}

/// **Two events of one record that the plan orders and that share a device have linked parts.** A
/// copy and a later fill share the host's row; the plan does not order them, and no wait does.
pub proof fn lemma_edge_linked(g1: OperatorGraph, p: WeightCuts, i: nat, i2: nat) -> (at: (
    DeviceId,
    DeviceId,
))
    requires
        i < i2 < 64,
        op_record(i) == op_record(i2),
        share_card(op_event(i), op_event(i2)),
        plan_orders(i, i2),
    ensures
        on_dev(i, at.0),
        on_dev(i2, at.1),
        linked(i, at.0, i2, at.1),
{
    let (e, e2) = (op_event(i), op_event(i2));
    let z = choose|z: DeviceId|
        (launched_on(e, z) && may_touch(e2, z)) || (launched_on(e2, z) && may_touch(e, z));
    assert((launched_on(e, z) && may_touch(e2, z)) || (launched_on(e2, z) && may_touch(e, z))) by {
        reveal(share_card);
    }
    if launched_on(e, z) && launched_on(e2, z) {
        lemma_launched_dev(g1, p, i, z);
        lemma_launched_dev(g1, p, i2, z);
        (z, z)
    } else {
        // One is a copy and the other runs on its host row: a fill before its copies, or the
        // readback before the read.
        let c = if launched_on(e, z) {
            i2
        } else {
            i
        };
        let o = if launched_on(e, z) {
            i
        } else {
            i2
        };
        lemma_only_peer(g1, p, c, z);
        lemma_launched_dev(g1, p, o, z);
        lemma_host_events(g1, p, o);
        lemma_staged_events(c);
        lemma_witness_has_part(g1, p, c);
        let x = op_launches(c)[0].device;
        lemma_copy_on_gpu(g1, p, c, x);
        assert(z == DeviceId(z.0) && x == DeviceId(x.0));
        lemma_op_pos(i);
        lemma_op_pos(i2);
        assert(c == i2 || z.0 == 3);
        if c == i2 {
            (z, x)
        } else {
            (x, z)
        }
    }
}

/// A copy to a GPU runs on a GPU, and a readback on GPU 0.
proof fn lemma_copy_on_gpu(g1: OperatorGraph, p: WeightCuts, j: nat, x: DeviceId)
    requires
        j < 64,
        is_staged(j) || j == 34 || j == 62,
        on_dev(j, x),
    ensures
        x.0 < 2,
        j == 34 || j == 62 ==> x.0 == 0,
{
    lemma_op_tab(g1, p, j);
    lemma_op_pos(j);
}

// ---------------------------------------------------------------- What an event's contract writes
// and consults, by slot
/// Byte `a` lies in slot `k`.
pub open spec fn in_slot(a: Addr, k: nat) -> bool {
    256 * k <= a.offset < 256 * k + 256
}

/// A byte that event `j`'s contract writes, at any memory, lies in the slot of a buffer that the
/// table says it writes.
pub proof fn lemma_writes_slot(g1: OperatorGraph, p: WeightCuts, j: nat, m: Mem, a: Addr) -> (b:
    nat)
    requires
        j < 64,
        views_write_bytes(m, run_args(op_record(j)), op_event(j).writes).contains(a),
    ensures
        b < 87,
        writes_buf(plan_at(j), op_unit(j) as int, op_local(j) as int, b),
        in_slot(a, rec_slot(op_record(j), b)),
        a.device == buffer_device(b),
{
    let (d, q, u, l, k) = (
        wit_d(g1, p),
        plan_at(j),
        op_unit(j) as int,
        op_local(j) as int,
        op_record(j),
    );
    lemma_op_placed(g1, p, j);
    lemma_unit_writes(d, q, u, l, run_args(k), m, a);
    let b = choose|b: nat|
        writes_buf(q, u, l, b) && #[trigger] buffer_bytes(
            run_args(k),
            d.plans[q as int].frame,
            BufferId(b),
        ).contains(a);
    lemma_toucher(g1, p, j, b);
    lemma_run_slot_bytes(g1, p, k, BufferId(b), a);
    lemma_slot_device(k, b);
    b
}

/// A byte that event `j`'s contract consults, at any memory, lies in the slot of a buffer that the
/// table says it touches.
pub proof fn lemma_touches_slot(g1: OperatorGraph, p: WeightCuts, j: nat, m: Mem, a: Addr) -> (b:
    nat)
    requires
        j < 64,
        touched(m, run_args(op_record(j)), op_event(j)).contains(a),
    ensures
        b < 87,
        touch_buf(plan_at(j), op_unit(j) as int, op_local(j) as int, b),
        in_slot(a, rec_slot(op_record(j), b)),
{
    let (d, q, u, l, k) = (
        wit_d(g1, p),
        plan_at(j),
        op_unit(j) as int,
        op_local(j) as int,
        op_record(j),
    );
    lemma_op_placed(g1, p, j);
    lemma_unit_bytes(d, q, u, l, run_args(k), m, a);
    let b = choose|b: nat|
        touch_buf(q, u, l, b) && #[trigger] buffer_bytes(
            run_args(k),
            d.plans[q as int].frame,
            BufferId(b),
        ).contains(a);
    lemma_table_buffer(j, b);
    lemma_run_slot_bytes(g1, p, k, BufferId(b), a);
    b
}

/// The tables name buffers of the frames.
proof fn lemma_table_buffer(j: nat, b: nat)
    requires
        j < 64,
        touch_buf(plan_at(j), op_unit(j) as int, op_local(j) as int, b),
    ensures
        b < 87,
{
    lemma_op_pos(j);
}

/// Event `j`'s views lie in the buffers of its tables, at its record's arguments.
pub proof fn lemma_op_placed(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        j < 64,
    ensures
        placed(wit_d(g1, p), plan_at(j), run_args(op_record(j))),
        op_record(j) < 3,
        plan_at(j) == (if op_record(j) == 0 {
            0nat
        } else {
            1nat
        }),
        op_unit(j) < wit_d(g1, p).plans[plan_at(j) as int].units.len(),
        op_local(j) < contract_of(wit_d(g1, p), plan_at(j), op_unit(j) as int).events.len(),
        crate::startup_conflicts::event_of(
            wit_d(g1, p),
            plan_at(j),
            op_unit(j) as int,
            op_local(j) as int,
        ) == op_event(j),
{
    lemma_op_pos(j);
    lemma_witness_unit_in(g1, p, j);
    lemma_witness_contract_events(g1, p, j);
    lemma_witness_contract_of(g1, p, plan_at(j), op_unit(j));
    lemma_run_frames(g1, p, op_record(j));
    lemma_split_placed(g1, p, run_shape(), wit_codec(), plan_at(j), run_args(op_record(j)));
}

/// **No two events that share a slot which one of them writes are unordered**: the earlier one is
/// before the later.
pub proof fn lemma_slot_hb(g1: OperatorGraph, p: WeightCuts, i: nat, i2: nat, b: nat, b2: nat)
    requires
        i < 64,
        i2 < 64,
        i != i2,
        b < 87,
        b2 < 87,
        writes_buf(plan_at(i), op_unit(i) as int, op_local(i) as int, b),
        touch_buf(plan_at(i2), op_unit(i2) as int, op_local(i2) as int, b2),
        rec_slot(op_record(i), b) == rec_slot(op_record(i2), b2),
    ensures
        ({
            let (d, r) = (wit_d(g1, p), wit_run());
            if i < i2 {
                hb(d, run_fences(r), r.trace, i as int, i2 as int)
            } else {
                hb(d, run_fences(r), r.trace, i2 as int, i as int)
            }
        }),
{
    lemma_op_pos(i);
    lemma_op_pos(i2);
    lemma_toucher(g1, p, i, b);
    lemma_written_slot(op_record(i), b);
    lemma_written_slot(op_record(i2), b2);
    assert(rec_slot(op_record(i), b) == b);
    if i < i2 {
        let at = lemma_shared_linked(g1, p, i, i2, b);
        lemma_linked_hb(g1, p, i, at.0, i2, at.1);
    } else {
        let at = lemma_shared_linked(g1, p, i2, i, b);
        lemma_linked_hb(g1, p, i2, at.0, i, at.1);
    }
}

/// A host buffer that the table says an event writes, the event touches; and it is a fill or a
/// readback.
proof fn lemma_host_written(g1: OperatorGraph, p: WeightCuts, j: nat, b: nat)
    requires
        j < 64,
        writes_buf(plan_at(j), op_unit(j) as int, op_local(j) as int, b),
        buffer_device(b).0 >= 2,
    ensures
        event_touches(op_event(j), BufferId(b)),
        is_fill(j) || j == 34 || j == 62,
{
    lemma_op_pos(j);
    if j < 8 {
        lemma_load_moves(g1, p, j);
    } else if op_place(j) < 12 {
        lemma_client_moves(g1, p, j);
    } else {
        lemma_token_moves(j);
    }
    lemma_moves_written(op_event(j), b);
}

/// **No upload sends back what a card left on the host** (`kept_uploads_ok`): the slot that it
/// reads is filled two events before by the host itself, so it is no kept source.
pub proof fn lemma_sub_kept(g1: OperatorGraph, p: WeightCuts)
    ensures
        kept_uploads_ok(wit_d(g1, p), wit_run()),
        forall|x: DeviceId, n: int, e: EventRef|
            !#[trigger] kept_upload(wit_d(g1, p), wit_run(), x, n, e),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    reveal(kept_uploads_ok);
    reveal(kept_upload);
    assert forall|x: DeviceId, n: int, e: EventRef| !#[trigger] kept_upload(d, r, x, n, e) by {
        if kept_upload(d, r, x, n, e) {
            lemma_logged_at(x, n, e);
            let j = n as nat;
            lemma_log_upload_staged(g1, p, j);
            lemma_op_event(g1, p, j);
            lemma_op_pos(j);
            let q = plan_at(j);
            assert(r.invocations[e.step as int] == wit_invocation(op_record(j))
                && r.invocations[e.step as int].plan == q);
            let b = choose|b: BufferId| #[trigger]
                kept_source(d, q, b) && event_touches(op_event(j), b);
            lemma_host_filled(g1, p, j, b);
        }
    }
}

/// The slot of the host's memory that staged copy `j` reads.
spec fn copy_slot(j: nat) -> BufferId {
    BufferId(
        if j < 8 {
            (70 + lane(j as int)) as nat
        } else {
            (74 + lane(op_place(j) as int)) as nat
        },
    )
}

/// Staged copy `j` touches no other buffer of a host.
proof fn lemma_copy_slot(g1: OperatorGraph, p: WeightCuts, j: nat, b: BufferId)
    requires
        j < 64 && is_staged(j),
        event_touches(op_event(j), b) && buffer_device(b.0).0 >= 2,
    ensures
        b == copy_slot(j),
{
    lemma_op_pos(j);
    if j < 8 {
        lemma_load_moves(g1, p, j);
    } else {
        lemma_client_moves(g1, p, j);
    }
    lemma_moves(op_event(j), copy_slot(j), Some(BufferId(copy_lands(j))), b);
}

/// Two events before staged copy `j` the host fills its slot, by an event of the same plan.
proof fn lemma_slot_filled(g1: OperatorGraph, p: WeightCuts, j: nat) -> (f: nat)
    requires
        j < 64 && is_staged(j),
    ensures
        f == j - 2 && plan_at(f) == plan_at(j) && is_fill(f) && event_touches(
            op_event(f),
            copy_slot(j),
        ),
{
    if j < 8 {
        lemma_load_filled(g1, p, j);
    } else {
        lemma_client_filled(g1, p, j);
    }
    (j - 2) as nat
}

/// `lemma_slot_filled` for a copy of the load plan.
proof fn lemma_load_filled(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        j < 8 && is_staged(j),
    ensures
        2 <= j && is_fill((j - 2) as nat) && event_touches(op_event((j - 2) as nat), copy_slot(j)),
{
    let f = (j - 2) as nat;
    assert(host_place(f as int) && lane(f as int) == lane(j as int));
    lemma_load_moves(g1, p, f);
    lemma_moves_written(op_event(f), (70 + lane(f as int)) as nat);
}

/// `lemma_slot_filled` for a copy of a client's value.
proof fn lemma_client_filled(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        8 <= j < 64 && is_staged(j),
    ensures
        10 <= j && is_fill((j - 2) as nat) && event_touches(op_event((j - 2) as nat), copy_slot(j)),
{
    let f = (j - 2) as nat;
    lemma_staged_events(j);
    let (a, b) = (op_place(f) as int, op_place(j) as int);
    assert(a == b - 2 && 0 <= a && b < 12);
    assert(host_place(a) && lane(a) == lane(b));
    lemma_client_moves(g1, p, f);
    lemma_moves_written(op_event(f), (74 + lane(a)) as nat);
}

/// Event `f` is one that the plan runs, on a host.
proof fn lemma_fill_named(g1: OperatorGraph, p: WeightCuts, f: nat, b: BufferId)
    requires
        f < 64 && is_fill(f) && event_touches(op_event(f), b),
        ({
            let fr = wit_d(g1, p).plans[plan_at(f) as int].frame;
            fr.buffers.contains_key(b) && is_host(
                wit_d(g1, p).devices,
                coral_spec::execution::plan_verifier::buffer_device(fr, b),
            )
        }),
    ensures
        names_host_buffer(wit_d(g1, p), plan_at(f), op_unit(f) as int, op_local(f) as int, b),
        contract_of(wit_d(g1, p), plan_at(f), op_unit(f) as int).events[op_local(f) as int]
            == op_event(f),
        op_event(f).launches[0].device == DeviceId(2),
{
    lemma_op_event(g1, p, f);
    lemma_op_pos(f);
    lemma_witness_unit_in(g1, p, f);
    lemma_witness_contract_events(g1, p, f);
    lemma_op_tab(g1, p, f);
    assert(on_dev(f, op_event(f).launches[0].device));
    lemma_fill_alone(g1, p, f, op_event(f).launches[0].device);
    reveal(names_host_buffer);
}

/// The host buffer that staged copy `j` reads is written by host code of the same plan, so it is no
/// kept source.
proof fn lemma_host_filled(g1: OperatorGraph, p: WeightCuts, j: nat, b: BufferId)
    requires
        j < 64,
        is_staged(j),
        event_touches(op_event(j), b),
    ensures
        !kept_source(wit_d(g1, p), plan_at(j), b),
{
    let (d, q) = (wit_d(g1, p), plan_at(j));
    if kept_source(d, q, b) {
        reveal(kept_source);
        reveal(copies_fit);
        reveal(copies_only);
        let s = choose|s: ReadbackBuffer| #[trigger] copies_fit(d, q, b, s);
        let (u0, l0) = choose|u: int, l: int| #[trigger] names_host_buffer(d, q, u, l, b);
        assert(d.plans[q as int].frame.buffers.contains_key(b) && is_host(
            d.devices,
            coral_spec::execution::plan_verifier::buffer_device(d.plans[q as int].frame, b),
        )) by {
            reveal(names_host_buffer);
        }
        lemma_event_home(g1, p, j, b);
        lemma_home_frame(g1, p, run_shape(), wit_codec(), q as int, b);
        assert(!is_host(d.devices, DeviceId(0)) && !is_host(d.devices, DeviceId(1)) && is_host(
            d.devices,
            DeviceId(2),
        ));
        lemma_copy_slot(g1, p, j, b);
        let f = lemma_slot_filled(g1, p, j);
        lemma_fill_named(g1, p, f, b);
        assert(driver_copy(d, op_event(f)));
    }
}

/// The buffer that such an event writes, it touches.
proof fn lemma_moves_written(e: AtomicEvent, b: nat)
    requires
        e.writes.len() == 1,
        stores_on(e.writes[0], BufferId(b)),
    ensures
        event_touches(e, BufferId(b)),
{
    reveal(view_on);
    assert(e.writes[0].write_units[0].buffer == BufferId(b));
    assert(view_touches(e.writes[0], BufferId(b)));
}

/// A byte that an event writes is one of a buffer that the table says it writes.
proof fn lemma_written_in(g1: OperatorGraph, p: WeightCuts, j: nat, a: Addr) -> (b: nat)
    requires
        j < 64,
        event_write_bytes(wit_d(g1, p), wit_run(), op_ref(wit_op(j))).contains(a),
    ensures
        writes_buf(plan_at(j), op_unit(j) as int, op_local(j) as int, b),
        buffer_bytes(
            run_args(op_record(j)),
            wit_d(g1, p).plans[plan_at(j) as int].frame,
            BufferId(b),
        ).contains(a),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    let (q, u, l, k) = (plan_at(j), op_unit(j) as int, op_local(j) as int, op_record(j));
    lemma_wit_run();
    lemma_op_event(g1, p, j);
    lemma_op_placed(g1, p, j);
    lemma_witness_op_event(j);
    assert(r.invocations[k as int] == wit_invocation(k));
    let m = r.invocations[k as int].units[u].events[l].m0;
    assert(views_write_bytes(m, run_args(k), op_event(j).writes).contains(a)) by {
        reveal(event_write_bytes);
    }
    lemma_unit_writes(d, q, u, l, run_args(k), m, a);
    choose|b: nat|
        writes_buf(q, u, l, b) && #[trigger] buffer_bytes(
            run_args(k),
            d.plans[q as int].frame,
            BufferId(b),
        ).contains(a)
}

/// A host byte that an event writes is one of its host bytes, and only a fill or a readback writes
/// one.
pub proof fn lemma_writes_host(g1: OperatorGraph, p: WeightCuts, j: nat, a: Addr)
    requires
        j < 64,
        event_write_bytes(wit_d(g1, p), wit_run(), op_ref(wit_op(j))).contains(a),
        is_host(wit_d(g1, p).devices, a.device),
    ensures
        host_bytes(wit_d(g1, p), wit_run(), op_ref(wit_op(j))).contains(a),
        is_fill(j) || j == 34 || j == 62,
{
    let k = op_record(j);
    let b = lemma_written_in(g1, p, j, a);
    lemma_wit_run();
    lemma_op_pos(j);
    lemma_op_event(g1, p, j);
    assert(wit_run().invocations[k as int] == wit_invocation(k));
    lemma_table_buffer(j, b);
    lemma_run_slot_bytes(g1, p, k, BufferId(b), a);
    lemma_slot_device(k, b);
    lemma_host_written(g1, p, j, b);
    reveal(host_bytes);
}

} // verus!
