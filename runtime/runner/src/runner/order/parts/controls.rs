//! Controls of `host_buffer_waits`, on the smallest run with a reading host: one GPU log, one log
//! of the reading host, and two records. Record k's read-back writes an outbox, and its host read H
//! k reads it. Record k2's read-back writes the same outbox. The pair that conflicts is (H k,
//! read-back k2). If a runner logs no wait of read-back k2 on H k, the pair is not joined through
//! the logs, so `host_buffer_waits` is false of any run whose plans make them touch one outbox.
//! With the wait it is joined; with the wait one entry too late it is not.
//!
//! Two more are about replayed entries: a wait on one launch of a replay joins no other launch of
//! it, and a replay that starts before the entry ahead of it ends breaks the core's `logs_ordered`.
#[cfg(verus_keep_ghost)]
use super::{joined_by_logs, occurrence_seen_by_log};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The GPU.
spec fn gpu() -> DeviceId {
    DeviceId(0)
}

/// The reading host.
spec fn reader() -> DeviceId {
    DeviceId(1)
}

/// Unit `u`'s first event in record `k`.
spec fn at(k: nat, u: nat) -> EventRef {
    EventRef { step: k, unit: u, local: 0 }
}

/// An `Op` entry at `at` with `waits`.
spec fn op_entry(at: EventRef, waits: ISet<Wait>) -> Submission {
    Submission::Op {
        at,
        num: 0,
        stream: 0,
        sent: Seq::empty(),
        staged: None,
        waits,
        known: ISet::empty(),
    }
}

/// The trace op of occurrence `e`.
spec fn op_of(o0: DeviceOp, e: EventRef) -> DeviceOp {
    DeviceOp { step: e.step, unit: e.unit, local: e.local, ..o0 }
}

/// The run: read-backs are unit 1 on the GPU, host reads unit 2 on the reader; each host read waits
/// on its record's read-back. `wait`: read-back k2 waits on H k. `late`: an entry after read-back
/// k2 (unit 3 of record 1) waits on H k instead. Trace ops: 0 read-back k, 1 read-back k2, 2 H k, 3
/// H k2.
spec fn outbox_run_at(r0: Run, o0: DeviceOp, wait: bool, late: bool) -> Run {
    let none = ISet::<Wait>::empty();
    let on_hk = none.insert(Wait::HostObserved(at(0, 2), reader()));
    let g_log = seq![
        op_entry(at(0, 1), none),
        op_entry(
            at(1, 1),
            if wait {
                on_hk
            } else {
                none
            },
        ),
    ] + if late {
        seq![op_entry(at(1, 3), on_hk)]
    } else {
        Seq::empty()
    };
    let h_log = seq![
        op_entry(at(0, 2), none.insert(Wait::HostObserved(at(0, 1), gpu()))),
        op_entry(at(1, 2), none.insert(Wait::HostObserved(at(1, 1), gpu()))),
    ];
    Run {
        logs: IMap::empty().insert(gpu(), g_log).insert(reader(), h_log),
        trace: DeviceTrace {
            ops: seq![
                op_of(o0, at(0, 1)),
                op_of(o0, at(1, 1)),
                op_of(o0, at(0, 2)),
                op_of(o0, at(1, 2)),
            ],
            ..r0.trace
        },
        ..r0
    }
}

/// The run without the late entry.
spec fn outbox_run(r0: Run, o0: DeviceOp, wait: bool) -> Run {
    outbox_run_at(r0, o0, wait, false)
}

/// **Control 1: without the wait, (H k, read-back k2) is not joined through the logs.**
proof fn control_readback_without_wait(r0: Run, o0: DeviceOp)
    ensures
        !joined_by_logs(outbox_run(r0, o0, false), 2, 1),
{
    let r = outbox_run(r0, o0, false);
    reveal(joined_by_logs);
    reveal(occurrence_seen_by_log);
    let (e1, e2) = (at(0, 2), at(1, 1));
    assert(op_ref(r.trace.ops[2]) == e1 && op_ref(r.trace.ops[1]) == e2);
    reveal(entry_has);
    // Only the reader's log holds H k, only the GPU's log holds read-back k2, at its entry 1.
    assert forall|dev: DeviceId, n: int| #[trigger] logged(r.logs, dev, n, e1) implies dev
        == reader() by {
        if dev == gpu() {
            assert(r.logs[dev][n]->Op_at.unit == 1);
        }
    }
    assert forall|dev: DeviceId, n: int| #[trigger] logged(r.logs, dev, n, e2) implies dev == gpu()
        && n == 1 by {
        if dev == reader() {
            assert(r.logs[dev][n]->Op_at.unit == 2);
        } else {
            assert(n == 0 ==> r.logs[dev][n]->Op_at.step == 0);
        }
    }
    // The GPU's log waits on nothing up to entry 1 and has no Saw.
    assert forall|o: EventRef|
        !#[trigger] occurrence_seen_by_log(r.logs, reader(), o, gpu(), 1) by {
        assert forall|mc: int| 0 <= mc <= 1 implies !#[trigger] entry_waits(
            r.logs[gpu()][mc],
        ).contains(Wait::HostObserved(o, reader())) by {}
        assert forall|n0: int| 0 <= n0 < 1 implies !#[trigger] entry_saw(
            r.logs[gpu()][n0],
        ).contains(o) by {}
    }
}

/// **Control 2: with the wait, the same pair is joined through the logs.**
proof fn witness_readback_with_wait(r0: Run, o0: DeviceOp)
    ensures
        joined_by_logs(outbox_run(r0, o0, true), 2, 1),
{
    let r = outbox_run(r0, o0, true);
    reveal(joined_by_logs);
    reveal(occurrence_seen_by_log);
    let (e1, e2) = (at(0, 2), at(1, 1));
    assert(op_ref(r.trace.ops[2]) == e1 && op_ref(r.trace.ops[1]) == e2);
    reveal(entry_has);
    assert(logged(r.logs, reader(), 0, e1));
    assert(logged(r.logs, gpu(), 1, e2));
    assert(entry_waits(r.logs[gpu()][1]).contains(Wait::HostObserved(e1, reader())));
    assert(occurrence_seen_by_log(r.logs, reader(), e1, gpu(), 1));
}

/// **Control 3: a wait one entry after read-back k2 does not join the pair**: a wait that comes too
/// late does not count.
proof fn control_readback_late_wait(r0: Run, o0: DeviceOp)
    ensures
        !joined_by_logs(outbox_run_at(r0, o0, false, true), 2, 1),
{
    let r = outbox_run_at(r0, o0, false, true);
    reveal(joined_by_logs);
    reveal(occurrence_seen_by_log);
    let (e1, e2) = (at(0, 2), at(1, 1));
    assert(op_ref(r.trace.ops[2]) == e1 && op_ref(r.trace.ops[1]) == e2);
    assert(r.logs[gpu()].len() == 3);
    reveal(entry_has);
    assert forall|dev: DeviceId, n: int| #[trigger] logged(r.logs, dev, n, e1) implies dev
        == reader() by {
        if dev == gpu() {
            assert(r.logs[dev][n]->Op_at.unit != 2);
        }
    }
    assert forall|dev: DeviceId, n: int| #[trigger] logged(r.logs, dev, n, e2) implies dev == gpu()
        && n == 1 by {
        if dev == reader() {
            assert(r.logs[dev][n]->Op_at.unit == 2);
        } else {
            assert(n != 1 ==> r.logs[dev][n]->Op_at != e2);
        }
    }
    assert forall|o: EventRef|
        !#[trigger] occurrence_seen_by_log(r.logs, reader(), o, gpu(), 1) by {
        assert forall|mc: int| 0 <= mc <= 1 implies !#[trigger] entry_waits(
            r.logs[gpu()][mc],
        ).contains(Wait::HostObserved(o, reader())) by {}
        assert forall|n0: int| 0 <= n0 < 1 implies !#[trigger] entry_saw(
            r.logs[gpu()][n0],
        ).contains(o) by {}
    }
}

// ---------------------------------------------------------------- Replayed entries
/// A replayed entry of `launches`, one launch each, with `waits`.
spec fn replay_entry(launches: Seq<EventRef>, waits: ISet<Wait>) -> Submission {
    Submission::Replay {
        launches: launches.map_values(|e: EventRef| (e, 0nat)),
        num: 0,
        stream: 0,
        graph: 0,
        node_of: Seq::empty(),
        edges: ISet::empty(),
        waits,
        known: ISet::empty(),
    }
}

/// The GPU replays one graph of record 0 holding units 1 and 2; the reader's host unit of record 1
/// waits on unit 2. Trace ops: 0 unit 1, 1 unit 2, 2 the reader's.
spec fn replay_run(r0: Run, o0: DeviceOp) -> Run {
    let g_log = seq![replay_entry(seq![at(0, 1), at(0, 2)], ISet::empty())];
    let h_log = seq![
        op_entry(at(1, 3), ISet::<Wait>::empty().insert(Wait::HostObserved(at(0, 2), gpu()))),
    ];
    Run {
        logs: IMap::empty().insert(gpu(), g_log).insert(reader(), h_log),
        trace: DeviceTrace {
            ops: seq![op_of(o0, at(0, 1)), op_of(o0, at(0, 2)), op_of(o0, at(1, 3))],
            ..r0.trace
        },
        ..r0
    }
}

/// **Control 4: inside one replayed entry nothing is assumed.** The reader waits on unit 2 of the
/// replay; that does not join unit 1, which the same entry holds, to the reader's op.
proof fn control_replay_other_launch(r0: Run, o0: DeviceOp)
    ensures
        !joined_by_logs(replay_run(r0, o0), 0, 2),
{
    let r = replay_run(r0, o0);
    reveal(joined_by_logs);
    let (e1, e2) = (at(0, 1), at(1, 3));
    assert(op_ref(r.trace.ops[0]) == e1 && op_ref(r.trace.ops[2]) == e2);
    reveal(entry_has);
    let g = r.logs[gpu()][0];
    assert(g->Replay_launches.len() == 2 && g->Replay_launches[0].0 == e1 && g->Replay_launches[1].0
        == at(0, 2));
    // Only the GPU's entry 0 holds unit 1, and the reader alone holds its op.
    assert forall|dev: DeviceId, n: int| #[trigger] logged(r.logs, dev, n, e1) implies dev == gpu()
        && n == 0 by {
        if dev == reader() {
            assert(r.logs[dev][n]->Op_at != e1);
        }
    }
    assert forall|dev: DeviceId, n: int| #[trigger] logged(r.logs, dev, n, e2) implies dev
        == reader() by {
        if dev == gpu() {
            let j = choose|j: int|
                0 <= j < g->Replay_launches.len() && (#[trigger] g->Replay_launches[j]).0 == e2;
            assert(j == 0 || j == 1);
        }
    }
    // Any occurrence the GPU's log holds is in entry 0, the one that holds unit 1: no later entry.
    assert forall|ma: int, o: EventRef| #[trigger] logged(r.logs, gpu(), ma, o) implies ma
        == 0 by {}
    assert forall|dev: DeviceId, n: int| #[trigger] logged(r.logs, dev, n, e2) implies n == 0 by {}
    // And the reader has not seen unit 1 itself: its one entry waits on unit 2 only.
    reveal(occurrence_seen_by_log);
    assert(!occurrence_seen_by_log(r.logs, gpu(), e1, reader(), 0)) by {
        assert forall|mc: int| 0 <= mc <= 0 implies !#[trigger] entry_waits(
            r.logs[reader()][mc],
        ).contains(Wait::HostObserved(e1, gpu())) by {
            assert(Wait::HostObserved(e1, gpu()) != Wait::HostObserved(at(0, 2), gpu()));
        }
    }
}

/// GPU log of two replayed entries: the second's first launch (record 0, unit 2) lies before the
/// first's last (unit 3).
spec fn crossed_run(r0: Run) -> Run {
    let g_log = seq![
        replay_entry(seq![at(0, 1), at(0, 3)], ISet::empty()),
        replay_entry(seq![at(0, 2)], ISet::empty()),
    ];
    Run { logs: IMap::empty().insert(gpu(), g_log), ..r0 }
}

/// **Control 5: a replay that starts before the entry ahead of it ends is out of order**: the
/// core's `logs_ordered` refuses the log, so the order these lemmas read from it cannot be met by
/// such a runner.
proof fn control_replays_crossed(r0: Run)
    ensures
        !logs_ordered(crossed_run(r0)),
{
    let r = crossed_run(r0);
    reveal(logs_ordered);
    reveal(entry_has);
    let (g0, g1) = (r.logs[gpu()][0], r.logs[gpu()][1]);
    assert(g0->Replay_launches[1].0 == at(0, 3) && g1->Replay_launches[0].0 == at(0, 2));
    assert(logged(r.logs, gpu(), 0, at(0, 3)));
    assert(logged(r.logs, gpu(), 1, at(0, 2)));
    assert(!ref_lt(at(0, 3), at(0, 2)));
}

} // verus!
