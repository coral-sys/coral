//! **The concrete run's trace and records**: the structural half of `reachable` on `serve_run`'s
//! run. Each event changes memory exactly at its stores (`lemma_witness_mem_step`), so the trace is
//! well formed, the records replay it, and they match it one to one.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
use crate::deploy::*;
use crate::serve_run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Memory steps
/// A load-written buffer (the host's cuts, the ranks' slices) changes only at its load event.
pub proof fn lemma_val_step_load(i: nat, k: nat, e: nat)
    requires
        i < 64,
        (70 <= k && k < 74) || k == 24 || k == 25 || k == 30 || k == 31,
        wit_val(i + 1, k, e) != wit_val(i, k, e),
    ensures
        writes_at(i, k),
{
}

/// An accumulator changes only at its part and at the all-reduce of each serving record.
pub proof fn lemma_val_step_acc(i: nat, k: nat, e: nat)
    requires
        i < 64,
        k == 10 || k == 11,
        wit_val(i + 1, k, e) != wit_val(i, k, e),
    ensures
        writes_at(i, k),
{
    assert(i == 8 + 14 + (k - 10) || i == 8 + 16 || i == 36 + 14 + (k - 10) || i == 36 + 16);
}

/// Any other serving buffer changes only at its one writer of each serving record.
pub proof fn lemma_val_step_serve(i: nat, k: nat, e: nat)
    requires
        i < 64,
        serve_place(k) < 99,
        k != 10 && k != 11,
        !((70 <= k && k < 74) || k == 24 || k == 25 || k == 30 || k == 31),
        wit_val(i + 1, k, e) != wit_val(i, k, e),
    ensures
        writes_at(i, k),
{
    assert(i == 8 + serve_place(k) || i == 36 + serve_place(k));
    assert(op_place(i) == serve_place(k));
}

/// A buffer's value changes only at an event that writes it.
pub proof fn lemma_witness_val_step(i: nat, k: nat, e: nat)
    requires
        i < 64,
        is_witness_buffer(k),
        wit_val(i + 1, k, e) != wit_val(i, k, e),
    ensures
        writes_at(i, k),
{
    if (70 <= k && k < 74) || k == 24 || k == 25 || k == 30 || k == 31 {
        lemma_val_step_load(i, k, e);
    } else if k == 10 || k == 11 {
        lemma_val_step_acc(i, k, e);
    } else if serve_place(k) < 99 {
        lemma_val_step_serve(i, k, e);
    }
}

/// Event `j` changes memory only at its stores, and its end memory is its start memory with its
/// stores applied.
pub proof fn lemma_witness_mem_step(j: nat)
    requires
        j < 64,
    ensures
        same_outside(wit_mem(j), wit_mem(j + 1), wit_stores(j)),
        wit_mem(j + 1) == apply(wit_mem(j), wit_event(j)),
{
    let (m0, m1, st) = (wit_mem(j), wit_mem(j + 1), wit_stores(j));
    assert forall|x: Addr| !st.contains(x) implies wit_byte(j, x) == wit_byte(j + 1, x) by {
        let k = (x.offset / 256) as nat;
        let o = (x.offset % 256) as nat;
        if x.offset >= 0 && in_buf(x, k) && wit_val(j, k, o / cell_width(k)) != wit_val(
            j + 1,
            k,
            o / cell_width(k),
        ) {
            lemma_witness_val_step(j, k, o / cell_width(k));
            assert(st.contains(x));
        }
    }
    assert forall|x: Addr| #[trigger] st.complement().contains(x) implies (m0.bytes.contains_key(x)
        <==> m1.bytes.contains_key(x)) && (m0.bytes.contains_key(x) ==> m0.bytes[x]
        == m1.bytes[x]) by {
        lemma_witness_mem(j, x);
        lemma_witness_mem(j + 1, x);
    }
    assert forall|x: Addr| #[trigger] st.contains(x) implies m1.bytes.contains_key(x) by {
        lemma_witness_mem(j + 1, x);
    }
    let a = apply(m0, wit_event(j));
    assert forall|x: Addr| #[trigger]
        a.bytes.contains_key(x) == m1.bytes.contains_key(x) && (a.bytes.contains_key(x)
            ==> a.bytes[x] == m1.bytes[x]) by {
        lemma_witness_mem(j, x);
        lemma_witness_mem(j + 1, x);
    }
    assert(a.bytes =~= m1.bytes);
}

// ---------------------------------------------------------------- Event positions
/// Event `j`'s record, unit and local index, and back.
pub proof fn lemma_op_pos(j: nat)
    requires
        j < 64,
    ensures
        op_record(j) < 3,
        op_unit(j) < wit_n_units(op_record(j)),
        op_local(j) < wit_n_events(op_record(j), op_unit(j)),
        op_index(op_record(j), op_unit(j), op_local(j)) == j,
{
}

pub proof fn lemma_op_index(k: nat, u: nat, l: nat)
    requires
        k < 3,
        u < wit_n_units(k),
        l < wit_n_events(k, u),
    ensures
        op_index(k, u, l) < 64,
        op_record(op_index(k, u, l)) == k,
        op_unit(op_index(k, u, l)) == u,
        op_local(op_index(k, u, l)) == l,
{
}

/// The record's units run back to back: unit `u`'s last event ends where unit `u + 1`'s first
/// starts.
pub proof fn lemma_unit_chain(k: nat, u: nat)
    requires
        k < 3,
        u + 1 < wit_n_units(k),
    ensures
        op_index(k, u, (wit_n_events(k, u) - 1) as nat) + 1 == op_index(k, u + 1, 0),
{
}

// ---------------------------------------------------------------- Records
/// Record `k`'s shape: its steps, plan, arguments, and unit `u`'s events.
pub proof fn lemma_witness_record(k: nat, u: nat, l: nat)
    requires
        k < 3,
        u < wit_n_units(k),
        l < wit_n_events(k, u),
    ensures
        wit_invocation(k).units.len() == wit_n_units(k),
        wit_invocation(k).units[u as int] == wit_unit(k, u),
        wit_invocation(k).units[u as int].events.len() == wit_n_events(k, u),
        wit_invocation(k).units[u as int].events[l as int] == wit_event(op_index(k, u, l)),
        wit_invocation(k).units[u as int].args == run_args(k),
{
    lemma_witness_unit(k, u);
}

/// Unit `u` of record `k` starts at state `op_index(k, u, 0)` and ends at the state after its last
/// event, and its events run back to back.
pub proof fn lemma_witness_unit_ends(k: nat, u: nat)
    requires
        k < 3,
        u < wit_n_units(k),
    ensures
        event_chain_ok(wit_unit(k, u)),
        entry(wit_unit(k, u)) == wit_mem(op_index(k, u, 0)),
        exit(wit_unit(k, u)) == wit_mem(op_index(k, u, (wit_n_events(k, u) - 1) as nat) + 1),
{
    lemma_witness_unit(k, u);
    let ev = wit_unit(k, u);
    assert forall|j: int| 0 <= j < ev.events.len() - 1 implies #[trigger] ev.events[j].m1
        == ev.events[j + 1].m0 by {
        assert(k >= 1 && u == 24 && j == 0);
    }
}

/// The records run back to back: every unit with the record's arguments, consecutive units chained,
/// and record 0's exit is record 1's entry.
pub proof fn lemma_witness_records_chain(k: nat)
    requires
        k < 3,
    ensures
        wit_invocation(k).units.len() == wit_n_units(k),
        forall|u: int|
            0 <= u < wit_invocation(k).units.len() ==> (#[trigger] wit_invocation(k).units[u]).args
                == wit_invocation(k).args && event_chain_ok(wit_invocation(k).units[u]),
        forall|u: int|
            0 <= u < wit_invocation(k).units.len() - 1 ==> exit(
                #[trigger] wit_invocation(k).units[u],
            ) == entry(wit_invocation(k).units[u + 1]),
        invocation_entry(wit_invocation(k)) == wit_mem(op_index(k, 0, 0)),
        invocation_exit(wit_invocation(k)) == wit_mem(
            if k == 0 {
                8nat
            } else if k == 1 {
                36nat
            } else {
                64nat
            },
        ),
{
    lemma_witness_records_units(k);
    lemma_witness_records_links(k);
    let n = wit_n_units(k);
    lemma_witness_record(k, 0, 0);
    lemma_witness_record(k, (n - 1) as nat, 0);
    lemma_witness_unit_ends(k, 0);
    lemma_witness_unit_ends(k, (n - 1) as nat);
}

/// Record `k`'s units share its arguments and each chains its events.
pub proof fn lemma_witness_records_units(k: nat)
    requires
        k < 3,
    ensures
        forall|u: int|
            0 <= u < wit_invocation(k).units.len() ==> (#[trigger] wit_invocation(k).units[u]).args
                == wit_invocation(k).args && event_chain_ok(wit_invocation(k).units[u]),
{
    let st = wit_invocation(k);
    assert forall|u: int| 0 <= u < st.units.len() implies (#[trigger] st.units[u]).args == st.args
        && event_chain_ok(st.units[u]) by {
        lemma_witness_record(k, u as nat, 0);
        lemma_witness_unit_ends(k, u as nat);
    }
}

/// Each unit of record `k` ends where the next starts.
pub proof fn lemma_witness_records_links(k: nat)
    requires
        k < 3,
    ensures
        forall|u: int|
            0 <= u < wit_invocation(k).units.len() - 1 ==> exit(
                #[trigger] wit_invocation(k).units[u],
            ) == entry(wit_invocation(k).units[u + 1]),
{
    let st = wit_invocation(k);
    assert forall|u: int| 0 <= u < st.units.len() - 1 implies exit(#[trigger] st.units[u]) == entry(
        st.units[u + 1],
    ) by {
        lemma_witness_record(k, u as nat, 0);
        lemma_witness_record(k, (u + 1) as nat, 0);
        lemma_witness_unit_ends(k, u as nat);
        lemma_witness_unit_ends(k, (u + 1) as nat);
        lemma_unit_chain(k, u as nat);
    }
}

// ---------------------------------------------------------------- The trace
/// Trace op `j` names event `j` of the records.
pub proof fn lemma_witness_op_event(j: nat)
    requires
        j < 64,
    ensures
        wit_run().trace.ops[j as int] == wit_op(j),
        wit_op(j).step < wit_run().invocations.len(),
        wit_op(j).plan == wit_run().invocations[wit_op(j).step as int].plan,
        wit_op(j).unit < wit_run().invocations[wit_op(j).step as int].units.len(),
        wit_op(j).local < wit_run().invocations[wit_op(j).step as int].units[wit_op(
            j,
        ).unit as int].events.len(),
        wit_run().invocations[wit_op(j).step as int].units[wit_op(j).unit as int].events[wit_op(
            j,
        ).local as int] == wit_event(j),
        wit_op(j).event == wit_event(j),
{
    lemma_wit_run();
    lemma_op_pos(j);
    lemma_witness_record(op_record(j), op_unit(j), op_local(j));
}

/// Two trace positions name two different events.
pub proof fn lemma_witness_ops_distinct(i: nat, i2: nat)
    requires
        i < i2 < 64,
    ensures
        wit_op(i).step != wit_op(i2).step || wit_op(i).unit != wit_op(i2).unit || wit_op(i).local
            != wit_op(i2).local,
{
    lemma_op_pos(i);
    lemma_op_pos(i2);
}

pub proof fn lemma_witness_device_trace_wf()
    ensures
        device_trace_wf(wit_run().trace),
{
    lemma_wit_run();
    let t = wit_run().trace;
    assert forall|i: int| 0 <= i < t.ops.len() implies same_outside(
        #[trigger] t.ops[i].event.m0,
        t.ops[i].event.m1,
        t.ops[i].event.stores,
    ) by {
        lemma_witness_mem_step(i as nat);
    }
    assert forall|i: int| 0 <= i < t.ops.len() - 1 implies #[trigger] t.ops[i].event.m1 == t.ops[i
        + 1].event.m0 by {
        assert(t.ops[i] == wit_op(i as nat));
        assert(t.ops[i + 1] == wit_op((i + 1) as nat));
    }
    assert(t.ops[0] == wit_op(0));
}

/// The records' first entry is the trace's start.
pub proof fn lemma_witness_first_entry()
    ensures
        wit_run().invocations.len() > 0,
        wit_run().trace.mem0 == invocation_entry(wit_run().invocations[0]),
{
    lemma_wit_run();
    lemma_witness_records_chain(0);
}

pub proof fn lemma_witness_records_replay(d: Deployment)
    ensures
        invocations_replay(d, wit_run()),
{
    let r = wit_run();
    lemma_witness_first_entry();
    lemma_wit_run();
    assert forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() && r.trace.ops[i].step < r.invocations.len()
            && r.trace.ops[i].unit < r.invocations[r.trace.ops[i].step as int].units.len()
            && r.trace.ops[i].local
            < r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events.len() implies {
        let e =
            r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events[r.trace.ops[i].local as int];
        &&& e.loads == r.trace.ops[i].event.loads
        &&& e.stores == r.trace.ops[i].event.stores
        &&& e.m1 == apply(e.m0, r.trace.ops[i].event)
    } by {
        lemma_witness_op_event(i as nat);
        lemma_witness_mem_step(i as nat);
    }
}

/// Every event of the records has its trace op (position `op_index`).
pub proof fn lemma_witness_ops_cover(k: int, u: int, j: int)
    requires
        0 <= k < wit_run().invocations.len(),
        0 <= u < wit_run().invocations[k].units.len(),
        0 <= j < wit_run().invocations[k].units[u].events.len(),
    ensures
        exists|i: int|
            0 <= i < wit_run().trace.ops.len() && #[trigger] wit_run().trace.ops[i].step == k
                && wit_run().trace.ops[i].unit == u && wit_run().trace.ops[i].local == j,
{
    lemma_wit_run();
    assert(k == 0 || k == 1 || k == 2);
    lemma_witness_records_chain(k as nat);
    lemma_witness_record(k as nat, u as nat, 0);
    lemma_witness_unit(k as nat, u as nat);
    let i = op_index(k as nat, u as nat, j as nat);
    lemma_op_index(k as nat, u as nat, j as nat);
    assert(wit_run().trace.ops[i as int] == wit_op(i));
    assert(wit_run().trace.ops[i as int].step == k && wit_run().trace.ops[i as int].unit == u
        && wit_run().trace.ops[i as int].local == j);
}

/// Trace op `i` names a record event with its plan.
pub proof fn lemma_witness_op_matches(i: int)
    requires
        0 <= i < 64,
    ensures
        ({
            let r = wit_run();
            let o = r.trace.ops[i];
            o.step < r.invocations.len() && o.plan == r.invocations[o.step as int].plan && o.unit
                < r.invocations[o.step as int].units.len() && o.local
                < r.invocations[o.step as int].units[o.unit as int].events.len()
        }),
{
    lemma_witness_op_event(i as nat);
}

/// Unit `u` of record `k` has its events at trace positions `op_index(k, u, 0)` and, for the
/// sampler, `op_index(k, u, 1)`.
pub open spec fn cover_ok(k: int, u: int) -> bool {
    &&& wit_run().invocations[k].units[u].events.len() <= 2
    &&& 0 <= op_index(k as nat, u as nat, 0) < wit_run().trace.ops.len()
    &&& wit_run().trace.ops[op_index(k as nat, u as nat, 0) as int].step == k
    &&& wit_run().trace.ops[op_index(k as nat, u as nat, 0) as int].unit == u
    &&& wit_run().trace.ops[op_index(k as nat, u as nat, 0) as int].local == 0
    &&& wit_run().invocations[k].units[u].events.len() == 2 ==> {
        &&& 0 <= op_index(k as nat, u as nat, 1) < wit_run().trace.ops.len()
        &&& wit_run().trace.ops[op_index(k as nat, u as nat, 1) as int].step == k
        &&& wit_run().trace.ops[op_index(k as nat, u as nat, 1) as int].unit == u
        &&& wit_run().trace.ops[op_index(k as nat, u as nat, 1) as int].local == 1
    }
}

/// One unit's events are at their trace positions.
pub proof fn lemma_witness_cover_one(k: int, u: int)
    requires
        0 <= k < wit_run().invocations.len(),
        0 <= u < wit_run().invocations[k].units.len(),
    ensures
        cover_ok(k, u),
{
    lemma_wit_run();
    assert(k == 0 || k == 1 || k == 2);
    assert(wit_run().invocations[k] == wit_invocation(k as nat));
    lemma_witness_record(k as nat, u as nat, 0);
    lemma_witness_unit(k as nat, u as nat);
    lemma_op_index(k as nat, u as nat, 0);
    lemma_witness_op_event(op_index(k as nat, u as nat, 0));
    if wit_n_events(k as nat, u as nat) == 2 {
        lemma_op_index(k as nat, u as nat, 1);
        lemma_witness_op_event(op_index(k as nat, u as nat, 1));
    }
}

/// Every unit's events are at their trace positions, keyed on the unit's event count (the goal's
/// own trigger, an event of the records, never occurs where the cover clause is proved).
pub proof fn lemma_witness_cover_all()
    ensures
        forall|k: int, u: int|
            #![trigger wit_run().invocations[k].units[u].events.len()]
            0 <= k < wit_run().invocations.len() && 0 <= u < wit_run().invocations[k].units.len()
                ==> cover_ok(k, u),
{
    assert forall|k: int, u: int|
        #![trigger wit_run().invocations[k].units[u].events.len()]
        0 <= k < wit_run().invocations.len() && 0 <= u
            < wit_run().invocations[k].units.len() implies cover_ok(k, u) by {
        lemma_witness_cover_one(k, u);
    }
}

/// The trace and the records name each other: each op names a record event with its plan, no two
/// name the same event, and every record event has its op. What `device_trace_submits_ok` asks of
/// the per-device logs is in `submissions`.
pub open spec fn device_trace_names_ok(r: Run) -> bool {
    &&& forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() ==> r.trace.ops[i].step < r.invocations.len()
            && r.trace.ops[i].plan == r.invocations[r.trace.ops[i].step as int].plan
            && r.trace.ops[i].unit < r.invocations[r.trace.ops[i].step as int].units.len()
            && r.trace.ops[i].local
            < r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events.len()
    &&& forall|i: int, i2: int|
        0 <= i < i2 < r.trace.ops.len() ==> (#[trigger] r.trace.ops[i]).step != (
        #[trigger] r.trace.ops[i2]).step || r.trace.ops[i].unit != r.trace.ops[i2].unit
            || r.trace.ops[i].local != r.trace.ops[i2].local
    &&& forall|k: int, u: int, j: int|
        #![trigger r.invocations[k].units[u].events[j]]
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && 0 <= j
            < r.invocations[k].units[u].events.len() ==> exists|i: int|
            0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == k && r.trace.ops[i].unit
                == u && r.trace.ops[i].local == j
}

pub proof fn lemma_witness_trace_matches()
    ensures
        device_trace_names_ok(wit_run()),
{
    let r = wit_run();
    lemma_wit_run();
    assert forall|i: int, i2: int| 0 <= i < i2 < r.trace.ops.len() implies (
    #[trigger] r.trace.ops[i]).step != (#[trigger] r.trace.ops[i2]).step || r.trace.ops[i].unit
        != r.trace.ops[i2].unit || r.trace.ops[i].local != r.trace.ops[i2].local by {
        lemma_witness_ops_distinct(i as nat, i2 as nat);
    }
    lemma_witness_cover_all();
    assert forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() implies r.trace.ops[i].step < r.invocations.len()
        && r.trace.ops[i].plan == r.invocations[r.trace.ops[i].step as int].plan
        && r.trace.ops[i].unit < r.invocations[r.trace.ops[i].step as int].units.len()
        && r.trace.ops[i].local
        < r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events.len() by {
        lemma_witness_op_matches(i);
    }
    assert forall|k: int, u: int, j: int|
        #![trigger r.invocations[k].units[u].events[j]]
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && 0 <= j
            < r.invocations[k].units[u].events.len() implies exists|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == k && r.trace.ops[i].unit
            == u && r.trace.ops[i].local == j by {
        lemma_witness_ops_cover(k, u, j);
    }
}

/// Every wait that the logs give points forward.
pub proof fn lemma_witness_fences_forward()
    ensures
        fences_forward(wit_run()),
{
    lemma_wit_run();
    let r = wit_run();
    reveal(run_fences);
    reveal(submitted_waits);
    reveal(waits_for);
    reveal(wait_kind);
    assert forall|e: EventRef, e2: EventRef| #[trigger]
        run_fences(r).contains((e, e2)) implies ref_lt(e, e2) by {
        let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger] waits_for(r.logs, (e, x), (e2, y));
        lemma_wait_forward(e, x, e2, y);
    }
}

/// An earlier event has an earlier reference.
pub proof fn lemma_op_ref_lt(j1: nat, j2: nat)
    requires
        j1 < j2 < 64,
    ensures
        ref_lt(op_ref(wit_op(j1)), op_ref(wit_op(j2))),
{
}

/// A log entry that holds a part of `e` is entry `n` of an event with `e` its reference.
pub proof fn lemma_logged_at(x: DeviceId, n: int, e: EventRef)
    requires
        logged(run_logs(), x, n, e),
    ensures
        0 <= n < 64,
        on_dev(n as nat, x),
        e == op_ref(wit_op(n as nat)),
        dev_log(x)[n] == (Submission::Op {
            at: op_ref(wit_op(n as nat)),
            num: n as nat,
            stream: 0,
            sent: part_sent(n as nat, x),
            staged: staged_of(n as nat),
            waits: waits_of(n as nat, x),
            known: known_of(n as nat, x),
        }),
{
    lemma_dev_log(x, 0);
    lemma_dev_log(x, n as nat);
    reveal(entry_has);
}

/// Every wait the logs give between two parts points forward.
pub proof fn lemma_wait_forward(e: EventRef, x: DeviceId, e2: EventRef, y: DeviceId)
    requires
        wait_kind(run_logs(), (e, x), (e2, y)) is Some,
    ensures
        ref_lt(e, e2),
{
    let logs = run_logs();
    reveal(wait_kind);
    if stream_wait(logs, (e, x), (e2, y)) {
        reveal(stream_wait);
        let (n1, n2) = choose|n1: int, n2: int|
            n1 < n2 && #[trigger] logged(logs, x, n1, e) && #[trigger] logged(logs, y, n2, e2)
                && entry_stream(logs[x][n1]) == entry_stream(logs[x][n2]);
        lemma_logged_at(x, n1, e);
        lemma_logged_at(y, n2, e2);
        lemma_op_ref_lt(n1 as nat, n2 as nat);
    } else if captured_wait(logs, (e, x), (e2, y)) {
        reveal(captured_wait);
        let n = choose|n: int| #[trigger]
            logged(logs, x, n, e) && logged(logs, x, n, e2) && entry_edges(logs[x][n]).contains(
                (e, e2),
            );
        lemma_logged_at(x, n, e);
    } else if device_wait(logs, (e, x), (e2, y)) {
        // No entry waits on a device: its call held no ticket.
        reveal(device_wait);
        let n = choose|n: int| #[trigger]
            logged(logs, y, n, e2) && entry_waits(logs[y][n]).contains(Wait::Device(e, x));
        lemma_logged_at(y, n, e2);
        assert(waits_of(n as nat, y).contains(Wait::Device(e, x)));
    } else {
        reveal(host_seen_wait);
        let n = choose|n: int| #[trigger]
            logged(logs, y, n, e2) && (entry_waits(logs[y][n]).contains(Wait::HostObserved(e, x))
                || exists|n0: int| 0 <= n0 < n && #[trigger] entry_saw(logs[y][n0]).contains(e));
        lemma_logged_at(y, n, e2);
        if entry_waits(logs[y][n]).contains(Wait::HostObserved(e, x)) {
            assert(waits_of(n as nat, y).contains(Wait::HostObserved(e, x)));
            lemma_op_index(e.step, e.unit, e.local);
            assert(e == op_ref(wit_op(ref_index(e))));
            lemma_op_ref_lt(ref_index(e), n as nat);
        } else {
            let n0 = choose|n0: int| 0 <= n0 < n && #[trigger] entry_saw(logs[y][n0]).contains(e);
            lemma_dev_log(y, n0 as nat);
        }
    }
}

} // verus!
