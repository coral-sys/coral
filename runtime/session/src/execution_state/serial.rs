//! **Every set of logs that keeps the engine's rules has a serial run**: one in which the submitted
//! events run one after another, each to its end. `rows` has the ten rows about what ran, of such a
//! run, from what each of its operations did.
//!
//! The order is one for all devices: by record, unit and event (`ref_lt`). It is no device's log
//! order alone; each log is a part of it (`logs_ordered`) and every wait of the logs points forward
//! in it (`fences_forward`). So a collective is one place in the order, whatever its communicator,
//! and an edge of a replayed graph is a wait like any other.
//!
//! What runs is a set of events that holds, with an event, all that it waits for (`closed`). Two
//! such sets:
//! - `any_part`: some part was handed over. This is "each submitted event".
//! - `can_run`: every part was handed over, and so of all that it waits for, step by step back.
//!   Where half a collective was handed over, only this one is a run that a machine can make.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::{
    exits_of, lemma_exits_on_hosts, lemma_planned_cover,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_record_facts::record_physical_facts;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::{
    fences_forward::lemma_session_fences_forward, logs_ordered::lemma_session_logs_ordered,
    waits_named::lemma_waits_named,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::*;
use coral_runtime_runner::runner::record::kept::*;
use coral_runtime_runner::runner::record::listed::*;
use coral_runtime_runner::runner::record::logged_all::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_meet::read_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::owner_order::lemma_owner_log;
use coral_runtime_runner::runner::sides::Sides;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::host_units_launch_once;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

pub mod build;
pub mod can;
pub mod host;
pub mod join;
mod later;
pub mod not_back;
pub mod received;
pub mod records;
pub mod rows;
pub mod scene;
pub mod staged;
pub mod told;
pub mod reads_stay;
pub mod units;
pub mod values;

verus! {

// ---------------------------------------------------------------- The order
/// The record has the event.
pub closed spec fn in_range(steps: Seq<PlanInvocation>, e: EventRef) -> bool {
    e.step < steps.len() && e.unit < steps[e.step as int].units.len() && e.local
        < steps[e.step as int].units[e.unit as int].events.len()
}

/// The first `n` events of unit `u` of record `k`.
pub closed spec fn unit_events(k: nat, u: nat, n: nat) -> Seq<EventRef> {
    Seq::new(n, |j: int| EventRef { step: k, unit: u, local: j as nat })
}

/// The events of the first `n` units of record `k`.
pub closed spec fn record_events(steps: Seq<PlanInvocation>, k: nat, n: nat) -> Seq<EventRef>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else {
        record_events(steps, k, (n - 1) as nat) + unit_events(
            k,
            (n - 1) as nat,
            steps[k as int].units[n - 1].events.len(),
        )
    }
}

/// The events of the first `n` records, in order.
pub closed spec fn run_events(steps: Seq<PlanInvocation>, n: nat) -> Seq<EventRef>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else {
        run_events(steps, (n - 1) as nat) + record_events(
            steps,
            (n - 1) as nat,
            steps[n - 1].units.len(),
        )
    }
}

/// Each comes before every later one.
pub closed spec fn rising(es: Seq<EventRef>) -> bool {
    forall|i: int, j: int| 0 <= i < j < es.len() ==> ref_lt(#[trigger] es[i], #[trigger] es[j])
}

/// The events of a record, in order, each once.
pub proof fn lemma_record_events(steps: Seq<PlanInvocation>, k: nat, n: nat)
    requires
        k < steps.len() && n <= steps[k as int].units.len(),
    ensures
        rising(record_events(steps, k, n)),
        forall|e: EventRef| #[trigger]
            record_events(steps, k, n).contains(e) <==> e.step == k && e.unit < n && in_range(
                steps,
                e,
            ),
    decreases n,
{
    if n > 0 {
        let m = (n - 1) as nat;
        lemma_record_events(steps, k, m);
        let (a, b) = (
            record_events(steps, k, m),
            unit_events(k, m, steps[k as int].units[m as int].events.len()),
        );
        let s = a + b;
        assert forall|i: int, j: int| 0 <= i < j < s.len() implies ref_lt(
            #[trigger] s[i],
            #[trigger] s[j],
        ) by {
            if i < a.len() && j >= a.len() {
                assert(a.contains(a[i]));
            }
        }
        assert forall|e: EventRef| #[trigger]
            s.contains(e) <==> e.step == k && e.unit < n && in_range(steps, e) by {
            if s.contains(e) {
                let i = choose|i: int| 0 <= i < s.len() && s[i] == e;
                if i < a.len() {
                    assert(a.contains(e));
                }
            } else if e.step == k && e.unit < n && in_range(steps, e) {
                if e.unit < m {
                    assert(a.contains(e));
                    let i = choose|i: int| 0 <= i < a.len() && a[i] == e;
                    assert(s[i] == e);
                } else {
                    assert(s[a.len() as int + e.local as int] == e);
                }
            }
        }
    }
}

/// **The order has every event of the run once, each before every later one.**
pub proof fn lemma_run_events(steps: Seq<PlanInvocation>, n: nat)
    requires
        n <= steps.len(),
    ensures
        rising(run_events(steps, n)),
        forall|e: EventRef| #[trigger]
            run_events(steps, n).contains(e) <==> e.step < n && in_range(steps, e),
    decreases n,
{
    if n > 0 {
        let m = (n - 1) as nat;
        lemma_run_events(steps, m);
        lemma_record_events(steps, m, steps[m as int].units.len());
        let (a, b) = (run_events(steps, m), record_events(steps, m, steps[m as int].units.len()));
        let s = a + b;
        assert forall|i: int, j: int| 0 <= i < j < s.len() implies ref_lt(
            #[trigger] s[i],
            #[trigger] s[j],
        ) by {
            if i < a.len() && j >= a.len() {
                assert(a.contains(a[i]) && b.contains(b[j - a.len()]));
            }
        }
        assert forall|e: EventRef| #[trigger]
            s.contains(e) <==> e.step < n && in_range(steps, e) by {
            if s.contains(e) {
                let i = choose|i: int| 0 <= i < s.len() && s[i] == e;
                if i < a.len() {
                    assert(a.contains(e));
                } else {
                    assert(b.contains(b[i - a.len()]));
                }
            } else if e.step < n && in_range(steps, e) {
                if e.step < m {
                    assert(a.contains(e));
                    let i = choose|i: int| 0 <= i < a.len() && a[i] == e;
                    assert(s[i] == e);
                } else {
                    assert(b.contains(e));
                    let i = choose|i: int| 0 <= i < b.len() && b[i] == e;
                    assert(s[a.len() + i] == e);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- What runs
/// The first `n` events of `es` that `pick` holds.
pub closed spec fn picked(es: Seq<EventRef>, pick: spec_fn(EventRef) -> bool, n: nat) -> Seq<
    EventRef,
>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else {
        let s = picked(es, pick, (n - 1) as nat);
        if pick(es[n - 1]) {
            s.push(es[n - 1])
        } else {
            s
        }
    }
}

/// A part of a rising list rises, and has what was picked.
pub proof fn lemma_picked(es: Seq<EventRef>, pick: spec_fn(EventRef) -> bool, n: nat)
    requires
        rising(es) && n <= es.len(),
    ensures
        rising(picked(es, pick, n)),
        forall|e: EventRef| #[trigger]
            picked(es, pick, n).contains(e) <==> pick(e) && exists|i: int|
                0 <= i < n && #[trigger] es[i] == e,
    decreases n,
{
    if n > 0 {
        let m = (n - 1) as nat;
        lemma_picked(es, pick, m);
        let (a, s, x) = (picked(es, pick, m), picked(es, pick, n), es[m as int]);
        assert forall|i: int, j: int| 0 <= i < j < s.len() implies ref_lt(
            #[trigger] s[i],
            #[trigger] s[j],
        ) by {
            assert(a.contains(a[i]));
            let k = choose|k: int| 0 <= k < m && #[trigger] es[k] == a[i];
            assert(ref_lt(es[k], es[m as int]));
        }
        assert forall|e: EventRef| #[trigger]
            s.contains(e) <==> pick(e) && exists|i: int| 0 <= i < n && #[trigger] es[i] == e by {
            if s.contains(e) {
                let i = choose|i: int| 0 <= i < s.len() && s[i] == e;
                if i < a.len() {
                    assert(a.contains(e));
                } else {
                    assert(es[m as int] == e);
                }
            } else if pick(e) && exists|i: int| 0 <= i < n && #[trigger] es[i] == e {
                let i = choose|i: int| 0 <= i < n && #[trigger] es[i] == e;
                if i < m {
                    assert(a.contains(e));
                    let j = choose|j: int| 0 <= j < a.len() && a[j] == e;
                    assert(s[j] == e);
                } else {
                    assert(s[a.len() as int] == e);
                }
            }
        }
    }
}

/// What an event does to the memory that it finds: one finished op.
pub type Act = spec_fn(EventRef, Mem) -> DeviceOp;

/// The op is the event's, with its record's plan; it starts from that memory, changes it only at
/// its stores, and ran to its end on every device.
pub closed spec fn whole_ops(r: Run, act: Act) -> bool {
    forall|e: EventRef, m: Mem|
        in_range(r.invocations, e) ==> {
            let o = #[trigger] act(e, m);
            &&& op_ref(o) == e && o.plan == r.invocations[e.step as int].plan && o.unfinished
                == ISet::<DeviceId>::empty()
            &&& o.event.m0 == m && same_outside(m, o.event.m1, o.event.stores)
        }
}

/// The memory after the first `n` events of `es`, one after another.
pub closed spec fn mem_after(act: Act, es: Seq<EventRef>, mem0: Mem, n: nat) -> Mem
    decreases n,
{
    if n == 0 {
        mem0
    } else {
        act(es[n - 1], mem_after(act, es, mem0, (n - 1) as nat)).event.m1
    }
}

/// The events of the run that `pick` holds, in order.
pub closed spec fn ran(r: Run, pick: spec_fn(EventRef) -> bool) -> Seq<EventRef> {
    let es = run_events(r.invocations, r.invocations.len());
    picked(es, pick, es.len())
}

/// **The serial trace**: they run one at a time, each to its end.
pub closed spec fn serial_device_trace(
    r: Run,
    pick: spec_fn(EventRef) -> bool,
    act: Act,
    mem0: Mem,
) -> DeviceTrace {
    let es = ran(r, pick);
    DeviceTrace {
        mem0,
        ops: Seq::new(es.len(), |i: int| act(es[i], mem_after(act, es, mem0, i as nat))),
    }
}

/// The run with that trace: the same records, logs and captures.
pub closed spec fn serial_run(r: Run, pick: spec_fn(EventRef) -> bool, act: Act, mem0: Mem) -> Run {
    Run { trace: serial_device_trace(r, pick, act, mem0), ..r }
}

// ---------------------------------------------------------------- The statement
/// With an event, the set has every event that it waits for, on any device and for any reason.
pub closed spec fn closed(r: Run, pick: spec_fn(EventRef) -> bool) -> bool {
    forall|a: EventRef, x: DeviceId, e: EventRef, y: DeviceId| #[trigger]
        waits_for(r.logs, (a, x), (e, y)) && pick(e) ==> pick(a)
}

/// The rules of the logs that the order rests on. No word of a trace is in them, and the engine
/// proves each of its session's logs (`producer::lemma_session_listed`, which asks nothing about
/// what ran).
// verus-lint: allow(no-new-open-spec): four named rules; a witness outside the crate shows them of its logs
pub open spec fn log_rules(d: Deployment, r: Run) -> bool {
    submitted_launches_ok(d, r) && logs_ordered(r) && waits_named(d, r) && fences_forward(r)
}

/// Every order of the logs holds of the trace: what an op waits for ran before it, and to its end.
pub closed spec fn orders_hold(r: Run) -> bool {
    &&& forall|i: int, i2: int, x: DeviceId, y: DeviceId|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] waits_for(
            r.logs,
            (op_ref(r.trace.ops[i]), x),
            (op_ref(r.trace.ops[i2]), y),
        ) ==> i < i2 && !r.trace.ops[i].unfinished.contains(x)
    &&& forall|i2: int, a: EventRef, x: DeviceId, y: DeviceId|
        0 <= i2 < r.trace.ops.len() && #[trigger] waits_for(
            r.logs,
            (a, x),
            (op_ref(r.trace.ops[i2]), y),
        ) ==> exists|i: int|
            0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == a
                && !r.trace.ops[i].unfinished.contains(x)
}

/// A wait points forward.
pub proof fn lemma_forward(r: Run, a: EventRef, x: DeviceId, e: EventRef, y: DeviceId)
    requires
        fences_forward(r),
        waits_for(r.logs, (a, x), (e, y)),
    ensures
        ref_lt(a, e),
{
    reveal(run_fences);
    reveal(submitted_waits);
    let p = (a, e);
    assert(waits_for(r.logs, (p.0, x), (p.1, y)));
    assert(submitted_waits(r.logs).contains(p));
    assert(run_fences(r).contains(p));
}

/// Op `i` of the serial trace, and the memory it starts from.
pub proof fn lemma_op(r: Run, pick: spec_fn(EventRef) -> bool, act: Act, mem0: Mem, i: int)
    requires
        whole_ops(r, act),
        0 <= i < ran(r, pick).len(),
    ensures
        ({
            let (es, t) = (ran(r, pick), serial_device_trace(r, pick, act, mem0));
            let (o, m) = (t.ops[i], mem_after(act, es, mem0, i as nat));
            &&& t.ops.len() == es.len() && op_ref(o) == es[i] && o.unfinished == ISet::<
                DeviceId,
            >::empty() && in_range(r.invocations, es[i]) && pick(es[i])
            &&& o.plan == r.invocations[es[i].step as int].plan && o.event.m0 == m && same_outside(
                m,
                o.event.m1,
                o.event.stores,
            )
            &&& mem_after(act, es, mem0, (i + 1) as nat) == o.event.m1
        }),
{
    lemma_ran(r, pick);
    let es = ran(r, pick);
    assert(es.contains(es[i]));
    let m = mem_after(act, es, mem0, i as nat);
    assert(serial_device_trace(r, pick, act, mem0).ops[i] == act(es[i], m));
}

/// What runs, and in what order.
pub proof fn lemma_ran(r: Run, pick: spec_fn(EventRef) -> bool)
    ensures
        rising(ran(r, pick)),
        forall|e: EventRef| #[trigger]
            ran(r, pick).contains(e) <==> pick(e) && in_range(r.invocations, e),
{
    let es = run_events(r.invocations, r.invocations.len());
    lemma_run_events(r.invocations, r.invocations.len());
    lemma_picked(es, pick, es.len());
    assert forall|e: EventRef| #[trigger]
        ran(r, pick).contains(e) <==> pick(e) && in_range(r.invocations, e) by {
        if pick(e) && in_range(r.invocations, e) {
            assert(es.contains(e));
            let i = choose|i: int| 0 <= i < es.len() && es[i] == e;
            assert(es[i] == e);
        }
        if ran(r, pick).contains(e) {
            let i = choose|i: int| 0 <= i < es.len() && #[trigger] es[i] == e;
            assert(es.contains(e));
        }
    }
}

/// An event that has a place in a rising order before another one is the earlier.
pub proof fn lemma_places(es: Seq<EventRef>, i: int, j: int)
    requires
        rising(es) && 0 <= i < es.len() && 0 <= j < es.len(),
        ref_lt(es[i], es[j]),
    ensures
        i < j,
{
    if j < i {
        assert(ref_lt(es[j], es[i]));
    }
}

/// **1. The orders.** One serial run keeps every wait of every log: streams, graphs' edges, device
/// waits, and what the host saw.
pub proof fn lemma_serial_orders(
    d: Deployment,
    r: Run,
    pick: spec_fn(EventRef) -> bool,
    act: Act,
    mem0: Mem,
)
    requires
        fences_forward(r),
        closed(r, pick),
        forall|e: EventRef| #[trigger] pick(e) ==> in_range(r.invocations, e),
        whole_ops(r, act),
    ensures
        orders_hold(serial_run(r, pick, act, mem0)),
{
    let (es, s) = (ran(r, pick), serial_run(r, pick, act, mem0));
    lemma_ran(r, pick);
    let ops = s.trace.ops;
    assert forall|i: int, i2: int, x: DeviceId, y: DeviceId|
        0 <= i < ops.len() && 0 <= i2 < ops.len() && #[trigger] waits_for(
            s.logs,
            (op_ref(ops[i]), x),
            (op_ref(ops[i2]), y),
        ) implies i < i2 && !ops[i].unfinished.contains(x) by {
        lemma_op(r, pick, act, mem0, i);
        lemma_op(r, pick, act, mem0, i2);
        lemma_forward(r, es[i], x, es[i2], y);
        lemma_places(es, i, i2);
    }
    assert forall|i2: int, a: EventRef, x: DeviceId, y: DeviceId|
        0 <= i2 < ops.len() && #[trigger] waits_for(
            s.logs,
            (a, x),
            (op_ref(ops[i2]), y),
        ) implies exists|i: int|
        0 <= i < i2 && #[trigger] op_ref(ops[i]) == a && !ops[i].unfinished.contains(x) by {
        lemma_op(r, pick, act, mem0, i2);
        assert(pick(a));
        assert(es.contains(a));
        let i = choose|i: int| 0 <= i < es.len() && es[i] == a;
        lemma_op(r, pick, act, mem0, i);
        lemma_forward(r, a, x, es[i2], y);
        lemma_places(es, i, i2);
        assert(op_ref(ops[i]) == a);
    }
}

/// **2. The memory.** The ops run back to back from the first memory, each changing it only at its
/// stores.
pub proof fn lemma_serial_memory(
    d: Deployment,
    r: Run,
    pick: spec_fn(EventRef) -> bool,
    act: Act,
    mem0: Mem,
)
    requires
        whole_ops(r, act),
    ensures
        back_to_back(d, serial_run(r, pick, act, mem0)),
        unfinished_in_parts(d, serial_run(r, pick, act, mem0)),
        device_trace_wf(serial_device_trace(r, pick, act, mem0)),
{
    let (es, s) = (ran(r, pick), serial_run(r, pick, act, mem0));
    let ops = s.trace.ops;
    reveal(back_to_back);
    reveal(unfinished_in_parts);
    if ops.len() > 0 {
        lemma_op(r, pick, act, mem0, 0);
    }
    assert forall|i: int| 0 <= i < ops.len() - 1 implies #[trigger] ops[i].event.m1 == ops[i
        + 1].event.m0 by {
        lemma_op(r, pick, act, mem0, i);
        lemma_op(r, pick, act, mem0, i + 1);
    }
    assert forall|i: int| 0 <= i < ops.len() implies same_outside(
        #[trigger] ops[i].event.m0,
        ops[i].event.m1,
        ops[i].event.stores,
    ) by {
        lemma_op(r, pick, act, mem0, i);
    }
    assert forall|i: int| 0 <= i < ops.len() implies (#[trigger] ops[i]).unfinished.subset_of(
        parts(d, s, op_ref(ops[i])),
    ) by {
        lemma_op(r, pick, act, mem0, i);
    }
}

/// **The two rows hold of the serial run**, and not for want of their conditions: `orders_hold` and
/// `back_to_back` are shown without them.
pub proof fn theorem_serial(
    d: Deployment,
    r: Run,
    pick: spec_fn(EventRef) -> bool,
    act: Act,
    mem0: Mem,
)
    requires
        fences_forward(r),
        closed(r, pick),
        forall|e: EventRef| #[trigger] pick(e) ==> in_range(r.invocations, e),
        whole_ops(r, act),
    ensures
        ({
            let s = serial_run(r, pick, act, mem0);
            &&& device_respects_waits(d, s) && device_trace_wf_ok(d, s)
            &&& orders_hold(s) && back_to_back(d, s) && ops_name_events(
                s,
            )
            // It leaves out no event of the set, and has no other.
            &&& forall|e: EventRef| #[trigger] pick(e) <==> op_present(s, e)
        }),
{
    let (es, s) = (ran(r, pick), serial_run(r, pick, act, mem0));
    let ops = s.trace.ops;
    lemma_ran(r, pick);
    lemma_serial_orders(d, r, pick, act, mem0);
    lemma_serial_memory(d, r, pick, act, mem0);
    assert forall|i: int, i2: int, x: DeviceId, y: DeviceId|
        0 <= i < ops.len() && 0 <= i2 < ops.len() && #[trigger] device_order_wait(
            s.logs,
            (op_ref(ops[i]), x),
            (op_ref(ops[i2]), y),
        ) implies i < i2 && !ops[i].unfinished.contains(x) by {
        lemma_device_wait(s, (op_ref(ops[i]), x), (op_ref(ops[i2]), y));
    }
    assert(device_waits_ran(d, s)) by {
        reveal(device_waits_ran);
        assert forall|i2: int, e: EventRef, x: DeviceId, y: DeviceId|
            0 <= i2 < ops.len() && !is_host(d.devices, x) && !is_host(d.devices, y)
                && #[trigger] device_order_wait(
                s.logs,
                (e, x),
                (op_ref(ops[i2]), y),
            ) implies exists|i: int|
            0 <= i < i2 && #[trigger] op_ref(ops[i]) == e && !ops[i].unfinished.contains(x) by {
            lemma_device_wait(s, (e, x), (op_ref(ops[i2]), y));
        }
    }
    assert(ops_name_events(s)) by {
        reveal(ops_name_events);
        assert forall|i: int| #![trigger ops[i]] 0 <= i < ops.len() implies in_range(
            r.invocations,
            op_ref(ops[i]),
        ) && ops[i].plan == r.invocations[ops[i].step as int].plan by {
            lemma_op(r, pick, act, mem0, i);
        }
        assert forall|i: int, i2: int| 0 <= i < i2 < ops.len() implies (#[trigger] ops[i]).step != (
        #[trigger] ops[i2]).step || ops[i].unit != ops[i2].unit || ops[i].local
            != ops[i2].local by {
            lemma_op(r, pick, act, mem0, i);
            lemma_op(r, pick, act, mem0, i2);
            assert(ref_lt(es[i], es[i2]));
        }
    }
    assert forall|e: EventRef| #[trigger] pick(e) <==> op_present(s, e) by {
        reveal(op_present);
        if pick(e) {
            assert(es.contains(e));
            let i = choose|i: int| 0 <= i < es.len() && es[i] == e;
            lemma_op(r, pick, act, mem0, i);
            assert(op_ref(ops[i]) == e);
        }
        if op_present(s, e) {
            let i = choose|i: int| 0 <= i < ops.len() && #[trigger] op_ref(ops[i]) == e;
            lemma_op(r, pick, act, mem0, i);
        }
    }
}

/// A wait on the device alone is a wait.
pub proof fn lemma_device_wait(r: Run, a: Part, b: Part)
    requires
        device_order_wait(r.logs, a, b),
    ensures
        waits_for(r.logs, a, b),
{
    reveal(waits_for);
    reveal(wait_kind);
}

// ---------------------------------------------------------------- The two sets
/// Some part of the event was handed over: "each submitted event".
pub closed spec fn any_part(r: Run) -> spec_fn(EventRef) -> bool {
    |e: EventRef| exists|x: DeviceId| #[trigger] part_logged(r.logs, (e, x))
}

/// The event has a part, and every part of it was handed over.
pub closed spec fn all_parts(d: Deployment, r: Run, e: EventRef) -> bool {
    let whole = forall|x: DeviceId| #[trigger]
        parts(d, r, e).contains(x) ==> part_logged(r.logs, (e, x));
    &&& is_event(d, r, e) && exists|x: DeviceId| #[trigger] parts(d, r, e).contains(x)
    &&& whole
}

/// Every event of `s` has all parts handed over, and `s` has all that it waits for.
pub closed spec fn event_set_complete(d: Deployment, r: Run, s: ISet<EventRef>) -> bool {
    &&& forall|e: EventRef| #[trigger] s.contains(e) ==> all_parts(d, r, e)
    &&& forall|a: EventRef, x: DeviceId, e: EventRef, y: DeviceId| #[trigger]
        waits_for(r.logs, (a, x), (e, y)) && s.contains(e) ==> s.contains(a)
}

/// Every part of the event was handed over, and so of all that it waits for, step by step back.
pub closed spec fn can_run(d: Deployment, r: Run) -> spec_fn(EventRef) -> bool {
    |e: EventRef| exists|s: ISet<EventRef>| #[trigger] s.contains(e) && event_set_complete(d, r, s)
}

/// An entry of a device's log with the event: its part there was handed over.
pub proof fn lemma_is_logged(logs: IMap<DeviceId, SubmitLog>, x: DeviceId, n: int, e: EventRef)
    requires
        logged(logs, x, n, e),
    ensures
        part_logged(logs, (e, x)),
{
    reveal(part_logged);
    let p = (e, x);
    assert(logged(logs, p.1, n, p.0));
}

/// What a wait names was handed over somewhere.
pub proof fn lemma_waited_logged(d: Deployment, r: Run, a: Part, b: Part)
    requires
        waits_named(d, r) && logs_ordered(r),
        waits_for(r.logs, a, b),
    ensures
        exists|z: DeviceId| #[trigger] part_logged(r.logs, (a.0, z)),
{
    reveal(part_logged);
    reveal(waits_for);
    reveal(wait_kind);
    if device_order_wait(r.logs, a, b) {
        let n = lemma_wait_logged(d, r, a, b);
        assert(part_logged(r.logs, (a.0, a.1)));
    } else {
        reveal(host_seen_wait);
        let n = choose|n: int| #[trigger]
            logged(r.logs, b.1, n, b.0) && (entry_waits(r.logs[b.1][n]).contains(
                Wait::HostObserved(a.0, a.1),
            ) || exists|n0: int|
                0 <= n0 < n && #[trigger] entry_saw(r.logs[b.1][n0]).contains(a.0));
        if entry_waits(r.logs[b.1][n]).contains(Wait::HostObserved(a.0, a.1)) {
            reveal(waits_named);
            let w = Wait::HostObserved(a.0, a.1);
            assert(entry_waits(r.logs[b.1][n]).contains(w));
            let n0 = choose|n0: int| #[trigger] logged(r.logs, wait_dev(w), n0, wait_ref(w));
            assert(logged(r.logs, a.1, n0, a.0));
            assert(part_logged(r.logs, (a.0, a.1)));
        } else {
            reveal(logs_ordered);
            let n0 = choose|n0: int|
                0 <= n0 < n && #[trigger] entry_saw(r.logs[b.1][n0]).contains(a.0);
            let (dev, e) = (b.1, a.0);
            assert(r.logs.contains_key(dev) && 0 <= n0 < r.logs[dev].len() && entry_saw(
                r.logs[dev][n0],
            ).contains(e));
            assert(exists|z: DeviceId, n2: int| #[trigger] logged(r.logs, z, n2, e));
            let (z, n2) = choose|z: DeviceId, n2: int| #[trigger] logged(r.logs, z, n2, e);
            lemma_is_logged(r.logs, z, n2, a.0);
        }
    }
}

/// **So is what can run**: the set that shows one event shows all that it waits for.
pub proof fn lemma_can_run_closed(d: Deployment, r: Run)
    ensures
        closed(r, can_run(d, r)),
        forall|e: EventRef| #[trigger]
            can_run(d, r)(e) ==> in_range(r.invocations, e) && all_parts(d, r, e),
{
    assert forall|a: EventRef, x: DeviceId, e: EventRef, y: DeviceId| #[trigger]
        waits_for(r.logs, (a, x), (e, y)) && can_run(d, r)(e) implies can_run(d, r)(a) by {
        let s = choose|s: ISet<EventRef>| #[trigger] s.contains(e) && event_set_complete(d, r, s);
        assert(s.contains(a));
    }
}

/// **3. Nothing is left out where nothing is half handed over**: if each event with a part handed
/// over up to `last` has them all, every such event can run. `last`: any event; a session's records
/// before a failed one, or all of them.
pub proof fn lemma_all_can_run(d: Deployment, r: Run, upto: spec_fn(EventRef) -> bool)
    requires
        log_rules(d, r),
        // Earlier than an event that is asked about is asked about too.
        forall|a: EventRef, e: EventRef| #[trigger] ref_lt(a, e) && upto(e) ==> upto(a),
        forall|e: EventRef| #[trigger] upto(e) && any_part(r)(e) ==> all_parts(d, r, e),
    ensures
        forall|e: EventRef| #[trigger] upto(e) && any_part(r)(e) ==> can_run(d, r)(e),
{
    let s = ISet::new(|e: EventRef| upto(e) && any_part(r)(e));
    assert forall|a: EventRef, x: DeviceId, e: EventRef, y: DeviceId| #[trigger]
        waits_for(r.logs, (a, x), (e, y)) && s.contains(e) implies s.contains(a) by {
        lemma_forward(r, a, x, e, y);
        lemma_waited_logged(d, r, (a, x), (e, y));
    }
    assert(event_set_complete(d, r, s));
    assert forall|e: EventRef| #[trigger] upto(e) && any_part(r)(e) implies can_run(d, r)(e) by {
        assert(s.contains(e));
    }
}

// ---------------------------------------------------------------- Half a collective
/// **Where half a collective was handed over, nothing after it runs.** Event `e` has a part on `y`
/// that was handed to nobody, and `e2` waits for `e`. Then no run of these logs, serial or not, in
/// which each part of an op was handed over and what an op waits for ran first, has an op of `e2`.
/// So the serial run of "each submitted event" is no run that a machine can make there, though both
/// rows hold of it.
pub proof fn lemma_half_stops(
    d: Deployment,
    r: Run,
    e: EventRef,
    x: DeviceId,
    y: DeviceId,
    e2: EventRef,
    z: DeviceId,
)
    requires
        parts(d, r, e).contains(y) && !part_logged(r.logs, (e, y)),
        waits_for(r.logs, (e, x), (e2, z)),
        orders_hold(r),
        forall|i: int, w: DeviceId|
            0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(w)
                ==> part_logged(r.logs, (op_ref(r.trace.ops[i]), w)),
    ensures
        !op_present(r, e2) && !op_present(r, e),
{
    reveal(op_present);
    if op_present(r, e) {
        let i = choose|i: int| 0 <= i < r.trace.ops.len() && #[trigger] op_ref(r.trace.ops[i]) == e;
        assert(parts(d, r, op_ref(r.trace.ops[i])).contains(y));
    }
    if op_present(r, e2) {
        let i2 = choose|i2: int|
            0 <= i2 < r.trace.ops.len() && #[trigger] op_ref(r.trace.ops[i2]) == e2;
        assert(waits_for(r.logs, (e, x), (op_ref(r.trace.ops[i2]), z)));
        let i = choose|i: int|
            0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
                && !r.trace.ops[i].unfinished.contains(x);
        assert(parts(d, r, op_ref(r.trace.ops[i])).contains(y));
    }
}

// ---------------------------------------------------------------- The answer
/// **Every run's logs that keep the rules have a serial run of all that can run, and both rows hold
/// of it.** Beside that: each part of each op was handed over.
pub proof fn theorem_serial_run(d: Deployment, r: Run, act: Act, mem0: Mem)
    requires
        log_rules(d, r) && whole_ops(r, act),
    ensures
        ({
            let s = serial_run(r, can_run(d, r), act, mem0);
            &&& device_respects_waits(d, s) && device_trace_wf_ok(d, s) && orders_hold(s)
                && back_to_back(d, s) && ops_name_events(s)
            &&& forall|e: EventRef| #[trigger] can_run(d, r)(e) <==> op_present(s, e)
            &&& forall|e: EventRef, w: DeviceId|
                op_present(s, e) && #[trigger] parts(d, s, e).contains(w) ==> part_logged(
                    s.logs,
                    (e, w),
                )
        }),
{
    lemma_can_run_closed(d, r);
    theorem_serial(d, r, can_run(d, r), act, mem0);
    let s = serial_run(r, can_run(d, r), act, mem0);
    assert forall|e: EventRef, w: DeviceId|
        op_present(s, e) && #[trigger] parts(d, s, e).contains(w) implies part_logged(
        s.logs,
        (e, w),
    ) by {
        assert(can_run(d, r)(e));
        assert(parts(d, r, e).contains(w));
    }
}

// ---------------------------------------------------------------- For a session
/// Two runs with one list of records, as far as their shape goes, and one set of logs. What the
/// records' memory holds may differ: a session's records are written over a trace, so another trace
/// gives them other memory.
pub closed spec fn alike(r: Run, s: Run) -> bool {
    &&& s.logs == r.logs && s.invocations.len() == r.invocations.len()
    &&& forall|k: int|
        #![trigger s.invocations[k]]
        0 <= k < r.invocations.len() ==> s.invocations[k].plan == r.invocations[k].plan
            && s.invocations[k].units.len() == r.invocations[k].units.len()
    &&& forall|k: int, u: int|
        #![trigger s.invocations[k].units[u]]
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len()
            ==> s.invocations[k].units[u].events.len() == r.invocations[k].units[u].events.len()
}

/// **The trace runs what the logs hold, once each** (`device_trace_logged`, a third row).
pub proof fn lemma_serial_logged(d: Deployment, r: Run, s: Run)
    requires
        ops_name_events(s) && s.logs == r.logs,
        forall|e: EventRef| #[trigger] can_run(d, r)(e) <==> op_present(s, e),
    ensures
        device_trace_logged(d, s),
{
    lemma_can_run_closed(d, r);
    reveal(device_trace_logged);
    reveal(ops_name_events);
    assert forall|i: int| 0 <= i < s.trace.ops.len() implies #[trigger] op_logged(s, i) by {
        let e = op_ref(s.trace.ops[i]);
        assert(op_present(s, e)) by {
            reveal(op_present);
        }
        assert(can_run(d, r)(e));
        let x = choose|x: DeviceId| #[trigger] parts(d, r, e).contains(x);
        assert(part_logged(r.logs, (e, x)));
        reveal(part_logged);
        reveal(op_logged);
        let n = choose|n: int| #[trigger] logged(r.logs, x, n, e);
        assert(logged(s.logs, x, n, op_ref(s.trace.ops[i])));
    }
}

/// **The same of any run over that trace whose records have the same shape.** `r` gives the logs
/// and the shape, `s` is the run over the serial trace. In a session: `r` any run of it, `s` the
/// one that `lemma_run_over` makes of the trace.
pub proof fn theorem_over_device_trace(d: Deployment, r: Run, s: Run, act: Act, mem0: Mem)
    requires
        log_rules(d, r) && whole_ops(r, act),
        alike(r, s) && s.trace == serial_device_trace(r, can_run(d, r), act, mem0),
    ensures
        device_respects_waits(d, s) && device_trace_wf_ok(d, s) && orders_hold(s) && back_to_back(
            d,
            s,
        ) && ops_name_events(s) && device_trace_logged(d, s),
        forall|e: EventRef| #[trigger] can_run(d, r)(e) <==> op_present(s, e),
        forall|e: EventRef, w: DeviceId|
            op_present(s, e) && #[trigger] parts(d, s, e).contains(w) ==> part_logged(
                s.logs,
                (e, w),
            ),
{
    theorem_serial_run(d, r, act, mem0);
    let t = serial_run(r, can_run(d, r), act, mem0);
    lemma_can_run_closed(d, r);
    assert(s.trace == t.trace && s.logs == t.logs);
    assert(orders_hold(s));
    assert(back_to_back(d, s)) by {
        reveal(back_to_back);
    }
    assert(unfinished_in_parts(d, s)) by {
        reveal(unfinished_in_parts);
        assert forall|i: int| 0 <= i < s.trace.ops.len() implies (
        #[trigger] s.trace.ops[i]).unfinished.subset_of(parts(d, s, op_ref(s.trace.ops[i]))) by {
            lemma_op(r, can_run(d, r), act, mem0, i);
        }
    }
    assert forall|e: EventRef| #[trigger] op_present(s, e) == op_present(t, e) by {
        reveal(op_present);
    }
    assert(ops_name_events(s)) by {
        reveal(ops_name_events);
        assert forall|i: int|
            #![trigger s.trace.ops[i]]
            0 <= i < s.trace.ops.len() implies in_range(s.invocations, op_ref(s.trace.ops[i]))
            && s.trace.ops[i].plan == s.invocations[s.trace.ops[i].step as int].plan by {
            assert(t.trace.ops[i] == s.trace.ops[i]);
        }
    }
    assert(device_respects_waits(d, s)) by {
        assert forall|i: int, i2: int, x: DeviceId, y: DeviceId|
            0 <= i < s.trace.ops.len() && 0 <= i2 < s.trace.ops.len()
                && #[trigger] device_order_wait(
                s.logs,
                (op_ref(s.trace.ops[i]), x),
                (op_ref(s.trace.ops[i2]), y),
            ) implies i < i2 && !s.trace.ops[i].unfinished.contains(x) by {
            lemma_device_wait(s, (op_ref(s.trace.ops[i]), x), (op_ref(s.trace.ops[i2]), y));
        }
        reveal(device_waits_ran);
        assert forall|i2: int, e: EventRef, x: DeviceId, y: DeviceId|
            0 <= i2 < s.trace.ops.len() && !is_host(d.devices, x) && !is_host(d.devices, y)
                && #[trigger] device_order_wait(
                s.logs,
                (e, x),
                (op_ref(s.trace.ops[i2]), y),
            ) implies exists|i: int|
            0 <= i < i2 && #[trigger] op_ref(s.trace.ops[i]) == e
                && !s.trace.ops[i].unfinished.contains(x) by {
            lemma_device_wait(s, (e, x), (op_ref(s.trace.ops[i2]), y));
        }
    }
    assert forall|e: EventRef, w: DeviceId|
        op_present(s, e) && #[trigger] parts(d, s, e).contains(w) implies part_logged(
        s.logs,
        (e, w),
    ) by {
        assert(can_run(d, r)(e));
        assert(parts(d, r, e).contains(w));
    }
    lemma_serial_logged(d, r, s);
}

// ---------------------------------------------------------------- What a log's entry names
/// A logged part is one of its event's.
pub proof fn lemma_logged_part(d: Deployment, r: Run, x: DeviceId, n: int, e: EventRef)
    requires
        submitted_launches_ok(d, r),
        logged(r.logs, x, n, e),
    ensures
        parts(d, r, e).contains(x),
{
    reveal(entry_has);
    match r.logs[x][n] {
        Submission::Op { at, .. } => {},
        Submission::Replay { launches: at, .. } => {
            let j = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == e;
            assert(event_of(d, r, at[j].0).launches[at[j].1 as int].device == x);
        },
        Submission::Saw { .. } => {},
    }
}

// ---------------------------------------------------------------- The session's own logs
/// **What the invariant and verified startup give of a run's logs**: their rules, whose logs they
/// are, and the shape of the records. No row about what a device or the host did is in the
/// `requires`, and no line about the logs.
#[verifier::opaque]
pub(crate) closed spec fn session_logs<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    r: Run,
) -> bool {
    &&& log_rules(d, r) && h.sides.logs_are(r.logs) && steps_written(d, r)
    &&& r.invocations.len() == h.lists.2.len()
    &&& forall|q: int|
        0 <= q < h.lists.2.len() ==> (#[trigger] r.invocations[q]).plan == h.lists.2[q].plan
}

proof fn lemma_session_logs<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
)
    requires
        session_runs(h, pe, d, r),
        record_physical_facts(h, d, r),
    ensures
        session_logs(h, d, r),
{
    lemma_session_runs(h, pe, d, r);
    lemma_holds_run(&h.sides, &h.steps, d, r);
    lemma_session_logs_ordered(&h.sides, &h.steps, d, r);
    lemma_session_fences_forward(&h.sides, &h.steps, d, r);
    assert(submitted_launches_ok(d, r)) by {
        reveal(record_physical_facts);
    }
    lemma_waits_named(d, r);
    reveal(session_logs);
}

/// Two runs of one session: the same logs, and records of the same shape.
proof fn lemma_alike<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    r: Run,
    s: Run,
)
    requires
        session_logs(h, d, r) && session_logs(h, d, s),
    ensures
        alike(r, s),
{
    reveal(session_logs);
    lemma_steps_shape(d, r);
    lemma_steps_shape(d, s);
    assert(s.logs =~= r.logs) by {
        reveal(Sides::logs_are);
    }
    assert forall|k: int|
        #![trigger s.invocations[k]]
        0 <= k < r.invocations.len() implies s.invocations[k].plan == r.invocations[k].plan
        && s.invocations[k].units.len() == r.invocations[k].units.len() by {
        assert(invocation_shape_ok(d, r.invocations[k]) && invocation_shape_ok(
            d,
            s.invocations[k],
        ));
    }
    assert forall|k: int, u: int|
        #![trigger s.invocations[k].units[u]]
        0 <= k < r.invocations.len() && 0 <= u
            < r.invocations[k].units.len() implies s.invocations[k].units[u].events.len()
        == r.invocations[k].units[u].events.len() by {
        assert(invocation_shape_ok(d, r.invocations[k]) && invocation_shape_ok(
            d,
            s.invocations[k],
        ));
        assert(r.invocations[k].units[u].events.len() == contract_of(
            d,
            r.invocations[k].plan,
            u,
        ).events.len());
    }
}

// ---------------------------------------------------------------- Nothing is left out
/// An event with a part on a host has that part alone.
proof fn lemma_host_event_one_part(d: Deployment, r: Run, e: EventRef, x: DeviceId, w: DeviceId)
    requires
        host_units_launch_once(d) && is_event(d, r, e),
        parts(d, r, e).contains(x) && parts(d, r, e).contains(w),
        is_host(d.devices, w),
    ensures
        x == w,
{
    let (q, u, j) = (r.invocations[e.step as int].plan, e.unit as int, e.local as int);
    let c = contract_of(d, q, u);
    assert(plan_event(d, q, u, j));
    assert(unit_host_built(d, q, u)) by {
        let l = choose|l: int|
            0 <= l < c.events[j].launches.len() && (#[trigger] c.events[j].launches[l]).device == w;
        assert(is_host(d.devices, c.events[j].launches[l].device));
    }
    assert(c.events[j].launches.len() == 1) by {
        reveal(host_units_launch_once);
    }
}

/// A part on a GPU of an event of a listed record whose events were all placed is in that GPU's
/// log.
proof fn lemma_gpu_part_logged<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    e: EventRef,
    w: DeviceId,
)
    requires
        plans_accepted(h.opened.1.raw, pe),
        session_runs(h, pe, d, r) && session_logs(h, d, r),
        is_event(d, r, e) && parts(d, r, e).contains(w) && !is_host(d.devices, w),
        e.step + 1 < r.invocations.len() || last_record_placed(h.lists.0),
    ensures
        part_logged(r.logs, (e, w)),
{
    let (s, l, xs, k) = (h.sides, h.lists, exits_of(h.opened.0), e.step as int);
    lemma_session_runs(h, pe, d, r);
    reveal(plans_accepted);
    lemma_planned_cover(d, s, h.host, h.opened.0, (l.0, l.2));
    lemma_exits_on_hosts::<B, K>(h.opened.0, h.opened.1, h.host.0);
    assert(steps_written(d, r) && s.logs_are(r.logs)) by {
        reveal(session_logs);
    }
    lemma_listed_steps(d, r, l.2);
    assert(l.0.len() == l.2.len() && submissions_numbered(l.0) && submissions_logged(s, l.0)
        && all_but_last_placed(l.0)) by {
        reveal(listed);
        reveal(subs_fit);
    }
    let plan = r.invocations[k].plan;
    assert(!read_of(xs(plan as int), e.unit as int)) by {
        reveal(exit_reads_on_hosts);
        assert(launched_on(contract_of(d, plan, e.unit as int).events[e.local as int], w));
    }
    let i = lemma_part_listed(d, r, s, xs, (l.0, l.2), e, w);
    let x = l.0[k];
    assert(x.placed.len() == x.ws.len()) by {
        reveal(all_but_last_placed);
    }
    assert(x.k == k) by {
        reveal(submissions_numbered);
    }
    lemma_submission_logged(s, l.0, k, i);
    let (owner, n) = (x.ws[i].owner, x.placed[i].1 as int);
    lemma_owner_log(s, owner, r.logs);
    assert(logged(r.logs, w, n, e));
    lemma_is_logged(r.logs, w, n, e);
}

/// **Nothing is half handed over**, but in a last record whose hand-over failed: an event with one
/// part in a log has them all there.
proof fn lemma_whole_events<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    e: EventRef,
)
    requires
        plans_accepted(h.opened.1.raw, pe),
        session_runs(h, pe, d, r) && session_logs(h, d, r),
        any_part(r)(e),
        e.step + 1 < r.invocations.len() || last_record_placed(h.lists.0),
    ensures
        all_parts(d, r, e),
{
    let x = choose|x: DeviceId| #[trigger] part_logged(r.logs, (e, x));
    let n = choose|n: int| #[trigger] logged(r.logs, x, n, e);
    assert(logged(r.logs, x, n, e)) by {
        reveal(part_logged);
    }
    assert(submitted_launches_ok(d, r)) by {
        reveal(session_logs);
    }
    assert(host_units_launch_once(d)) by {
        lemma_session_runs(h, pe, d, r);
        reveal(plans_accepted);
    }
    lemma_logged_event(d, r, x, n, e);
    lemma_logged_part(d, r, x, n, e);
    assert forall|w: DeviceId| #[trigger] parts(d, r, e).contains(w) implies part_logged(
        r.logs,
        (e, w),
    ) by {
        if is_host(d.devices, w) {
            lemma_host_event_one_part(d, r, e, x, w);
        } else {
            lemma_gpu_part_logged(h, pe, d, r, e, w);
        }
    }
}

} // verus!
