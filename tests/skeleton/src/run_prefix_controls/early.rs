//! An early part that nothing orders: refused where it writes a page that is read, allowed where it
//! writes elsewhere.
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::early_part_conflict::{
    lemma_early_joined, lemma_unordered_early_write_refused,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use crate::control_fixture::*;
#[cfg(verus_keep_ghost)]
use crate::submit_controls::*;
#[cfg(verus_keep_ghost)]
use crate::submit_order_controls::*;
#[cfg(verus_keep_ghost)]
use super::{
    cut_args, cut_base, cut_contract, cut_deployment, cut_launches, cut_run, early_elsewhere_run,
    early_run, lemma_cut_args, lemma_cut_buffer, lemma_cut_order_meet, lemma_cut_units,
    lemma_cut_view, lemma_one_step,
};
use vstd::prelude::*;

verus! {

/// What the two logs hold, and the two all-reduces.
pub(super) proof fn lemma_early_logs(s: nat, event: EventExecution)
    ensures
        ({
            let (d, r) = (cut_deployment(), early_run(s, event));
            &&& forall|x: DeviceId, n: int, e: EventRef| #[trigger]
                logged(r.logs, x, n, e) <==> (x == dev(1) && 0 <= n < 2 && e == at(n as nat, 0))
                    || (x == dev(2) && n == 0 && e == at(0, 0))
            &&& forall|k: nat|
                k < 2 ==> is_event(d, r, #[trigger] at(k, 0)) && event_of(d, r, at(k, 0))
                    == cut_contract(0).events[0]
            &&& args_ok(d, 0, cut_args())
        }),
{
    reveal(entry_has);
    let (d, r) = (cut_deployment(), early_run(s, event));
    lemma_cut_units();
    lemma_cut_args(ISet::empty(), event);
    assert(cut_run(ISet::empty(), event).invocations[0].args == cut_args());
    assert forall|k: nat| k < 2 implies is_event(d, r, #[trigger] at(k, 0)) && event_of(
        d,
        r,
        at(k, 0),
    ) == cut_contract(0).events[0] by {
        assert(r.invocations[k as int].units[0].events.len() == 1);
        assert(contract_of(d, 0, 0) == cut_contract(0));
    }
}

/// The early part and record 0's part on GPU 1 need an order, and the early one waits for the other
/// exactly when both are on one stream; on two streams no path joins them either way. Record 0's
/// part on GPU 2 shares no memory with it.
pub(super) proof fn lemma_early_meet(s: nat, event: EventExecution, y: DeviceId)
    ensures
        ({
            let (d, r, a, b) = (
                cut_deployment(),
                early_run(s, event),
                (at(0, 0), y),
                (at(1, 0), dev(1)),
            );
            &&& order_meet(d, r, a, b) <==> y == dev(1)
            &&& y == dev(1) ==> (part_path(r.logs, a, b) <==> s == 0)
            &&& y == dev(1) && s != 0 ==> !part_path(r.logs, b, a)
        }),
{
    lemma_early_logs(s, event);
    let (d, r, a, b) = (cut_deployment(), early_run(s, event), (at(0, 0), y), (at(1, 0), dev(1)));
    assert(!is_host(d.devices, dev(1)));
    assert(order_meet(d, r, a, b) <==> y == dev(1)) by {
        if order_meet(d, r, a, b) {
            lemma_cut_order_meet(r, a, b);
        }
        reveal(order_meet);
        let ls = cut_launches(0);
        assert(event_of(d, r, a.0).launches == ls && event_of(d, r, b.0).launches == ls);
        assert(ls.len() == 2 && ls[0].peer is None && ls[1].peer is None);
        assert(touches(d, r, a.0, y) =~= only(y));
        assert(touches(d, r, b.0, dev(1)) =~= only(dev(1)));
        assert(touches(d, r, b.0, dev(1)).contains(dev(1)));
        assert(is_host(d.devices, y) ==> y != dev(1));
    }
    if y == dev(1) {
        if s == 0 {
            lemma_same_stream(r.logs, a, b, 0, 1);
            lemma_one_step(r.logs, a, b);
        } else {
            assert forall|x: (EventRef, DeviceId), z: (EventRef, DeviceId)|
                !#[trigger] waits_for(r.logs, x, z) by {
                reveal(waits_for);
                reveal(wait_kind);
                reveal(stream_wait);
                reveal(captured_wait);
                reveal(device_wait);
                reveal(host_seen_wait);
                assert(!stream_wait(r.logs, x, z) && !captured_wait(r.logs, x, z) && !device_wait(
                    r.logs,
                    x,
                    z,
                ) && !host_seen_wait(r.logs, x, z));
            }
            lemma_no_path_without_waits(r.logs, a, b);
            lemma_no_path_without_waits(r.logs, b, a);
        }
    }
}

/// An all-reduce at these arguments writes and reads the first byte of GPU 1's buffer.
pub(crate) proof fn lemma_cut_page(m: Mem)
    ensures
        view_write_bytes(m, cut_args(), cut_contract(0).events[0].writes[0]).contains(cut_base(0)),
        views_footprint(m, cut_args(), cut_contract(0).events[0].reads).contains(cut_base(0)),
{
    let (e, idle_event) = (
        cut_contract(0).events[0],
        EventExecution { m0: m, m1: m, loads: ISet::empty(), stores: ISet::empty() },
    );
    lemma_cut_args(ISet::empty(), idle_event);
    assert(cut_run(ISet::empty(), idle_event).invocations[0].args == cut_args());
    lemma_cut_view(cut_args(), m, 0, true);
    lemma_cut_view(cut_args(), m, 0, false);
    lemma_cut_buffer(cut_args(), 0);
    assert(e.reads[0] == ex_view(0, false) && e.writes[0] == ex_view(0, true));
    assert(view_footprint(m, cut_args(), e.reads[0]).contains(cut_base(0)));
}

/// An all-reduce event at these arguments writes the first byte of GPU 1's buffer.
pub(crate) proof fn lemma_writes_first_byte(d: Deployment, r: Run, e: EventRef)
    requires
        event_of(d, r, e) == cut_contract(0).events[0],
        r.invocations[e.step as int].args == cut_args(),
    ensures
        event_write_bytes(d, r, e).contains(cut_base(0)),
{
    let m = r.invocations[e.step as int].units[e.unit as int].events[e.local as int].m0;
    lemma_cut_page(m);
    reveal(event_write_bytes);
    assert(view_write_bytes(
        m,
        r.invocations[e.step as int].args,
        event_of(d, r, e).writes[0],
    ).contains(cut_base(0)));
}

/// A trace op that ran an all-reduce at these arguments reads the first byte of GPU 1's buffer.
pub(crate) proof fn lemma_consults_first_byte(d: Deployment, r: Run, i: int)
    requires
        contract_of(
            d,
            r.trace.ops[i].plan,
            r.trace.ops[i].unit as int,
        ).events[r.trace.ops[i].local as int] == cut_contract(0).events[0],
        r.invocations[r.trace.ops[i].step as int].args == cut_args(),
    ensures
        contract_consults(d, r, i).contains(cut_base(0)),
{
    let o = r.trace.ops[i];
    lemma_cut_page(o.event.m0);
    assert(views_footprint(
        o.event.m0,
        r.invocations[o.step as int].args,
        cut_contract(0).events[0].reads,
    ).contains(cut_base(0)));
}

/// Record 1's all-reduce will write the first byte of GPU 1's buffer, and record 0's reads it.
pub(super) proof fn lemma_early_writes(s: nat, event: EventExecution)
    ensures
        event_write_bytes(cut_deployment(), early_run(s, event), at(1, 0)).contains(cut_base(0)),
        contract_consults(cut_deployment(), early_run(s, event), 0).contains(cut_base(0)),
{
    lemma_cut_units();
    let (d, r) = (cut_deployment(), early_run(s, event));
    assert(contract_of(d, 0, 0) == cut_contract(0));
    assert(r.invocations[0].plan == 0 && r.invocations[1].plan == 0 && r.invocations[0].args
        == cut_args() && r.invocations[1].args == cut_args());
    lemma_writes_first_byte(d, r, at(1, 0));
    assert(r.trace.ops[0] == ran(0, event));
    lemma_consults_first_byte(d, r, 0);
}

/// Record 0's op is the trace's one, and both its part on GPU 1 and the early part are in the log.
pub(super) proof fn lemma_early_there(s: nat, event: EventExecution)
    ensures
        ({
            let (d, r) = (cut_deployment(), early_run(s, event));
            &&& r.trace.ops.len() == 1 && op_ref(r.trace.ops[0]) == at(0, 0) && r.trace.ops[0].step
                == 0
            &&& part_logged(r.logs, (at(0, 0), dev(1))) && part_logged(r.logs, (at(1, 0), dev(1)))
                && !op_present(r, at(1, 0))
            &&& forall|e: EventRef, x: DeviceId| #[trigger]
                part_logged(r.logs, (e, x)) && !op_present(r, e) ==> (e, x) == (at(1, 0), dev(1))
            &&& is_event(d, r, at(1, 0)) && runs_early(d, event_of(d, r, at(1, 0))) && parts(
                d,
                r,
                at(0, 0),
            ).contains(dev(1))
        }),
{
    lemma_early_logs(s, event);
    let (d, r) = (cut_deployment(), early_run(s, event));
    assert(op_ref(r.trace.ops[0]) == at(0, 0));
    assert(logged(r.logs, dev(1), 0, at(0, 0)) && logged(r.logs, dev(1), 1, at(1, 0)));
    lemma_part_logged(r.logs, (at(0, 0), dev(1)), 0);
    lemma_part_logged(r.logs, (at(1, 0), dev(1)), 1);
    assert(!op_present(r, at(1, 0)) && op_present(r, at(0, 0))) by {
        reveal(op_present);
    }
    assert forall|e: EventRef, x: DeviceId| #[trigger]
        part_logged(r.logs, (e, x)) && !op_present(r, e) implies (e, x) == (at(1, 0), dev(1)) by {
        reveal(part_logged);
    }
    assert(is_event(d, r, at(0, 0)) && is_event(d, r, at(1, 0)));
    assert(event_of(d, r, at(1, 0)).launches == cut_launches(0) && cut_launches(0).len() == 2);
    assert(event_of(d, r, at(0, 0)).launches[0].device == dev(1));
}

/// On one stream the early part waits for record 0's part on its GPU, the only one it meets.
pub(super) proof fn lemma_early_waits(event: EventExecution)
    ensures
        early_parts_apart(cut_deployment(), early_run(0, event)),
{
    let (d, r, e) = (cut_deployment(), early_run(0, event), (at(1, 0), dev(1)));
    lemma_early_there(0, event);
    assert forall|i: int, y: DeviceId|
        0 <= i < r.trace.ops.len() && #[trigger] order_meet(
            d,
            r,
            (op_ref(r.trace.ops[i]), y),
            e,
        ) implies part_path(r.logs, (op_ref(r.trace.ops[i]), y), e) by {
        assert(op_ref(r.trace.ops[i]) == at(0, 0));
        lemma_early_meet(0, event, y);
    }
    lemma_early_joined(d, r, e);
}

/// On two streams nothing joins the two parts, and the early one will write a byte that record 0's
/// op names.
pub(super) proof fn lemma_early_races(s: nat, event: EventExecution)
    requires
        s != 0,
    ensures
        !early_parts_apart(cut_deployment(), early_run(s, event)),
{
    lemma_early_there(s, event);
    lemma_early_meet(s, event, dev(1));
    lemma_early_writes(s, event);
    lemma_unordered_early_write_refused(
        cut_deployment(),
        early_run(s, event),
        (at(0, 0), dev(1)),
        (at(1, 0), dev(1)),
        0,
        cut_base(0),
    );
}

/// **A half-submitted all-reduce may not write what an earlier record still reads.** Record 0 reads
/// a page on GPU 1, and record 1's all-reduce, of which only GPU 1's part was handed over, writes
/// that page. With the wait (one stream) the run is accepted; without it (two streams: both parts
/// logged and no path either way), refused.
pub(super) proof fn control_early_part_writes_read_page(s: nat, event: EventExecution)
    ensures
        early_parts_apart(cut_deployment(), early_run(s, event)) <==> s == 0,
{
    if s == 0 {
        lemma_early_waits(event);
    } else {
        lemma_early_races(s, event);
    }
}

/// The all-reduce will write the page that the kernel read.
pub(super) proof fn lemma_elsewhere_bytes(event: EventExecution)
    requires
        event.loads.contains(cut_base(0)),
    ensures
        event_write_bytes(cut_deployment(), early_elsewhere_run(event), at(1, 0)).contains(
            cut_base(0),
        ),
        op_consults(cut_deployment(), early_elsewhere_run(event), 0).contains(cut_base(0)),
{
    let (d, r, r0, e) = (
        cut_deployment(),
        early_elsewhere_run(event),
        early_run(0, event),
        at(1, 0),
    );
    lemma_early_writes(0, event);
    assert(r.invocations == r0.invocations);
    assert(event_write_bytes(d, r, e) == event_write_bytes(d, r0, e)) by {
        reveal(event_write_bytes);
        assert(event_of(d, r, e) == event_of(d, r0, e));
        assert(event_write_bytes(d, r, e) =~= event_write_bytes(d, r0, e));
    }
    assert(r.trace.ops[0].event == event);
}

/// The trace has the kernel's op, and GPU 2's part of the all-reduce is the only part in a log that
/// is in no op.
pub(super) proof fn lemma_elsewhere_there(event: EventExecution)
    ensures
        ({
            let r = early_elsewhere_run(event);
            &&& r.trace.ops.len() == 1 && op_ref(r.trace.ops[0]) == at(0, 1)
            &&& forall|e: EventRef, x: DeviceId| #[trigger]
                part_logged(r.logs, (e, x)) && !op_present(r, e) ==> (e, x) == (at(1, 0), dev(2))
        }),
{
    let r = early_elsewhere_run(event);
    assert(op_ref(r.trace.ops[0]) == at(0, 1));
    assert(op_present(r, at(0, 1))) by {
        reveal(op_present);
    }
    assert forall|x: DeviceId, n: int, e: EventRef| #[trigger] logged(r.logs, x, n, e) implies (x
        == dev(1) && e == at(0, 1)) || (x == dev(2) && e == at(1, 0)) by {
        reveal(entry_has);
    }
    reveal(part_logged);
}

/// The kernel has its part on GPU 1 alone, and that part does not meet GPU 2's part of the
/// all-reduce.
pub(super) proof fn lemma_elsewhere_unmet(event: EventExecution)
    ensures
        ({
            let (d, r) = (cut_deployment(), early_elsewhere_run(event));
            &&& parts(d, r, at(0, 1)) == only(dev(1))
            &&& !order_meet(d, r, (at(0, 1), dev(1)), (at(1, 0), dev(2)))
        }),
{
    let (d, r, a, e) = (cut_deployment(), early_elsewhere_run(event), at(0, 1), at(1, 0));
    lemma_cut_units();
    assert(event_of(d, r, a).launches == cut_launches(1) && event_of(d, r, e).launches
        == cut_launches(0)) by {
        assert(contract_of(d, 0, 1) == cut_contract(1) && contract_of(d, 0, 0) == cut_contract(0));
        assert(r.invocations[0].plan == 0 && r.invocations[1].plan == 0);
    }
    assert(parts(d, r, a) =~= only(dev(1))) by {
        let ls = event_of(d, r, a).launches;
        assert(ls == seq![ex_launch(1, None)] && ls[0].device == dev(1));
        assert(launched_on(event_of(d, r, a), dev(1)));
    }
    if order_meet(d, r, (a, dev(1)), (e, dev(2))) {
        lemma_cut_order_meet(r, (a, dev(1)), (e, dev(2)));
    }
    assert(touches(d, r, a, dev(1)) =~= only(dev(1)));
    assert(touches(d, r, e, dev(2)) =~= only(dev(2)));
}

/// **An early part on another GPU is no danger.** Record 0's kernel reads a page on GPU 1 that
/// record 1's all-reduce will write there; but only GPU 2's part of it was handed over, and that
/// part writes on GPU 2. No wait joins the two, and the run is accepted.
pub(super) proof fn example_early_part_elsewhere(event: EventExecution)
    requires
        event.loads.contains(cut_base(0)),
    ensures
        early_parts_apart(cut_deployment(), early_elsewhere_run(event)),
        !event_write_bytes(cut_deployment(), early_elsewhere_run(event), at(1, 0)).disjoint(
            op_consults(cut_deployment(), early_elsewhere_run(event), 0),
        ),
{
    let (d, r) = (cut_deployment(), early_elsewhere_run(event));
    lemma_elsewhere_bytes(event);
    lemma_elsewhere_there(event);
    lemma_elsewhere_unmet(event);
    let e: Part = (at(1, 0), dev(2));
    assert forall|i: int, y: DeviceId|
        0 <= i < r.trace.ops.len() && parts(d, r, op_ref(r.trace.ops[i])).contains(y)
            && #[trigger] order_meet(d, r, (op_ref(r.trace.ops[i]), y), e) implies part_path(
        r.logs,
        (op_ref(r.trace.ops[i]), y),
        e,
    ) by {
        assert(i == 0 && y == dev(1));
    }
    lemma_early_joined(d, r, e);
}

} // verus!
