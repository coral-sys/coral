//! An early part and an op of its own record that the plan orders (`early_parts_apart`, second
//! clause): with no wait between two such parts on one GPU the run is refused; two copies that only
//! read one host image need no wait; a host word that a read view loads as an index, or that only a
//! fact after the event reads, counts; a host buffer that an event only names does not.
#[cfg(verus_keep_ghost)]
use crate::control_fixture::*;
#[cfg(verus_keep_ghost)]
use crate::run_prefix_controls::*;
#[cfg(verus_keep_ghost)]
use crate::submit_controls::*;
#[cfg(verus_keep_ghost)]
use crate::submit_order_controls::*;
#[cfg(verus_keep_ghost)]
use crate::vendor_assumption_controls::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::meet_proof::{
    lemma_joints_meet, lemma_events_meet_sym, lemma_fact_meets, lemma_tile_meets,
};
use vstd::prelude::*;

verus! {

/// Logs in which no entry waits and no two entries of one log are on one stream have no part path.
pub(crate) proof fn lemma_unjoined(
    logs: IMap<DeviceId, SubmitLog>,
    a: (EventRef, DeviceId),
    b: (EventRef, DeviceId),
)
    requires
        forall|x: DeviceId, n: int|
            logs.contains_key(x) && 0 <= n < logs[x].len() ==> (#[trigger] logs[x][n]) is Op
                && entry_waits(logs[x][n]) == ISet::<Wait>::empty(),
        forall|x: DeviceId, n1: int, n2: int|
            logs.contains_key(x) && 0 <= n1 < n2 < logs[x].len() ==> entry_stream(
                #[trigger] logs[x][n1],
            ) != entry_stream(#[trigger] logs[x][n2]),
    ensures
        !part_path(logs, a, b),
{
    assert forall|x: (EventRef, DeviceId), y: (EventRef, DeviceId)|
        !#[trigger] waits_for(logs, x, y) by {
        reveal(waits_for);
        reveal(wait_kind);
        assert(!stream_wait(logs, x, y)) by {
            reveal(stream_wait);
        }
        assert(!captured_wait(logs, x, y)) by {
            reveal(captured_wait);
        }
        assert(!device_wait(logs, x, y)) by {
            reveal(device_wait);
        }
        assert(!host_seen_wait(logs, x, y)) by {
            reveal(host_seen_wait);
        }
    }
    lemma_no_path_without_waits(logs, a, b);
}

// ---------------------------------------------------------------- Two streams of one GPU
/// One record. Its first all-reduce ran on both GPUs. The host has handed its second one, which the
/// plan puts after the first, to GPU 1 only, on stream `s`; the first was on stream 0. No entry
/// waits.
spec fn record_run(s: nat, event: EventExecution) -> Run {
    let unit = UnitEvent { args: cut_args(), events: seq![event], body_values: IMap::empty() };
    let entry = |u: nat, g: nat, num: nat, stream: nat|
        Submission::Op {
            at: at(0, u),
            num,
            stream,
            sent: seq![cut_call(u, g)],
            staged: None,
            waits: ISet::empty(),
            known: ISet::empty(),
        };
    Run {
        invocations: seq![
            PlanInvocation { args: cut_args(), units: seq![unit, unit, unit], ..copy_invocation() },
        ],
        trace: DeviceTrace { mem0: event.m0, ops: seq![ran(0, event)] },
        ..run_of(two_logs(seq![entry(0, 1, 3, 0), entry(2, 1, 5, s)], seq![entry(0, 2, 3, 0)]))
    }
}

/// What the two logs hold, and the two all-reduces, which the plan orders.
proof fn lemma_record_run(s: nat, event: EventExecution)
    ensures
        ({
            let (d, r) = (cut_deployment(), record_run(s, event));
            &&& forall|x: DeviceId, n: int, e: EventRef| #[trigger]
                logged(r.logs, x, n, e) <==> (x == dev(1) && 0 <= n < 2 && e == at(0, 2 * n as nat))
                    || (x == dev(2) && n == 0 && e == at(0, 0))
            &&& forall|u: nat|
                u == 0 || u == 2 ==> is_event(d, r, #[trigger] at(0, u)) && event_of(d, r, at(0, u))
                    == cut_contract(0).events[0]
            &&& plan_ordered(d, r, at(0, 2), at(0, 0))
        }),
{
    let (d, r) = (cut_deployment(), record_run(s, event));
    assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) <==> (x == dev(1) && 0 <= n < 2 && e == at(0, 2 * n as nat)) || (x
            == dev(2) && n == 0 && e == at(0, 0)) by {
        reveal(entry_has);
    }
    lemma_cut_units();
    assert(cut_contract(2) == cut_contract(0));
    assert forall|u: nat| u == 0 || u == 2 implies is_event(d, r, #[trigger] at(0, u)) && event_of(
        d,
        r,
        at(0, u),
    ) == cut_contract(0).events[0] by {
        assert(r.invocations[0].units[u as int].events.len() == 1);
        assert(contract_of(d, 0, u as int) == cut_contract(u));
    }
    assert(plan_ordered(d, r, at(0, 2), at(0, 0))) by {
        reveal(plan_ordered);
        reveal(share_card);
        let ev = cut_contract(0).events[0];
        assert(ev.launches[0].device == dev(1));
        assert(launched_on(ev, dev(1)) && may_touch(ev, dev(1)));
        lemma_joints_meet(d.plans[0].frame, ev, ev);
        assert(d.plans[0].sync.contains((0nat, 2nat)));
        assert(plan_hb(d, 0, 0, 0, 2, 0));
    }
}

/// **A half-submitted all-reduce may not write what an op of its own record still reads.** The plan
/// orders the two and both have a part on GPU 1. On one stream the run is accepted; on two streams,
/// with no wait between them, refused.
proof fn control_early_part_same_record(s: nat, event: EventExecution)
    ensures
        early_parts_apart(cut_deployment(), record_run(s, event)) <==> s == 0,
{
    let (d, r) = (cut_deployment(), record_run(s, event));
    let (a, b) = ((at(0, 0), dev(1)), (at(0, 2), dev(1)));
    lemma_record_run(s, event);
    assert(op_ref(r.trace.ops[0]) == a.0);
    assert(!is_host(d.devices, dev(1)));
    assert(op_present(r, a.0) && !op_present(r, b.0)) by {
        reveal(op_present);
    }
    let ls = cut_launches(0);
    assert(event_of(d, r, a.0).launches == ls && event_of(d, r, b.0).launches == ls);
    assert(ls.len() == 2 && ls[0].device == dev(1) && ls[0].peer is None && ls[1].peer is None);
    if s == 0 {
        lemma_same_stream(r.logs, a, b, 0, 1);
        lemma_one_step(r.logs, a, b);
        assert forall|e: EventRef, x: DeviceId| #[trigger]
            part_logged(r.logs, (e, x)) && !op_present(r, e) implies (e, x) == b by {
            reveal(part_logged);
        }
        assert forall|y: DeviceId| #[trigger] order_meet(d, r, (a.0, y), b) implies y == dev(1) by {
            lemma_cut_order_meet(r, (a.0, y), b);
            assert(touches(d, r, a.0, y) =~= only(y));
            assert(touches(d, r, b.0, dev(1)) =~= only(dev(1)));
        }
        reveal(early_parts_apart);
    } else {
        lemma_part_logged(r.logs, b, 1);
        lemma_part_logged(r.logs, a, 0);
        lemma_unjoined(r.logs, a, b);
        lemma_unjoined(r.logs, b, a);
        assert(order_meet(d, r, a, b)) by {
            reveal(order_meet);
            assert(touches(d, r, a.0, a.1).contains(dev(1)) && touches(d, r, b.0, b.1).contains(
                dev(1),
            ));
        }
        lemma_writes_first_byte(d, r, b.0);
        assert(contract_of(d, 0, 0) == cut_contract(0)) by {
            lemma_cut_units();
        }
        lemma_consults_first_byte(d, r, 0);
        assert(event_write_bytes(d, r, b.0).contains(cut_base(0)) && contract_consults(
            d,
            r,
            0,
        ).contains(cut_base(0)));
        assert(parts(d, r, a.0).contains(dev(1)));
        assert(r.trace.ops[0].step == b.0.step);
        reveal(early_parts_apart);
    }
}

// ---------------------------------------------------------------- Two copies of one image
/// The copy of the host image (buffer 0) into GPU `g`'s buffer `g`, after the events `preds`.
pub(crate) open spec fn load_event(g: nat, preds: Seq<EventId>) -> AtomicEvent {
    AtomicEvent {
        launches: seq![ex_launch(g, Some(dev(0)))],
        preds,
        reads: seq![ex_view(0, false)],
        writes: seq![ex_view(g, true)],
        int_pre: Seq::empty(),
        int_post: Seq::empty(),
    }
}

/// Buffer `b` is four bytes on device `b`: the image on the host, one copy of it on each GPU.
pub(crate) open spec fn load_frame() -> ArgFrame {
    ArgFrame {
        params: IMap::empty(),
        allocs: IMap::new(
            |a: AllocId| a.0 < 3,
            |a: AllocId| AllocFrame { device: dev(a.0), tiles: seq![ex_linear(4)] },
        ),
        buffers: IMap::new(
            |b: BufferId| b.0 < 3,
            |b: BufferId| BufferFrame { alloc: AllocId(b.0), first: 0, count: 1 },
        ),
    }
}

/// One plan of one unit: the image goes to GPU 1, then to GPU 2. The second copy names the first as
/// its predecessor, which orders the two no more than a sync edge between two units would: they do
/// not meet (`events_meet`).
pub(crate) open spec fn load_deployment() -> Deployment {
    Deployment {
        contracts: IMap::new(
            |c: ContractId| c.0 == 0,
            |c: ContractId|
                KernelContract {
                    events: seq![load_event(1, Seq::empty()), load_event(2, seq![EventId(0)])],
                    ..ex_contract(Seq::empty(), Seq::empty(), Seq::empty())
                },
        ),
        plans: seq![
            ExecutionPlan {
                units: seq![Unit { contract: ContractId(0), binding: arbitrary(), stream: 0 }],
                streams: 1,
                sync: ISet::empty(),
                entry: Seq::empty(),
                exit: Seq::empty(),
                frame: load_frame(),
            },
        ],
        ..apart_deployment(2)
    }
}

/// Every buffer starts at offset 256 of its device.
pub(crate) open spec fn load_args() -> Args {
    Args {
        ints: IMap::empty(),
        base: IMap::new(
            |b: BufferId| b.0 < 3,
            |b: BufferId| Addr { device: dev(b.0), offset: 256 },
        ),
    }
}

/// Copy `j` of the record.
pub(crate) open spec fn load_ref(j: nat) -> EventRef {
    EventRef { step: 0, unit: 0, local: j }
}

/// Both copies were handed over, each to its GPU, and neither waits. The first is in the trace, the
/// second not yet.
pub(crate) open spec fn load_run(event: EventExecution) -> Run {
    let unit = UnitEvent {
        args: load_args(),
        events: seq![event, event],
        body_values: IMap::empty(),
    };
    Run {
        invocations: seq![
            PlanInvocation { args: load_args(), units: seq![unit], ..copy_invocation() },
        ],
        trace: DeviceTrace { mem0: event.m0, ops: seq![ran(0, event)] },
        ..run_of(
            two_logs(
                seq![op_entry(load_ref(0), 3, ISet::empty(), ISet::empty())],
                seq![op_entry(load_ref(1), 4, ISet::empty(), ISet::empty())],
            ),
        )
    }
}

/// Copy `j` reads the image, and writes no host byte.
proof fn lemma_load_bytes(event: EventExecution, j: nat)
    requires
        j < 2,
    ensures
        ({
            let (d, r) = (load_deployment(), load_run(event));
            &&& event_of(d, r, load_ref(j)) == load_event(
                j + 1,
                if j == 0 {
                    Seq::empty()
                } else {
                    seq![EventId(0)]
                },
            )
            &&& host_bytes(d, r, load_ref(j)).contains(Addr { device: dev(0), offset: 256 })
            &&& host_write_bytes(d, r, load_ref(j)) == ISet::<Addr>::empty()
        }),
{
    let (d, r) = (load_deployment(), load_run(event));
    let (e, f, args) = (load_ref(j), load_frame(), load_args());
    let ev = event_of(d, r, e);
    assert(d.contracts.contains_key(ContractId(0)));
    assert(ev == load_event(
        j + 1,
        if j == 0 {
            Seq::empty()
        } else {
            seq![EventId(0)]
        },
    ));
    assert(is_host(d.devices, dev(0)) && !is_host(d.devices, dev(1)) && !is_host(
        d.devices,
        dev(2),
    ));
    let x = Addr { device: dev(0), offset: 256 };
    assert(host_bytes(d, r, e).contains(x)) by {
        reveal(host_bytes);
        assert(ev.reads[0].cells[0].buffer == BufferId(0));
        assert(view_touches(ev.reads[0], BufferId(0)));
        assert(event_touches(ev, BufferId(0)));
        lemma_four_bytes(args, f, 0);
        assert(buffer_bytes(args, f, BufferId(0)).contains(x));
    }
    assert(host_write_bytes(d, r, e) =~= ISet::<Addr>::empty()) by {
        reveal(host_write_bytes);
        reveal(event_writes_buffer);
        assert forall|b: BufferId| #[trigger] event_writes_buffer(ev, b) implies b == BufferId(
            j + 1,
        ) by {
            assert(ev.writes.len() == 1 && ev.writes[0] == ex_view(j + 1, true));
        }
        assert(args.base[BufferId(j + 1)].device == dev(j + 1));
    }
}

/// **Two copies that read one host image need no wait between them.** The second names the first,
/// and still the plan orders the two nowhere: neither runs on a device that the other touches. Both
/// touch the image (`meet`), and no wait joins them; neither writes the host and they share no GPU,
/// so no part of the first needs an order with the second (`order_meet`), and the run is accepted.
pub(crate) proof fn example_two_loads_of_one_image(event: EventExecution)
    ensures
        ({
            let (d, r, a, b) = (
                load_deployment(),
                load_run(event),
                (load_ref(0), dev(1)),
                (load_ref(1), dev(2)),
            );
            &&& early_parts_apart(d, r)
            &&& event_of(d, r, b.0).preds.contains(EventId(a.0.local)) && !plan_ordered(
                d,
                r,
                b.0,
                a.0,
            )
            &&& part_logged(r.logs, a) && part_logged(r.logs, b) && !op_present(r, b.0)
            &&& meet(d, r, a, b) && !part_path(r.logs, a, b) && !part_path(r.logs, b, a)
            &&& forall|y: DeviceId|
                parts(d, r, a.0).contains(y) ==> !#[trigger] order_meet(d, r, (a.0, y), b)
        }),
{
    let (d, r, a, b) = (
        load_deployment(),
        load_run(event),
        (load_ref(0), dev(1)),
        (load_ref(1), dev(2)),
    );
    let image = Addr { device: dev(0), offset: 256 };
    lemma_load_bytes(event, 0);
    lemma_load_bytes(event, 1);
    assert(is_host(d.devices, dev(0)) && !is_host(d.devices, dev(1)) && !is_host(
        d.devices,
        dev(2),
    ));
    assert(op_ref(r.trace.ops[0]) == a.0);
    assert(op_present(r, a.0) && !op_present(r, b.0)) by {
        reveal(op_present);
    }
    assert(logged(r.logs, dev(1), 0, a.0) && logged(r.logs, dev(2), 0, b.0)) by {
        reveal(entry_has);
    }
    lemma_part_logged(r.logs, a, 0);
    lemma_part_logged(r.logs, b, 0);
    lemma_unjoined(r.logs, a, b);
    lemma_unjoined(r.logs, b, a);
    let (la, lb) = (event_of(d, r, a.0).launches, event_of(d, r, b.0).launches);
    assert(la == seq![ex_launch(1, Some(dev(0)))] && lb == seq![ex_launch(2, Some(dev(0)))]);
    assert(la[0].device == dev(1) && la[0].peer == Some(dev(0)) && lb[0].device == dev(2)
        && lb[0].peer == Some(dev(0)));
    assert(event_of(d, r, b.0).preds[0] == EventId(0));
    assert(!plan_ordered(d, r, b.0, a.0)) by {
        reveal(plan_ordered);
        reveal(events_meet);
        reveal(share_card);
        assert(contract_of(d, 0, 0).events[0] == event_of(d, r, a.0) && contract_of(
            d,
            0,
            0,
        ).events[1] == event_of(d, r, b.0));
    }
    assert(meet(d, r, a, b)) by {
        reveal(meet);
        assert(touches(d, r, a.0, a.1).contains(dev(0)) && touches(d, r, b.0, b.1).contains(
            dev(0),
        ));
        assert(host_bytes(d, r, a.0).contains(image) && host_bytes(d, r, b.0).contains(image));
    }
    assert forall|y: DeviceId| parts(d, r, a.0).contains(y) implies !#[trigger] order_meet(
        d,
        r,
        (a.0, y),
        b,
    ) by {
        reveal(order_meet);
        assert(y == dev(1));
        assert(touches(d, r, a.0, y) =~= only(dev(1)).insert(dev(0)));
        assert(touches(d, r, b.0, b.1) =~= only(dev(2)).insert(dev(0)));
    }
    assert forall|e: EventRef, x: DeviceId| #[trigger]
        part_logged(r.logs, (e, x)) && !op_present(r, e) implies (e, x) == b by {
        reveal(part_logged);
        reveal(entry_has);
    }
    reveal(early_parts_apart);
}

// ---------------------------------------------------------------- An event on a GPU and later work
// of the host
/// One plan of one unit: event `first`, then event `then`.
pub(crate) open spec fn named_pair(first: AtomicEvent, then: AtomicEvent) -> Deployment {
    Deployment {
        contracts: IMap::new(
            |c: ContractId| c.0 == 0,
            |c: ContractId|
                KernelContract {
                    events: seq![first, then],
                    ..ex_contract(Seq::empty(), Seq::empty(), Seq::empty())
                },
        ),
        ..load_deployment()
    }
}

/// The host writes buffer 0, after event 0.
pub(crate) open spec fn fill_event() -> AtomicEvent {
    AtomicEvent {
        launches: seq![ex_launch(0, None)],
        reads: Seq::empty(),
        ..load_event(0, seq![EventId(0)])
    }
}

/// One plan of one unit: event `first` on GPU 1, then the host writes buffer 0.
pub(crate) open spec fn fill_deployment(first: AtomicEvent) -> Deployment {
    named_pair(first, fill_event())
}

/// A fact that reads no word.
pub(crate) open spec fn passed_on() -> MemAssert {
    MemAssert::AllHold {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        conclusion: ex_const(0),
    }
}

/// The image goes to GPU 1, and the copy leaves a fact.
pub(crate) open spec fn checked_copy() -> AtomicEvent {
    AtomicEvent { int_post: seq![passed_on()], ..load_event(1, Seq::empty()) }
}

/// The host reads the image, after event 0, whose fact it asks.
pub(crate) open spec fn look_event() -> AtomicEvent {
    AtomicEvent {
        launches: seq![ex_launch(0, None)],
        writes: Seq::empty(),
        int_pre: seq![passed_on()],
        ..load_event(0, seq![EventId(0)])
    }
}

/// The copy and the look meet on the host by that fact alone: neither writes what the other names.
pub(crate) proof fn lemma_look_meets()
    ensures
        events_meet(load_frame(), checked_copy(), look_event()),
{
    let (copy, look) = (checked_copy(), look_event());
    reveal(share_card);
    assert(look.launches[0].device == dev(0) && copy.launches[0].peer == Some(dev(0)));
    assert(launched_on(look, dev(0)) && may_touch(copy, dev(0)));
    assert(copy.int_post[0] == look.int_pre[0]);
    lemma_fact_meets(load_frame(), copy, look, 0, 0);
}

/// An event with the host as its peer that accesses buffer 0 meets the host's write of it.
pub(crate) proof fn lemma_fill_meets(first: AtomicEvent)
    requires
        first.launches == seq![ex_launch(1, Some(dev(0)))],
        event_accesses(first, BufferId(0)),
    ensures
        events_meet(load_frame(), first, fill_event()),
{
    let fill = fill_event();
    reveal(share_card);
    reveal(event_writes_buffer);
    assert(fill.launches[0].device == dev(0) && first.launches[0].peer == Some(dev(0)));
    assert(launched_on(fill, dev(0)) && may_touch(first, dev(0)));
    assert(fill.writes[0].write_units[0].buffer == BufferId(0));
    assert(cells_in(fill.writes[0].write_units, BufferId(0)));
    assert(load_frame().buffers.contains_key(BufferId(0)));
    assert(tiles_meet(load_frame(), BufferId(0), BufferId(0))) by {
        reveal(tiles_meet);
    }
    lemma_tile_meets(load_frame(), fill, first, BufferId(0), BufferId(0));
    lemma_events_meet_sym(load_frame(), fill, first);
}

/// The first event is in the trace; the host's event was handed over and has not started. Neither
/// waits.
pub(crate) open spec fn fill_run(event: EventExecution) -> Run {
    let entry = |j: nat, num: nat| seq![op_entry(load_ref(j), num, ISet::empty(), ISet::empty())];
    Run {
        logs: IMap::empty().insert(dev(1), entry(0, 3)).insert(dev(0), entry(1, 4)),
        ..load_run(event)
    }
}

/// The first byte of host buffer 0.
pub(crate) open spec fn fill_byte() -> Addr {
    Addr { device: dev(0), offset: 256 }
}

/// An event on GPU 1 with the host as its peer and a host event that names it as its predecessor:
/// the plan orders them if they meet. No wait joins the two, and the host's event is the only early
/// part.
pub(crate) proof fn lemma_fill_run(first: AtomicEvent, then: AtomicEvent, event: EventExecution)
    requires
        first.launches == seq![ex_launch(1, Some(dev(0)))],
        then.launches == seq![ex_launch(0, None)] && then.preds == seq![EventId(0)],
    ensures
        ({
            let (d, r, a, b) = (
                named_pair(first, then),
                fill_run(event),
                (load_ref(0), dev(1)),
                (load_ref(1), dev(0)),
            );
            &&& contract_of(d, 0, 0).events[0] == first && contract_of(d, 0, 0).events[1] == then
            &&& event_of(d, r, a.0) == first && event_of(d, r, b.0) == then && is_event(d, r, b.0)
                && d.plans[0].frame == load_frame()
            &&& r.trace.ops.len() == 1 && op_ref(r.trace.ops[0]) == a.0
            &&& events_meet(load_frame(), first, then) ==> plan_ordered(d, r, b.0, a.0)
            &&& part_logged(r.logs, a) && part_logged(r.logs, b) && !op_present(r, b.0)
            &&& !part_path(r.logs, a, b) && !part_path(r.logs, b, a)
            &&& forall|y: DeviceId| #[trigger] parts(d, r, a.0).contains(y) <==> y == dev(1)
            &&& forall|e: EventRef, x: DeviceId| #[trigger]
                part_logged(r.logs, (e, x)) && !op_present(r, e) ==> (e, x) == b
            &&& touches(d, r, a.0, dev(1)) == only(dev(1)).insert(dev(0)) && touches(
                d,
                r,
                b.0,
                dev(0),
            ) == only(dev(0))
            &&& is_host(d.devices, dev(0)) && !is_host(d.devices, dev(1))
        }),
{
    let (d, r, a, b) = (
        named_pair(first, then),
        fill_run(event),
        (load_ref(0), dev(1)),
        (load_ref(1), dev(0)),
    );
    assert(d.contracts.contains_key(ContractId(0)));
    assert(event_of(d, r, a.0) == first && event_of(d, r, b.0) == then);
    assert(first.launches[0].device == dev(1) && first.launches[0].peer == Some(dev(0)));
    assert(then.launches[0].device == dev(0) && then.launches[0].peer is None);
    assert(op_ref(r.trace.ops[0]) == a.0);
    assert(op_present(r, a.0) && !op_present(r, b.0)) by {
        reveal(op_present);
    }
    assert(logged(r.logs, dev(1), 0, a.0) && logged(r.logs, dev(0), 0, b.0)) by {
        reveal(entry_has);
    }
    lemma_part_logged(r.logs, a, 0);
    lemma_part_logged(r.logs, b, 0);
    lemma_unjoined(r.logs, a, b);
    lemma_unjoined(r.logs, b, a);
    if events_meet(load_frame(), first, then) {
        reveal(plan_ordered);
        assert(then.preds[0] == EventId(0));
        assert(plan_hb(d, 0, 0, 0, 0, 1));
    }
    assert forall|e: EventRef, x: DeviceId| #[trigger]
        part_logged(r.logs, (e, x)) && !op_present(r, e) implies (e, x) == b by {
        reveal(part_logged);
        reveal(entry_has);
    }
    assert(touches(d, r, a.0, dev(1)) =~= only(dev(1)).insert(dev(0)));
    assert(touches(d, r, b.0, dev(0)) =~= only(dev(0)));
}

/// **A copy of the image and a later look of the host at it need no wait between them.** The plan
/// orders the two by a fact, both touch the image (`meet`), and no wait joins them; neither writes
/// the host and they share no GPU, so neither part needs an order with the other (`order_meet`),
/// and the run is accepted.
pub(crate) proof fn example_copy_then_look(event: EventExecution)
    ensures
        ({
            let (d, r) = (named_pair(checked_copy(), look_event()), fill_run(event));
            let (a, b) = ((load_ref(0), dev(1)), (load_ref(1), dev(0)));
            &&& early_parts_apart(d, r)
            &&& plan_ordered(d, r, b.0, a.0) && part_logged(r.logs, a) && part_logged(r.logs, b)
                && !op_present(r, b.0)
            &&& meet(d, r, a, b) && !part_path(r.logs, a, b) && !part_path(r.logs, b, a)
                && !order_meet(d, r, a, b)
        }),
{
    let (copy, look) = (checked_copy(), look_event());
    let (d, r) = (named_pair(copy, look), fill_run(event));
    let (a, b): ((EventRef, DeviceId), (EventRef, DeviceId)) = (
        (load_ref(0), dev(1)),
        (load_ref(1), dev(0)),
    );
    let image = fill_byte();
    lemma_fill_run(copy, look, event);
    lemma_look_meets();
    lemma_four_bytes(load_args(), load_frame(), 0);
    assert(buffer_bytes(load_args(), load_frame(), BufferId(0)).contains(image));
    assert(host_bytes(d, r, a.0).contains(image) && host_bytes(d, r, b.0).contains(image)) by {
        reveal(host_bytes);
        assert(copy.reads[0].cells[0].buffer == BufferId(0) && look.reads[0].cells[0].buffer
            == BufferId(0));
        assert(view_touches(copy.reads[0], BufferId(0)) && view_touches(
            look.reads[0],
            BufferId(0),
        ));
        assert(event_touches(copy, BufferId(0)) && event_touches(look, BufferId(0)));
    }
    assert(meet(d, r, a, b)) by {
        reveal(meet);
        assert(touches(d, r, a.0, a.1).contains(dev(0)) && touches(d, r, b.0, b.1).contains(
            dev(0),
        ));
    }
    assert(host_write_bytes(d, r, a.0) =~= ISet::<Addr>::empty() && host_write_bytes(d, r, b.0)
        =~= ISet::<Addr>::empty()) by {
        reveal(host_write_bytes);
        reveal(event_writes_buffer);
        assert forall|b: BufferId| #[trigger] event_writes_buffer(copy, b) implies b == BufferId(
            1,
        ) by {
            assert(copy.writes.len() == 1 && copy.writes[0] == ex_view(1, true));
        }
        assert(load_args().base[BufferId(1)].device == dev(1));
    }
    assert(!order_meet(d, r, a, b)) by {
        reveal(order_meet);
    }
    reveal(early_parts_apart);
}

/// The host's write covers the first byte of buffer 0.
pub(crate) proof fn lemma_fill_writes(first: AtomicEvent, event: EventExecution)
    ensures
        buffer_bytes(load_args(), load_frame(), BufferId(0)).contains(fill_byte()),
        host_write_bytes(fill_deployment(first), fill_run(event), load_ref(1)).contains(
            fill_byte(),
        ),
        event_write_bytes(fill_deployment(first), fill_run(event), load_ref(1)).contains(
            fill_byte(),
        ),
{
    let (d, r, args, z) = (fill_deployment(first), fill_run(event), load_args(), fill_byte());
    assert(d.contracts.contains_key(ContractId(0)));
    let fill = contract_of(d, 0, 0).events[1];
    assert(event_of(d, r, load_ref(1)) == fill && fill.writes[0] == ex_view(0, true));
    assert(is_host(d.devices, dev(0)));
    lemma_four_bytes(args, load_frame(), 0);
    let v = fill.writes[0];
    assert(host_write_bytes(d, r, load_ref(1)).contains(z)) by {
        reveal(host_write_bytes);
        reveal(event_writes_buffer);
        assert(v.write_units[0].buffer == BufferId(0));
        assert(cells_in(v.write_units, BufferId(0)));
        assert(event_writes_buffer(fill, BufferId(0)));
    }
    assert(event_write_bytes(d, r, load_ref(1)).contains(z)) by {
        reveal(event_write_bytes);
        let (m, pt) = (r.invocations[0].units[0].events[1].m0, Seq::<int>::empty());
        assert(eval_affine(m, args, pt, ex_const(0)) == Some(0int));
        assert(cell_addr(m, args, pt, v.write_units[0]) == Some(
            addr_plus(args.base[BufferId(0)], 0),
        ));
        assert(cell_bytes(m, args, pt, v.write_units[0]).contains(z));
        assert(cells_bytes(m, args, pt, v.write_units).contains(z));
        assert(point_ok(m, args, v, pt));
        assert(view_write_bytes(m, args, v).contains(z));
    }
}

/// When the first event accesses buffer 0 and its op consults the byte, the two parts need an
/// order, and the run, which has none, is refused.
pub(crate) proof fn lemma_fill_refused(first: AtomicEvent, event: EventExecution)
    requires
        first.launches == seq![ex_launch(1, Some(dev(0)))],
        event_accesses(first, BufferId(0)),
        contract_consults(fill_deployment(first), fill_run(event), 0).contains(fill_byte()),
    ensures
        order_meet(
            fill_deployment(first),
            fill_run(event),
            (load_ref(0), dev(1)),
            (load_ref(1), dev(0)),
        ),
        !early_parts_apart(fill_deployment(first), fill_run(event)),
{
    let (d, r, a, b) = (
        fill_deployment(first),
        fill_run(event),
        (load_ref(0), dev(1)),
        (load_ref(1), dev(0)),
    );
    lemma_fill_run(first, fill_event(), event);
    lemma_fill_meets(first);
    lemma_fill_writes(first, event);
    assert(host_access_bytes(d, r, a.0).contains(fill_byte())) by {
        reveal(host_access_bytes);
    }
    assert(order_meet(d, r, a, b)) by {
        reveal(order_meet);
    }
    reveal(early_parts_apart);
}

/// The term whose value is the word at the start of host buffer 0.
pub(crate) open spec fn host_word() -> Affine {
    Affine {
        linear: ex_linear(0),
        words: seq![(1int, Word { buffer: BufferId(0), index: ex_linear(0), kind: WordKind::U32 })],
    }
}

/// It loads a word of buffer 0, and reads the buffer's first byte to do so.
proof fn lemma_host_word()
    ensures
        affine_uses_buffer(host_word(), BufferId(0)),
        affine_reads(load_args(), Seq::empty(), host_word()).contains(fill_byte()),
{
    let (args, pt, word) = (load_args(), Seq::<int>::empty(), host_word().words[0].1);
    assert(word.buffer == BufferId(0));
    assert(eval_linear(args, pt, ex_linear(0)) == Some(0int));
    assert(word_width(word.kind) == 4);
    assert(word_addr(args, pt, word) == Some(addr_plus(args.base[BufferId(0)], 0int)));
    assert(word_bytes(args, pt, word).contains(fill_byte()));
}

/// A copy on GPU 1: a read of buffer 1 whose guard is the host word. The host is its peer, as the
/// seal asks of an event that loads a host word (`events_touch_own_devices`), so the two share a
/// device; it loads what the host writes, so they meet and the plan orders them.
pub(crate) open spec fn word_reader() -> AtomicEvent {
    AtomicEvent {
        reads: seq![View { guards: seq![host_word()], ..ex_view(1, false) }],
        writes: Seq::empty(),
        ..load_event(1, Seq::empty())
    }
}

/// The read's op consults the word: it is in the read view's footprint.
pub(crate) proof fn lemma_word_consulted(event: EventExecution)
    ensures
        contract_consults(fill_deployment(word_reader()), fill_run(event), 0).contains(fill_byte()),
{
    let (rd, args, pt) = (word_reader(), load_args(), Seq::<int>::empty());
    let v = rd.reads[0];
    lemma_host_word();
    lemma_fill_run(rd, fill_event(), event);
    assert(v.guards[0] == host_word());
    assert(guards_reads(args, pt, v.guards).contains(fill_byte()));
    assert(in_box(args, pt, v.rank, v.bounds));
    assert(view_footprint(event.m0, args, v).contains(fill_byte()));
    assert(views_footprint(event.m0, args, rd.reads).contains(fill_byte()));
}

/// **A host word that a read view only loads as an index is counted**: no cell of the read lies in
/// the host buffer, yet the two parts need an order, and with no wait between them the run is
/// refused.
pub(crate) proof fn control_index_word_counted(event: EventExecution)
    ensures
        order_meet(
            fill_deployment(word_reader()),
            fill_run(event),
            (load_ref(0), dev(1)),
            (load_ref(1), dev(0)),
        ),
        !early_parts_apart(fill_deployment(word_reader()), fill_run(event)),
{
    let rd = word_reader();
    let v = rd.reads[0];
    lemma_host_word();
    assert(v.guards[0] == host_word());
    assert(event_accesses(rd, BufferId(0))) by {
        reveal(event_accesses);
        assert(view_loads(v, BufferId(0)));
    }
    lemma_word_consulted(event);
    lemma_fill_refused(rd, event);
}

/// An event on GPU 1 with no view, the host its peer for the reason at `word_reader`, which states
/// after it that the host word is not negative.
pub(crate) open spec fn fact_reader() -> AtomicEvent {
    let fact = MemAssert::AllHold {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        conclusion: host_word(),
    };
    AtomicEvent {
        reads: Seq::empty(),
        writes: Seq::empty(),
        int_post: seq![fact],
        ..load_event(1, Seq::empty())
    }
}

/// The event accesses the host word's buffer, by its fact alone.
pub(crate) proof fn lemma_fact_accesses()
    ensures
        event_accesses(fact_reader(), BufferId(0)),
{
    reveal(event_accesses);
    let e = fact_reader();
    assert(host_word().words[0].1.buffer == BufferId(0));
    assert(affine_uses_buffer(host_word(), BufferId(0)));
    assert(fact_loads(e.int_post[0], BufferId(0)));
    assert(event_states(e, BufferId(0)));
}

/// The event's op consults the word: it is in its fact's footprint.
pub(crate) proof fn lemma_fact_consulted(event: EventExecution)
    ensures
        contract_consults(fill_deployment(fact_reader()), fill_run(event), 0).contains(fill_byte()),
{
    let (rd, args, pt) = (fact_reader(), load_args(), Seq::<int>::empty());
    lemma_host_word();
    lemma_fill_run(rd, fill_event(), event);
    assert(in_box(args, pt, 0, Seq::empty()));
    assert(footprint(event.m1, args, rd.int_post[0]).contains(fill_byte()));
    assert(asserts_footprint(event.m1, args, rd.int_post).contains(fill_byte()));
}

/// **A host word that only a fact after the event reads is counted**: the event has no view at all,
/// so it touches no buffer (`event_touches`), yet the two parts need an order, and with no wait
/// between them the run is refused.
pub(crate) proof fn control_post_fact_word_counted(event: EventExecution)
    ensures
        !event_touches(fact_reader(), BufferId(0)),
        order_meet(
            fill_deployment(fact_reader()),
            fill_run(event),
            (load_ref(0), dev(1)),
            (load_ref(1), dev(0)),
        ),
        !early_parts_apart(fill_deployment(fact_reader()), fill_run(event)),
{
    let rd = fact_reader();
    let fact = rd.int_post[0];
    lemma_host_word();
    assert(event_accesses(rd, BufferId(0))) by {
        reveal(event_accesses);
        assert(fact_loads(fact, BufferId(0)));
        assert(event_states(rd, BufferId(0)));
    }
    lemma_fact_consulted(event);
    lemma_fill_refused(rd, event);
}

/// An event on GPU 1, the host its peer for the reason at `word_reader`, that reads and writes
/// buffer 1 and only names host buffer 0: as a write unit of its read view and as a cell of its
/// write view. No byte moves through either.
spec fn namer() -> AtomicEvent {
    let host = ex_view(0, false).cells;
    AtomicEvent {
        reads: seq![View { write_units: host, ..ex_view(1, false) }],
        writes: seq![View { cells: host, ..ex_view(1, true) }],
        ..load_event(1, Seq::empty())
    }
}

/// It touches buffer 0 and accesses only buffer 1.
proof fn lemma_namer()
    ensures
        event_touches(namer(), BufferId(0)),
        forall|b: BufferId| #[trigger] event_accesses(namer(), b) ==> b == BufferId(1),
{
    let (e, host) = (namer(), ex_view(0, false).cells);
    assert(host[0].buffer == BufferId(0));
    assert(cells_touch(e.writes[0].cells, BufferId(0)));
    assert(view_touches(e.writes[0], BufferId(0)));
    assert(ex_const(0).words.len() == 0);
    assert forall|b: BufferId| #[trigger] event_accesses(e, b) implies b == BufferId(1) by {
        reveal(event_accesses);
        assert(!view_loads(e.reads[0], b) && !view_loads(e.writes[0], b));
        assert(!event_states(e, b));
    }
}

/// **A host buffer that an event only names needs no wait**: the host's write covers bytes of a
/// buffer that the first event touches and does not access, no wait joins the two, and the run is
/// accepted. The plan does not order them either: they do not meet (`events_meet`).
proof fn example_named_buffer_not_counted(event: EventExecution)
    ensures
        ({
            let (d, r, a, b) = (
                fill_deployment(namer()),
                fill_run(event),
                (load_ref(0), dev(1)),
                (load_ref(1), dev(0)),
            );
            &&& early_parts_apart(d, r)
            &&& part_logged(r.logs, a) && part_logged(r.logs, b) && !op_present(r, b.0)
            &&& !part_path(r.logs, a, b) && !part_path(r.logs, b, a) && !order_meet(d, r, a, b)
            &&& !host_write_bytes(d, r, b.0).disjoint(host_bytes(d, r, a.0))
        }),
{
    let (d, r, a, b) = (
        fill_deployment(namer()),
        fill_run(event),
        (load_ref(0), dev(1)),
        (load_ref(1), dev(0)),
    );
    lemma_fill_run(namer(), fill_event(), event);
    lemma_fill_writes(namer(), event);
    lemma_namer();
    assert(host_bytes(d, r, a.0).contains(fill_byte())) by {
        reveal(host_bytes);
    }
    assert(host_access_bytes(d, r, a.0) =~= ISet::<Addr>::empty()) by {
        reveal(host_access_bytes);
        assert(load_args().base[BufferId(1)].device == dev(1));
    }
    assert(host_write_bytes(d, r, a.0) =~= ISet::<Addr>::empty()) by {
        reveal(host_write_bytes);
        reveal(event_writes_buffer);
        assert(load_args().base[BufferId(1)].device == dev(1));
        assert(namer().writes[0].write_units[0].buffer == BufferId(1));
    }
    assert(!order_meet(d, r, a, b)) by {
        reveal(order_meet);
    }
    reveal(early_parts_apart);
}

} // verus!
