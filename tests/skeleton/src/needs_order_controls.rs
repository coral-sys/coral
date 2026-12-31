//! Where `ordered_parts_have_waits` and the first clause of `early_parts_apart` ask for a wait:
//! exactly where `order_meet` holds. A host word that only a fact of a GPU part reads counts,
//! though the two parts do not `meet`; two readers of one host image need no wait. The runs are
//! those of `early_record_controls.rs`, with a second record or with both events in the trace; why
//! their GPU event has the host as its peer stands there, at `word_reader`.
#[cfg(verus_keep_ghost)]
use crate::control_fixture::*;
#[cfg(verus_keep_ghost)]
use crate::early_record_controls::*;
#[cfg(verus_keep_ghost)]
use crate::run_prefix_controls::*;
#[cfg(verus_keep_ghost)]
use crate::submit_controls::*;
#[cfg(verus_keep_ghost)]
use crate::submit_order_controls::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// What a run says of an event's bytes and touched devices, it reads off the event's record: two
/// runs with one record at the event say the same.
proof fn lemma_same_record(d: Deployment, r: Run, r2: Run, e: EventRef, e2: EventRef, x: DeviceId)
    requires
        r.invocations[e.step as int] == r2.invocations[e2.step as int],
        e.unit == e2.unit && e.local == e2.local,
    ensures
        event_of(d, r2, e2) == event_of(d, r, e),
        touches(d, r2, e2, x) == touches(d, r, e, x),
        host_bytes(d, r2, e2) == host_bytes(d, r, e),
        host_access_bytes(d, r2, e2) == host_access_bytes(d, r, e),
        host_write_bytes(d, r2, e2) == host_write_bytes(d, r, e),
        event_write_bytes(d, r2, e2) == event_write_bytes(d, r, e),
{
    reveal(host_bytes);
    reveal(host_access_bytes);
    reveal(host_write_bytes);
    reveal(event_write_bytes);
    assert(event_of(d, r2, e2) == event_of(d, r, e));
    assert(touches(d, r2, e2, x) =~= touches(d, r, e, x));
    assert(host_bytes(d, r2, e2) =~= host_bytes(d, r, e));
    assert(host_access_bytes(d, r2, e2) =~= host_access_bytes(d, r, e));
    assert(host_write_bytes(d, r2, e2) =~= host_write_bytes(d, r, e));
    assert(event_write_bytes(d, r2, e2) =~= event_write_bytes(d, r, e));
}

/// So two parts meet, and need an order, in one run exactly when they do in the other.
proof fn lemma_same_pair(
    d: Deployment,
    r: Run,
    r2: Run,
    a: (EventRef, DeviceId),
    b: (EventRef, DeviceId),
    b2: (EventRef, DeviceId),
)
    requires
        r.invocations[a.0.step as int] == r2.invocations[a.0.step as int],
        r.invocations[b.0.step as int] == r2.invocations[b2.0.step as int],
        b.0.unit == b2.0.unit && b.0.local == b2.0.local && b.1 == b2.1,
    ensures
        meet(d, r2, a, b2) == meet(d, r, a, b),
        order_meet(d, r2, a, b2) == order_meet(d, r, a, b),
        event_of(d, r2, a.0) == event_of(d, r, a.0) && event_of(d, r2, b2.0) == event_of(d, r, b.0),
        event_write_bytes(d, r2, b2.0) == event_write_bytes(d, r, b.0),
{
    lemma_same_record(d, r, r2, a.0, a.0, a.1);
    lemma_same_record(d, r, r2, b.0, b2.0, b.1);
    reveal(meet);
    reveal(order_meet);
}

/// The event whose fact reads the host word and the host's write of it, in the run of
/// `early_record_controls.rs`: they need an order, they do not `meet` (the event has no view, so
/// its host bytes are none), and the write covers a byte that the event's op consults.
proof fn lemma_fact_pair(event: EventExecution)
    ensures
        ({
            let (d, r, a, b) = (
                fill_deployment(fact_reader()),
                fill_run(event),
                (load_ref(0), dev(1)),
                (load_ref(1), dev(0)),
            );
            &&& order_meet(d, r, a, b) && !meet(d, r, a, b)
            &&& event_write_bytes(d, r, b.0).contains(fill_byte()) && contract_consults(
                d,
                r,
                0,
            ).contains(fill_byte())
        }),
{
    let (d, r) = (fill_deployment(fact_reader()), fill_run(event));
    let rd = fact_reader();
    lemma_fill_run(rd, fill_event(), event);
    lemma_fill_writes(rd, event);
    control_post_fact_word_counted(event);
    lemma_fact_consulted(event);
    assert(host_bytes(d, r, load_ref(0)) =~= ISet::<Addr>::empty()) by {
        reveal(host_bytes);
        assert(rd.reads.len() == 0 && rd.writes.len() == 0);
    }
    reveal(meet);
}

// ---------------------------------------------------------------- Two records
/// Two records of the plan. Record 0's event is in the trace; record 1's write was handed over and
/// has not started. Neither waits.
spec fn word_two_records(event: EventExecution) -> Run {
    let record = fill_run(event).invocations[0];
    let entry = |k: nat, j: nat, num: nat|
        seq![op_entry(EventRef { step: k, unit: 0, local: j }, num, ISet::empty(), ISet::empty())];
    Run {
        invocations: seq![record, record],
        logs: IMap::empty().insert(dev(1), entry(0, 0, 3)).insert(dev(0), entry(1, 1, 4)),
        ..fill_run(event)
    }
}

/// **Record 1 may not write a word that a fact of record 0's event reads, with no wait between
/// them** (`early_parts_apart`, first clause). The two parts do not `meet`, so a rule that asked
/// where `meet` holds would accept the run.
proof fn control_fact_word_two_records(event: EventExecution)
    ensures
        ({
            let (d, r) = (fill_deployment(fact_reader()), word_two_records(event));
            let (a, b) = ((load_ref(0), dev(1)), (EventRef { step: 1, unit: 0, local: 1 }, dev(0)));
            &&& !meet(d, r, a, b) && order_meet(d, r, a, b)
            &&& !early_parts_apart(d, r)
        }),
{
    let (d, r0, r) = (fill_deployment(fact_reader()), fill_run(event), word_two_records(event));
    let (a, b0): ((EventRef, DeviceId), (EventRef, DeviceId)) = (
        (load_ref(0), dev(1)),
        (load_ref(1), dev(0)),
    );
    let b: (EventRef, DeviceId) = (EventRef { step: 1, unit: 0, local: 1 }, dev(0));
    lemma_fact_pair(event);
    lemma_fill_run(fact_reader(), fill_event(), event);
    lemma_fact_accesses();
    lemma_fill_meets(fact_reader());
    lemma_same_pair(d, r0, r, a, b0, b);
    assert(contract_consults(d, r, 0) == contract_consults(d, r0, 0)) by {
        assert(contract_consults(d, r, 0) =~= contract_consults(d, r0, 0));
    }
    assert(op_ref(r.trace.ops[0]) == a.0);
    assert(logged(r.logs, dev(1), 0, a.0) && logged(r.logs, dev(0), 0, b.0)) by {
        reveal(entry_has);
    }
    lemma_part_logged(r.logs, a, 0);
    lemma_part_logged(r.logs, b, 0);
    lemma_unjoined(r.logs, a, b);
    lemma_unjoined(r.logs, b, a);
    assert(!op_present(r, b.0)) by {
        reveal(op_present);
    }
    assert(is_event(d, r, b.0)) by {
        assert(is_event(d, r0, b0.0));
        assert(r.invocations[1] == r0.invocations[0]);
    }
    assert(parts(d, r, a.0).contains(dev(1))) by {
        assert(parts(d, r0, a.0).contains(dev(1)));
    }
    assert(r.trace.ops[0].step != b.0.step);
    reveal(early_parts_apart);
}

// ---------------------------------------------------------------- Both events ran
/// Run `r` of one record, with its unit's second event in the trace after the first.
spec fn both_ran(r: Run, event: EventExecution) -> Run {
    Run {
        trace: DeviceTrace {
            mem0: event.m0,
            ops: seq![ran(0, event), DeviceOp { local: 1, ..ran(0, event) }],
        },
        ..r
    }
}

/// When no part waits for another and the second event meets the first and names it as its
/// predecessor, that edge is all of happens-before.
proof fn lemma_both_ran_hb(d: Deployment, r: Run, event: EventExecution)
    requires
        forall|x: (EventRef, DeviceId), y: (EventRef, DeviceId)|
            !#[trigger] part_path(r.logs, x, y),
        contract_of(d, 0, 0).events[0].preds == Seq::<EventId>::empty(),
        contract_of(d, 0, 0).events[1].preds == seq![EventId(0)],
        events_meet(
            d.plans[0].frame,
            contract_of(d, 0, 0).events[0],
            contract_of(d, 0, 0).events[1],
        ),
        d.plans[0].sync == ISet::<(nat, nat)>::empty(),
    ensures
        forall|i: int, i2: int| #[trigger]
            hb(d, submitted_waits(r.logs), both_ran(r, event).trace, i, i2) <==> i == 0 && i2 == 1,
{
    let (f, t) = (submitted_waits(r.logs), both_ran(r, event).trace);
    assert forall|e1: EventRef, e2: EventRef| !#[trigger] f.contains((e1, e2)) by {
        reveal(submitted_waits);
        let p = (e1, e2);
        if f.contains(p) {
            let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger]
                waits_for(r.logs, (p.0, x), (p.1, y));
            lemma_one_step(r.logs, (p.0, x), (p.1, y));
        }
    }
    assert(contract_of(d, 0, 0).events[1].preds[0] == EventId(0));
    assert forall|i: int, i2: int| 0 <= i < 2 && 0 <= i2 < 2 implies (hb_edge(
        d,
        f,
        #[trigger] t.ops[i],
        #[trigger] t.ops[i2],
    ) <==> i == 0 && i2 == 1) by {}
    lemma_two_op_hb(d, f, t);
}

/// **The same word once both events ran** (`ordered_parts_have_waits`): happens-before orders the
/// event and the write, no path of waits joins the two parts, and the run is refused, though they
/// do not `meet`.
proof fn control_fact_word_ran(event: EventExecution)
    ensures
        ({
            let (d, r) = (fill_deployment(fact_reader()), both_ran(fill_run(event), event));
            &&& !meet(d, r, (load_ref(0), dev(1)), (load_ref(1), dev(0)))
            &&& !ordered_parts_have_waits(d, r)
        }),
{
    let (d, r0) = (fill_deployment(fact_reader()), fill_run(event));
    let r = both_ran(r0, event);
    let (a, b): ((EventRef, DeviceId), (EventRef, DeviceId)) = (
        (load_ref(0), dev(1)),
        (load_ref(1), dev(0)),
    );
    lemma_fact_pair(event);
    lemma_fill_run(fact_reader(), fill_event(), event);
    lemma_fact_accesses();
    lemma_fill_meets(fact_reader());
    lemma_same_pair(d, r0, r, a, b, b);
    assert(d.contracts.contains_key(ContractId(0)));
    assert forall|x: (EventRef, DeviceId), y: (EventRef, DeviceId)|
        !#[trigger] part_path(r0.logs, x, y) by {
        lemma_unjoined(r0.logs, x, y);
    }
    assert(r.logs == r0.logs);
    lemma_both_ran_hb(d, r0, event);
    assert(hb(d, submitted_waits(r.logs), r.trace, 0, 1));
    assert(op_ref(r.trace.ops[0]) == a.0 && op_ref(r.trace.ops[1]) == b.0);
    assert(parts(d, r, a.0).contains(a.1)) by {
        assert(parts(d, r0, a.0).contains(a.1));
    }
    assert(parts(d, r, b.0).contains(b.1)) by {
        let l = event_of(d, r, b.0).launches;
        assert(l == seq![ex_launch(0, None)] && l[0].device == dev(0));
    }
    reveal(ordered_parts_have_waits);
}

/// **Once a copy of the image and the host's look at it both ran, happens-before orders them and no
/// path of waits is asked** (`ordered_parts_have_waits`): both may touch the image (`meet`), and
/// neither writes it (`order_meet`). The one edge here is the plan's own, which `plan_edges_logged`
/// asks about on its own.
proof fn example_copy_then_look_ran(event: EventExecution)
    ensures
        ({
            let (d, r) = (
                named_pair(checked_copy(), look_event()),
                both_ran(fill_run(event), event),
            );
            let (a, b) = ((load_ref(0), dev(1)), (load_ref(1), dev(0)));
            &&& ordered_parts_have_waits(d, r)
            &&& hb(d, submitted_waits(r.logs), r.trace, 0, 1)
            &&& parts(d, r, a.0).contains(a.1) && parts(d, r, b.0).contains(b.1) && part_logged(
                r.logs,
                a,
            ) && part_logged(r.logs, b)
            &&& meet(d, r, a, b) && !part_path(r.logs, a, b)
        }),
{
    let (copy, look) = (checked_copy(), look_event());
    let (d, r0) = (named_pair(copy, look), fill_run(event));
    let r = both_ran(r0, event);
    let (a, b): ((EventRef, DeviceId), (EventRef, DeviceId)) = (
        (load_ref(0), dev(1)),
        (load_ref(1), dev(0)),
    );
    example_copy_then_look(event);
    lemma_fill_run(copy, look, event);
    lemma_look_meets();
    lemma_same_pair(d, r0, r, a, b, b);
    assert(d.contracts.contains_key(ContractId(0)));
    assert(event_of(d, r, a.0) == copy && event_of(d, r, b.0) == look);
    assert(copy.launches.len() == 1 && look.launches.len() == 1);
    assert(copy.launches[0].device == dev(1) && look.launches[0].device == dev(0));
    assert forall|x: (EventRef, DeviceId), y: (EventRef, DeviceId)|
        !#[trigger] part_path(r0.logs, x, y) by {
        lemma_unjoined(r0.logs, x, y);
    }
    assert(r.logs == r0.logs);
    lemma_both_ran_hb(d, r0, event);
    assert(op_ref(r.trace.ops[0]) == a.0 && op_ref(r.trace.ops[1]) == b.0);
    reveal(ordered_parts_have_waits);
}

} // verus!
