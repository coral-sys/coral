//! The run: six records, record `k` runs plan `k`, on two queues of the one card.
//!
//! | Record | Queue | Call | Waits |
//! | --- | --- | --- | --- |
//! | 0 | steps | a kernel reads the output, writes page A: 7 | |
//! | 1 | copies | page A goes to the slot | on the card, for 0 |
//! | 2 | steps | a kernel reads page A, writes the output | |
//! | 3 | copies | the slot goes to page B | its call held the end of 1 |
//! | 4 | steps | a kernel reads page B, writes the output | on the card, for 3 |
//! | 5 | copies | page B goes to the same slot | its call held the end of 3 |
//!
//! Page B holds 0 until record 3, so a copy back that did nothing would show.
#[cfg(verus_keep_ghost)]
use super::deploy::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The one event of record `k`.
pub open spec fn ref_of(k: int) -> EventRef {
    EventRef { step: k as nat, unit: 0, local: 0 }
}

/// The queue of record `k`: 0 has the steps, 1 the copies.
pub open spec fn queue_of(k: int) -> nat {
    if is_copy(k) {
        1
    } else {
        0
    }
}

/// What buffer `b` holds before record `k`.
pub open spec fn held(b: int, k: int) -> u8 {
    if b == 0 {
        if k > 0 {
            7
        } else {
            0
        }
    } else if b == 1 {
        if k > 1 {
            7
        } else {
            0
        }
    } else if b == 2 {
        if k > 3 {
            7
        } else {
            0
        }
    } else {
        if k > 4 {
            8
        } else if k > 2 {
            6
        } else {
            5
        }
    }
}

/// The memory before record `k`: the four bytes.
pub open spec fn mem_at(k: int) -> Mem {
    Mem {
        bytes: IMap::new(
            |x: Addr| x == place(0) || x == place(1) || x == place(2) || x == place(3),
            |x: Addr|
                if x == place(0) {
                    held(0, k)
                } else if x == place(1) {
                    held(1, k)
                } else if x == place(2) {
                    held(2, k)
                } else {
                    held(3, k)
                },
        ),
    }
}

/// What the upload carries: the byte 7, for page B.
pub open spec fn staged_byte() -> Mem {
    Mem { bytes: IMap::new(|x: Addr| byte(2).contains(x), |x: Addr| 7u8) }
}

pub open spec fn staged_of(k: int) -> Option<Mem> {
    if k == 3 {
        Some(staged_byte())
    } else {
        None
    }
}

/// What record `k` did. An upload loads nothing that the model sees: its source is what was staged.
pub open spec fn did(k: int) -> EventExecution {
    EventExecution {
        m0: mem_at(k),
        m1: mem_at(k + 1),
        loads: if k == 3 {
            ISet::empty()
        } else {
            byte(from_of(k))
        },
        stores: byte(to_of(k)),
    }
}

/// The words that the call got: two addresses and a length.
pub open spec fn call_of(k: int) -> Sent {
    let words = seq![
        SlotWord::Ptr(Some(place(from_of(k)))),
        SlotWord::Ptr(Some(place(to_of(k)))),
        SlotWord::Scalar(Some(1), 8),
    ];
    Sent { code: Seq::empty(), words, grid: Seq::empty(), block: Seq::empty(), comm: None }
}

/// The record whose end the call of record `k` held: the copy back held that of the copy out, and
/// the next copy out that of the copy back.
pub open spec fn end_held(k: int) -> Option<int> {
    let back = Some(1int);
    if k == 3 {
        back
    } else if k == 5 {
        Some(3int)
    } else {
        None
    }
}

/// The record that `k` waits for on the card, on the other queue.
pub open spec fn waited(k: int) -> Option<int> {
    if k == 1 {
        Some(0int)
    } else if k == 4 {
        Some(3int)
    } else {
        None
    }
}

pub open spec fn known_of(k: int) -> ISet<Know> {
    ISet::new(
        |t: Know|
            (end_held(k) matches Some(i) && t == Know::Done(0, i as nat, ref_of(i), card())) || (
            waited(k) matches Some(i) && t == Know::Submitted(0, i as nat, ref_of(i), card())),
    )
}

pub open spec fn waits_of(k: int) -> ISet<Wait> {
    ISet::new(|w: Wait| waited(k) matches Some(i) && w == Wait::Device(ref_of(i), card()))
}

/// Record `k`'s entry in the card's log.
pub open spec fn entry_at(k: int) -> Submission {
    Submission::Op {
        at: ref_of(k),
        num: k as nat,
        stream: queue_of(k),
        sent: seq![call_of(k)],
        staged: staged_of(k),
        waits: waits_of(k),
        known: known_of(k),
    }
}

pub open spec fn invocation_at(k: int) -> PlanInvocation {
    let unit = UnitEvent { args: args(), events: seq![did(k)], body_values: IMap::empty() };
    PlanInvocation {
        steps: Seq::empty(),
        plan: k as nat,
        args: args(),
        names: IMap::empty(),
        units: seq![unit],
    }
}

pub open spec fn op_at(k: int) -> DeviceOp {
    let sent = IMap::new(|l: nat| l == 0, |l: nat| call_of(k));
    DeviceOp {
        step: k as nat,
        plan: k as nat,
        unit: 0,
        local: 0,
        sent,
        staged: staged_of(k),
        event: did(k),
        unfinished: ISet::empty(),
    }
}

/// **The run**, each record to its end.
pub open spec fn page_run() -> Run {
    let trace = DeviceTrace { mem0: mem_at(0), ops: Seq::new(6, |k: int| op_at(k)) };
    let logs = IMap::new(
        |x: DeviceId| x == card(),
        |x: DeviceId| Seq::new(6, |k: int| entry_at(k)),
    );
    let given = seq![(card(), 256int, 1024nat), (DeviceId(0), 4096int, 1nat)];
    Run {
        step_graph: arbitrary(),
        invocations: Seq::new(6, |k: int| invocation_at(k)),
        ingress: IMap::empty(),
        weights: IMap::empty(),
        engine_fed: ISet::empty(),
        emitted: Seq::empty(),
        trace,
        logs,
        sid: 0,
        captured: IMap::empty(),
        given,
    }
}

/// Its records and operations, one for one.
pub proof fn lemma_shape(k: int)
    requires
        0 <= k < 6,
    ensures
        page_run().invocations.len() == 6 && page_run().trace.ops.len() == 6,
        page_run().invocations[k] == invocation_at(k) && page_run().trace.ops[k] == op_at(k)
            && op_ref(op_at(k)) == ref_of(k),
        page_run().invocations[k].units[0].events[0] == did(k),
{
}

/// Record `k`'s event is that of plan `k`, and its one part is the card's.
pub proof fn lemma_ref(k: int)
    requires
        0 <= k < 6,
    ensures
        is_event(offload(), page_run(), ref_of(k)),
        event_of(offload(), page_run(), ref_of(k)) == event_at(k),
        forall|x: DeviceId| #[trigger]
            parts(offload(), page_run(), ref_of(k)).contains(x) <==> x == card(),
{
    let (d, r) = (offload(), page_run());
    lemma_plan(k);
    lemma_shape(k);
    let e = event_at(k);
    assert(event_of(d, r, ref_of(k)) == e);
    assert forall|x: DeviceId| #[trigger] parts(d, r, ref_of(k)).contains(x) <==> x == card() by {
        if x == card() {
            assert(e.launches[0].device == x);
        }
        assert(parts(d, r, ref_of(k)).contains(x) == launched_on(e, x));
    }
}

/// The records have no other events.
pub proof fn lemma_only_refs(e: EventRef)
    requires
        is_event(offload(), page_run(), e),
    ensures
        e.step < 6 && e == ref_of(e.step as int),
{
    lemma_shape(e.step as int);
}

/// The log has record `k` at entry `k`, and nothing else.
pub proof fn lemma_log()
    ensures
        forall|x: DeviceId, k: int, e: EventRef| #[trigger]
            logged(page_run().logs, x, k, e) <==> x == card() && 0 <= k < 6 && e == ref_of(k),
        forall|x: DeviceId, k: int, t: Know| #[trigger]
            knew(page_run(), x, k, t) <==> x == card() && 0 <= k < 6 && known_of(k).contains(t),
        forall|x: DeviceId, k: int|
            #![trigger page_run().logs[x][k]]
            page_run().logs.contains_key(x) && 0 <= k < page_run().logs[x].len() ==> x == card()
                && k < 6 && page_run().logs[x][k] == entry_at(k),
        page_run().logs.contains_key(card()) && page_run().logs[card()].len() == 6,
{
    let r = page_run();
    assert forall|x: DeviceId, k: int, e: EventRef| #[trigger]
        logged(r.logs, x, k, e) <==> x == card() && 0 <= k < 6 && e == ref_of(k) by {
        reveal(entry_has);
        if x == card() && 0 <= k < 6 {
            assert(r.logs[x][k] == entry_at(k));
        }
    }
    assert forall|x: DeviceId, k: int, t: Know| #[trigger]
        knew(r, x, k, t) <==> x == card() && 0 <= k < 6 && known_of(k).contains(t) by {
        if x == card() && 0 <= k < 6 {
            assert(r.logs[x][k] == entry_at(k));
        }
    }
}

/// Whose end the call of record `k` held.
pub proof fn lemma_seen(k: int, e: EventRef, x: DeviceId)
    requires
        0 <= k < 6,
    ensures
        knew_done(page_run(), card(), k, e, x) <==> x == card() && end_held(k) is Some && e
            == ref_of(end_held(k)->0),
{
    let r = page_run();
    lemma_log();
    reveal(knew_done);
    if x == card() && end_held(k) is Some && e == ref_of(end_held(k)->0) {
        assert(knew(r, card(), k, Know::Done(0, end_held(k)->0 as nat, e, x)));
    }
}

/// What the call of record `k` writes, and which bytes of the host it names.
pub proof fn lemma_bytes(k: int)
    requires
        0 <= k < 6,
    ensures
        event_write_bytes(offload(), page_run(), ref_of(k)) == byte(to_of(k)),
        host_bytes(offload(), page_run(), ref_of(k)) == (if is_copy(k) {
            byte(1)
        } else {
            ISet::<Addr>::empty()
        }),
{
    let (d, r, e) = (offload(), page_run(), event_at(k));
    lemma_ref(k);
    lemma_plan(k);
    lemma_shape(k);
    lemma_places();
    lemma_byte_view(did(k).m0, args(), to_of(k));
    assert(e.writes[0] == byte_view(to_of(k)));
    assert(event_write_bytes(d, r, ref_of(k)) =~= byte(to_of(k))) by {
        reveal(event_write_bytes);
        assert forall|x: Addr| byte(to_of(k)).contains(x) implies event_write_bytes(
            d,
            r,
            ref_of(k),
        ).contains(x) by {
            assert(view_write_bytes(did(k).m0, args(), e.writes[0]).contains(x));
        }
    }
    assert forall|b: BufferId| #[trigger] event_touches(e, b) implies b.0 < 4 && (b.0 == from_of(k)
        || b.0 == to_of(k)) && buffer_bytes(args(), frame(), b) == byte(b.0 as int) by {
        lemma_names(k, b);
        lemma_span(args(), b);
    }
    lemma_names(k, BufferId(1));
    lemma_span(args(), BufferId(1));
    let h = if is_copy(k) {
        byte(1)
    } else {
        ISet::<Addr>::empty()
    };
    assert(host_bytes(d, r, ref_of(k)) =~= h) by {
        reveal(host_bytes);
        assert(is_copy(k) ==> event_touches(e, BufferId(1)));
        assert(!is_copy(k) ==> from_of(k) != 1 && to_of(k) != 1);
        assert forall|x: Addr, b: int|
            0 <= b < 4 && b != 1 && #[trigger] byte(b).contains(x) implies !is_host(
            d.devices,
            x.device,
        ) by {
            assert(x == place(b));
        }
        assert forall|x: Addr| byte(1).contains(x) implies is_host(d.devices, x.device) by {
            assert(x == place(1));
        }
    }
}

/// Record 3 alone is an upload.
pub proof fn lemma_up(k: int)
    requires
        0 <= k < 6,
    ensures
        is_upload(offload(), page_run(), ref_of(k)) <==> k == 3,
{
    let (d, r, e) = (offload(), page_run(), event_at(k));
    lemma_ref(k);
    lemma_plan(k);
    lemma_shape(k);
    lemma_places();
    reveal(is_upload);
    lemma_span(args(), BufferId(to_of(k) as nat));
    assert(e.writes[0] == byte_view(to_of(k)) && e.writes[0].write_units[0].buffer == BufferId(
        to_of(k) as nat,
    ));
    assert(cells_in(e.writes[0].write_units, BufferId(to_of(k) as nat)));
    assert forall|w: int, b: BufferId|
        0 <= w < e.writes.len() && #[trigger] cells_in(e.writes[w].write_units, b) implies b.0
        == to_of(k) by {
        assert(e.writes[w] == byte_view(to_of(k)));
    }
}

/// The four bytes before record `k`, and that record `k` changes its own alone.
pub proof fn lemma_mem(k: int)
    requires
        0 <= k < 6,
    ensures
        forall|b: int|
            0 <= b < 4 ==> mem_at(k).bytes.contains_key(#[trigger] place(b)) && mem_at(
                k,
            ).bytes[place(b)] == held(b, k),
        same_outside(mem_at(k), mem_at(k + 1), byte(to_of(k))),
        apply(mem_at(k), did(k)) == mem_at(k + 1),
{
    lemma_places();
    let (m, m2) = (mem_at(k), mem_at(k + 1));
    assert forall|b: int| 0 <= b < 4 implies m.bytes.contains_key(#[trigger] place(b))
        && m.bytes[place(b)] == held(b, k) by {
        assert(b == 0 || b == 1 || b == 2 || b == 3);
        assert(place(0) != place(1) && place(0) != place(2) && place(0) != place(3) && place(1)
            != place(2) && place(1) != place(3) && place(2) != place(3));
    }
    assert forall|x: Addr| !byte(to_of(k)).contains(x) implies (m.bytes.contains_key(x)
        <==> #[trigger] m2.bytes.contains_key(x)) && (m.bytes.contains_key(x) ==> m.bytes[x]
        == m2.bytes[x]) by {
        assert(x != place(to_of(k)));
        assert(k == 0 || k == 1 || k == 2 || k == 3 || k == 4 || k == 5);
    }
    assert forall|x: Addr| #[trigger] byte(to_of(k)).contains(x) implies m2.bytes.contains_key(
        x,
    ) by {
        assert(x == place(to_of(k)));
    }
    assert(apply(m, did(k)).bytes =~= m2.bytes);
}

} // verus!
