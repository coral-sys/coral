//! **A slot that goes up to the card again, in a run that is written out**: one card, one host, a
//! plan that copies a byte of the card to a slot and one that copies the slot to the card. So there
//! are runs to which the rule about kept sources (`kept_uploads_ok`) applies, and the other
//! submission rules let them pass.
//!
//! | Run | What holds |
//! | --- | --- |
//! | out, back | every submission rule, with an upload out of a kept source (`lemma_a_slot_goes_up`) |
//! | out, back, back, the second handed over after the first one's end was seen | the same, for both (`lemma_a_slot_goes_up_twice`) |
//! | out, back, back, the second handed over before that | `kept_uploads_ok` holds and `slots_kept` refuses it (`lemma_the_second_too_early_is_refused`) |
//!
//! What the card left in the slot (`left`) is free: no rule about the logs reads it. What the
//! trusted assumption makes of it is in `assumption_controls`, which also has the run with a kernel
//! whose integer fact is false (invocation 3).
use super::two_gpus::*;
use crate::execution::run::past_run::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::execution::memory::*;
use coral_spec::execution::run::host_static::*;
use coral_spec::execution::run::plan_edges::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

pub mod assumption_controls;

verus! {

// ---------------------------------------------------------------- The deployment
/// The card. Device 0 is its host.
spec fn one_card() -> DeviceId {
    DeviceId(1)
}

/// The byte of buffer `b`: buffer 0 is on the card, buffer 1 is the slot.
spec fn byte_place(b: int) -> Addr {
    if b == 0 {
        Addr { device: one_card(), offset: 256 }
    } else {
        Addr { device: DeviceId(0), offset: 512 }
    }
}

spec fn ptr_to(b: int) -> ArgSlot {
    ArgSlot::Ptr { buffer: BufferId(b as nat), offset: plain(constant_linear(0)) }
}

/// The driver's copy of buffer `from`, one byte, onto the other buffer.
spec fn copy_launch(from: int) -> Launch {
    let none = Seq::empty();
    let slots = seq![
        ptr_to(from),
        ptr_to(1 - from),
        ArgSlot::Scalar { value: plain(constant_linear(1)), width: 8 },
    ];
    Launch {
        kernel: KernelId(0),
        rank: RankId(0),
        device: one_card(),
        digest: Seq::empty(),
        grid: none,
        block: none,
        peer: Some(DeviceId(0)),
        slots,
        comm: None,
    }
}

/// The copy out of buffer `from`: a readback for 0, an upload for 1.
spec fn copy_event(from: int) -> AtomicEvent {
    let none = Seq::empty();
    AtomicEvent {
        launches: seq![copy_launch(from)],
        preds: Seq::empty(),
        reads: seq![byte_view(from)],
        writes: seq![byte_view(1 - from)],
        int_pre: none,
        int_post: none,
    }
}

spec fn copy_contract(from: int) -> KernelContract {
    KernelContract {
        events: seq![copy_event(from)],
        items: plain(constant_linear(0)),
        inputs: Seq::empty(),
        body: Seq::empty(),
        outputs: Seq::empty(),
    }
}

/// Buffer `b` is the one byte of allocation `b`.
spec fn copy_frame() -> ArgFrame {
    ArgFrame {
        params: IMap::empty(),
        allocs: IMap::new(
            |a: AllocId| a.0 < 2,
            |a: AllocId|
                AllocFrame {
                    device: byte_place(a.0 as int).device,
                    tiles: seq![constant_linear(1)],
                },
        ),
        buffers: IMap::new(
            |b: BufferId| b.0 < 2,
            |b: BufferId| BufferFrame { alloc: AllocId(b.0), first: 0, count: 1 },
        ),
    }
}

/// The plan of the one copy out of buffer `from`.
spec fn copy_plan(from: int) -> ExecutionPlan {
    let (none, at) = (Seq::empty(), plain(constant_linear(0)));
    let binding = Binding {
        body_nodes: Seq::empty(),
        item_group: at,
        item_index: at,
        inputs: Seq::empty(),
        outputs: Seq::empty(),
    };
    let unit = Unit { contract: ContractId(from as nat), binding, stream: 0 };
    ExecutionPlan {
        units: seq![unit],
        streams: 1,
        sync: ISet::empty(),
        entry: none,
        exit: none,
        frame: copy_frame(),
    }
}

/// The fact that no memory meets: `-1 >= 0`.
spec fn never() -> MemAssert {
    MemAssert::AllHold {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        conclusion: plain(constant_linear(-1)),
    }
}

spec fn wild_launch() -> Launch {
    Launch { kernel: KernelId(1), slots: Seq::empty(), peer: None, ..copy_launch(0) }
}

/// A kernel that names no buffer and asks `never`. Its contract lets it store nothing, and since
/// its fact is false no assumption says that it kept to that.
spec fn wild_event() -> AtomicEvent {
    let none = Seq::empty();
    AtomicEvent {
        launches: seq![wild_launch()],
        preds: Seq::empty(),
        reads: Seq::empty(),
        writes: Seq::empty(),
        int_pre: seq![never()],
        int_post: none,
    }
}

/// The one event of plan `q`: a copy, or the kernel of plan 2.
spec fn event_in(q: int) -> AtomicEvent {
    if q == 2 {
        wild_event()
    } else {
        copy_event(q)
    }
}

spec fn contract_in(q: int) -> KernelContract {
    if q == 2 {
        KernelContract { events: seq![wild_event()], ..copy_contract(0) }
    } else {
        copy_contract(q)
    }
}

/// Plan 2 states its kernel's fact at its entry, so it is sealed like any other: whoever runs it
/// owes the fact.
spec fn plan_in(q: int) -> ExecutionPlan {
    if q == 2 {
        ExecutionPlan { entry: seq![never()], ..copy_plan(2) }
    } else {
        copy_plan(q)
    }
}

/// A host and its card; plan 0 fills the slot, plan 1 sends it, plan 2 is a kernel that asks what
/// never holds.
spec fn offload_and_restore() -> Deployment {
    let host = DeviceInfo { node: 0, kind: DeviceKind::Host, ordinal: 0 };
    let gpu = DeviceInfo {
        node: 0,
        kind: DeviceKind::Device { backend: Seq::empty() },
        ordinal: 0,
    };
    let contracts = IMap::new(|c: ContractId| c.0 < 3, |c: ContractId| contract_in(c.0 as int));
    Deployment {
        reference_graph: arbitrary(),
        cert: arbitrary(),
        contracts,
        plans: seq![plan_in(0), plan_in(1), plan_in(2)],
        devices: seq![host, gpu],
    }
}

// ---------------------------------------------------------------- The run
/// Invocation 0 is the plan out, invocation 3 the kernel, each other one the plan back. Of a copy
/// it is also the buffer that it copies from.
spec fn copied_from(k: int) -> int {
    if k == 0 {
        0
    } else if k == 3 {
        2
    } else {
        1
    }
}

/// The one event of invocation `k`.
spec fn copy_ref(k: int) -> EventRef {
    EventRef { step: k as nat, unit: 0, local: 0 }
}

spec fn copy_args() -> Args {
    Args {
        ints: IMap::empty(),
        base: IMap::new(|b: BufferId| b.0 < 2, |b: BufferId| byte_place(b.0 as int)),
    }
}

/// The card's byte is `c`, the slot's `v`.
spec fn two_bytes_hold(c: u8, v: u8) -> Mem {
    Mem {
        bytes: IMap::new(
            |x: Addr| x == byte_place(0) || x == byte_place(1),
            |x: Addr|
                if x == byte_place(0) {
                    c
                } else {
                    v
                },
        ),
    }
}

/// The byte that upload `k` sends: the 7 that the card had, and after the kernel ran the 9 that it
/// left in the slot.
spec fn byte_sent(k: int) -> u8 {
    if k == 4 {
        9
    } else {
        7
    }
}

/// What an upload that sends `v` stores.
spec fn staged_byte(v: u8) -> Mem {
    Mem { bytes: IMap::new(|x: Addr| byte_range(byte_place(0), 1).contains(x), |x: Addr| v) }
}

/// What invocation `k` did, if the card left `left` in the slot. An upload loads nothing that the
/// model sees: its source is what was staged. The kernel stored 9 into the slot, which its contract
/// does not name.
spec fn copy_step(k: int, left: u8) -> EventExecution {
    let (card, slot, none) = (
        byte_range(byte_place(0), 1),
        byte_range(byte_place(1), 1),
        ISet::empty(),
    );
    if k == 0 {
        EventExecution {
            m0: two_bytes_hold(7, 0),
            m1: two_bytes_hold(7, left),
            loads: card,
            stores: slot,
        }
    } else if k == 3 {
        EventExecution {
            m0: two_bytes_hold(7, left),
            m1: two_bytes_hold(7, 9),
            loads: none,
            stores: slot,
        }
    } else if k == 4 {
        EventExecution {
            m0: two_bytes_hold(7, 9),
            m1: two_bytes_hold(9, 9),
            loads: none,
            stores: card,
        }
    } else {
        EventExecution {
            m0: two_bytes_hold(7, left),
            m1: two_bytes_hold(7, left),
            loads: none,
            stores: card,
        }
    }
}

spec fn copy_call(from: int) -> Sent {
    let words = seq![
        SlotWord::Ptr(Some(byte_place(from))),
        SlotWord::Ptr(Some(byte_place(1 - from))),
        SlotWord::Scalar(Some(1), 8),
    ];
    Sent { code: Seq::empty(), words, grid: Seq::empty(), block: Seq::empty(), comm: None }
}

/// The call of plan `q`'s one launch. The kernel gets no word.
spec fn call_in(q: int) -> Sent {
    if q == 2 {
        Sent { words: Seq::empty(), ..copy_call(0) }
    } else {
        copy_call(q)
    }
}

/// The end of invocation `k`'s copy was seen.
spec fn copy_ended(k: int) -> Know {
    Know::Done(0, k as nat, copy_ref(k), one_card())
}

/// What the call of invocation `k` held: the end of the readback, and those of the first two
/// uploads if `seen`.
spec fn ends_held(k: int, seen: bool) -> ISet<Know> {
    ISet::new(
        |t: Know|
            (k >= 1 && t == copy_ended(0)) || (k >= 2 && seen && t == copy_ended(1)) || (k >= 3
                && seen && t == copy_ended(2)),
    )
}

spec fn copy_staged(k: int) -> Option<Mem> {
    if k == 0 || k == 3 {
        None
    } else {
        Some(staged_byte(byte_sent(k)))
    }
}

/// Invocation `k`'s entry in the card's log. All of them go on one stream.
spec fn copy_entry(k: int, seen: bool) -> Submission {
    Submission::Op {
        at: copy_ref(k),
        num: k as nat,
        stream: 0,
        sent: seq![call_in(copied_from(k))],
        staged: copy_staged(k),
        waits: ISet::empty(),
        known: ends_held(k, seen),
    }
}

spec fn copy_invocation(k: int, left: u8) -> PlanInvocation {
    let unit = UnitEvent {
        args: copy_args(),
        events: seq![copy_step(k, left)],
        body_values: IMap::empty(),
    };
    PlanInvocation {
        steps: Seq::empty(),
        plan: copied_from(k) as nat,
        args: copy_args(),
        names: IMap::empty(),
        units: seq![unit],
    }
}

spec fn copy_op(k: int, left: u8) -> DeviceOp {
    let sent = IMap::new(|l: nat| l == 0, |l: nat| call_in(copied_from(k)));
    DeviceOp {
        step: k as nat,
        plan: copied_from(k) as nat,
        unit: 0,
        local: 0,
        sent,
        staged: copy_staged(k),
        event: copy_step(k, left),
        unfinished: ISet::empty(),
    }
}

/// **The first `n` invocations of: out, back, back, the kernel, back**, each run to its end. The
/// card left `left` in the slot. The calls held the ends of the uploads before them if `seen`.
spec fn slot_run(n: nat, seen: bool, left: u8) -> Run {
    let trace = DeviceTrace {
        mem0: two_bytes_hold(7, 0),
        ops: Seq::new(n, |k: int| copy_op(k, left)),
    };
    let logs = IMap::new(
        |x: DeviceId| x == one_card(),
        |x: DeviceId| Seq::new(n, |k: int| copy_entry(k, seen)),
    );
    let (none, given) = (
        IMap::empty(),
        seq![(one_card(), 256int, 1nat), (DeviceId(0), 512int, 1nat)],
    );
    Run {
        step_graph: arbitrary(),
        invocations: Seq::new(n, |k: int| copy_invocation(k, left)),
        ingress: IMap::empty(),
        weights: IMap::empty(),
        engine_fed: ISet::empty(),
        emitted: Seq::empty(),
        trace,
        logs,
        sid: 0,
        captured: none,
        given,
    }
}

// ---------------------------------------------------------------- What its events are
/// Plan `q`: one unit, one event with one launch on the card, no edge.
proof fn lemma_in(q: int)
    requires
        0 <= q < 3,
    ensures
        ({
            let (d, k, e) = (offload_and_restore(), contract_in(q), event_in(q));
            &&& d.plans.len() == 3 && d.plans[q] == plan_in(q) && d.plans[q].units.len() == 1
                && d.plans[q].units[0].contract == ContractId(q as nat)
            &&& d.plans[q].frame == copy_frame() && d.plans[q].sync == ISet::<(nat, nat)>::empty()
                && d.plans[q].exit.len() == 0
            &&& d.contracts.contains_key(ContractId(q as nat)) && d.contracts[ContractId(q as nat)]
                == k && contract_of(d, q as nat, 0) == k
            &&& k.events.len() == 1 && k.events[0] == e && k.items == plain(constant_linear(0))
                && k.inputs.len() == 0 && k.body.len() == 0 && k.outputs.len() == 0
            &&& e.preds.len() == 0 && e.int_post.len() == 0 && e.launches.len() == 1
                && e.launches[0] == (if q == 2 {
                wild_launch()
            } else {
                copy_launch(q)
            })
            &&& e.launches[0].device == one_card() && e.launches[0].comm is None
        }),
{
    assert(offload_and_restore().plans[q] == plan_in(q));
    assert(contract_of(offload_and_restore(), q as nat, 0) == contract_in(q));
}

proof fn lemma_event(q: nat, u: int, j: int)
    requires
        q < 3,
        plan_event(offload_and_restore(), q, u, j),
    ensures
        u == 0 && j == 0 && contract_of(offload_and_restore(), q, u) == contract_in(q as int),
        contract_of(offload_and_restore(), q, u).events[j] == event_in(q as int),
{
    lemma_in(q as int);
}

/// Invocation `k`'s event, and that it is one.
proof fn lemma_ref(n: nat, seen: bool, left: u8, k: int)
    requires
        0 <= k < n,
    ensures
        is_event(offload_and_restore(), slot_run(n, seen, left), copy_ref(k)),
        event_of(offload_and_restore(), slot_run(n, seen, left), copy_ref(k)) == event_in(
            copied_from(k),
        ),
        forall|x: DeviceId| #[trigger]
            parts(offload_and_restore(), slot_run(n, seen, left), copy_ref(k)).contains(x) <==> x
                == one_card(),
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    lemma_in(copied_from(k));
    assert(r.invocations[k] == copy_invocation(k, left));
    let e = event_in(copied_from(k));
    assert(event_of(d, r, copy_ref(k)) == e);
    assert forall|x: DeviceId| #[trigger]
        parts(d, r, copy_ref(k)).contains(x) <==> x == one_card() by {
        if x == one_card() {
            assert(e.launches[0].device == x);
        }
        assert(parts(d, r, copy_ref(k)).contains(x) == launched_on(e, x));
    }
}

/// The invocations have no other events.
proof fn lemma_only_refs(n: nat, seen: bool, left: u8, e: EventRef)
    requires
        is_event(offload_and_restore(), slot_run(n, seen, left), e),
    ensures
        e.step < n && e == copy_ref(e.step as int),
{
    assert(slot_run(n, seen, left).invocations[e.step as int] == copy_invocation(
        e.step as int,
        left,
    ));
}

/// The copy out of buffer `from` names the two buffers, writes the other one, and states no fact
/// about either.
proof fn lemma_names(from: int, b: BufferId)
    requires
        from == 0 || from == 1,
    ensures
        event_touches(copy_event(from), b) <==> b.0 < 2,
        event_writes_buffer(copy_event(from), b) <==> b.0 == 1 - from,
        !event_states(copy_event(from), b),
{
    let e = copy_event(from);
    reveal(event_writes_buffer);
    let (v, w) = (byte_view(from), byte_view(1 - from));
    assert(e.reads[0] == v && e.writes[0] == w);
    assert(v.cells[0].buffer == BufferId(from as nat) && w.cells[0].buffer == BufferId(
        (1 - from) as nat,
    ) && w.write_units[0].buffer == BufferId((1 - from) as nat));
    if b.0 == from {
        assert(cells_touch(v.cells, b));
        assert(view_touches(e.reads[0], b));
    }
    if b.0 == 1 - from {
        assert(cells_touch(w.cells, b));
        assert(view_touches(e.writes[0], b));
        assert(cells_in(e.writes[0].write_units, b));
    }
    assert forall|k: int|
        0 <= k < e.reads.len() && view_touches(#[trigger] e.reads[k], b) implies b.0 == from by {
        assert(e.reads[k] == v);
    }
    assert forall|k: int|
        0 <= k < e.writes.len() && view_touches(#[trigger] e.writes[k], b) implies b.0 == 1
        - from by {
        assert(e.writes[k] == w);
    }
    assert forall|k: int|
        0 <= k < e.writes.len() && cells_in(#[trigger] e.writes[k].write_units, b) implies b.0 == 1
        - from by {
        assert(e.writes[k] == w);
    }
}

/// The kernel names no buffer.
proof fn lemma_wild_names(b: BufferId)
    ensures
        !event_touches(wild_event(), b),
        !event_states(wild_event(), b),
{
    let e = wild_event();
    assert(e.int_pre[0] == never());
    assert forall|k: int| 0 <= k < e.int_pre.len() implies !fact_loads(
        #[trigger] e.int_pre[k],
        b,
    ) by {}
}

/// Buffer `b` is one byte, whatever the arguments.
proof fn lemma_span(args: Args, b: BufferId)
    requires
        b.0 < 2,
    ensures
        buffer_span(args, copy_frame(), copy_frame().buffers[b]) == Some((0int, 1int)),
        args.base.contains_key(b) ==> buffer_bytes(args, copy_frame(), b) == byte_range(
            args.base[b],
            1,
        ),
{
    let f = copy_frame();
    let tiles = f.allocs[f.buffers[b].alloc].tiles;
    assert(tiles =~= seq![constant_linear(1)]);
    lemma_const_linear(two_bytes_hold(7, 0), args, Seq::empty(), 1);
    reveal_with_fuel(tile_offset, 2);
    assert(tile_offset(args, tiles, 1) == Some(1int));
}

/// A copy writes the byte of the one buffer, and the host byte that it names is the slot's. The
/// kernel's contract names no byte.
proof fn lemma_bytes(n: nat, seen: bool, left: u8, k: int)
    requires
        0 <= k < n,
    ensures
        k != 3 ==> event_write_bytes(offload_and_restore(), slot_run(n, seen, left), copy_ref(k))
            == byte_range(byte_place(1 - copied_from(k)), 1),
        k != 3 ==> host_bytes(offload_and_restore(), slot_run(n, seen, left), copy_ref(k))
            == byte_range(byte_place(1), 1),
        k == 3 ==> event_write_bytes(offload_and_restore(), slot_run(n, seen, left), copy_ref(k))
            == ISet::<Addr>::empty(),
        k == 3 ==> host_bytes(offload_and_restore(), slot_run(n, seen, left), copy_ref(k))
            == ISet::<Addr>::empty(),
{
    if k == 3 {
        lemma_wild_bytes(n, seen, left);
    } else {
        lemma_copy_bytes(n, seen, left, k);
    }
}

proof fn lemma_wild_bytes(n: nat, seen: bool, left: u8)
    requires
        3 < n,
    ensures
        event_write_bytes(offload_and_restore(), slot_run(n, seen, left), copy_ref(3)) == ISet::<
            Addr,
        >::empty(),
        host_bytes(offload_and_restore(), slot_run(n, seen, left), copy_ref(3)) == ISet::<
            Addr,
        >::empty(),
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    lemma_ref(n, seen, left, 3);
    assert(event_of(d, r, copy_ref(3)) == wild_event());
    assert(event_write_bytes(d, r, copy_ref(3)) =~= ISet::<Addr>::empty()) by {
        reveal(event_write_bytes);
    }
    assert(host_bytes(d, r, copy_ref(3)) =~= ISet::<Addr>::empty()) by {
        reveal(host_bytes);
        assert forall|b: BufferId| !#[trigger] event_touches(wild_event(), b) by {
            lemma_wild_names(b);
        }
    }
}

proof fn lemma_copy_bytes(n: nat, seen: bool, left: u8, k: int)
    requires
        0 <= k < n && k != 3,
    ensures
        event_write_bytes(offload_and_restore(), slot_run(n, seen, left), copy_ref(k))
            == byte_range(byte_place(1 - copied_from(k)), 1),
        host_bytes(offload_and_restore(), slot_run(n, seen, left), copy_ref(k)) == byte_range(
            byte_place(1),
            1,
        ),
{
    let (d, r, from) = (offload_and_restore(), slot_run(n, seen, left), copied_from(k));
    lemma_ref(n, seen, left, k);
    lemma_in(from);
    let e = copy_event(from);
    assert(event_of(d, r, copy_ref(k)) == e);
    assert(r.invocations[k] == copy_invocation(k, left) && r.invocations[k].units[0].events[0]
        == copy_step(k, left));
    lemma_byte_view(copy_step(k, left).m0, copy_args(), 1 - from);
    assert(e.writes[0] == byte_view(1 - from));
    assert(event_write_bytes(d, r, copy_ref(k)) =~= byte_range(byte_place(1 - from), 1)) by {
        reveal(event_write_bytes);
        assert forall|x: Addr|
            byte_range(byte_place(1 - from), 1).contains(x) implies event_write_bytes(
            d,
            r,
            copy_ref(k),
        ).contains(x) by {
            assert(view_write_bytes(copy_step(k, left).m0, copy_args(), e.writes[0]).contains(x));
        }
    }
    lemma_copy_host_bytes(n, seen, left, k);
}

proof fn lemma_copy_host_bytes(n: nat, seen: bool, left: u8, k: int)
    requires
        0 <= k < n && k != 3,
    ensures
        host_bytes(offload_and_restore(), slot_run(n, seen, left), copy_ref(k)) == byte_range(
            byte_place(1),
            1,
        ),
{
    let (d, r, from) = (offload_and_restore(), slot_run(n, seen, left), copied_from(k));
    lemma_ref(n, seen, left, k);
    lemma_in(from);
    let e = copy_event(from);
    assert(event_of(d, r, copy_ref(k)) == e);
    assert(r.invocations[k] == copy_invocation(k, left) && r.invocations[k].args == copy_args()
        && d.plans[from].frame == copy_frame());
    assert forall|b: BufferId| #[trigger] event_touches(e, b) implies b.0 < 2 && buffer_bytes(
        copy_args(),
        copy_frame(),
        b,
    ) == byte_range(byte_place(b.0 as int), 1) by {
        lemma_names(from, b);
        lemma_span(copy_args(), b);
    }
    lemma_names(from, BufferId(1));
    lemma_span(copy_args(), BufferId(1));
    assert(host_bytes(d, r, copy_ref(k)) =~= byte_range(byte_place(1), 1)) by {
        reveal(host_bytes);
    }
}

/// Each copy but the first is an upload.
proof fn lemma_up(n: nat, seen: bool, left: u8, k: int)
    requires
        0 <= k < n,
    ensures
        is_upload(offload_and_restore(), slot_run(n, seen, left), copy_ref(k)) <==> k > 0 && k != 3,
{
    let (d, r, from) = (offload_and_restore(), slot_run(n, seen, left), copied_from(k));
    lemma_ref(n, seen, left, k);
    lemma_in(from);
    reveal(is_upload);
    if k == 3 {
        assert(event_of(d, r, copy_ref(3)).launches[0].peer is None);
        return;
    }
    let e = copy_event(from);
    assert(event_of(d, r, copy_ref(k)) == e);
    assert(e.launches[0] == copy_launch(from) && d.plans[from] == copy_plan(from)
        && r.invocations[k] == copy_invocation(k, left));
    assert(e.writes[0].write_units[0].buffer == BufferId((1 - from) as nat));
    assert forall|w: int, b: BufferId|
        0 <= w < e.writes.len() && #[trigger] cells_in(e.writes[w].write_units, b) implies b.0 == 1
        - from by {
        assert(e.writes[w] == byte_view(1 - from));
    }
    assert(cells_in(e.writes[0].write_units, BufferId((1 - from) as nat)));
}

// ---------------------------------------------------------------- The slot is a kept source, and
// the plans are admitted
proof fn lemma_host_names(q: nat, u: int, j: int, b: BufferId)
    requires
        q < 3,
    ensures
        names_host_buffer(offload_and_restore(), q, u, j, b) <==> q < 2 && u == 0 && j == 0 && b.0
            == 1,
{
    let d = offload_and_restore();
    reveal(names_host_buffer);
    lemma_in(q as int);
    if plan_event(d, q, u, j) {
        lemma_event(q, u, j);
        if q == 2 {
            lemma_wild_names(b);
        } else {
            lemma_names(q as int, b);
        }
    }
    if u == 0 && j == 0 {
        assert(plan_event(d, q, u, j));
    }
}

proof fn lemma_copies_only(q: nat)
    requires
        q < 2,
    ensures
        copies_only(offload_and_restore(), q, BufferId(1), one_card(), q == 0),
{
    let (d, b) = (offload_and_restore(), BufferId(1));
    reveal(copies_only);
    lemma_in(q as int);
    lemma_host_names(q, 0, 0, b);
    assert forall|u: int, j: int| #[trigger] names_host_buffer(d, q, u, j, b) implies {
        let e = contract_of(d, q, u).events[j];
        driver_copy(d, e) && e.launches[0].device == one_card() && event_touches(e, b)
            && event_writes_buffer(e, b) == (q == 0) && (q == 0 || writes_device_buffer(d, q, e))
    } by {
        lemma_host_names(q, u, j, b);
        assert(contract_of(d, q, 0) == copy_contract(q as int));
        assert(copy_event(q as int).launches[0] == copy_launch(q as int));
        lemma_names(q as int, b);
        lemma_names(q as int, BufferId(0));
        assert(q == 1 ==> writes_device_buffer(d, q, copy_event(1))) by {
            reveal(writes_device_buffer);
            assert(d.plans[1] == copy_plan(1));
        }
    }
}

/// The invocation's arguments fit each plan.
proof fn lemma_args_fit(q: nat)
    requires
        q < 3,
    ensures
        args_ok(offload_and_restore(), q, copy_args()),
{
    lemma_in(q as int);
    assert(offload_and_restore().plans[q as int].frame == copy_frame());
    lemma_span(copy_args(), BufferId(0));
    lemma_span(copy_args(), BufferId(1));
    assert forall|b: BufferId| #[trigger] copy_frame().buffers.contains_key(b) implies buffer_span(
        copy_args(),
        copy_frame(),
        copy_frame().buffers[b],
    ) == Some((0int, 1int)) by {
        lemma_span(copy_args(), b);
    }
}

proof fn lemma_slot_kept()
    ensures
        kept_source(offload_and_restore(), 1, BufferId(1)),
{
    let (d, b) = (offload_and_restore(), BufferId(1));
    let s = ReadbackBuffer { dev: one_card(), q: 0, b };
    lemma_copies_only(0);
    lemma_copies_only(1);
    lemma_in(0);
    lemma_in(1);
    assert(d.plans[0].frame == copy_frame() && d.plans[1].frame == copy_frame());
    assert(same_size(d, 1, b, 0, b)) by {
        reveal(same_size);
        assert forall|a: Args, a2: Args| #[trigger]
            args_ok(d, 1, a) && #[trigger] args_ok(d, 0, a2) implies buffer_span(
            a,
            copy_frame(),
            copy_frame().buffers[b],
        ) == Some((0int, 1int)) && buffer_span(a2, copy_frame(), copy_frame().buffers[b]) == Some(
            (0int, 1int),
        ) by {
            lemma_span(a, b);
            lemma_span(a2, b);
        }
    }
    assert(can_run(d, 0)) by {
        reveal(can_run);
        lemma_args_fit(0);
    }
    assert(copies_fit(d, 1, b, s)) by {
        reveal(copies_fit);
    }
    reveal(kept_source);
}

/// **Verified startup's rule admits the plans.**
proof fn lemma_admitted()
    ensures
        host_buffers_have_one_use(offload_and_restore()),
{
    let d = offload_and_restore();
    lemma_in(0);
    reveal(host_buffers_have_one_use);
    assert forall|q: nat, b: BufferId| q < d.plans.len() implies #[trigger] host_buffer_users(
        d,
        q,
        b,
    ) && host_buffer_one_use(d, q, b) by {
        assert(q < 3);
        lemma_slot_kept();
        assert(host_buffer_users(d, q, b)) by {
            reveal(host_buffer_users);
            assert forall|u: int, j: int| #[trigger] names_host_buffer(d, q, u, j, b) implies {
                let e = contract_of(d, q, u).events[j];
                &&& host_run(d, e) || driver_copy(d, e)
                &&& event_touches(e, b)
                &&& driver_copy(d, e) && !event_writes_buffer(e, b) ==> host_buffer_written(
                    d,
                    q,
                    b,
                    true,
                ) || kept_source(d, q, b)
            } by {
                lemma_host_names(q, u, j, b);
                lemma_copies_only(q);
                reveal(copies_only);
                assert(b == BufferId(1));
            }
        }
        assert(host_buffer_one_use(d, q, b)) by {
            reveal(host_buffer_one_use);
            assert forall|u: int, j: int, u2: int, j2: int|
                #![trigger names_host_buffer(d, q, u, j, b), names_host_buffer(d, q, u2, j2, b)]
                names_host_buffer(d, q, u, j, b) && names_host_buffer(d, q, u2, j2, b) implies u
                == u2 && j == j2 by {
                lemma_host_names(q, u, j, b);
                lemma_host_names(q, u2, j2, b);
            }
        }
    }
}

// ---------------------------------------------------------------- What its log says
/// The log has invocation `k`'s copy at entry `k`, and nothing else.
proof fn lemma_log(n: nat, seen: bool, left: u8)
    ensures
        forall|x: DeviceId, k: int, e: EventRef| #[trigger]
            logged(slot_run(n, seen, left).logs, x, k, e) <==> x == one_card() && 0 <= k < n && e
                == copy_ref(k),
        forall|x: DeviceId, k: int, t: Know| #[trigger]
            knew(slot_run(n, seen, left), x, k, t) <==> x == one_card() && 0 <= k < n && ends_held(
                k,
                seen,
            ).contains(t),
        forall|x: DeviceId, k: int|
            #![trigger slot_run(n, seen, left).logs[x][k]]
            slot_run(n, seen, left).logs.contains_key(x) && 0 <= k < slot_run(
                n,
                seen,
                left,
            ).logs[x].len() ==> x == one_card() && k < n && slot_run(n, seen, left).logs[x][k]
                == copy_entry(k, seen),
{
    let r = slot_run(n, seen, left);
    assert forall|x: DeviceId, k: int, e: EventRef| #[trigger]
        logged(r.logs, x, k, e) <==> x == one_card() && 0 <= k < n && e == copy_ref(k) by {
        reveal(entry_has);
        if x == one_card() && 0 <= k < n {
            assert(r.logs[x][k] == copy_entry(k, seen));
        }
    }
    assert forall|x: DeviceId, k: int, t: Know| #[trigger]
        knew(r, x, k, t) <==> x == one_card() && 0 <= k < n && ends_held(k, seen).contains(t) by {
        if x == one_card() && 0 <= k < n {
            assert(r.logs[x][k] == copy_entry(k, seen));
        }
    }
}

/// Whose end the call of invocation `k` had seen.
proof fn lemma_seen(n: nat, seen: bool, left: u8, k: int, e: EventRef, x: DeviceId)
    requires
        0 <= k < n,
    ensures
        knew_done(slot_run(n, seen, left), one_card(), k, e, x) <==> x == one_card() && ((k >= 1
            && e == copy_ref(0)) || (k >= 2 && seen && e == copy_ref(1)) || (k >= 3 && seen && e
            == copy_ref(2))),
{
    let r = slot_run(n, seen, left);
    lemma_log(n, seen, left);
    reveal(knew_done);
    if k >= 1 && e == copy_ref(0) && x == one_card() {
        assert(knew(r, one_card(), k, Know::Done(0, 0, e, x)));
    }
    if k >= 2 && seen && e == copy_ref(1) && x == one_card() {
        assert(knew(r, one_card(), k, Know::Done(0, 1, e, x)));
    }
    if k >= 3 && seen && e == copy_ref(2) && x == one_card() {
        assert(knew(r, one_card(), k, Know::Done(0, 2, e, x)));
    }
}

/// The event's one launch is on the card.
proof fn lemma_one_launch(q: int)
    requires
        0 <= q < 3,
    ensures
        launches_on(event_in(q).launches, one_card()) == seq![0int],
{
    let ls = event_in(q).launches;
    lemma_in(q);
    let s = Seq::new(ls.len(), |i: int| i);
    let on = |i: int| ls[i].device == one_card();
    reveal_with_fuel(Seq::filter, 2);
    assert(s.drop_last() =~= Seq::<int>::empty());
    assert(s.last() == 0 && on(0));
    assert(s.filter(on) =~= seq![0int]);
}

/// Buffer `b` begins at its place, and offset 0 from there is that place.
proof fn lemma_place_kept(b: int)
    requires
        b == 0 || b == 1,
    ensures
        copy_args().base.contains_key(BufferId(b as nat)) && copy_args().base[BufferId(b as nat)]
            == byte_place(b),
        (Addr { device: byte_place(b).device, offset: byte_place(b).offset + 0 }) == byte_place(b),
{
}

/// Two lists of three words with the same words are one list.
proof fn lemma_three_same(a: Seq<SlotWord>, b: Seq<SlotWord>)
    requires
        a.len() == 3 && b.len() == 3 && a[0] == b[0] && a[1] == b[1] && a[2] == b[2],
    ensures
        a == b,
{
    assert(a =~= b);
}

/// What the copy's launch receives is its call's words.
proof fn lemma_call_received(from: int, m: Mem)
    requires
        from == 0 || from == 1,
    ensures
        received(copy_launch(from), copy_args(), m) == copy_call(from).words,
{
    let (a, ws, got) = (
        copy_args(),
        copy_call(from).words,
        received(copy_launch(from), copy_args(), m),
    );
    lemma_const_linear(m, a, Seq::empty(), 0);
    lemma_const_linear(m, a, Seq::empty(), 1);
    lemma_place_kept(from);
    lemma_place_kept(1 - from);
    reveal(received);
    assert(got.len() == 3 && ws.len() == 3);
    assert(got[0] == ws[0]);
    assert(got[1] == ws[1]);
    assert(got[2] == ws[2]);
    lemma_three_same(got, ws);
}

/// The launch gets two addresses and a length, all defined.
proof fn lemma_call_words(from: int, m: Mem)
    requires
        from == 0 || from == 1,
    ensures
        received(copy_launch(from), copy_args(), m) == copy_call(from).words,
        slot_words_valid(copy_call(from).words),
{
    let ws = copy_call(from).words;
    lemma_call_received(from, m);
    assert(slot_words_valid(ws)) by {
        reveal(slot_words_valid);
        reveal(slot_word_valid);
        assert(slot_word_valid(ws[0]) && slot_word_valid(ws[1]) && slot_word_valid(ws[2]));
    }
}

/// The kernel's launch gets no word.
proof fn lemma_wild_words(m: Mem)
    ensures
        received(wild_launch(), copy_args(), m) == Seq::<SlotWord>::empty(),
        slot_words_valid(Seq::<SlotWord>::empty()),
{
    assert(received(wild_launch(), copy_args(), m) =~= Seq::<SlotWord>::empty()) by {
        reveal(received);
    }
    reveal(slot_words_valid);
}

/// The calls are those that the plans' launches say.
proof fn lemma_sents(n: nat, seen: bool, left: u8, k: int)
    requires
        0 <= k < n,
    ensures
        calls_match_launches(
            offload_and_restore(),
            slot_run(n, seen, left),
            copy_ref(k),
            one_card(),
            seq![call_in(copied_from(k))],
        ),
{
    let (d, r, from, m) = (
        offload_and_restore(),
        slot_run(n, seen, left),
        copied_from(k),
        copy_step(k, left).m0,
    );
    lemma_ref(n, seen, left, k);
    lemma_in(from);
    lemma_one_launch(from);
    if from == 2 {
        lemma_wild_words(m);
    } else {
        lemma_call_words(from, m);
    }
    assert(r.invocations[k] == copy_invocation(k, left) && r.invocations[k].units[0].events[0]
        == copy_step(k, left));
    let (l, s) = (event_in(from).launches[0], call_in(from));
    assert(s.words == received(l, copy_args(), m) && slot_words_valid(s.words));
    assert(event_of(d, r, copy_ref(k)).launches[0] == l);
    assert(dims_eval(m, copy_args(), l.grid, s.grid) && dims_eval(
        m,
        copy_args(),
        l.block,
        s.block,
    ));
    assert(sent_matches(d, r, copy_ref(k), 0, s)) by {
        reveal(sent_matches);
    }
    reveal(calls_match_launches);
}

// ---------------------------------------------------------------- The rule about kept sources
/// Entry `k` is an upload out of the slot, a kept source.
proof fn lemma_kept_upload(n: nat, seen: bool, left: u8, k: int)
    requires
        1 <= k < n && k != 3,
    ensures
        kept_upload(offload_and_restore(), slot_run(n, seen, left), one_card(), k, copy_ref(k)),
{
    let r = slot_run(n, seen, left);
    lemma_log(n, seen, left);
    lemma_ref(n, seen, left, k);
    lemma_in(1);
    lemma_up(n, seen, left, k);
    lemma_slot_kept();
    lemma_names(1, BufferId(1));
    assert(r.logs[one_card()][k] == copy_entry(k, seen) && r.invocations[k] == copy_invocation(
        k,
        left,
    ));
    reveal(kept_upload);
}

/// The readback, entry 0, filled the slot that upload `k` sends.
proof fn lemma_filled(n: nat, seen: bool, left: u8, k: int)
    requires
        1 <= k < n && k != 3,
    ensures
        filled_by(
            offload_and_restore(),
            slot_run(n, seen, left),
            one_card(),
            (k, copy_ref(k)),
            (0, copy_ref(0)),
        ),
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    lemma_log(n, seen, left);
    lemma_ref(n, seen, left, 0);
    lemma_bytes(n, seen, left, k);
    lemma_bytes(n, seen, left, 0);
    lemma_up(n, seen, left, 0);
    lemma_in(0);
    assert(r.logs[one_card()][0] == copy_entry(0, seen));
    assert(is_readback(d, r, one_card(), copy_ref(0))) by {
        reveal(is_readback);
        assert(copy_event(0).launches[0] == copy_launch(0));
    }
    assert(byte_range(byte_place(1), 1).contains(byte_place(1)));
    reveal(filled_by);
}

/// Upload `k` copies the slot to the card's byte.
proof fn lemma_sent_back(n: nat, seen: bool, left: u8, k: int)
    requires
        1 <= k < n && k != 3,
    ensures
        sends_the_slot(
            offload_and_restore(),
            slot_run(n, seen, left),
            copy_entry(k, seen),
            copy_ref(k),
        ),
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    lemma_bytes(n, seen, left, k);
    let (c, sent) = ((byte_place(1), byte_place(0), 1nat), copy_entry(k, seen)->Op_sent);
    assert(sent[0] == copy_call(1) && copy_entry(k, seen)->Op_staged == Some(
        staged_byte(byte_sent(k)),
    ));
    assert(one_copy(sent[0], c));
    assert(byte_range(c.0, c.2) == host_bytes(d, r, copy_ref(k)) && byte_range(c.1, c.2)
        == event_write_bytes(d, r, copy_ref(k)));
    reveal(sends_the_slot);
}

/// It sent what `m` has in the slot exactly if that is the byte it stored.
proof fn lemma_sent_left(k: int, seen: bool, m: Mem)
    requires
        1 <= k && k != 3,
    ensures
        sent_what_was_left(copy_entry(k, seen), m) <==> m.bytes.contains_key(byte_place(1))
            && m.bytes[byte_place(1)] == byte_sent(k),
{
    let (c, sent, b) = (
        (byte_place(1), byte_place(0), 1nat),
        copy_entry(k, seen)->Op_sent,
        staged_byte(byte_sent(k)),
    );
    assert(sent.len() == 1 && sent[0] == copy_call(1) && copy_entry(k, seen)->Op_staged == Some(b));
    assert(one_copy(sent[0], c));
    assert(addr_plus(c.0, 0) == byte_place(1) && addr_plus(c.1, 0) == byte_place(0));
    assert(byte_range(byte_place(0), 1).contains(byte_place(0)));
    assert(b.bytes.contains_key(byte_place(0)) && b.bytes[byte_place(0)] == byte_sent(k));
    reveal(sent_what_was_left);
    assert forall|c2: (Addr, Addr, nat), i: int|
        #![trigger one_copy(sent[0], c2), addr_plus(c2.0, i)]
        one_copy(sent[0], c2) && 0 <= i < c2.2 implies addr_plus(c2.0, i) == byte_place(1)
        && addr_plus(c2.1, i) == byte_place(0) by {
        let w = seq![
            SlotWord::Ptr(Some(c2.0)),
            SlotWord::Ptr(Some(c2.1)),
            SlotWord::Scalar(Some(c2.2 as int), 8),
        ];
        assert(sent[0].words == w && w[0] == sent[0].words[0] && w[1] == sent[0].words[1] && w[2]
            == sent[0].words[2]);
    }
}

/// **Upload `k` sends what the readback brought**: the readback is entry 0, its end was seen, and
/// nothing wrote the slot since.
proof fn lemma_kept_from(n: nat, seen: bool, left: u8, k: int)
    requires
        1 <= k < n && k != 3,
    ensures
        kept_from(
            offload_and_restore(),
            slot_run(n, seen, left),
            one_card(),
            (k, copy_ref(k)),
            (0, copy_ref(0)),
        ),
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    lemma_filled(n, seen, left, k);
    lemma_sent_back(n, seen, left, k);
    assert(r.logs[one_card()][k] == copy_entry(k, seen));
    assert(knew_or_later(d, r, one_card(), k, copy_ref(0), one_card())) by {
        reveal(knew_or_later);
        lemma_seen(n, seen, left, k, copy_ref(0), one_card());
    }
    assert(slot_untouched(d, r, one_card(), copy_ref(k), copy_ref(0))) by {
        reveal(slot_untouched);
        lemma_log(n, seen, left);
        lemma_bytes(n, seen, left, k);
        assert forall|x: DeviceId, n2: int, e2: EventRef| #[trigger]
            logged(r.logs, x, n2, e2) && is_event(d, r, e2) && ref_lt(
                copy_ref(0),
                e2,
            ) implies event_write_bytes(d, r, e2).disjoint(host_bytes(d, r, copy_ref(k))) by {
            lemma_bytes(n, seen, left, n2);
        }
    }
    reveal(kept_from);
}

proof fn lemma_kept_rule(n: nat, seen: bool, left: u8)
    ensures
        kept_uploads_ok(offload_and_restore(), slot_run(n, seen, left)),
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    reveal(kept_uploads_ok);
    assert forall|x: DeviceId, k: int, e: EventRef| #[trigger]
        kept_upload(d, r, x, k, e) implies kept_from(d, r, x, (k, e), (0, copy_ref(0))) by {
        reveal(kept_upload);
        lemma_log(n, seen, left);
        lemma_up(n, seen, left, k);
        lemma_kept_from(n, seen, left, k);
    }
}

// ---------------------------------------------------------------- The other rules
/// Two entries are joined by their stream, the earlier one first, and by nothing else.
proof fn lemma_waits(
    n: nat,
    seen: bool,
    left: u8,
    e: EventRef,
    x: DeviceId,
    e2: EventRef,
    y: DeviceId,
)
    ensures
        waits_for(slot_run(n, seen, left).logs, (e, x), (e2, y)) <==> x == one_card() && y
            == one_card() && e.step < e2.step < n && e == copy_ref(e.step as int) && e2 == copy_ref(
            e2.step as int,
        ),
{
    let logs = slot_run(n, seen, left).logs;
    lemma_log(n, seen, left);
    reveal(waits_for);
    reveal(wait_kind);
    reveal(stream_wait);
    reveal(captured_wait);
    reveal(device_wait);
    reveal(host_seen_wait);
    if x == one_card() && y == one_card() && e.step < e2.step < n && e == copy_ref(e.step as int)
        && e2 == copy_ref(e2.step as int) {
        let (i, j) = (e.step as int, e2.step as int);
        assert(logs[one_card()][i] == copy_entry(i, seen) && logs[one_card()][j] == copy_entry(
            j,
            seen,
        ));
        assert(logged(logs, one_card(), i, e) && logged(logs, one_card(), j, e2));
    }
}

/// Along a chain of happens-before edges the invocations rise.
proof fn lemma_chain_rises(n: nat, seen: bool, left: u8, path: Seq<int>, k: int)
    requires
        1 <= k < path.len(),
        forall|i: int| 0 <= i < path.len() ==> 0 <= #[trigger] path[i] < n,
        forall|i: int|
            #![trigger path[i]]
            0 <= i < path.len() - 1 ==> hb_edge(
                offload_and_restore(),
                submitted_waits(slot_run(n, seen, left).logs),
                slot_run(n, seen, left).trace.ops[path[i]],
                slot_run(n, seen, left).trace.ops[path[i + 1]],
            ),
    ensures
        path[0] < path[k],
    decreases k,
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    if k > 1 {
        lemma_chain_rises(n, seen, left, path, k - 1);
    }
    let (i, j) = (path[k - 1], path[k]);
    let (a, b) = (r.trace.ops[i], r.trace.ops[j]);
    assert(path[(k - 1) + 1] == j);
    assert(hb_edge(d, submitted_waits(r.logs), a, b));
    assert(a == copy_op(i, left) && b == copy_op(j, left));
    if a.step == b.step {
        lemma_in(copied_from(i));
    }
    reveal(submitted_waits);
    let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger]
        waits_for(r.logs, (op_ref(a), x), (op_ref(b), y));
    lemma_waits(n, seen, left, op_ref(a), x, op_ref(b), y);
}

/// What happens before an invocation is an earlier one.
proof fn lemma_not_after(n: nat, seen: bool, left: u8, i: int, j: int)
    requires
        hb(
            offload_and_restore(),
            submitted_waits(slot_run(n, seen, left).logs),
            slot_run(n, seen, left).trace,
            i,
            j,
        ),
    ensures
        0 <= i < j < n,
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    let path = choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == i && path.last() == j && (forall|k: int|
            0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len()) && (forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(
                d,
                submitted_waits(r.logs),
                r.trace.ops[path[k]],
                r.trace.ops[path[k + 1]],
            ));
    lemma_chain_rises(n, seen, left, path, path.len() - 1);
}

/// No plan has an edge.
proof fn lemma_no_edges(n: nat, seen: bool, left: u8)
    ensures
        plan_edges_logged(offload_and_restore(), slot_run(n, seen, left)),
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    reveal(plan_edges_logged);
    assert forall|e1: EventRef, e2: EventRef| !#[trigger] plan_edge(d, r, e1, e2) by {
        reveal(plan_edge);
        if plan_edge(d, r, e1, e2) {
            lemma_only_refs(n, seen, left, e2);
            lemma_ref(n, seen, left, e2.step as int);
            lemma_in(copied_from(e2.step as int));
            assert(r.invocations[e2.step as int] == copy_invocation(e2.step as int, left));
        }
    }
}

/// Every order that is asked is a wait of the stream.
proof fn lemma_parts_waited(n: nat, seen: bool, left: u8)
    ensures
        ordered_parts_have_waits(offload_and_restore(), slot_run(n, seen, left)),
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    reveal(ordered_parts_have_waits);
    assert forall|i: int, i2: int, d1: DeviceId, d2: DeviceId|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] hb(
            d,
            submitted_waits(r.logs),
            r.trace,
            i,
            i2,
        ) && parts(d, r, op_ref(r.trace.ops[i])).contains(d1) && parts(
            d,
            r,
            op_ref(r.trace.ops[i2]),
        ).contains(d2) && #[trigger] order_meet(
            d,
            r,
            (op_ref(r.trace.ops[i]), d1),
            (op_ref(r.trace.ops[i2]), d2),
        ) implies part_path(
        r.logs,
        (op_ref(r.trace.ops[i]), d1),
        (op_ref(r.trace.ops[i2]), d2),
    ) by {
        assert(r.trace.ops[i] == copy_op(i, left) && r.trace.ops[i2] == copy_op(i2, left));
        lemma_ref(n, seen, left, i);
        lemma_ref(n, seen, left, i2);
        lemma_not_after(n, seen, left, i, i2);
        lemma_waits(n, seen, left, copy_ref(i), one_card(), copy_ref(i2), one_card());
        let p = seq![(copy_ref(i), one_card()), (copy_ref(i2), one_card())];
        assert(part_link(r.logs, p, 0));
        assert(p.len() == 2 && p[0] == (copy_ref(i), one_card()) && p.last() == (
            copy_ref(i2),
            one_card(),
        ));
    }
}

proof fn lemma_waited(n: nat, seen: bool, left: u8)
    ensures
        waits_cover_hb(offload_and_restore(), slot_run(n, seen, left)),
        fences_forward(slot_run(n, seen, left)),
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    lemma_no_edges(n, seen, left);
    lemma_parts_waited(n, seen, left);
    assert forall|e: EventRef, e2: EventRef| #[trigger]
        run_fences(r).contains((e, e2)) implies ref_lt(e, e2) by {
        reveal(run_fences);
        reveal(submitted_waits);
        let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger] waits_for(r.logs, (e, x), (e2, y));
        lemma_waits(n, seen, left, e, x, e2, y);
    }
}

/// The rules over the tokens.
proof fn lemma_entry_tokens(n: nat, seen: bool, left: u8)
    ensures
        tokens_ok(slot_run(n, seen, left)),
{
    let r = slot_run(n, seen, left);
    lemma_log(n, seen, left);
    reveal(tokens_ok);
    assert forall|x: DeviceId, k: int, t: Know| #[trigger] knew(r, x, k, t) implies (
    t matches Know::Done(s, num, e, y) && s == 0 && y == one_card() && num < k && e == copy_ref(
        num as int,
    ) && logged(r.logs, y, num as int, e) && entry_num(r.logs[y][num as int]) == num) by {
        let j = if t == copy_ended(0) {
            0int
        } else if t == copy_ended(1) {
            1int
        } else {
            2int
        };
        assert(r.logs[one_card()][j] == copy_entry(j, seen) && r.logs[one_card()][k] == copy_entry(
            k,
            seen,
        ));
        assert(logged(r.logs, one_card(), j, copy_ref(j)));
    }
}

/// The rules over each entry by itself, and over the tokens.
proof fn lemma_entries(n: nat, seen: bool, left: u8)
    ensures
        submitted_launches_ok(offload_and_restore(), slot_run(n, seen, left)),
        uploads_staged(offload_and_restore(), slot_run(n, seen, left)),
        waits_named(offload_and_restore(), slot_run(n, seen, left)),
        waits_backed_by_tokens(offload_and_restore(), slot_run(n, seen, left)),
        replays_match(offload_and_restore(), slot_run(n, seen, left)),
        submissions_at_most_once(slot_run(n, seen, left)),
        logs_ordered(slot_run(n, seen, left)),
        tokens_ok(slot_run(n, seen, left)),
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    lemma_log(n, seen, left);
    assert forall|x: DeviceId, k: int|
        #![trigger r.logs[x][k]]
        r.logs.contains_key(x) && 0 <= k < r.logs[x].len() implies r.logs[x][k] == copy_entry(
        k,
        seen,
    ) && x == one_card() && is_event(d, r, copy_ref(k)) && parts(d, r, copy_ref(k)).contains(x)
        && d.contracts.contains_key(plan_unit(d, r.invocations[k].plan, 0).contract)
        && calls_match_launches(d, r, copy_ref(k), x, seq![call_in(copied_from(k))]) && (is_upload(
        d,
        r,
        copy_ref(k),
    ) <==> k > 0 && k != 3) && (k > 0 && k != 3 ==> staged_byte(byte_sent(k)).bytes.dom()
        == event_write_bytes(d, r, copy_ref(k))) by {
        lemma_ref(n, seen, left, k);
        lemma_sents(n, seen, left, k);
        lemma_up(n, seen, left, k);
        lemma_bytes(n, seen, left, k);
        lemma_in(copied_from(k));
        assert(r.invocations[k] == copy_invocation(k, left));
        assert(staged_byte(byte_sent(k)).bytes.dom() =~= byte_range(byte_place(0), 1));
    }
    assert(uploads_staged(d, r)) by {
        reveal(uploads_staged);
    }
    assert(waits_named(d, r)) by {
        reveal(waits_named);
    }
    assert(waits_backed_by_tokens(d, r)) by {
        reveal(waits_backed_by_tokens);
    }
    assert(replays_match(d, r)) by {
        reveal(replays_match);
        reveal(replay_ok);
    }
    assert(submissions_at_most_once(r)) by {
        reveal(submissions_at_most_once);
    }
    assert(logs_ordered(r)) by {
        reveal(logs_ordered);
    }
    lemma_entry_tokens(n, seen, left);
}

/// No host has a log, no launch is on one, no launch is part of a collective, and each entry's copy
/// is in the trace.
proof fn lemma_quiet_rules(n: nat, seen: bool, left: u8)
    ensures
        comm_ordered(offload_and_restore(), slot_run(n, seen, left)),
        host_order_ok(offload_and_restore(), slot_run(n, seen, left)),
        host_waits_ran(offload_and_restore(), slot_run(n, seen, left)),
        host_parts_logged(offload_and_restore(), slot_run(n, seen, left)),
        ops_name_events(slot_run(n, seen, left)),
        early_parts_apart(offload_and_restore(), slot_run(n, seen, left)),
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    lemma_log(n, seen, left);
    assert(!is_host(d.devices, one_card()));
    assert forall|k: int| 0 <= k < n implies #[trigger] r.trace.ops[k] == copy_op(k, left)
        && op_ref(copy_op(k, left)) == copy_ref(k) && r.invocations[k] == copy_invocation(
        k,
        left,
    ) by {}
    assert(comm_ordered(d, r)) by {
        reveal(comm_ordered);
        assert forall|e: EventRef| is_event(d, r, e) implies #[trigger] comm_of(
            d,
            r,
            e,
        ) is None by {
            lemma_only_refs(n, seen, left, e);
            lemma_ref(n, seen, left, e.step as int);
            lemma_in(copied_from(e.step as int));
        }
    }
    assert forall|x: DeviceId, k: int, e: EventRef, y: DeviceId| #[trigger]
        knew_done(r, x, k, e, y) implies y == one_card() by {
        reveal(knew_done);
    }
    assert(host_order_ok(d, r)) by {
        reveal(host_order_ok);
    }
    assert(host_waits_ran(d, r)) by {
        reveal(host_waits_ran);
    }
    assert(host_parts_logged(d, r)) by {
        reveal(host_parts_logged);
        assert forall|i: int, x: DeviceId|
            0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(
                x,
            ) implies x == one_card() by {
            lemma_ref(n, seen, left, i);
        }
    }
    assert(ops_name_events(r)) by {
        reveal(ops_name_events);
    }
    assert(early_parts_apart(d, r)) by {
        reveal(early_parts_apart);
        assert forall|e: EventRef, x: DeviceId| #[trigger]
            part_logged(r.logs, (e, x)) implies op_present(r, e) by {
            reveal(part_logged);
            reveal(op_present);
            let k = choose|k: int| #[trigger] logged(r.logs, x, k, e);
            assert(op_ref(r.trace.ops[k]) == e);
        }
    }
}

/// The slot is kept while a copy uses it: the readback's end was seen before each upload, and each
/// upload's before the next.
proof fn lemma_slots(n: nat, seen: bool, left: u8)
    requires
        n <= 2 || (n <= 5 && seen),
    ensures
        slots_kept(offload_and_restore(), slot_run(n, seen, left)),
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    lemma_log(n, seen, left);
    reveal(slots_kept);
    assert forall|x: DeviceId, k: int, y: DeviceId, k2: int, e: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, x, k, e) && #[trigger] logged(r.logs, y, k2, e2) && staged_at(r, x, k)
            && ref_lt(e, e2) implies event_write_bytes(d, r, e2).disjoint(host_bytes(d, r, e)) by {
        assert(k2 > 0);
        lemma_bytes(n, seen, left, k);
        lemma_bytes(n, seen, left, k2);
    }
    assert forall|x: DeviceId, k: int, y: DeviceId, k2: int, e: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, x, k, e) && #[trigger] logged(r.logs, y, k2, e2) && is_upload(d, r, e)
            && staged_at(r, y, k2) && ref_lt(e, e2) implies knew_or_later(d, r, y, k2, e, x) by {
        lemma_up(n, seen, left, k);
        lemma_seen(n, seen, left, k2, e, x);
        reveal(knew_or_later);
    }
    assert forall|x: DeviceId, k: int, e: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, x, k, e) && staged_at(r, x, k) && is_event(d, r, e2) && ref_lt(e2, e) && !(
        #[trigger] event_write_bytes(d, r, e2)).disjoint(host_bytes(d, r, e)) implies event_of(
        d,
        r,
        e2,
    ).launches.len() > 0 && forall|y: DeviceId| #[trigger]
        parts(d, r, e2).contains(y) ==> knew_or_later(d, r, x, k, e2, y) by {
        lemma_only_refs(n, seen, left, e2);
        lemma_ref(n, seen, left, e2.step as int);
        lemma_bytes(n, seen, left, k);
        lemma_bytes(n, seen, left, e2.step as int);
        if e2.step > 0 {
            assert(byte_range(byte_place(0), 1).disjoint(byte_range(byte_place(1), 1)));
        }
        lemma_seen(n, seen, left, k, e2, one_card());
        reveal(knew_or_later);
    }
}

proof fn lemma_all_rules(n: nat, seen: bool, left: u8)
    requires
        n <= 2 || (n <= 5 && seen),
    ensures
        submission_prefix_rules(offload_and_restore(), slot_run(n, seen, left)),
{
    reveal(submission_prefix_rules);
    lemma_entries(n, seen, left);
    lemma_quiet_rules(n, seen, left);
    lemma_waited(n, seen, left);
    lemma_kept_rule(n, seen, left);
    lemma_slots(n, seen, left);
}

// ---------------------------------------------------------------- The three runs
/// **A slot that a readback filled goes up**: the plans are admitted, the run keeps every
/// submission rule, and its second entry is an upload out of a kept source.
proof fn lemma_a_slot_goes_up()
    ensures
        host_buffers_have_one_use(offload_and_restore()),
        submission_prefix_rules(offload_and_restore(), slot_run(2, false, 7)),
        kept_upload(offload_and_restore(), slot_run(2, false, 7), one_card(), 1, copy_ref(1)),
{
    lemma_admitted();
    lemma_all_rules(2, false, 7);
    lemma_kept_upload(2, false, 7, 1);
}

/// **It goes up a second time**, handed over once the end of the first was seen: every rule holds,
/// and both are uploads out of a kept source.
proof fn lemma_a_slot_goes_up_twice()
    ensures
        submission_prefix_rules(offload_and_restore(), slot_run(3, true, 7)),
        kept_upload(offload_and_restore(), slot_run(3, true, 7), one_card(), 1, copy_ref(1)),
        kept_upload(offload_and_restore(), slot_run(3, true, 7), one_card(), 2, copy_ref(2)),
{
    lemma_all_rules(3, true, 7);
    lemma_kept_upload(3, true, 7, 1);
    lemma_kept_upload(3, true, 7, 2);
}

/// **The second one handed over before that end is refused, by `slots_kept`**: `kept_uploads_ok`
/// asks nothing of the first one's end and holds.
proof fn lemma_the_second_too_early_is_refused()
    ensures
        kept_uploads_ok(offload_and_restore(), slot_run(3, false, 7)),
        !slots_kept(offload_and_restore(), slot_run(3, false, 7)),
        !submission_prefix_rules(offload_and_restore(), slot_run(3, false, 7)),
{
    let (d, r) = (offload_and_restore(), slot_run(3, false, 7));
    lemma_kept_rule(3, false, 7);
    lemma_log(3, false, 7);
    lemma_up(3, false, 7, 1);
    lemma_bytes(3, false, 7, 1);
    lemma_bytes(3, false, 7, 2);
    assert(!knew_or_later(d, r, one_card(), 2, copy_ref(1), one_card())) by {
        reveal(knew_or_later);
        lemma_seen(3, false, 7, 2, copy_ref(1), one_card());
        lemma_seen(3, false, 7, 2, copy_ref(2), one_card());
    }
    assert(!slots_kept(d, r)) by {
        reveal(slots_kept);
        assert(r.logs[one_card()][2] == copy_entry(2, false));
        assert(logged(r.logs, one_card(), 1, copy_ref(1)) && logged(
            r.logs,
            one_card(),
            2,
            copy_ref(2),
        ) && staged_at(r, one_card(), 2));
        assert(host_bytes(d, r, copy_ref(1)).contains(byte_place(1)) && host_bytes(
            d,
            r,
            copy_ref(2),
        ).contains(byte_place(1)));
    }
    reveal(submission_prefix_rules);
}

} // verus!
