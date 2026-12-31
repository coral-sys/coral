//! Runs observed part way, on a small two-GPU plan (`cut_deployment`) that other controls reuse. A
//! run whose record is half submitted and whose collective is half done keeps every rule. Beside it
//! stand runs that are refused: a part waited for that still runs, a page overwritten while it is
//! read, an early part that nothing orders, and two names for one byte.
mod early;

#[cfg(verus_keep_ghost)]
use crate::no_kept_uploads::lemma_cards_kept;
#[cfg(verus_keep_ghost)]
use crate::control_fixture::*;
#[cfg(verus_keep_ghost)]
use crate::submit_controls::*;
#[cfg(verus_keep_ghost)]
use crate::submit_order_controls::*;
#[cfg(verus_keep_ghost)]
use crate::vendor_assumption_controls::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::plan_edges::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::meet_proof::lemma_joints_meet;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::early_part_conflict::{
    lemma_unordered_early_write_refused, lemma_early_joined,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
pub(crate) use early::{lemma_consults_first_byte, lemma_cut_page, lemma_writes_first_byte};

verus! {

// ---------------------------------------------------------------- A run cut in the middle
/// The launches of unit `u`: units 0 and 2 are all-reduces of GPUs 1 and 2 on one communicator,
/// each GPU handed its own buffer; unit 1 is a kernel on GPU 1 that names no buffer.
pub(crate) open spec fn cut_launches(u: nat) -> Seq<Launch> {
    if u == 1 {
        seq![ex_launch(1, None)]
    } else {
        seq![slot_launch(1, seq![0], Some(CommId(0))), slot_launch(2, seq![1], Some(CommId(0)))]
    }
}

/// Unit `u`'s contract. An all-reduce reads and writes both buffers.
pub(crate) open spec fn cut_contract(u: nat) -> KernelContract {
    if u == 1 {
        ex_contract(cut_launches(1), Seq::empty(), Seq::empty())
    } else {
        ex_contract(
            cut_launches(u),
            seq![ex_view(0, false), ex_view(1, false)],
            seq![ex_view(0, true), ex_view(1, true)],
        )
    }
}

/// Two buffers of four bytes: buffer 0 on GPU 1, buffer 1 on GPU 2.
pub(crate) open spec fn cut_frame() -> ArgFrame {
    ArgFrame {
        params: IMap::empty(),
        allocs: IMap::new(
            |a: AllocId| a.0 < 2,
            |a: AllocId| AllocFrame { device: dev(a.0 + 1), tiles: seq![ex_linear(4)] },
        ),
        buffers: IMap::new(
            |b: BufferId| b.0 < 2,
            |b: BufferId| BufferFrame { alloc: AllocId(b.0), first: 0, count: 1 },
        ),
    }
}

/// Where buffer `b` lies: at address 256 on GPU 1 or 512 on GPU 2, as real allocations start at
/// multiples of 256.
pub(crate) open spec fn cut_base(b: nat) -> Addr {
    Addr { device: dev(b + 1), offset: 256 * (b as int + 1) }
}

/// The device memory the run was given: one allocation a buffer.
pub(crate) open spec fn cut_given() -> Seq<(DeviceId, int, nat)> {
    seq![(dev(1), cut_base(0).offset, 4), (dev(2), cut_base(1).offset, 4)]
}

/// The arguments of every record.
pub(crate) open spec fn cut_args() -> Args {
    Args {
        ints: IMap::empty(),
        base: IMap::new(|b: BufferId| b.0 < 2, |b: BufferId| cut_base(b.0)),
    }
}

/// One plan of those three units, the first all-reduce before the second.
pub(crate) open spec fn cut_deployment() -> Deployment {
    Deployment {
        contracts: IMap::new(|c: ContractId| c.0 < 3, |c: ContractId| cut_contract(c.0)),
        plans: seq![
            ExecutionPlan {
                units: Seq::new(
                    3,
                    |u: int|
                        Unit { contract: ContractId(u as nat), binding: arbitrary(), stream: 0 },
                ),
                streams: 1,
                sync: only((0, 2)),
                entry: Seq::empty(),
                exit: Seq::empty(),
                frame: cut_frame(),
            },
        ],
        ..apart_deployment(2)
    }
}

/// The call of unit `u` on GPU `g`: an all-reduce gets the address of that GPU's buffer and runs on
/// communicator 0, at the GPU's rank in it.
pub(crate) open spec fn cut_call(u: nat, g: nat) -> Sent {
    Sent {
        words: if u == 1 {
            Seq::empty()
        } else {
            seq![SlotWord::Ptr(Some(cut_base((g - 1) as nat)))]
        },
        comm: comm_at(
            cut_launches(u),
            if g == 2 {
                1int
            } else {
                0int
            },
        ),
        ..bare_call()
    }
}

/// GPU `g`'s entry for unit `u`, numbered `num`: one call, no wait, no token.
spec fn cut_entry(u: nat, g: nat, num: nat) -> Submission {
    Submission::Op {
        at: at(0, u),
        num,
        stream: 0,
        sent: seq![cut_call(u, g)],
        staged: None,
        waits: ISet::empty(),
        known: ISet::empty(),
    }
}

/// The run, observed while the host is still handing over the record. GPU 1 was handed the first
/// collective and its kernel; GPU 2 was handed both collectives. GPU 1's part of the second one is
/// missing, so that collective is not in the trace. The trace holds the first collective, still
/// running on the devices `running`, and then GPU 1's kernel.
spec fn cut_run(running: ISet<DeviceId>, event: EventExecution) -> Run {
    let unit = UnitEvent { args: cut_args(), events: seq![event], body_values: IMap::empty() };
    Run {
        invocations: seq![
            PlanInvocation { args: cut_args(), units: seq![unit, unit, unit], ..copy_invocation() },
        ],
        trace: DeviceTrace {
            mem0: event.m0,
            ops: seq![DeviceOp { unfinished: running, ..ran(0, event) }, ran(1, event)],
        },
        given: cut_given(),
        ..run_of(
            two_logs(
                seq![cut_entry(0, 1, 3), cut_entry(1, 1, 4)],
                seq![cut_entry(0, 2, 3), cut_entry(2, 2, 5)],
            ),
        )
    }
}

/// What the plan's units and the two logs are.
proof fn lemma_cut_logs(running: ISet<DeviceId>, event: EventExecution)
    ensures
        ({
            let (d, r) = (cut_deployment(), cut_run(running, event));
            &&& forall|x: DeviceId, n: int, e: EventRef| #[trigger]
                logged(r.logs, x, n, e) <==> (x == dev(1) && 0 <= n < 2 && e == at(0, n as nat))
                    || (x == dev(2) && 0 <= n < 2 && e == at(0, 2 * n as nat))
            &&& forall|x: DeviceId, n: int, k: Know| !#[trigger] knew(r, x, n, k)
            &&& forall|u: nat|
                u < 3 ==> is_event(d, r, #[trigger] at(0, u)) && event_of(d, r, at(0, u)).launches
                    == cut_launches(u)
            &&& forall|e: EventRef| #[trigger]
                is_event(d, r, e) ==> e == at(0, e.unit) && e.unit < 3
            &&& !is_host(d.devices, dev(1)) && !is_host(d.devices, dev(2))
        }),
{
    reveal(entry_has);
    let (d, r) = (cut_deployment(), cut_run(running, event));
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1))
        && d.contracts.contains_key(ContractId(2)));
    assert(r.logs[dev(1)] == seq![cut_entry(0, 1, 3), cut_entry(1, 1, 4)] && r.logs[dev(2)] == seq![
        cut_entry(0, 2, 3),
        cut_entry(2, 2, 5),
    ]);
    assert forall|u: nat| u < 3 implies is_event(d, r, #[trigger] at(0, u)) && event_of(
        d,
        r,
        at(0, u),
    ).launches == cut_launches(u) by {
        assert(r.invocations[0].units[u as int].events.len() == 1);
        assert(d.plans[0].units[u as int].contract == ContractId(u));
    }
}

/// Which of unit `u`'s launches runs on GPU `g`.
pub(crate) proof fn lemma_cut_launch(u: nat, g: nat)
    requires
        ((u == 0 || u == 2) && (g == 1 || g == 2)) || (u == 1 && g == 1),
    ensures
        launches_on(cut_launches(u), dev(g)) == seq![
            if g == 2 {
                1int
            } else {
                0int
            },
        ],
{
    reveal_with_fuel(Seq::filter, 3);
    let ls = cut_launches(u);
    if u != 1 {
        let ids = seq![0int, 1int];
        assert(Seq::new(ls.len(), |i: int| i) =~= ids);
        assert(ids.drop_last() =~= seq![0int]);
        assert(seq![0int].drop_last() =~= Seq::<int>::empty());
        assert(ls[0].device == dev(1) && ls[1].device == dev(2));
    } else {
        let ids = seq![0int];
        assert(Seq::new(ls.len(), |i: int| i) =~= ids);
        assert(ids.drop_last() =~= Seq::<int>::empty());
    }
    assert(launches_on(ls, dev(g)) =~= seq![
        if g == 2 {
            1int
        } else {
            0int
        },
    ]);
}

/// A launch that takes buffer `b` alone receives where it starts, and that fits.
proof fn lemma_one_buffer(l: Launch, b: nat, m: Mem)
    requires
        b < 2 && l.slots == seq![ArgSlot::Ptr { buffer: BufferId(b), offset: ex_const(0) }],
    ensures
        received(l, cut_args(), m) == seq![SlotWord::Ptr(Some(cut_base(b)))],
        slot_words_valid(seq![SlotWord::Ptr(Some(cut_base(b)))]),
{
    assert(received(l, cut_args(), m) =~= seq![SlotWord::Ptr(Some(cut_base(b)))]) by {
        reveal(received);
        assert(eval_affine(m, cut_args(), Seq::empty(), ex_const(0)) == Some(0int));
    }
    reveal(slot_words_valid);
    reveal(slot_word_valid);
}

/// The words of unit `u`'s call on GPU `g`.
pub(crate) proof fn lemma_cut_words(u: nat, g: nat, m: Mem)
    requires
        ((u == 0 || u == 2) && (g == 1 || g == 2)) || (u == 1 && g == 1),
    ensures
        received(
            cut_launches(u)[if g == 2 {
                1int
            } else {
                0int
            }],
            cut_args(),
            m,
        ) == cut_call(u, g).words,
        slot_words_valid(cut_call(u, g).words),
{
    let l = cut_launches(u)[if g == 2 {
        1int
    } else {
        0int
    }];
    if u != 1 {
        assert(l.slots =~= seq![
            ArgSlot::Ptr { buffer: BufferId((g - 1) as nat), offset: ex_const(0) },
        ]);
        lemma_one_buffer(l, (g - 1) as nat, m);
    } else {
        reveal(received);
        reveal(slot_words_valid);
        assert(received(l, cut_args(), m) =~= Seq::empty());
    }
}

/// The calls of unit `u` on GPU `g` are what its one launch there expects.
proof fn lemma_cut_calls(running: ISet<DeviceId>, event: EventExecution, u: nat, g: nat)
    requires
        ((u == 0 || u == 2) && (g == 1 || g == 2)) || (u == 1 && g == 1),
    ensures
        calls_match_launches(
            cut_deployment(),
            cut_run(running, event),
            at(0, u),
            dev(g),
            seq![cut_call(u, g)],
        ),
        parts(cut_deployment(), cut_run(running, event), at(0, u)).contains(dev(g)),
{
    reveal(calls_match_launches);
    reveal(sent_matches);
    lemma_cut_logs(running, event);
    let (d, r) = (cut_deployment(), cut_run(running, event));
    let ls = event_of(d, r, at(0, u)).launches;
    let l = if g == 2 {
        1int
    } else {
        0int
    };
    assert(ls == cut_launches(u) && ls[l].device == dev(g));
    lemma_cut_launch(u, g);
    lemma_cut_words(u, g, event.m0);
    assert(sent_matches(d, r, at(0, u), l, cut_call(u, g)));
}

/// Every entry made so far is right, in order and once.
proof fn lemma_cut_entries(running: ISet<DeviceId>, event: EventExecution)
    ensures
        submitted_launches_ok(cut_deployment(), cut_run(running, event)),
        submissions_at_most_once(cut_run(running, event)),
        logs_ordered(cut_run(running, event)),
        tokens_ok(cut_run(running, event)),
        waits_named(cut_deployment(), cut_run(running, event)),
        waits_backed_by_tokens(cut_deployment(), cut_run(running, event)),
        replays_match(cut_deployment(), cut_run(running, event)),
{
    reveal(submissions_at_most_once);
    reveal(logs_ordered);
    reveal(tokens_ok);
    reveal(waits_named);
    reveal(waits_backed_by_tokens);
    reveal(replays_match);
    reveal(replay_ok);
    lemma_cut_logs(running, event);
    let (d, r) = (cut_deployment(), cut_run(running, event));
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1))
        && d.contracts.contains_key(ContractId(2)));
    assert(r.logs[dev(1)] == seq![cut_entry(0, 1, 3), cut_entry(1, 1, 4)] && r.logs[dev(2)] == seq![
        cut_entry(0, 2, 3),
        cut_entry(2, 2, 5),
    ]);
    lemma_cut_calls(running, event, 0, 1);
    lemma_cut_calls(running, event, 1, 1);
    lemma_cut_calls(running, event, 0, 2);
    lemma_cut_calls(running, event, 2, 2);
}

/// This plan's buffers are all on GPUs, so its events write no host byte: two parts that need an
/// order share a GPU.
pub(crate) proof fn lemma_cut_order_meet(r: Run, a: (EventRef, DeviceId), b: (EventRef, DeviceId))
    requires
        r.invocations[a.0.step as int].plan == 0 && r.invocations[a.0.step as int].args
            == cut_args(),
        r.invocations[b.0.step as int].plan == 0 && r.invocations[b.0.step as int].args
            == cut_args(),
        order_meet(cut_deployment(), r, a, b),
    ensures
        exists|x: DeviceId|
            !is_host(cut_deployment().devices, x) && #[trigger] touches(
                cut_deployment(),
                r,
                a.0,
                a.1,
            ).contains(x) && touches(cut_deployment(), r, b.0, b.1).contains(x),
{
    reveal(order_meet);
    reveal(host_write_bytes);
    let d = cut_deployment();
    assert forall|x: Addr, b: BufferId| is_host(d.devices, x.device) implies !(
    #[trigger] buffer_bytes(cut_args(), cut_frame(), b).contains(x)) by {
        assert(b.0 < 2 ==> cut_args().base[b].device == dev(b.0 + 1));
        assert(!is_host(d.devices, dev(1)) && !is_host(d.devices, dev(2)));
    }
    assert(d.plans[0].frame == cut_frame());
    assert(host_write_bytes(d, r, a.0) =~= ISet::<Addr>::empty());
    assert(host_write_bytes(d, r, b.0) =~= ISet::<Addr>::empty());
}

/// The two ops name the record's first two events. GPU 2's part of the second all-reduce is in no
/// op: the plan orders it after the first all-reduce, and on GPU 2 it waits for it. The plan orders
/// it neither way with GPU 1's kernel.
proof fn lemma_cut_ops(running: ISet<DeviceId>, event: EventExecution)
    ensures
        ops_name_events(cut_run(running, event)),
        early_parts_apart(cut_deployment(), cut_run(running, event)),
{
    reveal(ops_name_events);
    lemma_cut_logs(running, event);
    let (d, r) = (cut_deployment(), cut_run(running, event));
    let (a, b) = ((at(0, 0), dev(2)), (at(0, 2), dev(2)));
    lemma_cut_waits(running, event, a, b);
    lemma_one_step(r.logs, a, b);
    assert(op_ref(r.trace.ops[0]) == at(0, 0) && op_ref(r.trace.ops[1]) == at(0, 1));
    assert forall|e: EventRef, x: DeviceId| #[trigger]
        part_logged(r.logs, (e, x)) && !op_present(r, e) implies (e, x) == b by {
        reveal(part_logged);
        reveal(op_present);
    }
    lemma_cut_meets(running, event);
    assert forall|i: int, y: DeviceId|
        0 <= i < r.trace.ops.len() && (r.trace.ops[i].step == b.0.step ==> plan_ordered(
            d,
            r,
            b.0,
            op_ref(r.trace.ops[i]),
        )) && #[trigger] order_meet(d, r, (op_ref(r.trace.ops[i]), y), b) implies part_path(
        r.logs,
        (op_ref(r.trace.ops[i]), y),
        b,
    ) by {
        assert(i == 0 || i == 1);
    }
    lemma_early_joined(d, r, b);
}

/// The plan leaves GPU 2's part of the second all-reduce and GPU 1's kernel unordered, and of the
/// first all-reduce that part meets GPU 2's alone.
proof fn lemma_cut_meets(running: ISet<DeviceId>, event: EventExecution)
    ensures
        !plan_ordered(cut_deployment(), cut_run(running, event), at(0, 2), at(0, 1)),
        forall|y: DeviceId| #[trigger]
            order_meet(cut_deployment(), cut_run(running, event), (at(0, 0), y), (at(0, 2), dev(2)))
                ==> y == dev(2),
{
    lemma_cut_logs(running, event);
    let (d, r, b) = (cut_deployment(), cut_run(running, event), (at(0, 2), dev(2)));
    assert(!plan_ordered(d, r, b.0, at(0, 1))) by {
        reveal(plan_ordered);
        assert(contract_of(d, 0, 1).events[0].preds.len() == 0 && contract_of(
            d,
            0,
            2,
        ).events[0].preds.len() == 0);
    }
    assert forall|y: DeviceId| #[trigger] order_meet(d, r, (at(0, 0), y), b) implies y == dev(
        2,
    ) by {
        lemma_cut_order_meet(r, (at(0, 0), y), b);
        assert(event_of(d, r, at(0, 0)).launches == cut_launches(0) && event_of(
            d,
            r,
            at(0, 2),
        ).launches == cut_launches(2));
        assert(touches(d, r, at(0, 0), y) =~= only(y));
        assert(touches(d, r, at(0, 2), dev(2)) =~= only(dev(2)));
    }
}

/// Nothing is uploaded and no work is the host's.
proof fn lemma_cut_no_host(running: ISet<DeviceId>, event: EventExecution)
    ensures
        uploads_staged(cut_deployment(), cut_run(running, event)),
        slots_kept(cut_deployment(), cut_run(running, event)),
        host_order_ok(cut_deployment(), cut_run(running, event)),
        host_waits_ran(cut_deployment(), cut_run(running, event)),
        host_parts_logged(cut_deployment(), cut_run(running, event)),
{
    reveal(uploads_staged);
    reveal(is_upload);
    reveal(slots_kept);
    reveal(host_order_ok);
    reveal(op_on_host);
    reveal(knew_done);
    reveal(host_waits_ran);
    reveal(host_parts_logged);
    lemma_cut_logs(running, event);
    let (d, r) = (cut_deployment(), cut_run(running, event));
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1))
        && d.contracts.contains_key(ContractId(2)));
    assert forall|i: int, x: DeviceId|
        0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(
            x,
        ) implies !is_host(d.devices, x) by {
        assert(event_of(d, r, op_ref(r.trace.ops[i])).launches == cut_launches(i as nat));
    }
}

/// Part `b` waits for part `a`: on GPU 1's stream its kernel for the first collective, on GPU 2's
/// the second collective for the first.
spec fn cut_waits(a: (EventRef, DeviceId), b: (EventRef, DeviceId)) -> bool {
    a.0 == at(0, 0) && ((a.1 == dev(1) && b == (at(0, 1), dev(1))) || (a.1 == dev(2) && b == (
        at(0, 2),
        dev(2),
    )))
}

/// Those are the only waits of the logs.
proof fn lemma_cut_waits(
    running: ISet<DeviceId>,
    event: EventExecution,
    a: (EventRef, DeviceId),
    b: (EventRef, DeviceId),
)
    ensures
        waits_for(cut_run(running, event).logs, a, b) <==> cut_waits(a, b),
        device_order_wait(cut_run(running, event).logs, a, b) <==> cut_waits(a, b),
        stream_wait(cut_run(running, event).logs, a, b) <==> cut_waits(a, b),
{
    reveal(waits_for);
    reveal(wait_kind);
    reveal(captured_wait);
    reveal(device_wait);
    reveal(host_seen_wait);
    lemma_cut_logs(running, event);
    let logs = cut_run(running, event).logs;
    assert(logs[dev(1)] == seq![cut_entry(0, 1, 3), cut_entry(1, 1, 4)] && logs[dev(2)] == seq![
        cut_entry(0, 2, 3),
        cut_entry(2, 2, 5),
    ]);
    assert(stream_wait(logs, a, b) <==> cut_waits(a, b)) by {
        reveal(stream_wait);
        if cut_waits(a, b) {
            let (n1, n2) = (0int, 1int);
            assert(logged(logs, a.1, n1, a.0) && logged(logs, b.1, n2, b.0));
            assert(entry_stream(logs[a.1][n1]) == entry_stream(logs[a.1][n2]));
        }
    }
    assert(!captured_wait(logs, a, b) && !device_wait(logs, a, b) && !host_seen_wait(logs, a, b));
}

/// One wait is a path of parts.
pub(crate) proof fn lemma_one_step(
    logs: IMap<DeviceId, SubmitLog>,
    a: (EventRef, DeviceId),
    b: (EventRef, DeviceId),
)
    requires
        waits_for(logs, a, b),
    ensures
        part_path(logs, a, b),
{
    let path = seq![a, b];
    assert(part_link(logs, path, 0));
    assert(path.len() >= 2 && path[0] == a && path.last() == b);
}

/// The two collectives share a communicator. Both were handed to GPU 2 only, and there the second
/// waits for the first.
proof fn lemma_cut_comm(running: ISet<DeviceId>, event: EventExecution)
    ensures
        comm_ordered(cut_deployment(), cut_run(running, event)),
{
    let (d, r) = (cut_deployment(), cut_run(running, event));
    let (a, b) = ((at(0, 0), dev(2)), (at(0, 2), dev(2)));
    lemma_cut_collectives(running, event);
    // The later one is logged on GPU 2 alone, and the earlier one there too.
    assert(part_logged(r.logs, a) && forall|y: DeviceId| #[trigger]
        part_logged(r.logs, (at(0, 2), y)) ==> y == dev(2)) by {
        lemma_cut_logs(running, event);
        reveal(part_logged);
        assert(logged(r.logs, a.1, 0, a.0));
    }
    assert(call_path(r.logs, a, b)) by {
        lemma_cut_waits(running, event, a, b);
        lemma_stream_calls(r.logs, a, b);
    }
    reveal(comm_ordered);
}

/// The run's collectives are its first event and its third.
proof fn lemma_cut_collectives(running: ISet<DeviceId>, event: EventExecution)
    ensures
        ({
            let (d, r) = (cut_deployment(), cut_run(running, event));
            forall|e: EventRef| #[trigger]
                is_event(d, r, e) && comm_of(d, r, e) is Some ==> e == at(0, 0) || e == at(0, 2)
        }),
{
    lemma_cut_logs(running, event);
    let (d, r) = (cut_deployment(), cut_run(running, event));
    assert forall|e: EventRef| #[trigger] is_event(d, r, e) && comm_of(d, r, e) is Some implies e
        == at(0, 0) || e == at(0, 2) by {
        assert(event_of(d, r, e).launches == cut_launches(e.unit));
    }
}

/// The plan's one edge leads to the second all-reduce, which lacks GPU 1's part, so no wait is
/// asked for it yet.
proof fn lemma_cut_plan_edges(running: ISet<DeviceId>, event: EventExecution)
    ensures
        plan_edges_logged(cut_deployment(), cut_run(running, event)),
{
    reveal(plan_edges_logged);
    lemma_cut_logs(running, event);
    let (d, r) = (cut_deployment(), cut_run(running, event));
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1))
        && d.contracts.contains_key(ContractId(2)));
    assert forall|e1: EventRef, e2: EventRef| #[trigger]
        plan_edge(d, r, e1, e2) implies !fully_logged(d, r, e2) by {
        assert(d.plans[0].sync.contains((e1.unit, e2.unit)) ==> e1.unit == 0 && e2.unit == 2);
        assert(contract_of(d, 0, e2.unit as int).events[0].preds.len() == 0);
        assert(e2 == at(0, 2));
        if fully_logged(d, r, e2) {
            reveal(fully_logged);
            assert(event_of(d, r, e2).launches == cut_launches(2));
            assert(event_of(d, r, e2).launches[0].device == dev(1));
            assert(parts(d, r, e2).contains(dev(1)));
        }
    }
}

/// Only the first op happens before the second.
proof fn lemma_cut_hb(running: ISet<DeviceId>, event: EventExecution, i: int, i2: int)
    requires
        hb(
            cut_deployment(),
            submitted_waits(cut_run(running, event).logs),
            cut_run(running, event).trace,
            i,
            i2,
        ),
    ensures
        i == 0 && i2 == 1,
{
    reveal(submitted_waits);
    lemma_cut_logs(running, event);
    let (d, r) = (cut_deployment(), cut_run(running, event));
    let f = submitted_waits(r.logs);
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1))
        && d.contracts.contains_key(ContractId(2)));
    assert forall|x: (EventRef, DeviceId), y: (EventRef, DeviceId)| #[trigger]
        waits_for(r.logs, x, y) <==> cut_waits(x, y) by {
        lemma_cut_waits(running, event, x, y);
    }
    assert(op_ref(r.trace.ops[0]) == at(0, 0) && op_ref(r.trace.ops[1]) == at(0, 1));
    assert forall|j: int, j2: int|
        0 <= j < 2 && 0 <= j2 < 2 && hb_edge(
            d,
            f,
            #[trigger] r.trace.ops[j],
            #[trigger] r.trace.ops[j2],
        ) implies j == 0 && j2 == 1 by {
        assert(contract_of(d, 0, r.trace.ops[j].unit as int).events[0].preds.len() == 0);
    }
    let path = choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
            0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len()) && (forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(
                d,
                f,
                r.trace.ops[path[k]],
                r.trace.ops[path[k + 1]],
            ));
    assert(hb_edge(d, f, r.trace.ops[path[0]], r.trace.ops[path[1]]));
    if path.len() > 2 {
        assert(hb_edge(d, f, r.trace.ops[path[1]], r.trace.ops[path[2]]));
    }
}

/// An event of one launch runs on that launch's device alone.
proof fn lemma_one_launch_parts(d: Deployment, r: Run, e: EventRef, x: DeviceId)
    requires
        event_of(d, r, e).launches.len() == 1,
        event_of(d, r, e).launches[0].device == x,
    ensures
        parts(d, r, e) == only(x),
{
    let c = event_of(d, r, e);
    let (p, o) = (parts(d, r, e), only(x));
    assert forall|y: DeviceId| #[trigger] p.contains(y) <==> o.contains(y) by {
        assert(p.contains(y) == launched_on(c, y));
        if launched_on(c, y) {
            let l = choose|l: int|
                0 <= l < c.launches.len() && (#[trigger] c.launches[l]).device == y;
            assert(l == 0 && y == x);
        }
        if y == x {
            assert(c.launches[0].device == y);
            assert(launched_on(c, y));
        }
        assert(o.contains(y) == (y == x));
    }
    assert(p =~= o);
}

/// GPU 1's kernel runs on GPU 1 alone.
proof fn lemma_cut_kernel_parts(running: ISet<DeviceId>, event: EventExecution)
    ensures
        parts(cut_deployment(), cut_run(running, event), at(0, 1)) == only(dev(1)),
{
    let (d, r) = (cut_deployment(), cut_run(running, event));
    assert(d.contracts.contains_key(ContractId(1)));
    let e = event_of(d, r, at(0, 1));
    assert(e.launches == cut_launches(1));
    assert(e.launches.len() == 1 && e.launches[0].device == dev(1));
    lemma_one_launch_parts(d, r, at(0, 1), dev(1));
}

/// GPU 2's part of the first collective shares no memory with GPU 1's kernel.
proof fn lemma_cut_parts_apart(running: ISet<DeviceId>, event: EventExecution)
    ensures
        !order_meet(
            cut_deployment(),
            cut_run(running, event),
            (at(0, 0), dev(2)),
            (at(0, 1), dev(1)),
        ),
{
    let (d, r) = (cut_deployment(), cut_run(running, event));
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1)));
    if order_meet(d, r, (at(0, 0), dev(2)), (at(0, 1), dev(1))) {
        lemma_cut_order_meet(r, (at(0, 0), dev(2)), (at(0, 1), dev(1)));
    }
    assert(event_of(d, r, at(0, 0)).launches == cut_launches(0) && event_of(d, r, at(0, 1)).launches
        == cut_launches(1));
    assert(touches(d, r, at(0, 0), dev(2)) =~= only(dev(2)));
    assert(touches(d, r, at(0, 1), dev(1)) =~= only(dev(1)));
}

/// GPU 1's kernel waits for the collective on its stream, which orders GPU 1's two parts. GPU 2's
/// part of the collective shares no memory with GPU 1's kernel, so nothing has to order those two.
proof fn lemma_cut_order(running: ISet<DeviceId>, event: EventExecution)
    ensures
        waits_cover_hb(cut_deployment(), cut_run(running, event)),
        fences_forward(cut_run(running, event)),
{
    lemma_cut_plan_edges(running, event);
    reveal(ordered_parts_have_waits);
    reveal(run_fences);
    reveal(submitted_waits);
    lemma_cut_logs(running, event);
    let (d, r) = (cut_deployment(), cut_run(running, event));
    let f = submitted_waits(r.logs);
    let (a, b) = ((at(0, 0), dev(1)), (at(0, 1), dev(1)));
    lemma_cut_waits(running, event, a, b);
    lemma_one_step(r.logs, a, b);
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1))
        && d.contracts.contains_key(ContractId(2)));
    assert forall|x: (EventRef, DeviceId), y: (EventRef, DeviceId)| #[trigger]
        waits_for(r.logs, x, y) <==> cut_waits(x, y) by {
        lemma_cut_waits(running, event, x, y);
    }
    assert(op_ref(r.trace.ops[0]) == at(0, 0) && op_ref(r.trace.ops[1]) == at(0, 1));
    assert forall|i: int, i2: int| #[trigger] hb(d, f, r.trace, i, i2) implies i == 0 && i2
        == 1 by {
        lemma_cut_hb(running, event, i, i2);
    }
    lemma_cut_kernel_parts(running, event);
    lemma_cut_parts_apart(running, event);
}

/// At any arguments the frame allows, buffer `b` is four bytes from its base.
pub(crate) proof fn lemma_cut_buffer(args: Args, b: nat)
    requires
        args_ok(cut_deployment(), 0, args),
        b < 2,
    ensures
        buffer_bytes(args, cut_frame(), BufferId(b)) == byte_range(args.base[BufferId(b)], 4),
        args.base.contains_key(BufferId(b)),
{
    let (f, tiles) = (cut_frame(), seq![ex_linear(4)]);
    assert(cut_deployment().plans[0].frame == f && f.buffers.contains_key(BufferId(b)));
    lemma_four_bytes(args, f, b);
}

/// A buffer whose allocation is one tile of four bytes is four bytes from its base.
pub(crate) proof fn lemma_four_bytes(args: Args, f: ArgFrame, b: nat)
    requires
        f.buffers[BufferId(b)] == (BufferFrame { alloc: AllocId(b), first: 0, count: 1 }),
        f.allocs[AllocId(b)].tiles == seq![ex_linear(4)],
    ensures
        buffer_span(args, f, f.buffers[BufferId(b)]) == Some((0int, 4int)),
        args.base.contains_key(BufferId(b)) ==> buffer_bytes(args, f, BufferId(b)) == byte_range(
            args.base[BufferId(b)],
            4,
        ),
{
    let tiles = seq![ex_linear(4)];
    assert(eval_linear(args, Seq::empty(), ex_linear(4)) == Some(4int));
    reveal_with_fuel(tile_offset, 3);
    assert(tile_offset(args, tiles, 0) == Some(0int));
    assert(tile_offset(args, tiles, 1) == Some(4int));
}

/// An all-reduce's view of buffer `b` is that buffer's bytes, all at defined addresses, and it
/// loads no word.
pub(crate) proof fn lemma_cut_view(args: Args, m: Mem, b: nat, write: bool)
    requires
        args_ok(cut_deployment(), 0, args),
        b < 2,
    ensures
        !write ==> view_footprint(m, args, ex_view(b, write)) == buffer_bytes(
            args,
            cut_frame(),
            BufferId(b),
        ),
        write ==> view_write_bytes(m, args, ex_view(b, write)) == buffer_bytes(
            args,
            cut_frame(),
            BufferId(b),
        ),
        view_defined(m, args, ex_view(b, write)),
        view_index_words(args, ex_view(b, write)) == ISet::<Addr>::empty(),
{
    lemma_cut_buffer(args, b);
    let (v, pt, base) = (ex_view(b, write), Seq::<int>::empty(), args.base[BufferId(b)]);
    let cs = if write {
        v.write_units
    } else {
        v.cells
    };
    assert(eval_affine(m, args, pt, ex_const(0)) == Some(0int));
    assert(eval_linear(args, pt, v.lane) == Some(0int));
    assert(cell_addr(m, args, pt, cs[0]) == Some(addr_plus(base, 0)));
    assert(cell_bytes(m, args, pt, cs[0]) =~= byte_range(base, 4));
    assert(cells_bytes(m, args, pt, cs) =~= byte_range(base, 4));
    assert(point_ok(m, args, v, pt));
    assert forall|p: Point| #[trigger] in_box(args, p, v.rank, v.bounds) implies p == pt by {
        assert(p =~= pt);
    }
    if write {
        assert(view_write_bytes(m, args, v) =~= byte_range(base, 4));
    } else {
        assert(view_footprint(m, args, v) =~= byte_range(base, 4));
    }
    assert(view_index_words(args, v) =~= ISet::<Addr>::empty());
}

/// What the plan's units are.
pub(crate) proof fn lemma_cut_units()
    ensures
        ({
            let d = cut_deployment();
            &&& d.plans.len() == 1 && d.plans[0].units.len() == 3 && d.plans[0].frame == cut_frame()
                && d.plans[0].sync == only((0nat, 2nat))
            &&& no_values(d)
            &&& forall|u: int|
                0 <= u < 3 ==> #[trigger] contract_of(d, 0, u) == cut_contract(u as nat)
                    && d.contracts.contains_key(d.plans[0].units[u].contract)
        }),
{
    let d = cut_deployment();
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1))
        && d.contracts.contains_key(ContractId(2)));
}

/// Two views that are defined are, as a list.
proof fn lemma_two_defined(m: Mem, args: Args, v: View, w: View)
    requires
        view_defined(m, args, v) && view_defined(m, args, w),
    ensures
        views_defined(m, args, seq![v, w]),
{
    let vs = seq![v, w];
    assert(vs.len() == 2 && vs[0] == v && vs[1] == w);
}

/// Two views that read no table read none as a list.
proof fn lemma_two_index_words(args: Args, v: View, w: View)
    requires
        view_index_words(args, v) == ISet::<Addr>::empty() && view_index_words(args, w) == ISet::<
            Addr,
        >::empty(),
    ensures
        views_index_words(args, seq![v, w]) == ISet::<Addr>::empty(),
{
    let vs = seq![v, w];
    assert(vs.len() == 2 && vs[0] == v && vs[1] == w);
    assert(views_index_words(args, vs) =~= ISet::<Addr>::empty());
}

/// Two views that read inside `frame` do as a list.
proof fn lemma_two_read(m: Mem, args: Args, v: View, w: View, frame: ISet<Addr>)
    requires
        view_footprint(m, args, v).subset_of(frame) && view_footprint(m, args, w).subset_of(frame),
    ensures
        views_footprint(m, args, seq![v, w]).subset_of(frame),
{
    let vs = seq![v, w];
    assert(vs.len() == 2 && vs[0] == v && vs[1] == w);
}

/// Two views that write inside `frame` do as a list.
proof fn lemma_two_written(m: Mem, args: Args, v: View, w: View, frame: ISet<Addr>)
    requires
        view_write_bytes(m, args, v).subset_of(frame) && view_write_bytes(m, args, w).subset_of(
            frame,
        ),
    ensures
        views_write_bytes(m, args, seq![v, w]).subset_of(frame),
{
    let vs = seq![v, w];
    assert(vs.len() == 2 && vs[0] == v && vs[1] == w);
}

/// What holds of each of two views holds of the pair.
proof fn lemma_two_views(m: Mem, args: Args, v: View, w: View, frame: ISet<Addr>)
    requires
        view_defined(m, args, v) && view_defined(m, args, w),
        view_index_words(args, v) == ISet::<Addr>::empty() && view_index_words(args, w) == ISet::<
            Addr,
        >::empty(),
    ensures
        views_defined(m, args, seq![v, w]),
        views_index_words(args, seq![v, w]) == ISet::<Addr>::empty(),
        view_footprint(m, args, v).subset_of(frame) && view_footprint(m, args, w).subset_of(frame)
            ==> views_footprint(m, args, seq![v, w]).subset_of(frame),
        view_write_bytes(m, args, v).subset_of(frame) && view_write_bytes(m, args, w).subset_of(
            frame,
        ) ==> views_write_bytes(m, args, seq![v, w]).subset_of(frame),
{
    lemma_two_defined(m, args, v, w);
    lemma_two_index_words(args, v, w);
    if view_footprint(m, args, v).subset_of(frame) && view_footprint(m, args, w).subset_of(frame) {
        lemma_two_read(m, args, v, w, frame);
    }
    if view_write_bytes(m, args, v).subset_of(frame) && view_write_bytes(m, args, w).subset_of(
        frame,
    ) {
        lemma_two_written(m, args, v, w, frame);
    }
}

/// The all-reduce's two views, read or written, at any arguments: inside the frame, defined, and no
/// table read.
proof fn lemma_cut_views(args: Args, m: Mem, write: bool)
    requires
        args_ok(cut_deployment(), 0, args),
    ensures
        ({
            let (vs, frame) = (
                seq![ex_view(0, write), ex_view(1, write)],
                frame_bytes(cut_deployment(), 0, args),
            );
            &&& !write ==> views_footprint(m, args, vs).subset_of(frame)
            &&& write ==> views_write_bytes(m, args, vs).subset_of(frame)
            &&& views_defined(m, args, vs)
            &&& views_index_words(args, vs) == ISet::<Addr>::empty()
        }),
{
    let (f, frame) = (cut_frame(), frame_bytes(cut_deployment(), 0, args));
    assert forall|b: nat| b < 2 implies buffer_bytes(args, f, #[trigger] cut_buffer(b)).subset_of(
        frame,
    ) by {
        assert(cut_deployment().plans[0].frame == f && f.buffers.contains_key(cut_buffer(b)));
    }
    lemma_cut_view(args, m, 0, write);
    lemma_cut_view(args, m, 1, write);
    assert(cut_buffer(0) == BufferId(0) && cut_buffer(1) == BufferId(1));
    lemma_two_views(m, args, ex_view(0, write), ex_view(1, write), frame);
}

/// Buffer `b`.
spec fn cut_buffer(b: nat) -> BufferId {
    BufferId(b)
}

/// Unit `u`'s event at any arguments: it stays in the frame, every address is defined, it reads no
/// table, and the kernel (`u == 1`) touches nothing.
pub(crate) proof fn lemma_cut_unit(args: Args, m: Mem, u: nat)
    requires
        args_ok(cut_deployment(), 0, args),
        u < 3,
    ensures
        ({
            let (e, frame) = (cut_contract(u).events[0], frame_bytes(cut_deployment(), 0, args));
            &&& views_footprint(m, args, e.reads).subset_of(frame) && views_write_bytes(
                m,
                args,
                e.writes,
            ).subset_of(frame)
            &&& views_defined(m, args, e.reads) && views_defined(m, args, e.writes)
            &&& pre_tables(m, args, e) == ISet::<Addr>::empty() && asserts_footprint(
                m,
                args,
                e.int_post,
            ) == ISet::<Addr>::empty()
            &&& u == 1 ==> views_footprint(m, args, e.reads) == ISet::<Addr>::empty()
                && views_write_bytes(m, args, e.writes) == ISet::<Addr>::empty()
        }),
{
    let e = cut_contract(u).events[0];
    if u == 1 {
        lemma_no_views(m, args, e.reads);
        lemma_no_views(m, args, e.writes);
        assert(views_index_words(args, e.reads) =~= ISet::<Addr>::empty() && views_index_words(
            args,
            e.writes,
        ) =~= ISet::<Addr>::empty());
    } else {
        assert(e.reads == seq![ex_view(0, false), ex_view(1, false)] && e.writes == seq![
            ex_view(0, true),
            ex_view(1, true),
        ]);
        lemma_cut_views(args, m, false);
        lemma_cut_views(args, m, true);
    }
    assert(asserts_footprint(m, args, e.int_pre) =~= ISet::<Addr>::empty());
    assert(asserts_footprint(m, args, e.int_post) =~= ISet::<Addr>::empty());
    assert(pre_tables(m, args, e) =~= ISet::<Addr>::empty());
}

/// Two events that the plan leaves unordered: one of them is the kernel's.
proof fn lemma_cut_unordered(q: nat, u: int, j: int, u2: int, j2: int)
    requires
        q == 0,
        plan_unordered(cut_deployment(), q, u, j, u2, j2),
    ensures
        0 <= u < 3 && 0 <= u2 < 3 && j == 0 && j2 == 0 && (u == 1 || u2 == 1),
{
    lemma_cut_units();
    let d = cut_deployment();
    assert(d.plans[0].sync.contains((0nat, 2nat)));
    let (e0, e2) = (contract_of(d, 0, 0).events[0], contract_of(d, 0, 2).events[0]);
    let f = d.plans[0].frame;
    assert(events_meet(f, e0, e2) && events_meet(f, e2, e0)) by {
        reveal(share_card);
        assert(e0.launches[0].device == dev(1) && e2.launches[0].device == dev(1));
        assert(launched_on(e0, dev(1)) && launched_on(e2, dev(1)));
        assert(launched_on(e0, dev(1)) && may_touch(e2, dev(1)));
        assert(launched_on(e2, dev(1)) && may_touch(e0, dev(1)));
        lemma_joints_meet(f, e0, e2);
        lemma_joints_meet(f, e2, e0);
    }
}

/// So nothing conflicts.
proof fn lemma_cut_conflicts()
    ensures
        plan_accesses_safe(cut_deployment()),
{
    reveal(plan_accesses_safe);
    lemma_cut_units();
    let d = cut_deployment();
    assert(events_within_buffers(d)) by {
        assert forall|q: nat, u: int, j: int, args: Args, m: Mem|
            q == 0 && 0 <= u < 3 && j == 0 && args_ok(
                d,
                q,
                args,
            ) implies #[trigger] event_within_buffers(d, q, u, j, args, m) by {
            lemma_cut_unit(args, m, u as nat);
        }
    }
    assert(unordered_spare_index_words(d)) by {
        assert forall|q: nat, args: Args, u: int, j: int, u2: int, j2: int, m1: Mem, m2: Mem|
            args_ok(d, q, args) && plan_unordered(
                d,
                q,
                u,
                j,
                u2,
                j2,
            ) implies #[trigger] spares_index_words_of(d, q, args, u, j, u2, j2, m1, m2) by {
            lemma_cut_unordered(q, u, j, u2, j2);
            lemma_cut_unit(args, m2, u2 as nat);
        }
    }
    assert(unordered_writes_disjoint(d)) by {
        assert forall|q: nat, args: Args, u: int, j: int, u2: int, j2: int, m1: Mem, m2: Mem|
            args_ok(d, q, args) && plan_unordered(
                d,
                q,
                u,
                j,
                u2,
                j2,
            ) implies #[trigger] writes_disjoint_from(d, q, args, u, j, u2, j2, m1, m2) by {
            lemma_cut_unordered(q, u, j, u2, j2);
            lemma_cut_unit(args, m1, u as nat);
            lemma_cut_unit(args, m2, u2 as nat);
        }
    }
}

/// Which buffers unit `u` uses, and which it writes: an all-reduce both, the kernel none.
proof fn lemma_cut_touches(u: nat, x: BufferId)
    requires
        u < 3,
    ensures
        event_touches(cut_contract(u).events[0], x) <==> u != 1 && x.0 < 2,
        unit_touches(cut_contract(u), x) <==> u != 1 && x.0 < 2,
        u != 1 && x.0 < 2 ==> view_touches(cut_contract(u).events[0].reads[x.0 as int], x)
            && cells_in(cut_contract(u).events[0].writes[x.0 as int].write_units, x),
{
    reveal(unit_touches);
    let e = cut_contract(u).events[0];
    assert forall|b: nat, w: bool| #[trigger]
        view_touches(ex_view(b, w), x) <==> x == BufferId(b) by {
        let v = ex_view(b, w);
        assert((if w {
            v.write_units
        } else {
            v.cells
        })[0].buffer == BufferId(b));
        assert(cells_touch(
            if w {
                v.write_units
            } else {
                v.cells
            },
            BufferId(b),
        ));
    }
    if u != 1 {
        assert(e.reads[0] == ex_view(0, false) && e.reads[1] == ex_view(1, false) && e.writes[0]
            == ex_view(0, true) && e.writes[1] == ex_view(1, true));
        if x.0 < 2 {
            assert(e.reads[x.0 as int] == ex_view(x.0, false) && e.writes[x.0 as int] == ex_view(
                x.0,
                true,
            ));
            assert(e.writes[x.0 as int].write_units[0].buffer == x);
        }
    }
}

/// The launches are well formed: the all-reduces name one communicator, each GPU gets its own
/// buffer, and reads and writes it.
pub(crate) proof fn lemma_cut_event_launches(u: nat)
    requires
        u < 3,
    ensures
        event_launches_ok(cut_deployment().devices, cut_frame(), cut_contract(u).events[0]),
        event_on_devices(cut_frame(), cut_contract(u).events[0]),
{
    reveal(event_launches_ok);
    reveal(launches_span_devices);
    reveal(launch_terms_static);
    let (k, f) = (cut_contract(u), cut_frame());
    let e = k.events[0];
    assert forall|x: BufferId| #[trigger] event_touches(e, x) <==> u != 1 && x.0 < 2 by {
        lemma_cut_touches(u, x);
    }
    if u != 1 {
        let ls = e.launches;
        assert(ls[0].device == dev(1) && ls[1].device == dev(2));
        assert(ls[0].slots =~= seq![ArgSlot::Ptr { buffer: BufferId(0), offset: ex_const(0) }]);
        assert(ls[1].slots =~= seq![ArgSlot::Ptr { buffer: BufferId(1), offset: ex_const(0) }]);
        lemma_cut_touches(u, BufferId(0));
        lemma_cut_touches(u, BufferId(1));
        lemma_touch_accesses(e, BufferId(0));
        lemma_touch_accesses(e, BufferId(1));
        assert(reads_and_writes_on(f, e, dev(1)) && reads_and_writes_on(f, e, dev(2))) by {
            reveal(reads_and_writes_on);
        }
        assert forall|x: BufferId| #[trigger] event_touches(e, x) implies slot_names(e, f, x)
            && launched_on(e, buffer_device(f, x)) by {
            reveal(slot_names);
            assert(ls[x.0 as int].slots[0] is Ptr);
            assert(ls[x.0 as int].device == buffer_device(f, x));
        }
    }
}

/// The devices are listed, each beside its host.
proof fn lemma_cut_devices_listed()
    ensures
        devices_ok(cut_deployment()),
{
    reveal(devices_ok);
    lemma_cut_units();
    assert(cut_deployment().devices[0].kind is Host);
}

/// Each launch runs on the GPUs of the buffers that it touches.
proof fn lemma_cut_launches_on_device()
    ensures
        events_touch_own_devices(cut_deployment()),
{
    lemma_cut_units();
    let d = cut_deployment();
    assert forall|q: int, u: int, j: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() implies event_on_devices(
        d.plans[q].frame,
        #[trigger] contract_of(d, q as nat, u).events[j],
    ) && event_launches_ok(d.devices, d.plans[q].frame, contract_of(d, q as nat, u).events[j]) by {
        lemma_cut_event_launches(u as nat);
    }
}

/// The plan runs forward, and what comes before a predecessor of a step comes before the step.
proof fn lemma_cut_forward()
    ensures
        plans_forward(cut_deployment()),
        plans_closed(cut_deployment()),
{
    lemma_cut_units();
}

/// The devices are listed and the plan runs forward.
proof fn lemma_cut_devices()
    ensures
        devices_ok(cut_deployment()),
        events_touch_own_devices(cut_deployment()),
        plans_forward(cut_deployment()),
        plans_closed(cut_deployment()),
{
    lemma_cut_devices_listed();
    lemma_cut_launches_on_device();
    lemma_cut_forward();
}

/// Any record at these arguments whose units have one event each fits: each buffer has its own four
/// bytes.
pub(crate) proof fn lemma_cut_record_args(st: PlanInvocation)
    requires
        st.plan == 0,
        st.args == cut_args(),
        st.units.len() == 3,
        forall|u: int| 0 <= u < 3 ==> (#[trigger] st.units[u]).events.len() == 1,
    ensures
        invocation_args_ok(cut_deployment(), st),
        args_ok(cut_deployment(), 0, cut_args()),
{
    reveal(writes_apart);
    lemma_cut_units();
    let (f, args) = (cut_frame(), cut_args());
    lemma_four_bytes(args, f, 0);
    lemma_four_bytes(args, f, 1);
    assert forall|b: BufferId| #[trigger] f.buffers.contains_key(b) implies b == BufferId(0) || b
        == BufferId(1) by {
        assert(b == BufferId(b.0));
    }
    assert forall|b: BufferId, x: Addr| #[trigger] buffer_bytes(args, f, b).contains(x) implies b.0
        < 2 && x.device == dev(b.0 + 1) by {
        lemma_cut_numbers(b, x);
    }
}

/// A byte of buffer `b` is on its GPU, at one of the buffer's own four numbers.
pub(crate) proof fn lemma_cut_numbers(b: BufferId, x: Addr)
    requires
        buffer_bytes(cut_args(), cut_frame(), b).contains(x),
    ensures
        b.0 < 2 && x.device == dev(b.0 + 1) && cut_base(b.0).offset <= x.offset < cut_base(
            b.0,
        ).offset + 4,
{
    if b.0 < 2 {
        assert(b == BufferId(b.0));
        lemma_four_bytes(cut_args(), cut_frame(), b.0);
    } else {
        assert(!cut_args().base.contains_key(b));
    }
}

/// Every record of `r` runs a plan of `d` over these two buffers, at these arguments.
pub(crate) open spec fn over_cut_frame(d: Deployment, r: Run) -> bool {
    forall|k: int|
        0 <= k < r.invocations.len() ==> (#[trigger] r.invocations[k]).args == cut_args()
            && d.plans[r.invocations[k].plan as int].frame == cut_frame()
}

/// Such records use no address number on two devices, whichever plans they run.
pub(crate) proof fn lemma_frame_addresses(d: Deployment, r: Run)
    requires
        over_cut_frame(d, r),
    ensures
        addresses_apart(d, r),
{
    reveal(addresses_apart);
    assert forall|b: BufferId, x: Addr| #[trigger]
        buffer_bytes(cut_args(), cut_frame(), b).contains(x) implies b.0 < 2 && x.device == dev(
        b.0 + 1,
    ) && cut_base(b.0).offset <= x.offset < cut_base(b.0).offset + 4 by {
        lemma_cut_numbers(b, x);
    }
}

/// Such records use memory the run was given, each buffer from the start of its allocation.
pub(crate) proof fn lemma_frame_given(d: Deployment, r: Run)
    requires
        over_cut_frame(d, r),
        r.given == cut_given(),
    ensures
        buffers_aligned_in_allocations(d, r),
{
    reveal(buffers_aligned_in_allocations);
    reveal(bases_aligned);
    reveal(in_one_allocation);
    let (args, f) = (cut_args(), cut_frame());
    assert forall|k: int, b: BufferId|
        0 <= k < r.invocations.len() && #[trigger] is_placed_device_buffer(
            d,
            r,
            k,
            b,
        ) implies in_one_allocation(
        r,
        args.base[b].device,
        args.base[b].offset,
        args.base[b].offset + (buffer_span(args, f, f.buffers[b])->Some_0.1 - buffer_span(
            args,
            f,
            f.buffers[b],
        )->Some_0.0),
    ) by {
        assert(r.invocations[k].args == args && b == BufferId(b.0));
        lemma_four_bytes(args, f, b.0);
        assert(r.given[b.0 as int].0 == args.base[b].device);
    }
}

/// Records of this one plan use no address number on two devices.
pub(crate) proof fn lemma_cut_addresses(r: Run)
    requires
        forall|k: int|
            0 <= k < r.invocations.len() ==> (#[trigger] r.invocations[k]).plan == 0
                && r.invocations[k].args == cut_args(),
    ensures
        addresses_apart(cut_deployment(), r),
{
    lemma_cut_units();
    lemma_frame_addresses(cut_deployment(), r);
}

/// Records of this one plan use memory the run was given.
pub(crate) proof fn lemma_cut_given(r: Run)
    requires
        forall|k: int|
            0 <= k < r.invocations.len() ==> (#[trigger] r.invocations[k]).plan == 0
                && r.invocations[k].args == cut_args(),
        r.given == cut_given(),
    ensures
        buffers_aligned_in_allocations(cut_deployment(), r),
{
    lemma_cut_units();
    lemma_frame_given(cut_deployment(), r);
}

/// The record's arguments fit, in the memory the run was given.
proof fn lemma_cut_args(running: ISet<DeviceId>, event: EventExecution)
    ensures
        invocations_args_ok(cut_deployment(), cut_run(running, event)),
        buffers_aligned_in_allocations(cut_deployment(), cut_run(running, event)),
{
    let r = cut_run(running, event);
    lemma_cut_record_args(r.invocations[0]);
    lemma_cut_addresses(r);
    lemma_cut_given(r);
}

/// So the plan is sound.
pub(crate) proof fn lemma_cut_seal()
    ensures
        seal_physical(cut_deployment()),
{
    lemma_cut_units();
    let d = cut_deployment();
    assert forall|u: int| 0 <= u < 3 implies d.contracts.contains_key(
        #[trigger] d.plans[0].units[u].contract,
    ) by {
        let k = contract_of(d, 0, u);
    }
    lemma_cut_devices();
    lemma_cut_conflicts();
    lemma_idle_reaching_ints(d);
    lemma_idle_reaching_values(d);
    lemma_cut_joints();
    lemma_cut_comms();
}

/// GPUs 1 and 2, where both all-reduces run.
pub(crate) open spec fn cut_gpus() -> ISet<DeviceId> {
    ISet::new(|x: DeviceId| x == dev(1) || x == dev(2))
}

/// An all-reduce has one launch on each of them, and the kernel names no communicator.
pub(crate) proof fn lemma_cut_whole(e: AtomicEvent, u: nat)
    requires
        u < 3,
        e.launches == cut_launches(u),
    ensures
        one_launch_each(e),
        event_comm(e) is Some ==> forall|x: DeviceId| #[trigger]
            launched_on(e, x) <==> cut_gpus().contains(x),
{
    if u == 1 {
        lemma_lone_launch(e);
    } else {
        assert(e.launches[0].device == dev(1) && e.launches[1].device == dev(2) && e.launches.len()
            == 2);
        reveal(one_launch_each);
    }
}

/// So the two all-reduces of the one communicator run on the same GPUs.
proof fn lemma_cut_comms()
    ensures
        collectives_call_every_device(cut_deployment()),
{
    let d = cut_deployment();
    lemma_cut_units();
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() implies {
        let e = contract_of(d, q, u).events[j];
        one_launch_each(e) && (event_comm(e) is Some ==> forall|x: DeviceId| #[trigger]
            launched_on(e, x) <==> cut_gpus().contains(x))
    } by {
        assert(q == 0 && contract_of(d, 0, u) == cut_contract(u as nat));
        lemma_cut_whole(contract_of(d, q, u).events[j], u as nat);
    }
    lemma_comms_whole(d, cut_gpus());
}

/// The two all-reduces state no fact, and their views read no word.
proof fn lemma_cut_joints()
    ensures
        joints_plain(cut_deployment()),
{
    let d = cut_deployment();
    lemma_cut_units();
    reveal(joints_plain);
    reveal(joint_plain);
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() implies joint_plain(
        d,
        q,
        contract_of(d, q, u).events[j],
    ) by {
        assert(q == 0 && contract_of(d, 0, u) == cut_contract(u as nat));
        lemma_no_index_words(cut_contract(u as nat).events[0].reads);
        lemma_no_index_words(cut_contract(u as nat).events[0].writes);
    }
}

/// The host kept every rule for what it handed over so far, whichever parts of the collective still
/// run.
proof fn lemma_cut_rules(running: ISet<DeviceId>, event: EventExecution)
    ensures
        submission_prefix_rules(cut_deployment(), cut_run(running, event)),
        invocations_args_ok(cut_deployment(), cut_run(running, event)),
        seal_physical(cut_deployment()),
{
    reveal(submission_prefix_rules);
    lemma_cut_entries(running, event);
    lemma_cut_no_host(running, event);
    lemma_cut_comm(running, event);
    lemma_cut_ops(running, event);
    lemma_cut_order(running, event);
    lemma_cut_seal();
    lemma_cut_args(running, event);
    lemma_cards_kept(cut_deployment(), cut_run(running, event));
}

/// **A run may be cut in the middle of a record, and inside a collective.** The first collective is
/// complete when `running` is empty; the second was handed to GPU 2 and not yet to GPU 1. The rules
/// for what was handed over hold, and the record is not complete.
proof fn example_cut_inside_a_collective(running: ISet<DeviceId>, event: EventExecution)
    ensures
        submission_prefix_rules(cut_deployment(), cut_run(running, event)),
        !invocations_complete(cut_deployment(), cut_run(running, event), 0),
        !device_trace_submits_ok(cut_deployment(), cut_run(running, event)),
{
    reveal(invocations_complete);
    lemma_cut_rules(running, event);
    lemma_cut_logs(running, event);
    let (d, r) = (cut_deployment(), cut_run(running, event));
    assert(event_of(d, r, at(0, 2)).launches[0].device == dev(1));
    assert(parts(d, r, at(0, 2)).contains(dev(1)));
    assert(at(0, 2) == EventRef { step: 0int as nat, unit: 2int as nat, local: 0int as nat });
    assert(r.invocations[0].units[2].events.len() == 1);
}

/// **A collective may be half done.** GPU 1's kernel waits for GPU 1's part only, so it may run
/// while GPU 2's part still runs.
proof fn example_half_done_collective(event: EventExecution)
    ensures
        ({
            let (d, r) = (cut_deployment(), cut_run(only(dev(2)), event));
            submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
                && device_respects_waits(d, r) && completion_reports_truthful(d, r)
        }),
{
    reveal(completion_reports_truthful);
    reveal(knew_done);
    let (running, d, r) = (only(dev(2)), cut_deployment(), cut_run(only(dev(2)), event));
    lemma_cut_rules(running, event);
    lemma_cut_logs(running, event);
    assert forall|x: (EventRef, DeviceId), y: (EventRef, DeviceId)| #[trigger]
        device_order_wait(r.logs, x, y) implies cut_waits(x, y) by {
        lemma_cut_waits(running, event, x, y);
    }
    assert(op_ref(r.trace.ops[0]) == at(0, 0) && op_ref(r.trace.ops[1]) == at(0, 1));
    assert(device_waits_ran(d, r)) by {
        reveal(device_waits_ran);
        assert forall|i2: int, e: EventRef, d1: DeviceId, d2: DeviceId|
            0 <= i2 < r.trace.ops.len() && !is_host(d.devices, d1) && !is_host(d.devices, d2)
                && #[trigger] device_order_wait(
                r.logs,
                (e, d1),
                (op_ref(r.trace.ops[i2]), d2),
            ) implies exists|i: int|
            0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
                && !r.trace.ops[i].unfinished.contains(d1) by {
            lemma_cut_waits(running, event, (e, d1), (op_ref(r.trace.ops[i2]), d2));
            assert(op_ref(r.trace.ops[0]) == e);
        }
    }
}

/// **The part an op waits for must have finished.** The same run with GPU 1's part still running:
/// GPU 1's kernel started on a part that was not done, which `device_respects_waits` excludes. (An
/// upload whose bytes a kernel waits for is the same case.)
proof fn control_waited_part_still_runs(event: EventExecution)
    ensures
        ({
            let (d, r) = (cut_deployment(), cut_run(only(dev(1)), event));
            submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
                && !device_respects_waits(d, r)
        }),
{
    let (running, d, r) = (only(dev(1)), cut_deployment(), cut_run(only(dev(1)), event));
    lemma_cut_rules(running, event);
    lemma_cut_logs(running, event);
    lemma_cut_waits(running, event, (at(0, 0), dev(1)), (at(0, 1), dev(1)));
    assert(op_ref(r.trace.ops[0]) == at(0, 0) && op_ref(r.trace.ops[1]) == at(0, 1));
    assert(device_order_wait(
        r.logs,
        (op_ref(r.trace.ops[0]), dev(1)),
        (op_ref(r.trace.ops[1]), dev(1)),
    ));
}

// ---------------------------------------------------------------- Records that overlap
/// Record 0 reads page `x` back to the host, and record 1's kernel, still running, has already
/// stored into `x`. No entry orders the two.
spec fn overlap_run(back: EventExecution, kernel: EventExecution) -> Run {
    let unit = UnitEvent { args: no_args(), events: seq![back], body_values: IMap::empty() };
    let first = PlanInvocation { args: no_args(), units: seq![unit, unit], ..copy_invocation() };
    let running = DeviceOp { step: 1, unfinished: only(dev(1)), ..ran(1, kernel) };
    Run {
        invocations: seq![first, first],
        trace: DeviceTrace { mem0: back.m0, ops: seq![ran(0, back), running] },
        ..run_of(IMap::empty())
    }
}

/// **A readback races an unfinished kernel of the next record**: refused by
/// `unordered_invocations_disjoint`, which counts the bytes an unfinished op has stored so far.
proof fn control_readback_page_overwritten(back: EventExecution, kernel: EventExecution, x: Addr)
    requires
        back.loads.contains(x),
        kernel.stores.contains(x),
    ensures
        !unordered_invocations_disjoint(apart_deployment(2), overlap_run(back, kernel)),
{
    reveal(run_fences);
    reveal(submitted_waits);
    let (d, r) = (apart_deployment(2), overlap_run(back, kernel));
    let f = run_fences(r);
    assert forall|a: (EventRef, DeviceId), b: (EventRef, DeviceId)|
        !#[trigger] waits_for(r.logs, a, b) by {
        lemma_no_wait(a, b);
    }
    assert(f =~= ISet::<(EventRef, EventRef)>::empty());
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1)));
    assert forall|i: int, i2: int| 0 <= i < 2 && 0 <= i2 < 2 implies !hb_edge(
        d,
        f,
        #[trigger] r.trace.ops[i],
        #[trigger] r.trace.ops[i2],
    ) by {
        assert(contract_of(d, 0, r.trace.ops[i].unit as int).events[0].preds.len() == 0);
    }
    assert forall|i: int, i2: int| !#[trigger] hb(d, f, r.trace, i, i2) by {
        if hb(d, f, r.trace, i, i2) {
            let path = choose|path: Seq<int>|
                #![trigger path.len(), path[0]]
                path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
                    0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len()) && (forall|
                    k: int,
                |
                    #![trigger path[k]]
                    0 <= k < path.len() - 1 ==> hb_edge(
                        d,
                        f,
                        r.trace.ops[path[k]],
                        r.trace.ops[path[k + 1]],
                    ));
            assert(0 <= path[1] < 2);
            assert(hb_edge(d, f, r.trace.ops[path[0]], r.trace.ops[path[1]]));
        }
    }
    assert(unordered(d, r, 1, 0));
    assert(op_writes(d, r, 1).contains(x) && op_consults(d, r, 0).contains(x));
}

/// Record 0's all-reduce ran on both GPUs. The host has handed record 1's to GPU 1 only, on stream
/// `s`; record 0's was on stream 0. That early part is in no op yet, and it will write the page
/// that record 0's all-reduce reads.
spec fn early_run(s: nat, event: EventExecution) -> Run {
    let unit = UnitEvent { args: cut_args(), events: seq![event], body_values: IMap::empty() };
    let record = PlanInvocation {
        args: cut_args(),
        units: seq![unit, unit, unit],
        ..copy_invocation()
    };
    let entry = |k: nat, g: nat, num: nat, stream: nat|
        Submission::Op {
            at: at(k, 0),
            num,
            stream,
            sent: seq![cut_call(0, g)],
            staged: None,
            waits: ISet::empty(),
            known: ISet::empty(),
        };
    Run {
        invocations: seq![record, record],
        trace: DeviceTrace { mem0: event.m0, ops: seq![ran(0, event)] },
        ..run_of(two_logs(seq![entry(0, 1, 3, 0), entry(1, 1, 5, s)], seq![entry(0, 2, 3, 0)]))
    }
}

/// Record 0's kernel ran on GPU 1. The host has handed record 1's all-reduce to GPU 2 only.
spec fn early_elsewhere_run(event: EventExecution) -> Run {
    let one = Submission::Op {
        at: at(0, 1),
        num: 3,
        stream: 0,
        sent: seq![cut_call(1, 1)],
        staged: None,
        waits: ISet::empty(),
        known: ISet::empty(),
    };
    let two = Submission::Op {
        at: at(1, 0),
        num: 4,
        stream: 0,
        sent: seq![cut_call(0, 2)],
        staged: None,
        waits: ISet::empty(),
        known: ISet::empty(),
    };
    Run {
        trace: DeviceTrace { mem0: event.m0, ops: seq![ran(1, event)] },
        logs: two_logs(seq![one], seq![two]),
        ..early_run(0, event)
    }
}

// ---------------------------------------------------------------- One byte, one name
/// Two host devices of one machine, each with one buffer of four bytes: the staging slot on the
/// first and the readback buffer on the second.
spec fn two_hosts() -> Deployment {
    Deployment {
        plans: seq![
            ExecutionPlan {
                units: Seq::empty(),
                streams: 1,
                sync: ISet::empty(),
                entry: Seq::empty(),
                exit: Seq::empty(),
                frame: ArgFrame {
                    params: IMap::empty(),
                    allocs: IMap::new(
                        |a: AllocId| a.0 < 2,
                        |a: AllocId| AllocFrame { device: dev(a.0), tiles: seq![ex_linear(4)] },
                    ),
                    buffers: IMap::new(
                        |b: BufferId| b.0 < 2,
                        |b: BufferId| BufferFrame { alloc: AllocId(b.0), first: 0, count: 1 },
                    ),
                },
            },
        ],
        devices: seq![ex_device(DeviceKind::Host, 0), ex_device(DeviceKind::Host, 1)],
        ..copy_deployment(0, seq![1])
    }
}

/// The slot starts at address 0 and the readback buffer at address `o`.
spec fn two_hosts_args(o: int) -> Args {
    Args {
        ints: IMap::empty(),
        base: IMap::new(
            |b: BufferId| b.0 < 2,
            |b: BufferId|
                Addr {
                    device: dev(b.0),
                    offset: if b.0 == 0 {
                        0
                    } else {
                        o
                    },
                },
        ),
    }
}

/// One record at those arguments.
spec fn two_hosts_run(o: int) -> Run {
    Run {
        invocations: seq![
            PlanInvocation { args: two_hosts_args(o), units: Seq::empty(), ..copy_invocation() },
        ],
        ..run_of(IMap::empty())
    }
}

/// Each buffer is its four bytes, and no other buffer has bytes.
proof fn lemma_two_hosts_bytes(o: int, b: BufferId)
    ensures
        buffer_bytes(two_hosts_args(o), two_hosts().plans[0].frame, b) == if b.0 < 2 {
            byte_range(two_hosts_args(o).base[b], 4)
        } else {
            ISet::<Addr>::empty()
        },
{
    let (args, f) = (two_hosts_args(o), two_hosts().plans[0].frame);
    if b.0 < 2 {
        lemma_four_bytes(args, f, b.0);
    } else {
        assert(!args.base.contains_key(b));
    }
}

/// **One byte has one name.** The two host rows are one process's memory. A readback buffer at the
/// staging slot's address would be the same bytes under another name, and no rule about races would
/// see it: refused. Four bytes further it is accepted.
proof fn control_two_names_for_one_byte(o: int)
    requires
        o >= 0,
    ensures
        addresses_apart(two_hosts(), two_hosts_run(o)) <==> o >= 4,
{
    reveal(addresses_apart);
    let (d, r, f) = (two_hosts(), two_hosts_run(o), two_hosts().plans[0].frame);
    assert(r.invocations[0].args == two_hosts_args(o) && r.invocations[0].plan == 0);
    assert forall|b: BufferId| #[trigger]
        buffer_bytes(two_hosts_args(o), f, b) == if b.0 < 2 {
            byte_range(two_hosts_args(o).base[b], 4)
        } else {
            ISet::<Addr>::empty()
        } by {
        lemma_two_hosts_bytes(o, b);
    }
    if o < 4 {
        let (x, y) = (Addr { device: dev(0), offset: o }, Addr { device: dev(1), offset: o });
        assert(buffer_bytes(
            r.invocations[0].args,
            d.plans[r.invocations[0].plan as int].frame,
            BufferId(0),
        ).contains(x));
        assert(buffer_bytes(
            r.invocations[0].args,
            d.plans[r.invocations[0].plan as int].frame,
            BufferId(1),
        ).contains(y));
    }
}

} // verus!
