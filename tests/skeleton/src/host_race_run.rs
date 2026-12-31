//! The two-record runs of `host_race_controls`, and which conditions of the host rows each keeps.
//! Record 0 is a fill, host work that writes a staging slot, and record 1 is another call, whose
//! first part is on GPU 1 (`row_of`: a host thread's copy is on host row 0). Each has a plan of one
//! unit.
#[cfg(verus_keep_ghost)]
use crate::no_kept_uploads::lemma_unstaged_kept;
#[cfg(verus_keep_ghost)]
use {
    crate::control_fixture::*,
    crate::run_prefix_controls::*,
    crate::submit_controls::*,
    crate::vendor_assumption_controls::{bare_call, lemma_no_views},
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::*,
    coral_spec::execution::memory::{*, View},
    coral_spec::execution::run::host_static::*,
    coral_spec::execution::run::plan_edges::*,
    coral_spec::execution::run::*,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::host_entries_own;
#[cfg(verus_keep_ghost)]
use {coral_theorems::execution::plan_verifier::*, coral_theorems::execution::run::lone_controls::*};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The calls
/// What a record runs. Buffer 0 is GPU 1's and buffer 1 is the slot, on host row 2.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost type, which only proofs read"))]
pub(crate) ghost enum Call {
    /// Host row 2 writes the slot.
    Fill,
    /// Host row 2 writes the slot, and the contract does not say so.
    Blind,
    /// GPU 1 writes the slot, with host row 2 as its peer.
    Copy,
    /// GPU 1 writes its own buffer.
    Kernel,
    /// GPU 1 and host row 2 each read and write their buffer, as one collective.
    Joint,
    /// GPU 1 runs a kernel that was handed the slot's address, and its contract names no buffer.
    Stray,
    /// Host row 0 copies into the slot, with host row 2 as its peer.
    Thread,
    /// Host row 2 and GPU 1, and no buffer.
    Pair,
}

/// Host row 2 writes the slot.
pub(crate) open spec fn fills(a: Call) -> bool {
    a is Fill || a is Blind
}

/// The call can stand beside a fill: its first part is on another row than the fill's.
pub(crate) open spec fn beside(b: Call) -> bool {
    one_call(b) || b is Joint || b is Thread
}

/// The call is one launch on GPU 1, so it stands in the trace once it has started.
pub(crate) open spec fn one_call(b: Call) -> bool {
    b is Copy || b is Kernel || b is Stray
}

/// The row whose log holds record 1's first part.
pub(crate) open spec fn row_of(b: Call) -> DeviceId {
    if b is Thread {
        dev(0)
    } else {
        dev(1)
    }
}

/// The pointer to the start of buffer `b`.
pub(crate) open spec fn ptr_to(b: nat) -> ArgSlot {
    ArgSlot::Ptr { buffer: BufferId(b), offset: ex_const(0) }
}

/// The launches of call `c`. The first is the one that record 1's log holds.
pub(crate) open spec fn launches_of(c: Call) -> Seq<Launch> {
    match c {
        Call::Fill | Call::Blind => seq![ex_launch(2, None)],
        Call::Copy => seq![Launch { slots: seq![ptr_to(1)], ..ex_launch(1, Some(dev(2))) }],
        Call::Kernel => seq![Launch { slots: seq![ptr_to(0)], ..ex_launch(1, None) }],
        Call::Joint => seq![
            Launch { slots: seq![ptr_to(0)], comm: Some(CommId(0)), ..ex_launch(1, None) },
            Launch { comm: Some(CommId(0)), ..ex_launch(2, None) },
        ],
        Call::Stray => seq![Launch { slots: seq![ptr_to(1)], ..ex_launch(1, None) }],
        Call::Thread => seq![ex_launch(0, Some(dev(2)))],
        Call::Pair => seq![ex_launch(2, None), ex_launch(1, None)],
    }
}

/// The buffers call `c` reads and writes, as its contract names them.
pub(crate) open spec fn views_of(c: Call, write: bool) -> Seq<View> {
    match c {
        Call::Fill | Call::Copy | Call::Thread => if write {
            seq![ex_view(1, true)]
        } else {
            Seq::empty()
        },
        Call::Kernel => if write {
            seq![ex_view(0, true)]
        } else {
            Seq::empty()
        },
        Call::Joint => seq![ex_view(0, write), ex_view(1, write)],
        Call::Blind | Call::Stray | Call::Pair => Seq::empty(),
    }
}

/// Call `c`'s contract: one event.
pub(crate) open spec fn contract_for(c: Call) -> KernelContract {
    ex_contract(launches_of(c), views_of(c, false), views_of(c, true))
}

// ---------------------------------------------------------------- The deployment
/// Plan `q` runs its one unit alone.
pub(crate) open spec fn lone_plan(q: nat) -> ExecutionPlan {
    ExecutionPlan {
        units: seq![Unit { contract: ContractId(q), binding: arbitrary(), stream: 0 }],
        streams: 1,
        sync: ISet::empty(),
        entry: Seq::empty(),
        exit: Seq::empty(),
        frame: cut_frame(),
    }
}

/// The call of plan `q`.
pub(crate) open spec fn call_at(a: Call, b: Call, q: int) -> Call {
    if q == 0 {
        a
    } else {
        b
    }
}

/// Plan 0 runs `a` and plan 1 runs `b`, on host rows 0 and 2 and GPU 1. Opaque: read through
/// `lemma_pair`.
#[verifier::opaque]
pub(crate) open spec fn pair_of(a: Call, b: Call) -> Deployment {
    Deployment {
        contracts: IMap::new(
            |c: ContractId| c.0 < 2,
            |c: ContractId| contract_for(call_at(a, b, c.0 as int)),
        ),
        plans: seq![lone_plan(0), lone_plan(1)],
        devices: seq![
            ex_device(DeviceKind::Host, 0),
            ex_device(DeviceKind::Device { backend: seq!['g'] }, 0),
            ex_device(DeviceKind::Host, 1),
        ],
        ..cut_deployment()
    }
}

/// What the deployment is.
pub(crate) proof fn lemma_pair(a: Call, b: Call)
    ensures
        ({
            let d = pair_of(a, b);
            &&& d.plans.len() == 2 && d.devices.len() == 3
            &&& forall|q: int|
                0 <= q < 2 ==> (#[trigger] d.plans[q]) == lone_plan(q as nat) && contract_of(
                    d,
                    q as nat,
                    0,
                ) == contract_for(call_at(a, b, q)) && d.contracts.contains_key(
                    ContractId(q as nat),
                )
            &&& forall|c: ContractId| #[trigger]
                d.contracts.contains_key(c) ==> c.0 < 2 && d.contracts[c] == contract_for(
                    call_at(a, b, c.0 as int),
                )
            &&& is_host(d.devices, dev(0)) && !is_host(d.devices, dev(1)) && is_host(
                d.devices,
                dev(2),
            )
        }),
{
    reveal(pair_of);
    let d = pair_of(a, b);
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1)));
}

// ---------------------------------------------------------------- The run
/// The slot's four bytes.
pub(crate) open spec fn slot() -> ISet<Addr> {
    byte_range(cut_base(1), 4)
}

/// No byte is there yet.
pub(crate) open spec fn empty_memory() -> Mem {
    Mem { bytes: IMap::empty() }
}

/// The slot holds what the other call wrote.
pub(crate) open spec fn written_memory() -> Mem {
    Mem { bytes: IMap::new(|x: Addr| slot().contains(x), |x: Addr| 1u8) }
}

/// The fill while it runs: it has stored nothing yet, and the other call's bytes have landed in its
/// slot.
pub(crate) open spec fn running_fill() -> DeviceOp {
    let event = EventExecution {
        m0: empty_memory(),
        m1: written_memory(),
        loads: ISet::empty(),
        stores: ISet::empty(),
    };
    DeviceOp { unfinished: only(dev(2)), ..ran(0, event) }
}

/// The other call, done.
pub(crate) open spec fn other_op() -> DeviceOp {
    let event = EventExecution {
        m0: written_memory(),
        m1: written_memory(),
        loads: ISet::empty(),
        stores: slot(),
    };
    DeviceOp { step: 1, plan: 1, ..ran(0, event) }
}

/// The trace while the fill runs: the other call is in it once all its parts have started.
pub(crate) open spec fn device_trace_ops(whole: bool) -> Seq<DeviceOp> {
    if whole {
        seq![running_fill(), other_op()]
    } else {
        seq![running_fill()]
    }
}

/// The call that part 0 of `c` received at arguments `args`.
pub(crate) open spec fn words_received_by_call(c: Call, args: Args) -> Sent {
    let ls = launches_of(c);
    Sent { words: received(ls[0], args, empty_memory()), comm: comm_at(ls, 0), ..bare_call() }
}

/// An entry for record `k`'s one event.
pub(crate) open spec fn entry_for(k: nat, num: nat, sent: Sent, waits: ISet<Wait>) -> Submission {
    Submission::Op {
        at: at(k, 0),
        num,
        stream: 0,
        sent: seq![sent],
        staged: None,
        waits,
        known: ISet::empty(),
    }
}

/// A record of plan `q`.
pub(crate) open spec fn invocation_for(q: nat, args: Args) -> PlanInvocation {
    let event = EventExecution {
        m0: empty_memory(),
        m1: empty_memory(),
        loads: ISet::empty(),
        stores: ISet::empty(),
    };
    PlanInvocation {
        plan: q,
        args,
        units: seq![UnitEvent { args, events: seq![event], body_values: IMap::empty() }],
        ..copy_invocation()
    }
}

/// Record 0 is the fill and record 1 is `b`, at arguments `args` and with `waits` in its entry.
/// Opaque: read through `lemma_run`.
#[verifier::opaque]
pub(crate) open spec fn run_with(b: Call, args: Args, waits: ISet<Wait>, whole: bool) -> Run {
    Run {
        invocations: seq![invocation_for(0, cut_args()), invocation_for(1, args)],
        trace: DeviceTrace { mem0: empty_memory(), ops: device_trace_ops(whole) },
        given: cut_given(),
        ..run_of(
            IMap::empty().insert(dev(2), seq![entry_for(0, 3, bare_call(), ISet::empty())]).insert(
                row_of(b),
                seq![entry_for(1, 4, words_received_by_call(b, args), waits)],
            ),
        )
    }
}

/// What the records, the trace and the logs hold.
pub(crate) proof fn lemma_run(b: Call, args: Args, waits: ISet<Wait>, whole: bool)
    ensures
        ({
            let r = run_with(b, args, waits, whole);
            &&& r.invocations == seq![invocation_for(0, cut_args()), invocation_for(1, args)]
            &&& r.trace.ops == device_trace_ops(whole) && r.given == cut_given()
            &&& forall|x: DeviceId| #[trigger]
                r.logs.contains_key(x) <==> x == row_of(b) || x == dev(2)
            &&& r.logs[dev(2)] == seq![entry_for(0, 3, bare_call(), ISet::empty())]
            &&& r.logs[row_of(b)] == seq![entry_for(1, 4, words_received_by_call(b, args), waits)]
        }),
{
    reveal(run_with);
}

/// Each log holds its one record's event, and no call held a token.
pub(crate) proof fn lemma_logged(b: Call, args: Args, waits: ISet<Wait>, whole: bool)
    ensures
        ({
            let r = run_with(b, args, waits, whole);
            &&& forall|x: DeviceId, n: int, e: EventRef| #[trigger]
                logged(r.logs, x, n, e) <==> n == 0 && ((x == dev(2) && e == at(0, 0)) || (x
                    == row_of(b) && e == at(1, 0)))
            &&& forall|x: DeviceId, n: int, k: Know| !#[trigger] knew(r, x, n, k)
        }),
{
    reveal(entry_has);
    lemma_run(b, args, waits, whole);
}

/// The run's occurrences are the two records' one event each.
pub(crate) proof fn lemma_events(a: Call, b: Call, args: Args, waits: ISet<Wait>, whole: bool)
    ensures
        ({
            let (d, r) = (pair_of(a, b), run_with(b, args, waits, whole));
            &&& forall|e: EventRef| #[trigger]
                is_event(d, r, e) <==> e == at(e.step, 0) && e.step < 2
            &&& forall|k: nat|
                k < 2 ==> event_of(d, r, #[trigger] at(k, 0)) == contract_for(
                    call_at(a, b, k as int),
                ).events[0]
        }),
{
    lemma_pair(a, b);
    lemma_run(b, args, waits, whole);
    let (d, r) = (pair_of(a, b), run_with(b, args, waits, whole));
    assert(r.invocations[0].plan == 0 && r.invocations[1].plan == 1);
    assert(d.plans[0] == lone_plan(0) && d.plans[1] == lone_plan(1));
}

/// The fill is host row 2's alone, and record 1's logged part is `row_of`'s: its only one, but for
/// the collective.
pub(crate) proof fn lemma_parts(a: Call, b: Call, args: Args, waits: ISet<Wait>, whole: bool)
    requires
        fills(a) && beside(b),
    ensures
        ({
            let (d, r) = (pair_of(a, b), run_with(b, args, waits, whole));
            &&& forall|x: DeviceId| #[trigger] parts(d, r, at(0, 0)).contains(x) <==> x == dev(2)
            &&& parts(d, r, at(1, 0)).contains(row_of(b))
            &&& !(b is Joint) ==> forall|x: DeviceId| #[trigger]
                parts(d, r, at(1, 0)).contains(x) ==> x == row_of(b)
        }),
{
    lemma_events(a, b, args, waits, whole);
    assert(launches_of(a)[0].device == dev(2) && launches_of(b)[0].device == row_of(b));
    let (d, r) = (pair_of(a, b), run_with(b, args, waits, whole));
    assert(launched_on(event_of(d, r, at(0, 0)), dev(2)) && launched_on(
        event_of(d, r, at(1, 0)),
        row_of(b),
    ));
}

// ---------------------------------------------------------------- The host thread
/// No occurrence is logged twice, the host's entry names its own row's event, and its log is in
/// order.
pub(crate) proof fn lemma_thread_facts(a: Call, b: Call, args: Args, waits: ISet<Wait>, whole: bool)
    requires
        fills(a) && beside(b),
    ensures
        submissions_at_most_once(run_with(b, args, waits, whole)) && host_entries_own(
            pair_of(a, b),
            run_with(b, args, waits, whole),
        ),
        host_order_ok(pair_of(a, b), run_with(b, args, waits, whole)) && host_waits_ran(
            pair_of(a, b),
            run_with(b, args, waits, whole),
        ),
{
    lemma_pair(a, b);
    lemma_logged(b, args, waits, whole);
    lemma_events(a, b, args, waits, whole);
    lemma_parts(a, b, args, waits, whole);
    reveal(submissions_at_most_once);
    reveal(host_entries_own);
    reveal(knew_done);
    reveal(host_order_ok);
    reveal(host_waits_ran);
}

/// The host logged every host part of the trace, which is the fill, and no op is twice.
pub(crate) open spec fn fills_logged(d: Deployment, r: Run) -> bool {
    &&& forall|i: int, x: DeviceId|
        0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(x)
            && is_host(d.devices, x) ==> x == dev(2) && logged(r.logs, x, 0, op_ref(r.trace.ops[i]))
    &&& forall|i: int, i2: int|
        0 <= i < i2 < r.trace.ops.len() ==> op_ref(#[trigger] r.trace.ops[i]) != op_ref(
            #[trigger] r.trace.ops[i2],
        )
}

/// So it is when the trace is the run's, the fill is host row 2's alone and the other call, if
/// there, is GPU 1's alone.
proof fn lemma_fills_from(d: Deployment, r: Run, whole: bool)
    requires
        r.trace.ops == device_trace_ops(whole),
        logged(r.logs, dev(2), 0, at(0, 0)) && !is_host(d.devices, dev(1)),
        forall|x: DeviceId| #[trigger] parts(d, r, at(0, 0)).contains(x) ==> x == dev(2),
        whole ==> forall|x: DeviceId| #[trigger] parts(d, r, at(1, 0)).contains(x) ==> x == dev(1),
    ensures
        fills_logged(d, r),
{
    assert(op_ref(running_fill()) == at(0, 0) && op_ref(other_op()) == at(1, 0));
}

/// Every host part of the trace is the fill, which the host logged. (A collective's own host part
/// is in no log, so its op is in no trace: `whole` is false there.)
pub(crate) proof fn lemma_host_logged(a: Call, b: Call, args: Args, waits: ISet<Wait>, whole: bool)
    requires
        fills(a) && beside(b) && (whole ==> one_call(b)),
    ensures
        fills_logged(pair_of(a, b), run_with(b, args, waits, whole)),
{
    lemma_pair(a, b);
    lemma_run(b, args, waits, whole);
    lemma_logged(b, args, waits, whole);
    lemma_events(a, b, args, waits, whole);
    lemma_parts(a, b, args, waits, whole);
    let (d, r) = (pair_of(a, b), run_with(b, args, waits, whole));
    if whole {
        assert(launches_of(b).len() == 1 && launches_of(b)[0].device == dev(1));
        assert(event_of(d, r, at(1, 0)).launches == launches_of(b));
    }
    lemma_fills_from(d, r, whole);
}

// ---------------------------------------------------------------- The submission rules
/// One launch is alone on its row.
pub(crate) proof fn lemma_one_on(ls: Seq<Launch>)
    requires
        ls.len() == 1,
    ensures
        launches_on(ls, ls[0].device) == seq![0int],
{
    reveal_with_fuel(Seq::filter, 3);
    let all = Seq::new(ls.len(), |i: int| i);
    assert(all =~= seq![0int]);
    assert(all.drop_last() =~= Seq::<int>::empty());
    assert(launches_on(ls, ls[0].device) =~= seq![0int]);
}

/// So is each of two launches on two rows.
pub(crate) proof fn lemma_two_on(ls: Seq<Launch>)
    requires
        ls.len() == 2,
        ls[0].device != ls[1].device,
    ensures
        launches_on(ls, ls[0].device) == seq![0int],
        launches_on(ls, ls[1].device) == seq![1int],
{
    reveal_with_fuel(Seq::filter, 4);
    let all = Seq::new(ls.len(), |i: int| i);
    assert(all =~= seq![0int, 1]);
    assert(all.drop_last() =~= seq![0int]);
    assert(all.drop_last().drop_last() =~= Seq::<int>::empty());
    assert(launches_on(ls, ls[0].device) =~= seq![0int]);
    assert(launches_on(ls, ls[1].device) =~= seq![1int]);
}

/// A pointer slot gives its buffer's address, which fits a word.
proof fn lemma_ptr_word(l: Launch, args: Args, b: nat)
    requires
        l.slots == seq![ptr_to(b)],
        args.base.contains_key(BufferId(b)),
        0 <= args.base[BufferId(b)].offset < 1024,
    ensures
        slot_words_valid(received(l, args, empty_memory())),
{
    reveal(received);
    reveal(slot_words_valid);
    reveal(slot_word_valid);
    assert(eval_affine(empty_memory(), args, Seq::empty(), ex_const(0)) == Some(0int));
    let ws = received(l, args, empty_memory());
    assert(ws.len() == 1 && ws[0] == SlotWord::Ptr(Some(args.base[BufferId(b)])));
}

/// The arguments of record 1: those of record 0, or another place for GPU 1's buffer.
pub(crate) open spec fn args_fit(args: Args) -> bool {
    args == cut_args() || args == moved_args()
}

/// Where such arguments put the frame's two buffers.
pub(crate) proof fn lemma_bases(args: Args)
    requires
        args_fit(args),
    ensures
        args.ints == IMap::<ParamId, int>::empty(),
        args.base.contains_key(BufferId(0)) && args.base.contains_key(BufferId(1)),
        args.base[BufferId(0)].device == dev(1) && 0 <= args.base[BufferId(0)].offset < 1024,
        args.base[BufferId(1)] == cut_base(1) && cut_base(1) == (Addr {
            device: dev(2),
            offset: 512,
        }),
{
}

/// What the first launch of a call received fits.
proof fn lemma_first_words(c: Call, args: Args)
    requires
        args_fit(args),
    ensures
        slot_words_valid(received(launches_of(c)[0], args, empty_memory())),
        launches_of(c)[0].digest == Seq::<u8>::empty() && launches_of(c)[0].grid.len() == 0
            && launches_of(c)[0].block.len() == 0,
{
    lemma_bases(args);
    let l = launches_of(c)[0];
    if c is Copy || c is Stray {
        lemma_ptr_word(l, args, 1);
    } else if c is Kernel || c is Joint {
        lemma_ptr_word(l, args, 0);
    } else {
        lemma_no_words(l, args);
    }
}

/// A launch without slots received no word.
pub(crate) proof fn lemma_no_words(l: Launch, args: Args)
    requires
        l.slots.len() == 0,
    ensures
        received(l, args, empty_memory()) == Seq::<SlotWord>::empty(),
        slot_words_valid(Seq::<SlotWord>::empty()),
{
    reveal(received);
    reveal(slot_words_valid);
    assert(received(l, args, empty_memory()) =~= Seq::<SlotWord>::empty());
}

/// So an entry with that one call says what its part expects.
proof fn lemma_sents(d: Deployment, r: Run, k: nat, c: Call, args: Args)
    requires
        event_of(d, r, at(k, 0)) == contract_for(c).events[0],
        r.invocations[k as int] == invocation_for(k, args),
        args_fit(args),
    ensures
        calls_match_launches(
            d,
            r,
            at(k, 0),
            launches_of(c)[0].device,
            seq![words_received_by_call(c, args)],
        ),
{
    if launches_of(c).len() == 1 {
        lemma_one_on(launches_of(c));
    } else {
        lemma_two_on(launches_of(c));
    }
    lemma_first_words(c, args);
    reveal(calls_match_launches);
    reveal(sent_matches);
    assert(event_of(d, r, at(k, 0)).launches == launches_of(c));
    assert(r.invocations[k as int].units[0].events[0].m0 == empty_memory());
    assert(sent_matches(d, r, at(k, 0), 0, words_received_by_call(c, args)));
}

/// Two logs of one entry each are right when each entry is.
proof fn lemma_entries_right(
    d: Deployment,
    r: Run,
    y: DeviceId,
    s0: Sent,
    s1: Sent,
    waits: ISet<Wait>,
)
    requires
        forall|x: DeviceId| #[trigger] r.logs.contains_key(x) <==> x == y || x == dev(2),
        r.logs[dev(2)] == seq![entry_for(0, 3, s0, ISet::empty())],
        r.logs[y] == seq![entry_for(1, 4, s1, waits)],
        is_event(d, r, at(0, 0)) && is_event(d, r, at(1, 0)),
        d.contracts.contains_key(plan_unit(d, r.invocations[0].plan, 0).contract)
            && d.contracts.contains_key(plan_unit(d, r.invocations[1].plan, 0).contract),
        parts(d, r, at(0, 0)).contains(dev(2)) && parts(d, r, at(1, 0)).contains(y),
        calls_match_launches(d, r, at(0, 0), dev(2), seq![s0]) && calls_match_launches(
            d,
            r,
            at(1, 0),
            y,
            seq![s1],
        ),
    ensures
        submitted_launches_ok(d, r),
{
}

/// Each entry's call is what its part expects.
proof fn lemma_both_sents(a: Call, b: Call, args: Args, waits: ISet<Wait>, whole: bool)
    requires
        fills(a) && beside(b),
        args_fit(args),
    ensures
        calls_match_launches(
            pair_of(a, b),
            run_with(b, args, waits, whole),
            at(0, 0),
            dev(2),
            seq![bare_call()],
        ),
        calls_match_launches(
            pair_of(a, b),
            run_with(b, args, waits, whole),
            at(1, 0),
            row_of(b),
            seq![words_received_by_call(b, args)],
        ),
{
    let (d, r) = (pair_of(a, b), run_with(b, args, waits, whole));
    lemma_run(b, args, waits, whole);
    lemma_events(a, b, args, waits, whole);
    lemma_no_words(launches_of(a)[0], cut_args());
    lemma_sents(d, r, 0, a, cut_args());
    lemma_sents(d, r, 1, b, args);
    assert(launches_of(a)[0].device == dev(2) && launches_of(b)[0].device == row_of(b));
}

/// Each entry is right.
proof fn lemma_submitted(a: Call, b: Call, args: Args, waits: ISet<Wait>, whole: bool)
    requires
        fills(a) && beside(b),
        args_fit(args),
    ensures
        submitted_launches_ok(pair_of(a, b), run_with(b, args, waits, whole)),
{
    let (d, r) = (pair_of(a, b), run_with(b, args, waits, whole));
    lemma_pair(a, b);
    lemma_run(b, args, waits, whole);
    lemma_events(a, b, args, waits, whole);
    lemma_parts(a, b, args, waits, whole);
    lemma_both_sents(a, b, args, waits, whole);
    assert(d.plans[0] == lone_plan(0) && d.plans[1] == lone_plan(1));
    lemma_entries_right(d, r, row_of(b), bare_call(), words_received_by_call(b, args), waits);
}

/// No entry waits, holds a token, is staged or is a replay, and each log has one entry.
proof fn lemma_quiet(a: Call, b: Call, args: Args, whole: bool)
    ensures
        lone_plans(pair_of(a, b)) && quiet_logs(run_with(b, args, ISet::empty(), whole)),
        forall|i: int|
            0 <= i < run_with(b, args, ISet::empty(), whole).trace.ops.len() ==> op_in_plan(
                pair_of(a, b),
                #[trigger] run_with(b, args, ISet::empty(), whole).trace.ops[i],
            ),
{
    reveal(lone_plans);
    reveal(quiet_logs);
    let (d, r) = (pair_of(a, b), run_with(b, args, ISet::empty(), whole));
    lemma_pair(a, b);
    lemma_run(b, args, ISet::empty(), whole);
    assert(d.plans[0] == lone_plan(0) && d.plans[1] == lone_plan(1));
}

/// No call is an upload: none of a GPU has a host as its peer and writes a GPU's buffer.
proof fn lemma_no_upload(a: Call, b: Call, args: Args, whole: bool)
    requires
        fills(a) && beside(b),
    ensures
        !is_upload(pair_of(a, b), run_with(b, args, ISet::empty(), whole), at(0, 0)),
        !is_upload(pair_of(a, b), run_with(b, args, ISet::empty(), whole), at(1, 0)),
{
    let (d, r) = (pair_of(a, b), run_with(b, args, ISet::empty(), whole));
    lemma_pair(a, b);
    lemma_run(b, args, ISet::empty(), whole);
    lemma_events(a, b, args, ISet::empty(), whole);
    lemma_places();
    assert(d.plans[1] == lone_plan(1) && r.invocations[1].plan == 1);
    let e = event_of(d, r, at(1, 0));
    assert(e == contract_for(b).events[0] && e.launches == launches_of(b));
    assert(!is_upload(d, r, at(1, 0))) by {
        reveal(is_upload);
        if b is Copy {
            assert(e.writes == seq![ex_view(1, true)]);
            assert forall|w: int, x: BufferId|
                0 <= w < e.writes.len() && #[trigger] cells_in(e.writes[w].write_units, x) implies x
                == BufferId(1) by {
                assert(e.writes[w] == ex_view(1, true));
            }
        } else if b is Thread {
            assert(is_host(d.devices, e.launches[0].device));
        } else {
            assert(e.launches[0].peer is None);
        }
    }
    assert(!is_upload(d, r, at(0, 0))) by {
        reveal(is_upload);
        assert(event_of(d, r, at(0, 0)).launches[0] == ex_launch(2, None));
    }
}

/// So nothing orders the two calls when no entry waits.
pub(crate) proof fn lemma_unordered(a: Call, b: Call, args: Args, whole: bool, i: int, i2: int)
    ensures
        !hb(
            pair_of(a, b),
            run_fences(run_with(b, args, ISet::empty(), whole)),
            run_with(b, args, ISet::empty(), whole).trace,
            i,
            i2,
        ),
{
    lemma_quiet(a, b, args, whole);
    lemma_quiet_unordered(pair_of(a, b), run_with(b, args, ISet::empty(), whole));
}

/// Each call is in the trace, or it is one launch that is not work of a host row's own: so no part
/// ran of a call that the trace does not name. (Half of a collective would be such a part:
/// `host_half_run`.)
proof fn lemma_early(a: Call, b: Call, args: Args, whole: bool)
    requires
        fills(a) && beside(b),
        !(b is Joint),
    ensures
        early_parts_apart(pair_of(a, b), run_with(b, args, ISet::empty(), whole)),
        ops_name_events(run_with(b, args, ISet::empty(), whole)),
{
    let (d, r) = (pair_of(a, b), run_with(b, args, ISet::empty(), whole));
    lemma_pair(a, b);
    lemma_run(b, args, ISet::empty(), whole);
    lemma_events(a, b, args, ISet::empty(), whole);
    reveal(ops_name_events);
    assert(op_ref(running_fill()) == at(0, 0) && op_ref(other_op()) == at(1, 0) && r.trace.ops[0]
        == running_fill());
    assert forall|e: EventRef| #[trigger] is_event(d, r, e) implies op_present(r, e) || !runs_early(
        d,
        event_of(d, r, e),
    ) by {
        reveal(op_present);
        if e.step == 0 {
            assert(op_ref(r.trace.ops[0]) == e);
        } else if whole {
            assert(op_ref(r.trace.ops[1]) == e);
        } else {
            assert(e == at(1, 0) && event_of(d, r, e).launches == launches_of(b));
        }
    }
    reveal(early_parts_apart);
}

/// The fill's write view reads no table.
pub(crate) proof fn lemma_index_words(args: Args, a: Call)
    requires
        fills(a),
    ensures
        views_index_words(args, views_of(a, true)) == ISet::<Addr>::empty(),
{
    let vs = views_of(a, true);
    if a is Fill {
        assert(vs.len() == 1 && vs[0] == ex_view(1, true));
        assert(view_index_words(args, ex_view(1, true)) =~= ISet::<Addr>::empty());
    }
    assert(views_index_words(args, vs) =~= ISet::<Addr>::empty());
}

/// One collective at most: none can be ordered against another.
proof fn lemma_one_collective(a: Call, b: Call, args: Args, waits: ISet<Wait>, whole: bool)
    requires
        fills(a) && beside(b),
    ensures
        comm_ordered(pair_of(a, b), run_with(b, args, waits, whole)),
{
    let (d, r) = (pair_of(a, b), run_with(b, args, waits, whole));
    lemma_events(a, b, args, waits, whole);
    reveal(comm_ordered);
    assert(event_of(d, r, at(0, 0)).launches == launches_of(a));
    assert(comm_of(d, r, at(0, 0)) is None);
    assert forall|e: EventRef| is_event(d, r, e) && #[trigger] comm_of(d, r, e) is Some implies e
        == at(1, 0) by {
        assert(e == at(e.step, 0));
    }
}

/// The host's parts of such a run stand in its log.
proof fn lemma_host_parts(a: Call, b: Call, args: Args, whole: bool)
    requires
        fills(a) && beside(b) && (whole ==> one_call(b)),
        args_fit(args),
    ensures
        host_parts_logged(pair_of(a, b), run_with(b, args, ISet::empty(), whole)),
{
    lemma_thread_facts(a, b, args, ISet::empty(), whole);
    lemma_host_logged(a, b, args, ISet::empty(), whole);
    lemma_run(b, args, ISet::empty(), whole);
    reveal(host_parts_logged);
}

/// What follows from no entry waiting, for the logs, the waits, the replays and the fences.
proof fn lemma_quiet_kept(a: Call, b: Call, args: Args, whole: bool)
    ensures
        ({
            let (d, r) = (pair_of(a, b), run_with(b, args, ISet::empty(), whole));
            &&& logs_ordered(r) && tokens_ok(r) && fences_forward(r)
            &&& waits_named(d, r) && waits_backed_by_tokens(d, r) && replays_match(d, r)
                && waits_cover_hb(d, r)
        }),
{
    lemma_quiet(a, b, args, whole);
    lemma_quiet_rules(pair_of(a, b), run_with(b, args, ISet::empty(), whole));
}

/// No upload is sent, so no slot is asked for anything.
proof fn lemma_slots_unasked(a: Call, b: Call, args: Args, whole: bool)
    requires
        fills(a) && beside(b),
    ensures
        ({
            let (d, r) = (pair_of(a, b), run_with(b, args, ISet::empty(), whole));
            slots_kept(d, r) && uploads_staged(d, r) && kept_uploads_ok(d, r)
        }),
{
    lemma_quiet(a, b, args, whole);
    lemma_no_upload(a, b, args, whole);
    lemma_run(b, args, ISet::empty(), whole);
    lemma_quiet_slots(pair_of(a, b), run_with(b, args, ISet::empty(), whole));
    lemma_unstaged_kept(pair_of(a, b), run_with(b, args, ISet::empty(), whole));
}

/// So a run whose entries do not wait keeps every submission rule, unless its other call is half of
/// a collective.
pub(crate) proof fn lemma_rules(a: Call, b: Call, args: Args, whole: bool)
    requires
        fills(a) && beside(b) && !(b is Joint) && (whole ==> one_call(b)),
        args_fit(args),
    ensures
        submission_prefix_rules(pair_of(a, b), run_with(b, args, ISet::empty(), whole)),
{
    lemma_submitted(a, b, args, ISet::empty(), whole);
    lemma_thread_facts(a, b, args, ISet::empty(), whole);
    lemma_host_parts(a, b, args, whole);
    lemma_quiet_kept(a, b, args, whole);
    lemma_slots_unasked(a, b, args, whole);
    lemma_early(a, b, args, whole);
    lemma_one_collective(a, b, args, ISet::empty(), whole);
    reveal(submission_prefix_rules);
}

// ---------------------------------------------------------------- The seal
/// A view of buffer `b` touches that buffer alone.
pub(crate) proof fn lemma_view_touch(b: nat, write: bool, x: BufferId)
    ensures
        view_touches(ex_view(b, write), x) <==> x == BufferId(b),
        write ==> cells_in(ex_view(b, write).write_units, BufferId(b)),
{
    let v = ex_view(b, write);
    let cs = if write {
        v.write_units
    } else {
        v.cells
    };
    assert(cs.len() == 1 && cs[0].buffer == BufferId(b) && cs[0].offset.words.len() == 0);
    assert(cells_touch(cs, BufferId(b)));
}

/// Whether a call touches buffer `x`.
pub(crate) open spec fn touched(c: Call, x: BufferId) -> bool {
    match c {
        Call::Fill | Call::Copy | Call::Thread => x == BufferId(1),
        Call::Kernel => x == BufferId(0),
        Call::Joint => x == BufferId(0) || x == BufferId(1),
        Call::Blind | Call::Stray | Call::Pair => false,
    }
}

/// Its contract says the same, and states no integer fact.
pub(crate) proof fn lemma_touches(c: Call, x: BufferId)
    ensures
        event_touches(contract_for(c).events[0], x) <==> touched(c, x),
        !event_states(contract_for(c).events[0], x),
{
    let e = contract_for(c).events[0];
    let (vs, ws) = (e.reads, e.writes);
    assert(vs == views_of(c, false) && ws == views_of(c, true));
    assert forall|b: nat, write: bool| #[trigger]
        view_touches(ex_view(b, write), x) <==> x == BufferId(b) by {
        lemma_view_touch(b, write, x);
    }
    if touched(c, x) {
        let k: int = if c is Joint && x == BufferId(1) {
            1
        } else {
            0
        };
        assert(ws[k] == ex_view(x.0, true) && x == BufferId(x.0));
        assert(view_touches(ws[k], x));
    }
}

/// Where the frame's two buffers are.
pub(crate) proof fn lemma_places()
    ensures
        cut_frame().buffers.contains_key(BufferId(0)) && cut_frame().buffers.contains_key(
            BufferId(1),
        ),
        buffer_device(cut_frame(), BufferId(0)) == dev(1) && buffer_device(cut_frame(), BufferId(1))
            == dev(2),
        forall|b: BufferId| #[trigger]
            cut_frame().buffers.contains_key(b) ==> b == BufferId(0) || b == BufferId(1),
{
    let f = cut_frame();
    assert(f.allocs[AllocId(0)].device == dev(1) && f.allocs[AllocId(1)].device == dev(2));
    assert forall|b: BufferId| #[trigger] f.buffers.contains_key(b) implies b == BufferId(0) || b
        == BufferId(1) by {
        assert(b == BufferId(b.0));
    }
}

/// A call of one launch is handed what it touches, on its row or its peer.
proof fn lemma_single_fits(c: Call, devices: Seq<DeviceInfo>)
    requires
        c is Fill || c is Blind || c is Copy || c is Kernel || c is Thread,
        is_host(devices, dev(0)) && is_host(devices, dev(2)) && !is_host(devices, dev(1)),
    ensures
        event_on_devices(cut_frame(), contract_for(c).events[0]),
        event_launches_ok(devices, cut_frame(), contract_for(c).events[0]),
        cites_its_events(contract_for(c)) && peers_copy_only(contract_for(c)),
{
    let (f, k) = (cut_frame(), contract_for(c));
    let e = k.events[0];
    let l = e.launches[0];
    lemma_places();
    assert(e.launches == launches_of(c) && e.launches.len() == 1);
    assert(launched_on(e, l.device));
    assert forall|x: BufferId| #[trigger] event_touches(e, x) implies f.buffers.contains_key(x)
        && may_touch(e, buffer_device(f, x)) by {
        lemma_touches(c, x);
    }
    assert forall|x: BufferId| !#[trigger] event_states(e, x) by {
        lemma_touches(c, x);
    }
    reveal(event_launches_ok);
    reveal(launches_span_devices);
    reveal(launch_terms_static);
    if c is Fill || c is Blind || c is Thread {
        assert(launches_on_host(devices, e)) by {
            reveal(launches_on_host);
            assert(is_host(devices, e.launches[0].device));
        }
    } else {
        let b = if c is Copy {
            BufferId(1)
        } else {
            BufferId(0)
        };
        assert(l.slots == seq![ptr_to(b.0)] && reaches(l, buffer_device(f, b)));
        lemma_touches(c, b);
        coral_theorems::execution::plan_verifier::lemma_touch_accesses(e, b);
        assert forall|x: BufferId| #[trigger] event_touches(e, x) implies slot_names(e, f, x) by {
            reveal(slot_names);
            lemma_touches(c, x);
            assert(e.launches[0].slots[0] is Ptr);
        }
    }
}

/// The collective reads and writes on each of its rows.
proof fn lemma_joint_fits(devices: Seq<DeviceInfo>)
    requires
        is_host(devices, dev(2)) && !is_host(devices, dev(1)),
    ensures
        event_on_devices(cut_frame(), contract_for(Call::Joint).events[0]),
        event_launches_ok(devices, cut_frame(), contract_for(Call::Joint).events[0]),
        cites_its_events(contract_for(Call::Joint)) && peers_copy_only(contract_for(Call::Joint)),
{
    let (c, f, k) = (Call::Joint, cut_frame(), contract_for(Call::Joint));
    let e = k.events[0];
    lemma_places();
    let ls = e.launches;
    assert(ls == launches_of(c) && ls.len() == 2 && ls[0].device == dev(1) && ls[1].device == dev(
        2,
    ));
    assert(launched_on(e, dev(1)) && launched_on(e, dev(2)));
    assert forall|x: BufferId| #[trigger] event_touches(e, x) implies f.buffers.contains_key(x)
        && may_touch(e, buffer_device(f, x)) by {
        lemma_touches(c, x);
    }
    assert forall|x: BufferId| !#[trigger] event_states(e, x) by {
        lemma_touches(c, x);
    }
    assert(launches_on_host(devices, e)) by {
        reveal(launches_on_host);
        assert(is_host(devices, ls[1].device));
    }
    lemma_touches(c, BufferId(0));
    coral_theorems::execution::plan_verifier::lemma_touch_accesses(e, BufferId(0));
    assert forall|l: int| 0 <= l < 2 implies #[trigger] reads_and_writes_on(f, e, ls[l].device) by {
        reveal(reads_and_writes_on);
        let b = BufferId(l as nat);
        assert(e.reads[l] == ex_view(l as nat, false) && e.writes[l] == ex_view(l as nat, true));
        assert(e.reads[l].cells[0].buffer == b && e.writes[l].write_units[0].buffer == b);
        assert(view_touches(e.reads[l], b) && cells_in(e.writes[l].write_units, b));
        assert(buffer_device(f, b) == ls[l].device);
    }
    assert(launches_span_devices(e)) by {
        reveal(launches_span_devices);
        assert(e.launches[0].device != e.launches[1].device);
    }
    assert(e.launches[0].slots == seq![ptr_to(0)] && e.launches[1].slots.len() == 0);
    assert(reaches(e.launches[0], buffer_device(f, BufferId(0))));
    assert(launch_terms_static(e.launches[0])) by {
        reveal(launch_terms_static);
    }
    reveal(event_launches_ok);
}

/// Three listed rows, each with a host on its machine, serve plans whose launches name only them.
proof fn lemma_rows_listed(d: Deployment, k0: KernelContract, k1: KernelContract)
    requires
        d.devices.len() == 3 && d.devices[0].kind is Host && d.devices[1].kind is Device
            && d.devices[2].kind is Host,
        d.devices[0].node == 0 && d.devices[1].node == 0 && d.devices[2].node == 0
            && d.devices[0].ordinal != d.devices[2].ordinal,
        d.plans.len() == 2 && d.plans[0] == lone_plan(0) && d.plans[1] == lone_plan(1),
        contract_of(d, 0, 0) == k0 && contract_of(d, 1, 0) == k1 && k0.events.len() == 1
            && k1.events.len() == 1,
        forall|l: int|
            0 <= l < k0.events[0].launches.len() ==> (#[trigger] k0.events[0].launches[l]).device.0
                < 3 && (k0.events[0].launches[l].peer matches Some(h) ==> h.0 < 3),
        forall|l: int|
            0 <= l < k1.events[0].launches.len() ==> (#[trigger] k1.events[0].launches[l]).device.0
                < 3 && (k1.events[0].launches[l].peer matches Some(h) ==> h.0 < 3),
    ensures
        devices_ok(d),
{
    reveal(devices_ok);
    assert forall|q: int, u: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() implies u == 0
        && #[trigger] contract_of(d, q as nat, u) == (if q == 0 {
        k0
    } else {
        k1
    }) by {
        assert(d.plans[q] == lone_plan(q as nat));
    }
    assert forall|q: int, a: AllocId|
        0 <= q < d.plans.len() && #[trigger] d.plans[q].frame.allocs.contains_key(
            a,
        ) implies d.plans[q].frame.allocs[a].device.0 < 3 by {
        assert(d.plans[q] == lone_plan(q as nat));
    }
}

/// So the deployment's rows are listed.
proof fn lemma_rows(a: Call, b: Call)
    ensures
        devices_ok(pair_of(a, b)),
{
    let d = pair_of(a, b);
    lemma_pair(a, b);
    assert(d.plans[0] == lone_plan(0) && d.plans[1] == lone_plan(1));
    assert(d.devices == seq![
        ex_device(DeviceKind::Host, 0),
        ex_device(DeviceKind::Device { backend: seq!['g'] }, 0),
        ex_device(DeviceKind::Host, 1),
    ]) by {
        reveal(pair_of);
    }
    lemma_rows_listed(d, contract_for(a), contract_for(b));
}

/// Views of the frame's two buffers lie in the frame, at any memory.
proof fn lemma_views_in_frame(vs: Seq<View>, args: Args, m: Mem, w: bool)
    requires
        args_ok(cut_deployment(), 0, args),
        forall|k: int|
            0 <= k < vs.len() ==> #[trigger] vs[k] == ex_view(0, w) || vs[k] == ex_view(1, w),
    ensures
        views_defined(m, args, vs),
        w ==> views_write_bytes(m, args, vs).subset_of(frame_bytes(cut_deployment(), 0, args)),
        !w ==> views_footprint(m, args, vs).subset_of(frame_bytes(cut_deployment(), 0, args)),
{
    lemma_cut_units();
    lemma_places();
    lemma_cut_view(args, m, 0, w);
    lemma_cut_view(args, m, 1, w);
}

/// Every access of a call lies in the frame, at any memory.
proof fn lemma_in_frame(c: Call, args: Args, m: Mem)
    requires
        args_ok(cut_deployment(), 0, args),
    ensures
        ({
            let (e, frame) = (contract_for(c).events[0], frame_bytes(cut_deployment(), 0, args));
            &&& views_footprint(m, args, e.reads).subset_of(frame) && views_write_bytes(
                m,
                args,
                e.writes,
            ).subset_of(frame)
            &&& views_defined(m, args, e.reads) && views_defined(m, args, e.writes)
        }),
{
    let e = contract_for(c).events[0];
    assert(e.reads == views_of(c, false) && e.writes == views_of(c, true));
    lemma_views_in_frame(e.reads, args, m, false);
    lemma_views_in_frame(e.writes, args, m, true);
}

/// Every access of the pair's two events lies in their plans' frame.
proof fn lemma_events_in_frame(a: Call, b: Call, q: nat, args: Args, m: Mem)
    requires
        q < 2 && args_ok(pair_of(a, b), q, args),
    ensures
        event_within_buffers(pair_of(a, b), q, 0, 0, args, m),
{
    let d = pair_of(a, b);
    lemma_pair(a, b);
    lemma_cut_units();
    assert(d.plans[q as int] == lone_plan(q));
    assert(args_ok(cut_deployment(), 0, args));
    lemma_in_frame(call_at(a, b, q as int), args, m);
    assert(frame_bytes(d, q, args) =~= frame_bytes(cut_deployment(), 0, args));
}

/// Launches sit on their devices when each plan's one contract does.
proof fn lemma_sits(d: Deployment, k0: KernelContract, k1: KernelContract)
    requires
        d.plans.len() == 2 && d.plans[0] == lone_plan(0) && d.plans[1] == lone_plan(1),
        contract_of(d, 0, 0) == k0 && contract_of(d, 1, 0) == k1,
        k0.events.len() == 1 && k0.events[0].launches.len() > 0 && k1.events.len() == 1
            && k1.events[0].launches.len() > 0,
        cites_its_events(k0) && peers_copy_only(k0) && cites_its_events(k1) && peers_copy_only(k1),
        event_on_devices(cut_frame(), k0.events[0]) && event_launches_ok(
            d.devices,
            cut_frame(),
            k0.events[0],
        ),
        event_on_devices(cut_frame(), k1.events[0]) && event_launches_ok(
            d.devices,
            cut_frame(),
            k1.events[0],
        ),
    ensures
        events_touch_own_devices(d),
{
    assert forall|q: int, u: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() implies u == 0
        && #[trigger] contract_of(d, q as nat, u) == (if q == 0 {
        k0
    } else {
        k1
    }) && d.plans[q].frame == cut_frame() by {
        assert(d.plans[q] == lone_plan(q as nat));
    }
}

/// Every launch is on its buffers' rows.
proof fn lemma_on_rows(a: Call, b: Call)
    requires
        fills(a),
        b is Copy || b is Kernel || b is Joint || b is Thread,
    ensures
        events_touch_own_devices(pair_of(a, b)),
{
    let d = pair_of(a, b);
    lemma_pair(a, b);
    lemma_single_fits(a, d.devices);
    if b is Joint {
        lemma_joint_fits(d.devices);
    } else {
        lemma_single_fits(b, d.devices);
    }
    assert(d.plans[0] == lone_plan(0) && d.plans[1] == lone_plan(1));
    lemma_sits(d, contract_for(a), contract_for(b));
}

/// No call states a fact, and no view of one reads a word: so the collective is plain.
proof fn lemma_pair_joints(a: Call, b: Call)
    ensures
        joints_plain(pair_of(a, b)),
{
    let d = pair_of(a, b);
    lemma_pair(a, b);
    reveal(joints_plain);
    reveal(joint_plain);
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() implies joint_plain(
        d,
        q,
        contract_of(d, q, u).events[j],
    ) by {
        let c = call_at(a, b, q as int);
        assert(d.plans[q as int] == lone_plan(q) && contract_of(d, q, u) == contract_for(c));
        lemma_no_index_words(views_of(c, false));
        lemma_no_index_words(views_of(c, true));
    }
}

/// The collective has one launch on GPU 1 and one on row 2, and no other call names a communicator.
proof fn lemma_pair_comms(a: Call, b: Call)
    requires
        fills(a),
        b is Copy || b is Kernel || b is Joint || b is Thread,
    ensures
        collectives_call_every_device(pair_of(a, b)),
{
    let d = pair_of(a, b);
    lemma_pair(a, b);
    let on = ISet::new(|x: DeviceId| x == dev(1) || x == dev(2));
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() implies {
        let e = contract_of(d, q, u).events[j];
        one_launch_each(e) && (event_comm(e) is Some ==> forall|x: DeviceId| #[trigger]
            launched_on(e, x) <==> on.contains(x))
    } by {
        let c = call_at(a, b, q as int);
        assert(d.plans[q as int] == lone_plan(q) && contract_of(d, q, u) == contract_for(c));
        let e = contract_of(d, q, u).events[j];
        assert(e.launches == launches_of(c));
        if c is Joint {
            assert(e.launches[0].device == dev(1) && e.launches[1].device == dev(2)
                && e.launches.len() == 2);
            reveal(one_launch_each);
        } else {
            lemma_lone_launch(e);
        }
    }
    lemma_comms_whole(d, on);
}

/// So the plans are sealed, but for a kernel with an address that its contract does not name.
pub(crate) proof fn lemma_sealed(a: Call, b: Call)
    requires
        fills(a),
        b is Copy || b is Kernel || b is Joint || b is Thread,
    ensures
        seal_physical(pair_of(a, b)),
{
    let d = pair_of(a, b);
    lemma_pair(a, b);
    lemma_quiet(a, b, cut_args(), false);
    lemma_rows(a, b);
    lemma_on_rows(a, b);
    lemma_pair_joints(a, b);
    lemma_pair_comms(a, b);
    assert forall|q: nat, args: Args, m: Mem|
        q < d.plans.len() && args_ok(d, q, args) implies #[trigger] event_within_buffers(
        d,
        q,
        0,
        0,
        args,
        m,
    ) by {
        lemma_events_in_frame(a, b, q, args, m);
    }
    lemma_lone_sealed(d);
}

// ---------------------------------------------------------------- One use a host buffer
/// Which host buffer a plan's one event names: the slot, and only when it touches it.
proof fn lemma_names(a: Call, b: Call, q: nat, u: int, j: int, x: BufferId)
    requires
        q < 2,
        names_host_buffer(pair_of(a, b), q, u, j, x),
    ensures
        u == 0 && j == 0 && x == BufferId(1) && event_touches(
            contract_for(call_at(a, b, q as int)).events[0],
            x,
        ),
{
    lemma_pair(a, b);
    lemma_places();
    reveal(names_host_buffer);
    let d = pair_of(a, b);
    assert(d.plans[q as int] == lone_plan(q));
    lemma_touches(call_at(a, b, q as int), x);
}

/// A fill writes the slot by host code and a copy by a driver, each in a plan of its own.
pub(crate) proof fn lemma_one_use(a: Call, b: Call)
    requires
        fills(a),
        one_call(b),
    ensures
        host_buffers_have_one_use(pair_of(a, b)),
{
    let d = pair_of(a, b);
    lemma_pair(a, b);
    reveal(host_buffers_have_one_use);
    assert forall|q: nat, x: BufferId| q < d.plans.len() implies #[trigger] host_buffer_users(
        d,
        q,
        x,
    ) && host_buffer_one_use(d, q, x) by {
        let c = call_at(a, b, q as int);
        let e = contract_for(c).events[0];
        assert(d.plans[q as int] == lone_plan(q) && contract_of(d, q, 0) == contract_for(c));
        reveal(host_buffer_users);
        reveal(host_buffer_one_use);
        assert forall|u: int, j: int| #[trigger] names_host_buffer(d, q, u, j, x) implies u == 0
            && j == 0 && x == BufferId(1) && event_touches(e, x) && (c is Fill || c is Copy) by {
            lemma_names(a, b, q, u, j, x);
            lemma_touches(c, x);
        }
        if c is Fill || c is Copy {
            assert(e.launches == launches_of(c) && e.launches.len() == 1);
            assert(event_writes_buffer(e, BufferId(1))) by {
                reveal(event_writes_buffer);
                lemma_view_touch(1, true, BufferId(1));
                assert(e.writes == seq![ex_view(1, true)]);
                assert(e.writes[0] == ex_view(1, true));
                assert(cells_in(e.writes[0].write_units, BufferId(1)));
            }
            assert(c is Fill ==> host_run(d, e));
            assert(c is Copy ==> driver_copy(d, e));
        }
    }
}

// ---------------------------------------------------------------- The arguments
/// Record 1's arguments with GPU 1's buffer at the slot's address number.
pub(crate) open spec fn moved_args() -> Args {
    Args {
        ints: IMap::empty(),
        base: IMap::new(
            |b: BufferId| b.0 < 2,
            |b: BufferId|
                if b.0 == 0 {
                    Addr { device: dev(1), offset: 512 }
                } else {
                    cut_base(1)
                },
        ),
    }
}

/// Bases on the frame's rows fit the frame, with four bytes a buffer.
pub(crate) proof fn lemma_args_fit(d: Deployment, q: nat, args: Args)
    requires
        q < d.plans.len() && d.plans[q as int].frame == cut_frame(),
        args_fit(args),
    ensures
        args_ok(d, q, args),
        buffer_bytes(args, cut_frame(), BufferId(0)) == byte_range(args.base[BufferId(0)], 4),
        buffer_bytes(args, cut_frame(), BufferId(1)) == byte_range(args.base[BufferId(1)], 4),
{
    lemma_places();
    lemma_bases(args);
    lemma_four_bytes(args, cut_frame(), 0);
    lemma_four_bytes(args, cut_frame(), 1);
}

/// Two buffers that one call touches are the frame's.
proof fn lemma_two_touched(c: Call, x: BufferId, y: BufferId)
    requires
        x != y,
        events_write(contract_for(c), x) && unit_touches(contract_for(c), y),
    ensures
        (x == BufferId(0) && y == BufferId(1)) || (x == BufferId(1) && y == BufferId(0)),
{
    let e = contract_for(c).events[0];
    assert(event_touches(e, y)) by {
        reveal(unit_touches);
        lemma_touches(c, y);
    }
    assert(event_touches(e, x)) by {
        let (j, k) = choose|j: int, k: int|
            0 <= j < contract_for(c).events.len() && 0 <= k < contract_for(c).events[j].writes.len()
                && cells_in(#[trigger] contract_for(c).events[j].writes[k].write_units, x);
        assert(contract_for(c).events[j] == e);
        assert(cells_touch(e.writes[k].write_units, x));
        assert(view_touches(e.writes[k], x));
    }
    lemma_touches(c, x);
    lemma_touches(c, y);
}

/// A call names one buffer, or two that share no byte, so its record is right.
proof fn lemma_record_right(d: Deployment, q: nat, c: Call, args: Args)
    requires
        q < d.plans.len() && d.plans[q as int] == lone_plan(q) && contract_of(d, q, 0)
            == contract_for(c),
        args_fit(args),
    ensures
        invocation_args_ok(d, invocation_for(q, args)),
{
    lemma_args_fit(d, q, args);
    lemma_bases(args);
    assert(writes_apart(d, q, args)) by {
        reveal(writes_apart);
        assert forall|x: BufferId, y: BufferId|
            x != y && #[trigger] events_write(contract_for(c), x) && #[trigger] unit_touches(
                contract_for(c),
                y,
            ) implies buffer_bytes(args, cut_frame(), x).disjoint(
            buffer_bytes(args, cut_frame(), y),
        ) by {
            lemma_two_touched(c, x, y);
        }
    }
}

/// No two rows of the machine share an address number in the run.
proof fn lemma_numbers_apart(d: Deployment, r: Run)
    requires
        forall|k: int|
            0 <= k < r.invocations.len() ==> (#[trigger] r.invocations[k]).args == cut_args()
                && d.plans[r.invocations[k].plan as int].frame == cut_frame(),
    ensures
        addresses_apart(d, r),
{
    reveal(addresses_apart);
    assert forall|k: int, x: BufferId, y: Addr|
        0 <= k < r.invocations.len() && #[trigger] buffer_bytes(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            x,
        ).contains(y) implies (y.device == dev(1) && y.offset < 512) || (y.device == dev(2)
        && y.offset >= 512) by {
        lemma_places();
        lemma_four_bytes(r.invocations[k].args, cut_frame(), 0);
        lemma_four_bytes(r.invocations[k].args, cut_frame(), 1);
        assert(x == BufferId(x.0) && r.invocations[k].args.base.contains_key(x));
    }
}

/// Both records are right.
proof fn lemma_records_right(a: Call, b: Call, args: Args)
    requires
        args_fit(args),
    ensures
        invocation_args_ok(pair_of(a, b), invocation_for(0, cut_args())) && invocation_args_ok(
            pair_of(a, b),
            invocation_for(1, args),
        ),
{
    let d = pair_of(a, b);
    lemma_pair(a, b);
    assert(d.plans[0] == lone_plan(0) && d.plans[1] == lone_plan(1));
    lemma_record_right(d, 0, a, cut_args());
    lemma_record_right(d, 1, b, args);
}

/// Two right records in memory that the run was given have right arguments.
proof fn lemma_args_from(d: Deployment, r: Run)
    requires
        r.invocations == seq![invocation_for(0, cut_args()), invocation_for(1, cut_args())]
            && r.given == cut_given(),
        d.plans.len() == 2 && d.plans[0] == lone_plan(0) && d.plans[1] == lone_plan(1),
        !is_host(d.devices, dev(1)) && is_host(d.devices, dev(2)),
        invocation_args_ok(d, invocation_for(0, cut_args())) && invocation_args_ok(
            d,
            invocation_for(1, cut_args()),
        ),
    ensures
        invocations_args_ok(d, r),
{
    lemma_numbers_apart(d, r);
    lemma_given(d, r);
}

/// So the arguments of the run are right.
pub(crate) proof fn lemma_args_right(a: Call, b: Call, waits: ISet<Wait>, whole: bool)
    ensures
        invocations_args_ok(pair_of(a, b), run_with(b, cut_args(), waits, whole)),
{
    lemma_pair(a, b);
    lemma_run(b, cut_args(), waits, whole);
    lemma_records_right(a, b, cut_args());
    lemma_args_from(pair_of(a, b), run_with(b, cut_args(), waits, whole));
}

/// GPU 1's buffer is where the run was given memory for it.
proof fn lemma_given(d: Deployment, r: Run)
    requires
        !is_host(d.devices, dev(1)) && is_host(d.devices, dev(2)),
        r.given == cut_given(),
        forall|k: int|
            0 <= k < r.invocations.len() ==> (#[trigger] r.invocations[k]).args == cut_args()
                && d.plans[r.invocations[k].plan as int].frame == cut_frame(),
    ensures
        buffers_aligned_in_allocations(d, r),
{
    lemma_places();
    let f = cut_frame();
    assert forall|k: int| 0 <= k < r.invocations.len() implies bases_aligned(
        (#[trigger] r.invocations[k]).args,
        d.plans[r.invocations[k].plan as int].frame,
        d.devices,
    ) by {
        reveal(bases_aligned);
    }
    let lo = cut_base(0).offset;
    assert(in_one_allocation(r, dev(1), lo, lo + 4)) by {
        reveal(in_one_allocation);
        let g: int = 0;
        assert(r.given.len() == 2 && r.given[g] == (dev(1), lo, 4nat));
        assert(r.given[g].0 == dev(1) && r.given[g].1 <= lo && lo + 4 <= r.given[g].1
            + r.given[g].2);
    }
    assert forall|k: int, x: BufferId|
        0 <= k < r.invocations.len() && #[trigger] is_placed_device_buffer(d, r, k, x) implies x
        == BufferId(0) && r.invocations[k].args.base[x] == cut_base(0) && buffer_span(
        r.invocations[k].args,
        f,
        f.buffers[x],
    ) == Some((0int, 4int)) by {
        assert(r.invocations[k].args == cut_args());
        lemma_four_bytes(r.invocations[k].args, f, 0);
    }
    reveal(buffers_aligned_in_allocations);
}

} // verus!
