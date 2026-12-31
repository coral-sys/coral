//! A run that keeps every rule of ours while the vendor's half goes wrong: a completion reported
//! too early, and a kernel that writes outside its stores. So those vendor rows are real
//! assumptions and our rules do not imply them.
#[cfg(verus_keep_ghost)]
use crate::no_kept_uploads::lemma_unfilled_kept;
#[cfg(verus_keep_ghost)]
use crate::control_fixture::*;
#[cfg(verus_keep_ghost)]
use crate::submit_controls::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::names_host_buffer;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::plan_edges::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::past_run;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::{
    lemma_unordered_ops_apart_before, lemma_one_stream, lemma_param_facts,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use coral_spec::execution::kernel_contract::EventExecution;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The vendor rows can fail
/// Unit 0 runs on GPU 1 and unit 1 on device `v`.
pub(crate) open spec fn apart_dev(v: nat, u: nat) -> nat {
    if u == 0 {
        1
    } else {
        v
    }
}

/// Unit 0 is a kernel on GPU 1; unit 1 is a kernel on GPU 2 (`v == 2`) or on GPU 3 (`v == 3`), or
/// host work (`v == 0`, and `v == 4` on the second host row). Nothing orders them and neither names
/// a buffer. With `v == 3` or `v == 4` one of them (`asks_never`) asks an integer fact that the
/// plan takes from its own entry facts and that is false (`never`): the plan is sealed, since a run
/// that starts with its entry facts true would meet it.
pub(crate) open spec fn apart_deployment(v: nat) -> Deployment {
    Deployment {
        contracts: IMap::new(|c: ContractId| c.0 < 2, |c: ContractId| apart_contract(v, c.0)),
        plans: seq![
            ExecutionPlan {
                units: seq![
                    Unit { contract: ContractId(0), binding: arbitrary(), stream: 0 },
                    Unit { contract: ContractId(1), binding: arbitrary(), stream: 0 },
                ],
                streams: 1,
                sync: ISet::empty(),
                entry: if v >= 3 {
                    seq![never()]
                } else {
                    Seq::empty()
                },
                exit: Seq::empty(),
                frame: ArgFrame {
                    params: IMap::empty(),
                    allocs: IMap::empty(),
                    buffers: IMap::empty(),
                },
            },
        ],
        devices: if v >= 3 {
            seq![
                ex_device(DeviceKind::Host, 0),
                ex_device(DeviceKind::Device { backend: seq!['g'] }, 0),
                ex_device(DeviceKind::Device { backend: seq!['g'] }, 1),
                ex_device(DeviceKind::Device { backend: seq!['g'] }, 2),
                ex_device(DeviceKind::Host, 1),
            ]
        } else {
            seq![
                ex_device(DeviceKind::Host, 0),
                ex_device(DeviceKind::Device { backend: seq!['g'] }, 0),
                ex_device(DeviceKind::Device { backend: seq!['g'] }, 1),
            ]
        },
        ..copy_deployment(0, seq![1])
    }
}

/// What the two calls did.
#[expect(dead_code, reason = "only proofs make one, and plain cargo erases them")]
pub(crate) ghost struct Acts {
    /// Unit 0's event.
    pub e0: EventExecution,
    /// Unit 1's event.
    pub e1: EventExecution,
}

/// Unit `u`'s event.
pub(crate) open spec fn act(a: Acts, u: nat) -> EventExecution {
    if u == 0 {
        a.e0
    } else {
        a.e1
    }
}

/// Both calls did `event`.
pub(crate) open spec fn both(event: EventExecution) -> Acts {
    Acts { e0: event, e1: event }
}

/// The fixture's cases: where unit 1 runs.
pub(crate) open spec fn unit_1_placements(v: nat) -> bool {
    v == 0 || v == 2 || v == 3 || v == 4
}

/// An integer fact that no memory and no argument meets: `-1 >= 0`.
pub(crate) open spec fn never() -> MemAssert {
    MemAssert::AllHold {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        conclusion: ex_const(-1),
    }
}

/// Unit `u` asks an entry fact that is false: unit 1 when it is on GPU 3, unit 0 when unit 1 is
/// work of the second host row.
pub(crate) open spec fn asks_never(v: nat, u: nat) -> bool {
    (v == 3 && u == 1) || (v == 4 && u == 0)
}

/// Unit `u`'s contract: one launch, and the false entry fact where it asks one.
pub(crate) open spec fn apart_contract(v: nat, u: nat) -> KernelContract {
    let k = ex_contract(seq![ex_launch(apart_dev(v, u), None)], Seq::empty(), Seq::empty());
    if asks_never(v, u) {
        KernelContract { events: seq![AtomicEvent { int_pre: seq![never()], ..k.events[0] }], ..k }
    } else {
        k
    }
}

/// The call of a launch with no slots and no grid.
pub(crate) open spec fn bare_call() -> Sent {
    Sent {
        code: Seq::empty(),
        words: Seq::empty(),
        grid: Seq::empty(),
        block: Seq::empty(),
        comm: None,
    }
}

/// No parameter and no buffer.
pub(crate) open spec fn no_args() -> Args {
    Args { ints: IMap::empty(), base: IMap::empty() }
}

/// Unit `u`'s entry, numbered `3 + u`, holding `known`.
pub(crate) open spec fn apart_entry(u: nat, known: ISet<Know>) -> Submission {
    Submission::Op {
        at: at(0, u),
        num: 3 + u,
        stream: 0,
        sent: seq![bare_call()],
        staged: None,
        waits: ISet::empty(),
        known,
    }
}

/// One record of that plan. Unit 1 was handed over with `Done` for unit 0. The trace ran `first`
/// and then the other.
pub(crate) open spec fn apart_run(v: nat, first: nat, a: Acts) -> Run {
    let unit = |e: EventExecution|
        UnitEvent { args: no_args(), events: seq![e], body_values: IMap::empty() };
    Run {
        invocations: seq![
            PlanInvocation {
                args: no_args(),
                units: seq![unit(a.e0), unit(a.e1)],
                ..copy_invocation()
            },
        ],
        trace: DeviceTrace {
            mem0: act(a, first).m0,
            ops: seq![
                ran(first, act(a, first)),
                ran((1 - first) as nat, act(a, (1 - first) as nat)),
            ],
        },
        ..run_of(
            IMap::empty().insert(dev(1), seq![apart_entry(0, ISet::empty())]).insert(
                dev(v),
                seq![apart_entry(1, only(Know::Done(sid(), 3, at(0, 0), dev(1))))],
            ),
        )
    }
}

/// What the two logs hold: GPU 1 holds unit 0 and device `v` unit 1, and nothing else is logged.
pub(crate) proof fn lemma_apart_logs(v: nat, first: nat, a: Acts)
    requires
        first < 2,
        unit_1_placements(v),
    ensures
        ({
            let (d, r) = (apart_deployment(v), apart_run(v, first, a));
            &&& forall|x: DeviceId, n: int, e: EventRef| #[trigger]
                logged(r.logs, x, n, e) <==> n == 0 && ((x == dev(1) && e == at(0, 0)) || (x == dev(
                    v,
                ) && e == at(0, 1)))
            &&& forall|x: DeviceId, n: int, k: Know| #[trigger]
                knew(r, x, n, k) <==> x == dev(v) && n == 0 && k == Know::Done(
                    sid(),
                    3,
                    at(0, 0),
                    dev(1),
                )
            &&& forall|u: nat|
                u < 2 ==> is_event(d, r, #[trigger] at(0, u)) && event_of(d, r, at(0, u)).launches
                    == seq![ex_launch(apart_dev(v, u), None)]
        }),
{
    reveal(entry_has);
    let (d, r) = (apart_deployment(v), apart_run(v, first, a));
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1)));
    assert(r.logs[dev(1)] == seq![apart_entry(0, ISet::empty())]);
    assert(r.logs[dev(v)] == seq![apart_entry(1, only(Know::Done(sid(), 3, at(0, 0), dev(1))))]);
    assert forall|u: nat| u < 2 implies is_event(d, r, #[trigger] at(0, u)) && event_of(
        d,
        r,
        at(0, u),
    ).launches == seq![ex_launch(apart_dev(v, u), None)] by {
        assert(r.invocations[0].units[u as int].events.len() == 1);
        assert(d.plans[0].units[u as int].contract == ContractId(u));
    }
}

/// The one launch of unit `u` gets one call with no words.
proof fn lemma_apart_call(v: nat, first: nat, a: Acts, u: nat)
    requires
        first < 2,
        unit_1_placements(v),
        u < 2,
    ensures
        calls_match_launches(
            apart_deployment(v),
            apart_run(v, first, a),
            at(0, u),
            dev(apart_dev(v, u)),
            seq![bare_call()],
        ),
        parts(apart_deployment(v), apart_run(v, first, a), at(0, u)).contains(dev(apart_dev(v, u))),
{
    reveal(calls_match_launches);
    reveal(sent_matches);
    lemma_apart_logs(v, first, a);
    let (d, r) = (apart_deployment(v), apart_run(v, first, a));
    let (l, g) = (ex_launch(apart_dev(v, u), None), dev(apart_dev(v, u)));
    let ls = event_of(d, r, at(0, u)).launches;
    assert(ls == seq![l] && ls[0].device == g);
    lemma_one_launch(l, act(a, u).m0);
    assert(sent_matches(d, r, at(0, u), 0, bare_call()));
}

/// A launch alone in its event is the only one on its device, and one without slots gets no words.
proof fn lemma_one_launch(l: Launch, m: Mem)
    requires
        l.slots.len() == 0,
    ensures
        launches_on(seq![l], l.device) == seq![0int],
        received(l, no_args(), m) == Seq::<SlotWord>::empty(),
        slot_words_valid(Seq::<SlotWord>::empty()),
{
    reveal(received);
    reveal(slot_words_valid);
    reveal_with_fuel(Seq::filter, 3);
    let (ls, ids) = (seq![l], seq![0int]);
    assert(Seq::new(ls.len(), |i: int| i) =~= ids);
    assert(ids.drop_last() =~= Seq::<int>::empty());
    assert(launches_on(ls, l.device) =~= seq![0int]);
    assert(received(l, no_args(), m) =~= Seq::<SlotWord>::empty());
}

/// Both entries say what their launch expects.
proof fn lemma_apart_entries(v: nat, first: nat, a: Acts)
    requires
        first < 2,
        unit_1_placements(v),
    ensures
        submitted_launches_ok(apart_deployment(v), apart_run(v, first, a)),
{
    lemma_apart_logs(v, first, a);
    let d = apart_deployment(v);
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1)));
    lemma_apart_call(v, first, a, 0);
    lemma_apart_call(v, first, a, 1);
}

/// The plan has no edge.
proof fn lemma_apart_no_plan_edge(v: nat, first: nat, a: Acts)
    requires
        first < 2,
        unit_1_placements(v),
    ensures
        plan_edges_logged(apart_deployment(v), apart_run(v, first, a)),
{
    reveal(plan_edges_logged);
    let (d, r) = (apart_deployment(v), apart_run(v, first, a));
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1)));
    assert forall|e1: EventRef, e2: EventRef| !#[trigger] plan_edge(d, r, e1, e2) by {
        if plan_edge(d, r, e1, e2) {
            assert(e2.unit < 2);
            assert(contract_of(d, 0, e2.unit as int).events[0].preds.len() == 0);
        }
    }
}

/// No edge of any kind joins the two ops, and no entry waits.
pub(crate) proof fn lemma_apart_no_order(v: nat, first: nat, a: Acts)
    requires
        first < 2,
        unit_1_placements(v),
    ensures
        waits_cover_hb(apart_deployment(v), apart_run(v, first, a)),
        fences_forward(apart_run(v, first, a)),
        forall|i: int, i2: int|
            !#[trigger] hb(
                apart_deployment(v),
                run_fences(apart_run(v, first, a)),
                apart_run(v, first, a).trace,
                i,
                i2,
            ),
{
    lemma_apart_no_plan_edge(v, first, a);
    reveal(ordered_parts_have_waits);
    reveal(run_fences);
    reveal(submitted_waits);
    reveal(waits_for);
    reveal(wait_kind);
    reveal(stream_wait);
    reveal(captured_wait);
    reveal(device_wait);
    reveal(host_seen_wait);
    lemma_apart_logs(v, first, a);
    let (d, r) = (apart_deployment(v), apart_run(v, first, a));
    let f = submitted_waits(r.logs);
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1)));
    assert forall|a: (EventRef, DeviceId), b: (EventRef, DeviceId)|
        !#[trigger] waits_for(r.logs, a, b) by {
        assert(!stream_wait(r.logs, a, b));
        assert(!captured_wait(r.logs, a, b));
        assert(!device_wait(r.logs, a, b));
        assert(!host_seen_wait(r.logs, a, b));
    }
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
            assert(0 <= path[0] < 2 && 0 <= path[1] < 2);
            assert(hb_edge(d, f, r.trace.ops[path[0]], r.trace.ops[path[1]]));
        }
    }
}

/// Unit 1's one token is right: this session, unit 0's entry number, and unit 0 comes before
/// unit 1.
pub(crate) proof fn lemma_apart_tokens(v: nat, first: nat, a: Acts)
    requires
        first < 2,
        unit_1_placements(v),
    ensures
        tokens_ok(apart_run(v, first, a)),
{
    reveal(tokens_ok);
    lemma_apart_logs(v, first, a);
    let r = apart_run(v, first, a);
    assert(logged(r.logs, dev(1), 0, at(0, 0)) && entry_num(r.logs[dev(1)][0]) == 3);
    assert(logged(r.logs, dev(v), 0, at(0, 1)) && entry_num(r.logs[dev(v)][0]) == 4);
    assert forall|x: DeviceId, n: int, k: Know| #[trigger] knew(r, x, n, k) implies (match k {
        Know::Submitted(s, num, e, y) => false,
        Know::Done(s, num, e, y) => s == r.sid && num < entry_num(r.logs[x][n]) && y == dev(1)
            && num == 3 && e == at(0, 0),
    }) by {}
    assert forall|
        x: DeviceId,
        n: int,
        n2: int,
        s: SessionId,
        num: nat,
        e: EventRef,
        y: DeviceId,
        e2: EventRef,
    | #[trigger]
        knew(r, x, n, Know::Done(s, num, e, y)) && n <= n2 && #[trigger] logged(
            r.logs,
            x,
            n2,
            e2,
        ) implies ref_lt(e, e2) by {}
    assert forall|
        x: DeviceId,
        n: int,
        s: SessionId,
        num: nat,
        e: EventRef,
        y: DeviceId,
        n0: int,
        e2: EventRef,
    | #[trigger]
        knew(r, x, n, Know::Done(s, num, e, y)) && #[trigger] logged(r.logs, y, n0, e2)
            && entry_num(r.logs[y][n0]) == num implies knew(r, x, n, Know::Done(s, num, e2, y)) by {
        assert(y == dev(1) && n0 == 0 && e2 == at(0, 0) && e == at(0, 0));
    }
}

/// Each unit is handed over once, and no two collectives share a communicator: there are none.
pub(crate) proof fn lemma_apart_once(v: nat, first: nat, a: Acts)
    requires
        first < 2,
        unit_1_placements(v),
    ensures
        submissions_at_most_once(apart_run(v, first, a)),
        comm_ordered(apart_deployment(v), apart_run(v, first, a)),
{
    reveal(comm_ordered);
    reveal(submissions_at_most_once);
    lemma_apart_logs(v, first, a);
    let (d, r) = (apart_deployment(v), apart_run(v, first, a));
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1)));
    assert forall|k: int, u: int, j: int, x: DeviceId|
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && 0 <= j
            < r.invocations[k].units[u].events.len() && #[trigger] parts(
            d,
            r,
            EventRef { step: k as nat, unit: u as nat, local: j as nat },
        ).contains(x) implies exists|n: int| #[trigger]
        logged(r.logs, x, n, EventRef { step: k as nat, unit: u as nat, local: j as nat }) by {
        assert(EventRef { step: k as nat, unit: u as nat, local: j as nat } == at(0, u as nat));
        assert(logged(r.logs, x, 0, at(0, u as nat)));
    }
    assert(comm_ordered(d, r)) by {
        assert forall|e: EventRef| is_event(d, r, e) implies #[trigger] comm_of(
            d,
            r,
            e,
        ) is None by {
            assert(e == at(0, e.unit));
        }
    }
}

/// Every log holds at most one entry, and that entry is a plain hand-over that waits on nothing.
spec fn lone_entries(r: Run) -> bool {
    forall|x: DeviceId, n: int|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() ==> n == 0 && (
        #[trigger] r.logs[x][n]) is Op && entry_waits(r.logs[x][n]) == ISet::<Wait>::empty()
}

/// The two entries are such.
proof fn lemma_apart_lone(v: nat, first: nat, a: Acts)
    requires
        first < 2,
        unit_1_placements(v),
    ensures
        lone_entries(apart_run(v, first, a)),
{
    let r = apart_run(v, first, a);
    assert(r.logs[dev(1)] == seq![apart_entry(0, ISet::empty())]);
    assert(r.logs[dev(v)] == seq![apart_entry(1, only(Know::Done(sid(), 3, at(0, 0), dev(1))))]);
}

/// Logs of one entry each are in order, whatever the run.
proof fn lemma_lone_ordered(r: Run)
    requires
        lone_entries(r),
    ensures
        logs_ordered(r),
{
    reveal(logs_ordered);
}

/// Where no entry waits and none is a replay, the rules about waits and replays hold, whatever the
/// run.
proof fn lemma_lone_waits(d: Deployment, r: Run)
    requires
        lone_entries(r),
    ensures
        waits_named(d, r),
        replays_match(d, r),
        waits_backed_by_tokens(d, r),
{
    reveal(waits_named);
    reveal(replays_match);
    reveal(replay_ok);
    reveal(waits_backed_by_tokens);
}

/// No entry waits, none is a replay, and the logs are in order.
pub(crate) proof fn lemma_apart_waits(v: nat, first: nat, a: Acts)
    requires
        first < 2,
        unit_1_placements(v),
    ensures
        logs_ordered(apart_run(v, first, a)),
        waits_named(apart_deployment(v), apart_run(v, first, a)),
        replays_match(apart_deployment(v), apart_run(v, first, a)),
        waits_backed_by_tokens(apart_deployment(v), apart_run(v, first, a)),
{
    lemma_apart_lone(v, first, a);
    lemma_lone_ordered(apart_run(v, first, a));
    lemma_lone_waits(apart_deployment(v), apart_run(v, first, a));
}

/// Its two ops name the record's two events.
pub(crate) proof fn lemma_apart_ops(v: nat, first: nat, a: Acts)
    requires
        first < 2,
        unit_1_placements(v),
    ensures
        ops_name_events(apart_run(v, first, a)),
{
    reveal(ops_name_events);
}

/// Every part that was handed over is in the trace.
pub(crate) proof fn lemma_apart_present(v: nat, first: nat, a: Acts)
    requires
        first < 2,
        unit_1_placements(v),
    ensures
        early_parts_apart(apart_deployment(v), apart_run(v, first, a)),
{
    reveal(early_parts_apart);
    reveal(part_logged);
    reveal(op_present);
    lemma_apart_logs(v, first, a);
    let r = apart_run(v, first, a);
    let i = if first == 0 {
        0int
    } else {
        1int
    };
    assert(op_ref(r.trace.ops[i]) == at(0, 0) && op_ref(r.trace.ops[1 - i]) == at(0, 1));
}

/// Neither unit is an upload.
pub(crate) proof fn lemma_apart_uploads(v: nat, first: nat, a: Acts)
    requires
        first < 2,
        unit_1_placements(v),
    ensures
        uploads_staged(apart_deployment(v), apart_run(v, first, a)),
        slots_kept(apart_deployment(v), apart_run(v, first, a)),
{
    reveal(uploads_staged);
    reveal(is_upload);
    reveal(slots_kept);
    lemma_apart_logs(v, first, a);
    let (d, r) = (apart_deployment(v), apart_run(v, first, a));
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1)));
    assert(!is_host(d.devices, dev(1)) && (is_host(d.devices, dev(v)) <==> v == 0 || v == 4));
}

/// The rules about host work hold, also where unit 1 is host work: its part is in its row's log.
pub(crate) proof fn lemma_apart_host(v: nat, first: nat, a: Acts)
    requires
        first < 2,
        unit_1_placements(v),
    ensures
        host_order_ok(apart_deployment(v), apart_run(v, first, a)),
        host_waits_ran(apart_deployment(v), apart_run(v, first, a)),
        host_parts_logged(apart_deployment(v), apart_run(v, first, a)),
{
    reveal(host_order_ok);
    reveal(host_waits_ran);
    reveal(host_parts_logged);
    reveal(knew_done);
    lemma_apart_logs(v, first, a);
    let (d, r) = (apart_deployment(v), apart_run(v, first, a));
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1)));
    assert(!is_host(d.devices, dev(1)) && (is_host(d.devices, dev(v)) <==> v == 0 || v == 4));
    assert forall|i: int, x: DeviceId|
        0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(x)
            && is_host(d.devices, x) implies exists|n: int| #[trigger]
        logged(r.logs, x, n, op_ref(r.trace.ops[i])) by {
        assert(logged(r.logs, x, 0, op_ref(r.trace.ops[i])));
    }
}

/// The one plan has the two units, each with its contract, no sync edge and no exit fact.
proof fn lemma_apart_units(v: nat)
    requires
        unit_1_placements(v),
    ensures
        ({
            let d = apart_deployment(v);
            &&& d.plans.len() == 1 && d.plans[0].units.len() == 2 && d.plans[0].exit.len() == 0
                && d.plans[0].sync == ISet::<(nat, nat)>::empty()
            &&& forall|u: int|
                0 <= u < 2 ==> {
                    let k = #[trigger] contract_of(d, 0, u);
                    &&& d.contracts.contains_key(d.plans[0].units[u].contract)
                    &&& k == apart_contract(v, u as nat)
                }
        }),
{
    let d = apart_deployment(v);
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1)));
}

/// The devices are listed, device 0 is the host.
proof fn lemma_apart_devices_ok(v: nat)
    requires
        unit_1_placements(v),
    ensures
        devices_ok(apart_deployment(v)),
{
    reveal(devices_ok);
    let d = apart_deployment(v);
    assert(d.devices[0].kind is Host);
}

/// Unit `u`'s contract has one launch, on one device, with no peer, no slot and no buffer.
proof fn lemma_apart_launch(v: nat, u: nat)
    requires
        unit_1_placements(v),
        u < 2,
    ensures
        ({
            let (d, k) = (apart_deployment(v), apart_contract(v, u));
            &&& k.events.len() == 1 && k.events[0].launches.len() == 1
            &&& forall|b: BufferId|
                !contract_cites(k, b) && !contract_stores(k, b) && !event_touches(k.events[0], b)
                    && !event_states(k.events[0], b)
            &&& k.events[0].launches[0].peer is None
            &&& event_launches_ok(d.devices, d.plans[0].frame, k.events[0])
        }),
{
    reveal(event_launches_ok);
    reveal(launches_span_devices);
    reveal(launch_terms_static);
}

/// Each launch is right on the listed devices, and touches nothing.
proof fn lemma_apart_on_device(v: nat)
    requires
        unit_1_placements(v),
    ensures
        events_touch_own_devices(apart_deployment(v)),
{
    lemma_apart_units(v);
    lemma_apart_launch(v, 0);
    lemma_apart_launch(v, 1);
    let d = apart_deployment(v);
    assert(contract_of(d, 0, 0) == apart_contract(v, 0) && contract_of(d, 0, 1) == apart_contract(
        v,
        1,
    ));
}

/// The one plan's units have contracts, and nothing waits for anything.
proof fn lemma_apart_plans(v: nat)
    requires
        unit_1_placements(v),
    ensures
        plans_have_contracts(apart_deployment(v)),
        plans_forward(apart_deployment(v)),
        plans_closed(apart_deployment(v)),
{
    lemma_apart_units(v);
}

/// The devices are listed, the launches are right on them, every unit has a contract and nothing
/// waits.
proof fn lemma_apart_devices(v: nat)
    requires
        unit_1_placements(v),
    ensures
        devices_ok(apart_deployment(v)),
        events_touch_own_devices(apart_deployment(v)),
        plans_have_contracts(apart_deployment(v)),
        plans_forward(apart_deployment(v)),
        plans_closed(apart_deployment(v)),
{
    lemma_apart_devices_ok(v);
    lemma_apart_on_device(v);
    lemma_apart_plans(v);
}

/// Each integer fact that event `e` asks is `never`, and is the plan's first entry fact too.
pub(crate) open spec fn doubts_entry(d: Deployment, e: AtomicEvent) -> bool {
    forall|f: int|
        0 <= f < e.int_pre.len() ==> #[trigger] e.int_pre[f] == never() && d.plans[0].entry.len()
            > 0 && d.plans[0].entry[0] == never()
}

/// `never` holds at no memory.
pub(crate) proof fn lemma_never(m: Mem, args: Args)
    ensures
        !holds(no_codecs(), m, args, IMap::empty(), never(), IMap::empty()),
{
    let (f, pt) = (never(), Seq::<int>::empty());
    assert(f->AllHold_conclusion == ex_const(-1));
    assert(eval_affine(m, args, pt, f->AllHold_conclusion) == Some(-1int));
    assert(in_box(args, pt, f->AllHold_rank, f->AllHold_bounds));
    assert(guards_hold(m, args, pt, f->AllHold_guards));
}

/// One plan whose units have one event each and neither take nor give a value, ask no integer fact
/// but a false one of the plan's entry, and whose end promises nothing.
pub(crate) open spec fn no_values(d: Deployment) -> bool {
    &&& d.plans.len() == 1 && d.plans[0].exit.len() == 0
    &&& forall|u: int|
        0 <= u < d.plans[0].units.len() ==> {
            let k = #[trigger] contract_of(d, 0, u);
            k.inputs.len() == 0 && k.outputs.len() == 0 && k.events.len() == 1 && doubts_entry(
                d,
                k.events[0],
            )
        }
}

/// One plan whose units have one event each, with no predecessor, which read, write and assert
/// nothing; no unit waits for another, and the plan's end promises nothing. The one integer fact an
/// event may ask is a false entry fact of the plan.
pub(crate) open spec fn idle(d: Deployment) -> bool {
    &&& d.plans.len() == 1 && d.plans[0].exit.len() == 0 && d.plans[0].sync == ISet::<
        (nat, nat),
    >::empty()
    &&& forall|u: int|
        0 <= u < d.plans[0].units.len() ==> {
            let k = #[trigger] contract_of(d, 0, u);
            &&& k.inputs.len() == 0 && k.outputs.len() == 0 && k.events.len() == 1
            &&& d.contracts.contains_key(d.plans[0].units[u].contract) && k.events[0].preds.len()
                == 0
            &&& k.events[0].reads.len() == 0 && k.events[0].writes.len() == 0
            &&& doubts_entry(d, k.events[0]) && k.events[0].int_post.len() == 0
            &&& k.events[0].launches.len() == 1 && event_comm(k.events[0]) is None
        }
}

/// The one plan is plan 0, and an unordered pair is two of its units' one event each.
proof fn lemma_idle_range(d: Deployment)
    requires
        idle(d),
    ensures
        forall|q: nat, args: Args| #[trigger] args_ok(d, q, args) ==> q == 0,
        forall|q: nat, u: int, j: int, u2: int, j2: int| #[trigger]
            plan_unordered(d, q, u, j, u2, j2) && q == 0 ==> 0 <= u < d.plans[0].units.len() && 0
                <= u2 < d.plans[0].units.len() && j == 0 && j2 == 0,
{
}

/// An event with no write view misses every fact.
proof fn lemma_unwritten_misses(e: AtomicEvent, args: Args, c: MemAssert)
    requires
        e.writes.len() == 0,
    ensures
        writes_disjoint_from_fact(e, args, c),
{
    assert forall|m1: Mem, m2: Mem| #[trigger]
        ints_hold(e.int_pre, m1, args) implies views_write_bytes(m1, args, e.writes).disjoint(
        #[trigger] footprint(m2, args, c),
    ) by {
        lemma_no_views(m1, args, e.writes);
    }
}

/// No event of the plan overwrites a false fact: none writes.
proof fn lemma_idle_no_writer(d: Deployment, q: nat, args: Args, at: (int, int), c: MemAssert)
    requires
        no_values(d),
        unwritten_plan(d),
        q == 0,
    ensures
        no_writer_between(d, q, args, at.0, at.1, c, IntFactSource::Entry(0)),
{
    let s = IntFactSource::Entry(0);
    assert forall|u3: int, j3: int|
        plan_event(d, q, u3, j3) && #[trigger] may_run_between(
            d,
            q,
            u3,
            j3,
            at.0,
            at.1,
            s,
        ) implies writes_disjoint_from_fact(contract_of(d, q, u3).events[j3], args, c) by {
        assert(contract_of(d, 0, u3).events[0].writes.len() == 0);
        lemma_unwritten_misses(contract_of(d, q, u3).events[j3], args, c);
    }
}

/// Each integer fact has the plan's entry as its source, which nothing overwrites.
proof fn lemma_idle_reaching_src(d: Deployment)
    requires
        no_values(d),
        forall|u: int|
            0 <= u < d.plans[0].units.len() && (#[trigger] contract_of(
                d,
                0,
                u,
            )).events[0].int_pre.len() > 0 ==> unwritten_plan(d),
    ensures
        int_facts_sourced(d),
{
    // Hidden to keep the cost of this proof down.
    hide(no_writer_between);
    assert forall|q: nat, args: Args, u: int, j: int, f: int|
        q < d.plans.len() && args_ok(d, q, args) && plan_event(d, q, u, j) && 0 <= f < contract_of(
            d,
            q,
            u,
        ).events[j].int_pre.len() implies #[trigger] int_fact_sourced(d, q, args, u, j, f) by {
        let c = contract_of(d, 0, u).events[0].int_pre[f];
        assert(c == never());
        lemma_idle_no_writer(d, q, args, (u, j), c);
        assert(int_fact_source_valid(d, q, u, j, c, IntFactSource::Entry(0)));
    }
}

/// Where the entry facts hold no event asks a false one. The plan promises none at its end.
proof fn lemma_idle_record(d: Deployment, st: PlanInvocation)
    requires
        no_values(d),
        invocation_shape_ok(d, st),
        invocation_args_ok(d, st),
        int_entry_holds(d, st),
    ensures
        events_int_pre(d, st),
        int_exit_holds(d, st),
{
    assert(st.plan == 0);
    lemma_never(invocation_entry(st), st.args);
    if d.plans[0].entry.len() > 0 && d.plans[0].entry[0] == never() {
        assert(d.plans[0].entry[0] is AllHold);
        assert(int_fact_holds(invocation_entry(st), st.args, d.plans[0].entry[0]));
    } else {
        assert forall|u: int| 0 <= u < d.plans[0].units.len() implies (#[trigger] contract_of(
            d,
            0,
            u,
        )).events[0].int_pre.len() == 0 by {
            let e = contract_of(d, 0, u).events[0];
            if e.int_pre.len() > 0 {
                assert(e.int_pre[0] == never());
            }
        }
    }
}

/// Each integer fact has its source, and no record breaks one (`lemma_idle_reaching_src`,
/// `lemma_idle_record`).
pub(crate) proof fn lemma_idle_reaching_ints(d: Deployment)
    requires
        no_values(d),
        forall|u: int|
            0 <= u < d.plans[0].units.len() && (#[trigger] contract_of(
                d,
                0,
                u,
            )).events[0].int_pre.len() > 0 ==> unwritten_plan(d),
    ensures
        int_facts_sourced(d),
        reaching_defs_int_ok(d),
{
    lemma_idle_reaching_src(d);
    assert forall|st: PlanInvocation| #[trigger]
        invocation_shape_ok(d, st) && invocation_args_ok(d, st) && int_entry_holds(
            d,
            st,
        ) implies events_int_pre(d, st) && int_exit_holds(d, st) by {
        lemma_idle_record(d, st);
    }
}

/// No event of the plan writes.
pub(crate) open spec fn unwritten_plan(d: Deployment) -> bool {
    forall|u: int|
        0 <= u < d.plans[0].units.len() ==> (#[trigger] contract_of(d, 0, u)).events[0].writes.len()
            == 0
}

/// No unit has an input or an output, so nothing is read before it is written.
pub(crate) proof fn lemma_idle_reaching_values(d: Deployment)
    requires
        no_values(d),
    ensures
        reaching_values_ok(d),
{
    assert forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
        reach_premises(d, w, st, env) implies st.plan == 0 && st.units.len()
        == d.plans[0].units.len() by {}
}

/// No views, no bytes.
pub(crate) proof fn lemma_no_views(m: Mem, args: Args, vs: Seq<View>)
    requires
        vs.len() == 0,
    ensures
        views_footprint(m, args, vs) == ISet::<Addr>::empty(),
        views_write_bytes(m, args, vs) == ISet::<Addr>::empty(),
{
    assert(views_footprint(m, args, vs) =~= ISet::<Addr>::empty());
    assert(views_write_bytes(m, args, vs) =~= ISet::<Addr>::empty());
}

/// Every access lies in the frame: there is none.
proof fn lemma_idle_accesses_in_frame(d: Deployment)
    requires
        idle(d),
    ensures
        events_within_buffers(d),
{
    lemma_idle_range(d);
    assert forall|q: nat, u: int, j: int, args: Args, m: Mem|
        q == 0 && 0 <= u < d.plans[0].units.len() && j == 0 implies #[trigger] event_within_buffers(
        d,
        q,
        u,
        j,
        args,
        m,
    ) by {
        lemma_no_views(m, args, contract_of(d, 0, u).events[0].reads);
        lemma_no_views(m, args, contract_of(d, 0, u).events[0].writes);
    }
}

/// No event of the plan overwrites what an unordered one asserts or indexes by.
proof fn lemma_idle_no_asserted_overwrite(d: Deployment)
    requires
        idle(d),
    ensures
        unordered_spare_index_words(d),
{
    lemma_idle_range(d);
    assert forall|q: nat, args: Args, u: int, j: int, u2: int, j2: int, m1: Mem, m2: Mem|
        q == 0 && 0 <= u < d.plans[0].units.len() && 0 <= u2 < d.plans[0].units.len() && j == 0
            && j2 == 0 implies #[trigger] spares_index_words_of(
        d,
        q,
        args,
        u,
        j,
        u2,
        j2,
        m1,
        m2,
    ) by {
        lemma_no_views(m1, args, contract_of(d, 0, u).events[0].writes);
    }
}

/// No event of the plan overwrites what an unordered one reads or writes.
proof fn lemma_idle_no_accessed_overwrite(d: Deployment)
    requires
        idle(d),
    ensures
        unordered_writes_disjoint(d),
{
    lemma_idle_range(d);
    assert forall|q: nat, args: Args, u: int, j: int, u2: int, j2: int, m1: Mem, m2: Mem|
        q == 0 && 0 <= u < d.plans[0].units.len() && 0 <= u2 < d.plans[0].units.len() && j == 0
            && j2 == 0 implies #[trigger] writes_disjoint_from(
        d,
        q,
        args,
        u,
        j,
        u2,
        j2,
        m1,
        m2,
    ) by {
        lemma_no_views(m1, args, contract_of(d, 0, u).events[0].writes);
    }
}

/// The plan has no collective: each of its events has one launch.
proof fn lemma_idle_joints(d: Deployment)
    requires
        idle(d),
    ensures
        joints_plain(d),
{
    reveal(joints_plain);
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() implies contract_of(
        d,
        q,
        u,
    ).events[j].launches.len() <= 1 by {
        assert(contract_of(d, 0, u).events[0].launches.len() == 1);
    }
}

/// So no event names a communicator.
proof fn lemma_idle_comms(d: Deployment)
    requires
        idle(d),
    ensures
        collectives_call_every_device(d),
{
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() implies one_launch_each(
        contract_of(d, q, u).events[j],
    ) && event_comm(contract_of(d, q, u).events[j]) is None by {
        let k = contract_of(d, 0, u);
        lemma_lone_launch(k.events[0]);
    }
    lemma_comms_whole(d, ISet::empty());
}

/// Such a plan is sound when its launches are.
pub(crate) proof fn lemma_idle_seal(d: Deployment)
    requires
        idle(d),
        devices_ok(d),
        events_touch_own_devices(d),
        plans_forward(d),
        plans_closed(d),
    ensures
        seal_physical(d),
{
    reveal(plan_accesses_safe);
    assert forall|u: int| 0 <= u < d.plans[0].units.len() implies d.contracts.contains_key(
        #[trigger] d.plans[0].units[u].contract,
    ) by {
        let k = contract_of(d, 0, u);
    }
    lemma_idle_reaching_ints(d);
    lemma_idle_reaching_values(d);
    lemma_idle_accesses_in_frame(d);
    lemma_idle_no_asserted_overwrite(d);
    lemma_idle_no_accessed_overwrite(d);
    lemma_idle_joints(d);
    lemma_idle_comms(d);
}

/// So the plan itself is sound.
pub(crate) proof fn lemma_apart_seal(v: nat)
    requires
        unit_1_placements(v),
    ensures
        seal_physical(apart_deployment(v)),
{
    lemma_apart_devices(v);
    lemma_apart_units(v);
    lemma_idle_seal(apart_deployment(v));
}

/// The record's arguments fit the frame, and use only memory the run was given: it asks for
/// nothing.
proof fn lemma_apart_args(v: nat, first: nat, a: Acts)
    requires
        unit_1_placements(v),
    ensures
        invocations_args_ok(apart_deployment(v), apart_run(v, first, a)),
        buffers_aligned_in_allocations(apart_deployment(v), apart_run(v, first, a)),
{
    reveal(buffers_aligned_in_allocations);
    reveal(bases_aligned);
    reveal(writes_apart);
    reveal(addresses_apart);
    reveal(unit_touches);
    let d = apart_deployment(v);
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1)));
}

/// The logs keep every rule of ours, in whichever order the trace ran the two units.
pub(crate) proof fn lemma_apart_rules(v: nat, first: nat, a: Acts)
    requires
        first < 2,
        unit_1_placements(v),
    ensures
        submission_prefix_rules(apart_deployment(v), apart_run(v, first, a)),
        invocations_args_ok(apart_deployment(v), apart_run(v, first, a)),
        seal_physical(apart_deployment(v)),
{
    hide(apart_run);
    hide(apart_deployment);
    reveal(submission_prefix_rules);
    lemma_apart_entries(v, first, a);
    lemma_apart_tokens(v, first, a);
    lemma_apart_no_order(v, first, a);
    lemma_apart_once(v, first, a);
    lemma_apart_ops(v, first, a);
    lemma_apart_present(v, first, a);
    lemma_apart_waits(v, first, a);
    lemma_apart_uploads(v, first, a);
    lemma_apart_host(v, first, a);
    lemma_apart_seal(v);
    lemma_apart_args(v, first, a);
    lemma_apart_kept(v, first, a);
}

/// The plan names no buffer, so none is a slot that a card filled.
proof fn lemma_apart_kept(v: nat, first: nat, a: Acts)
    ensures
        kept_uploads_ok(apart_deployment(v), apart_run(v, first, a)),
{
    reveal(names_host_buffer);
    lemma_unfilled_kept(apart_deployment(v), apart_run(v, first, a));
}

/// The driver told unit 1's call that unit 0 was done, and unit 0's effects came after unit 1's:
/// that run keeps every rule of ours and breaks `completion_reports_truthful`, whether unit 1 ran
/// on a GPU or on the host. So the row is a real assumption about the driver, for host entries too.
proof fn control_done_was_false(v: nat, event: EventExecution)
    requires
        v == 0 || v == 2,
    ensures
        submission_prefix_rules(apart_deployment(v), apart_run(v, 1, both(event))),
        invocations_args_ok(apart_deployment(v), apart_run(v, 1, both(event))) && seal_physical(
            apart_deployment(v),
        ),
        !completion_reports_truthful(apart_deployment(v), apart_run(v, 1, both(event))),
{
    reveal(completion_reports_truthful);
    reveal(knew_done);
    reveal(complete);
    lemma_apart_rules(v, 1, both(event));
    lemma_apart_logs(v, 1, both(event));
    let (d, r) = (apart_deployment(v), apart_run(v, 1, both(event)));
    assert(knew(r, dev(v), 0, Know::Done(r.sid, 3, at(0, 0), dev(1))));
    assert(knew_done(r, dev(v), 0, at(0, 0), dev(1)));
    assert(!is_host(d.devices, dev(1)));
    assert(is_event(d, r, at(0, 0)));
    assert(complete(d, r, r.sid, done_at(r, dev(v), 0), at(0, 0)));
    assert(op_ref(r.trace.ops[1]) == at(0, 0) && op_ref(r.trace.ops[0]) == at(0, 1));
    assert(logged(r.logs, dev(v), 0, op_ref(r.trace.ops[0])));
}

/// The two units name no byte, so their contracts do not meet, in whichever order they ran.
pub(crate) proof fn lemma_apart_no_race(v: nat, first: nat, a: Acts)
    requires
        first < 2,
        unit_1_placements(v),
    ensures
        contracts_apart(apart_deployment(v), past_run(apart_deployment(v), apart_run(v, first, a))),
{
    reveal(contracts_apart);
    let d = apart_deployment(v);
    let r = past_run(d, apart_run(v, first, a));
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1)));
    assert forall|i: int, i2: int|
        0 <= i < 2 && 0 <= i2 < 2 && #[trigger] ops_unordered(d, r, i, i2) implies contract_writes(
        d,
        r,
        i,
    ).disjoint(contract_consults(d, r, i2)) by {
        assert(contract_of(d, 0, r.trace.ops[i].unit as int).events[0].writes.len() == 0);
        assert(contract_writes(d, r, i) =~= ISet::<Addr>::empty());
    }
}

/// So they are apart up to any op.
proof fn lemma_apart_upto_of(v: nat, first: nat, a: Acts)
    requires
        first < 2,
        unit_1_placements(v),
    ensures
        forall|n: int| #[trigger]
            unordered_ops_apart_before(
                apart_deployment(v),
                past_run(apart_deployment(v), apart_run(v, first, a)),
                n,
            ),
{
    lemma_apart_no_race(v, first, a);
    lemma_unordered_ops_apart_before(
        apart_deployment(v),
        past_run(apart_deployment(v), apart_run(v, first, a)),
    );
}

/// Every rule of ours that the rows about bytes ask holds of the run.
pub(crate) proof fn lemma_apart_duties(v: nat, first: nat, a: Acts)
    requires
        first < 2,
        unit_1_placements(v),
    ensures
        engine_duties(apart_deployment(v), apart_run(v, first, a)),
        forall|n: int| #[trigger]
            unordered_ops_apart_before(
                apart_deployment(v),
                past_run(apart_deployment(v), apart_run(v, first, a)),
                n,
            ),
{
    let (d, r) = (apart_deployment(v), apart_run(v, first, a));
    lemma_apart_upto_of(v, first, a);
    lemma_one_stream(d, r, 0);
    lemma_apart_rules(v, first, a);
    lemma_apart_no_race(v, first, a);
    lemma_param_facts(d, r);
}

/// A kernel that changes a byte it does not report as stored breaks `device_trace_wf_ok`, while
/// every rule of ours holds and no call has an integer fact that could be false.
proof fn control_kernel_writes_outside(event: EventExecution)
    requires
        !same_outside(event.m0, event.m1, event.stores),
    ensures
        submission_prefix_rules(apart_deployment(2), apart_run(2, 0, both(event))),
        invocations_args_ok(apart_deployment(2), apart_run(2, 0, both(event))) && seal_physical(
            apart_deployment(2),
        ),
        !device_trace_wf_ok(apart_deployment(2), apart_run(2, 0, both(event))),
{
    reveal(back_to_back);
    reveal(op_on_host);
    lemma_apart_no_race(2, 0, both(event));
    lemma_apart_rules(2, 0, both(event));
    let (d, r) = (apart_deployment(2), apart_run(2, 0, both(event)));
    assert(d.contracts.contains_key(ContractId(0)));
    assert(!is_host(d.devices, dev(1)));
    assert(!op_on_host(d, r.trace.ops[0]));
    lemma_apart_duties(2, 0, both(event));
    assert(entry_facts_hold_below(d, past_run(d, r), r.trace.ops.len() as int)) by {
        reveal(entry_facts_hold_below);
        assert forall|i: int| 0 <= i < r.trace.ops.len() implies #[trigger] op_entry_facts_hold(
            d,
            past_run(d, r),
            i,
        ) by {
            assert(contract_of(d, 0, r.trace.ops[i].unit as int).events[0].int_pre.len() == 0);
        }
    }
}

} // verus!
