//! **Two records race on one buffer, and the device rows say nothing of what came of it.** Record 0
//! runs a kernel on GPU 1 that writes a buffer. Record 1 writes the same buffer: it runs the kernel
//! again (`p == 0`), or uploads four staged bytes into it (`p == 1`). They are on two streams and
//! no entry waits, so the two may overlap. Every rule for the logs, the arguments and the plans
//! holds, whatever the two calls did.
//!
//! What the GPU leaves then fits no order of whole calls, need not stay inside a contract, need not
//! be a right value and need not be the upload's bytes. A trusted sentence that spoke of this run
//! would be false. `device_safe`, `device_ok`, `device_trace_wf_ok` and the staged half of
//! `device_ran_logged_calls` ask `contracts_apart`, which is false here, so they do not. One
//! control each, at the end.
//!
//! A run that writes, with two calls of one record, and for which `contracts_apart` holds:
//! `example_apart_with_writes` in `unfinished_run`.
//!
//! The memory is that of `run_prefix_controls`, but its third device is a host row here, so buffer
//! 1 is the staging slot.
#[cfg(verus_keep_ghost)]
use crate::no_kept_uploads::lemma_first_written_kept;
#[cfg(verus_keep_ghost)]
use crate::control_fixture::*;
#[cfg(verus_keep_ghost)]
use crate::run_prefix_controls::*;
#[cfg(verus_keep_ghost)]
use crate::submit_controls::*;
#[cfg(verus_keep_ghost)]
use crate::vendor_assumption_controls::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::lone_controls::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The plans and the run
/// The pointer to the start of buffer `b`.
pub(crate) open spec fn race_ptr(b: nat) -> ArgSlot {
    ArgSlot::Ptr { buffer: BufferId(b), offset: ex_const(0) }
}

/// Plan `p`'s launch on GPU 1: the kernel, handed the target; or the copy from the slot to the
/// target, its peer the host.
pub(crate) open spec fn race_launch(p: nat) -> Launch {
    if p == 0 {
        Launch { slots: seq![race_ptr(0)], ..ex_launch(1, None) }
    } else {
        Launch { slots: seq![race_ptr(1), race_ptr(0)], ..ex_launch(1, Some(dev(2))) }
    }
}

/// The contract of plan `p`'s one unit: both write the target (buffer 0), and the copy reads the
/// slot (buffer 1).
pub(crate) open spec fn race_contract(p: nat) -> KernelContract {
    ex_contract(
        seq![race_launch(p)],
        if p == 0 {
            Seq::empty()
        } else {
            seq![ex_view(1, false)]
        },
        seq![ex_view(0, true)],
    )
}

/// Plan `p` runs that unit alone.
pub(crate) open spec fn race_plan(p: nat) -> ExecutionPlan {
    ExecutionPlan {
        units: seq![Unit { contract: ContractId(p), binding: arbitrary(), stream: 0 }],
        streams: 1,
        sync: ISet::empty(),
        entry: Seq::empty(),
        exit: Seq::empty(),
        frame: cut_frame(),
    }
}

/// The two plans, on a host, a GPU and a second host row. Opaque: read through `lemma_race_plans`.
#[verifier::opaque]
pub(crate) open spec fn race_deployment() -> Deployment {
    Deployment {
        contracts: IMap::new(|c: ContractId| c.0 < 2, |c: ContractId| race_contract(c.0)),
        plans: seq![race_plan(0), race_plan(1)],
        devices: seq![
            ex_device(DeviceKind::Host, 0),
            ex_device(DeviceKind::Device { backend: seq!['g'] }, 0),
            ex_device(DeviceKind::Host, 1),
        ],
        ..cut_deployment()
    }
}

/// What the host staged: four bytes for the target.
pub(crate) open spec fn race_staged() -> Mem {
    Mem { bytes: IMap::new(|x: Addr| byte_range(cut_base(0), 4).contains(x), |x: Addr| 1u8) }
}

/// The bytes plan `p`'s call was staged with.
spec fn race_bytes(p: nat) -> Option<Mem> {
    if p == 0 {
        None
    } else {
        Some(race_staged())
    }
}

/// Plan `p`'s call: the addresses its launch names.
pub(crate) open spec fn race_call(p: nat) -> Sent {
    let ptr = |b: nat| SlotWord::Ptr(Some(cut_base(b)));
    Sent {
        words: if p == 0 {
            seq![ptr(0)]
        } else {
            seq![ptr(1), ptr(0)]
        },
        ..bare_call()
    }
}

/// Record `k`'s entry, of plan `p`: on stream `k`, no wait, no token.
spec fn race_entry(k: nat, p: nat) -> Submission {
    Submission::Op {
        at: at(k, 0),
        num: 3 + k,
        stream: k,
        sent: seq![race_call(p)],
        staged: race_bytes(p),
        waits: ISet::empty(),
        known: ISet::empty(),
    }
}

/// A record of plan `p` whose call did `e`.
pub(crate) open spec fn race_invocation(p: nat, e: EventExecution) -> PlanInvocation {
    PlanInvocation {
        plan: p,
        args: cut_args(),
        units: seq![UnitEvent { args: cut_args(), events: seq![e], body_values: IMap::empty() }],
        ..copy_invocation()
    }
}

/// Record `k`'s call in the trace, finished: it received what its entry says.
spec fn race_op(k: nat, p: nat, e: EventExecution) -> DeviceOp {
    DeviceOp {
        step: k,
        plan: p,
        sent: IMap::empty().insert(0, race_call(p)),
        staged: race_bytes(p),
        ..ran(0, e)
    }
}

/// The plan of record `k`: the kernel's first, then `p`.
spec fn plan_at(p: nat, k: nat) -> nat {
    if k == 0 {
        0
    } else {
        p
    }
}

/// The run: record 0's kernel did `e0` and record 1's call did `e1`, whatever these are. Opaque:
/// read through `lemma_race_run`.
#[verifier::opaque]
spec fn race_run(p: nat, e0: EventExecution, e1: EventExecution) -> Run {
    Run {
        invocations: seq![race_invocation(0, e0), race_invocation(p, e1)],
        trace: DeviceTrace { mem0: e0.m0, ops: seq![race_op(0, 0, e0), race_op(1, p, e1)] },
        given: cut_given(),
        ..run_of(IMap::empty().insert(dev(1), seq![race_entry(0, 0), race_entry(1, p)]))
    }
}

/// What the plans are.
pub(crate) proof fn lemma_race_plans()
    ensures
        ({
            let d = race_deployment();
            &&& d.plans.len() == 2 && d.devices.len() == 3
            &&& forall|q: int|
                0 <= q < 2 ==> (#[trigger] d.plans[q]) == race_plan(q as nat) && contract_of(
                    d,
                    q as nat,
                    0,
                ) == race_contract(q as nat) && d.contracts.contains_key(ContractId(q as nat))
            &&& forall|c: ContractId| #[trigger]
                d.contracts.contains_key(c) ==> c.0 < 2 && d.contracts[c] == race_contract(c.0)
            &&& is_host(d.devices, dev(0)) && !is_host(d.devices, dev(1)) && is_host(
                d.devices,
                dev(2),
            )
        }),
{
    reveal(race_deployment);
    let d = race_deployment();
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1)));
}

/// What the records, the trace and the one log hold.
proof fn lemma_race_run(p: nat, e0: EventExecution, e1: EventExecution)
    ensures
        ({
            let r = race_run(p, e0, e1);
            &&& r.invocations.len() == 2 && r.invocations[0] == race_invocation(0, e0)
                && r.invocations[1] == race_invocation(p, e1)
            &&& r.trace.ops.len() == 2 && r.trace.ops[0] == race_op(0, 0, e0) && r.trace.ops[1]
                == race_op(1, p, e1)
            &&& op_ref(r.trace.ops[0]) == at(0, 0) && op_ref(r.trace.ops[1]) == at(1, 0)
            &&& r.given == cut_given()
            &&& forall|x: DeviceId| #[trigger] r.logs.contains_key(x) <==> x == dev(1)
            &&& r.logs[dev(1)] == seq![race_entry(0, 0), race_entry(1, p)]
        }),
{
    reveal(race_run);
}

/// Which occurrences the log holds; no call held a token.
proof fn lemma_race_logged(p: nat, e0: EventExecution, e1: EventExecution)
    ensures
        ({
            let r = race_run(p, e0, e1);
            &&& forall|x: DeviceId, n: int, e: EventRef| #[trigger]
                logged(r.logs, x, n, e) <==> x == dev(1) && 0 <= n < 2 && e == at(n as nat, 0)
            &&& forall|x: DeviceId, n: int, k: Know| !#[trigger] knew(r, x, n, k)
        }),
{
    reveal(entry_has);
    lemma_race_run(p, e0, e1);
}

/// The run's occurrences are the two records' one event each.
proof fn lemma_race_events(p: nat, e0: EventExecution, e1: EventExecution)
    requires
        p < 2,
    ensures
        ({
            let (d, r) = (race_deployment(), race_run(p, e0, e1));
            &&& forall|e: EventRef| #[trigger]
                is_event(d, r, e) <==> e == at(e.step, 0) && e.step < 2
            &&& forall|k: nat|
                k < 2 ==> event_of(d, r, #[trigger] at(k, 0)) == race_contract(
                    plan_at(p, k),
                ).events[0]
        }),
{
    lemma_race_plans();
    lemma_race_run(p, e0, e1);
    let (d, r) = (race_deployment(), race_run(p, e0, e1));
    assert forall|e: EventRef| #[trigger]
        is_event(d, r, e) <==> e == at(e.step, 0) && e.step < 2 by {
        if e.step < 2 {
            assert(r.invocations[e.step as int].plan == plan_at(p, e.step));
            assert(d.plans[plan_at(p, e.step) as int] == race_plan(plan_at(p, e.step)));
        }
    }
    assert forall|k: nat| k < 2 implies event_of(d, r, #[trigger] at(k, 0)) == race_contract(
        plan_at(p, k),
    ).events[0] by {
        assert(r.invocations[k as int].plan == plan_at(p, k));
        assert(d.plans[plan_at(p, k) as int] == race_plan(plan_at(p, k)));
    }
}

// ---------------------------------------------------------------- One call
/// Which buffers plan `p`'s call uses: the target, and the copy the slot too.
pub(crate) proof fn lemma_race_touches(p: nat, x: BufferId)
    requires
        p < 2,
    ensures
        event_touches(race_contract(p).events[0], x) <==> x == BufferId(0) || (p == 1 && x
            == BufferId(1)),
        unit_touches(race_contract(p), x) <==> x == BufferId(0) || (p == 1 && x == BufferId(1)),
{
    reveal(unit_touches);
    let e = race_contract(p).events[0];
    let (v, w) = (ex_view(0, true), ex_view(1, false));
    assert(v.write_units[0].buffer == BufferId(0) && w.cells[0].buffer == BufferId(1));
    assert(cells_touch(v.write_units, BufferId(0)) && cells_touch(w.cells, BufferId(1)));
    assert(e.writes[0] == v && view_touches(e.writes[0], BufferId(0)));
    if p == 1 {
        assert(e.reads[0] == w && view_touches(e.reads[0], BufferId(1)));
    }
    if event_touches(e, x) {
        assert(view_touches(v, x) || (p == 1 && view_touches(w, x)));
    }
    assert(race_contract(p).events[0] == e);
}

/// The launch is alone in its event.
pub(crate) proof fn lemma_race_alone(p: nat)
    ensures
        launches_on(seq![race_launch(p)], dev(1)) == seq![0int],
{
    reveal_with_fuel(Seq::filter, 3);
    let (ls, ids) = (seq![race_launch(p)], seq![0int]);
    assert(Seq::new(ls.len(), |i: int| i) =~= ids);
    assert(ids.drop_last() =~= Seq::<int>::empty());
    assert(launches_on(ls, dev(1)) =~= ids);
}

/// The two addresses fit their slots.
proof fn lemma_race_words_fit(p: nat)
    ensures
        slot_words_valid(race_call(p).words),
{
    reveal(slot_words_valid);
    reveal(slot_word_valid);
    let w = race_call(p).words;
    assert(slot_word_valid(w[0]));
    if p != 0 {
        assert(slot_word_valid(w[1]));
    }
}

/// The offset 0 is 0, whatever the memory.
proof fn lemma_no_offset(m: Mem)
    ensures
        eval_affine(m, cut_args(), Seq::empty(), ex_const(0)) == Some(0int),
{
}

/// The launch receives the addresses of its buffers.
pub(crate) proof fn lemma_race_words(p: nat, m: Mem)
    ensures
        received(race_launch(p), cut_args(), m) == race_call(p).words,
        slot_words_valid(race_call(p).words),
{
    hide(eval_affine);
    lemma_race_words_fit(p);
    let (got, w) = (received(race_launch(p), cut_args(), m), race_call(p).words);
    assert(got.len() == w.len() && got[0] == w[0] && (p != 0 ==> got[1] == w[1])) by {
        reveal(received);
        lemma_no_offset(m);
        assert(cut_args().base.contains_key(BufferId(0)) && cut_args().base.contains_key(
            BufferId(1),
        ));
    }
    assert(got =~= w);
}

/// So record `k`'s one call is the expected one, and GPU 1 its one participant.
proof fn lemma_race_call(p: nat, e0: EventExecution, e1: EventExecution, k: nat)
    requires
        p < 2,
        k < 2,
    ensures
        calls_match_launches(
            race_deployment(),
            race_run(p, e0, e1),
            at(k, 0),
            dev(1),
            seq![race_call(plan_at(p, k))],
        ),
        parts(race_deployment(), race_run(p, e0, e1), at(k, 0)) == only(dev(1)),
{
    reveal(calls_match_launches);
    reveal(sent_matches);
    let (d, r, q) = (race_deployment(), race_run(p, e0, e1), plan_at(p, k));
    lemma_race_run(p, e0, e1);
    lemma_race_events(p, e0, e1);
    lemma_race_alone(q);
    lemma_race_words(q, r.invocations[k as int].units[0].events[0].m0);
    let ls = event_of(d, r, at(k, 0)).launches;
    assert(ls == seq![race_launch(q)] && ls[0] == race_launch(q));
    assert(sent_matches(d, r, at(k, 0), 0, race_call(q)));
    let e = event_of(d, r, at(k, 0));
    assert(race_launch(q).device == dev(1));
    assert forall|x: DeviceId| #[trigger] launched_on(e, x) == (x == dev(1)) by {
        if launched_on(e, x) {
            let l = choose|l: int|
                0 <= l < e.launches.len() && (#[trigger] e.launches[l]).device == x;
            assert(l == 0);
        }
        assert(e.launches[0].device == dev(1));
    }
    assert forall|x: DeviceId| #[trigger]
        parts(d, r, at(k, 0)).contains(x) == only(dev(1)).contains(x) by {
        assert(parts(d, r, at(k, 0)).contains(x) == launched_on(e, x));
        assert(only(dev(1)).contains(x) == (x == dev(1)));
    }
    assert(parts(d, r, at(k, 0)) =~= only(dev(1)));
}

/// Whether arguments fit a plan is a question of its frame alone.
proof fn lemma_same_frame_args(d: Deployment, d2: Deployment, q2: nat, args: Args)
    requires
        args_ok(d, 0, args),
        q2 < d2.plans.len() && d2.plans[q2 as int].frame == d.plans[0].frame,
    ensures
        args_ok(d2, q2, args),
{
}

/// The arguments fit the frame.
pub(crate) proof fn lemma_race_args_fit()
    ensures
        args_ok(cut_deployment(), 0, cut_args()),
        args_ok(race_deployment(), 0, cut_args()) && args_ok(race_deployment(), 1, cut_args()),
{
    let unit = UnitEvent {
        args: cut_args(),
        events: seq![arbitrary()],
        body_values: IMap::empty(),
    };
    lemma_cut_record_args(
        PlanInvocation { args: cut_args(), units: seq![unit, unit, unit], ..copy_invocation() },
    );
    lemma_race_plans();
    lemma_cut_units();
    lemma_same_frame_args(cut_deployment(), race_deployment(), 0, cut_args());
    lemma_same_frame_args(cut_deployment(), race_deployment(), 1, cut_args());
}

/// Both calls write the target's four bytes, at any memory.
pub(crate) proof fn lemma_race_target(p: nat, m: Mem)
    ensures
        views_write_bytes(m, cut_args(), race_contract(p).events[0].writes) == byte_range(
            cut_base(0),
            4,
        ),
        byte_range(cut_base(0), 4).contains(cut_base(0)),
{
    lemma_race_args_fit();
    lemma_cut_view(cut_args(), m, 0, true);
    lemma_cut_buffer(cut_args(), 0);
    let ws = race_contract(p).events[0].writes;
    assert(ws.len() == 1 && ws[0] == ex_view(0, true));
    assert(views_write_bytes(m, cut_args(), ws) =~= view_write_bytes(m, cut_args(), ws[0]));
}

// ---------------------------------------------------------------- The rules
/// Plan `q`'s one write view names the target, which is on GPU 1.
pub(crate) proof fn lemma_race_write_view(q: nat)
    ensures
        race_contract(q).events[0].writes.len() == 1,
        cells_in(race_contract(q).events[0].writes[0].write_units, BufferId(0)),
        buffer_device(cut_frame(), BufferId(0)) == dev(1),
{
    let v = ex_view(0, true);
    assert(v.write_units.len() == 1 && v.write_units[0].buffer == BufferId(0));
    assert(cells_in(v.write_units, BufferId(0)));
    assert(race_contract(q).events[0].writes[0] == v);
    assert(cut_frame().buffers[BufferId(0)].alloc == AllocId(0) && cut_frame().allocs[AllocId(
        0,
    )].device == dev(1));
}

/// Record `k`'s event writes the target.
proof fn lemma_race_writes(p: nat, e0: EventExecution, e1: EventExecution, k: nat)
    requires
        p < 2,
        k < 2,
    ensures
        event_write_bytes(race_deployment(), race_run(p, e0, e1), at(k, 0)) == byte_range(
            cut_base(0),
            4,
        ),
{
    lemma_race_run(p, e0, e1);
    lemma_race_events(p, e0, e1);
    let (d, r, q) = (race_deployment(), race_run(p, e0, e1), plan_at(p, k));
    let m = r.invocations[k as int].units[0].events[0].m0;
    lemma_race_target(q, m);
    assert(event_of(d, r, at(k, 0)) == race_contract(q).events[0] && r.invocations[k as int].args
        == cut_args());
    assert(event_write_bytes(d, r, at(k, 0)) =~= views_write_bytes(
        m,
        r.invocations[k as int].args,
        event_of(d, r, at(k, 0)).writes,
    )) by {
        reveal(event_write_bytes);
    }
}

/// Record 1's event is an upload when `p == 1`, and no other event is one.
proof fn lemma_race_uploads(p: nat, e0: EventExecution, e1: EventExecution, k: nat)
    requires
        p < 2,
        k < 2,
    ensures
        event_write_bytes(race_deployment(), race_run(p, e0, e1), at(k, 0)) == byte_range(
            cut_base(0),
            4,
        ),
        is_upload(race_deployment(), race_run(p, e0, e1), at(k, 0)) <==> plan_at(p, k) == 1,
{
    reveal(is_upload);
    lemma_race_writes(p, e0, e1, k);
    lemma_race_plans();
    lemma_race_run(p, e0, e1);
    lemma_race_events(p, e0, e1);
    let (d, r, q) = (race_deployment(), race_run(p, e0, e1), plan_at(p, k));
    let e = race_contract(q).events[0];
    lemma_race_write_view(q);
    assert(event_of(d, r, at(k, 0)) == e);
    assert(e.launches.len() == 1 && e.launches[0] == race_launch(q));
    assert(r.invocations[k as int].plan == q && d.plans[q as int] == race_plan(q)
        && d.plans[q as int].frame == cut_frame());
    assert(!is_host(d.devices, buffer_device(cut_frame(), BufferId(0))));
}

/// The staged entry holds exactly the bytes its contract writes, and no call writes a slot.
proof fn lemma_race_slots(p: nat, e0: EventExecution, e1: EventExecution)
    requires
        p < 2,
    ensures
        uploads_staged(race_deployment(), race_run(p, e0, e1)),
        slots_kept(race_deployment(), race_run(p, e0, e1)),
{
    let (d, r) = (race_deployment(), race_run(p, e0, e1));
    lemma_race_plans();
    lemma_race_run(p, e0, e1);
    lemma_race_logged(p, e0, e1);
    lemma_race_events(p, e0, e1);
    lemma_race_uploads(p, e0, e1, 0);
    lemma_race_uploads(p, e0, e1, 1);
    assert(uploads_staged(d, r)) by {
        reveal(uploads_staged);
        assert(race_staged().bytes.dom() =~= byte_range(cut_base(0), 4));
    }
    assert(slots_kept(d, r)) by {
        reveal(slots_kept);
        assert forall|e: EventRef|
            byte_range(cut_base(0), 4).disjoint(#[trigger] host_bytes(d, r, e)) by {
            reveal(host_bytes);
        }
    }
}

/// Two plans of one unit; and two entries on two streams, which wait for nothing.
proof fn lemma_race_quiet(p: nat, e0: EventExecution, e1: EventExecution)
    requires
        p < 2,
    ensures
        lone_plans(race_deployment()) && quiet_logs(race_run(p, e0, e1)),
        forall|i: int|
            0 <= i < race_run(p, e0, e1).trace.ops.len() ==> op_in_plan(
                race_deployment(),
                #[trigger] race_run(p, e0, e1).trace.ops[i],
            ),
{
    reveal(lone_plans);
    reveal(quiet_logs);
    let (d, r) = (race_deployment(), race_run(p, e0, e1));
    lemma_race_plans();
    lemma_race_run(p, e0, e1);
    assert forall|i: int| 0 <= i < 2 implies op_in_plan(d, #[trigger] r.trace.ops[i]) by {
        assert(r.trace.ops[i].plan == plan_at(p, i as nat));
        assert(d.plans[plan_at(p, i as nat) as int] == race_plan(plan_at(p, i as nat)));
    }
}

/// Each entry holds the calls that its contract asks for.
proof fn lemma_race_entries(p: nat, e0: EventExecution, e1: EventExecution)
    requires
        p < 2,
    ensures
        submitted_launches_ok(race_deployment(), race_run(p, e0, e1)),
{
    let (d, r) = (race_deployment(), race_run(p, e0, e1));
    lemma_race_plans();
    lemma_race_run(p, e0, e1);
    lemma_race_logged(p, e0, e1);
    lemma_race_events(p, e0, e1);
    lemma_race_uploads(p, e0, e1, 1);
    lemma_race_call(p, e0, e1, 0);
    lemma_race_call(p, e0, e1, 1);
    assert(d.plans[0] == race_plan(0) && d.plans[p as int] == race_plan(p));
    assert(submitted_launches_ok(d, r));
}

/// No call is a collective's, and no part is early: both calls are in the trace. No rule asks that
/// calls of two records are joined, so the two streams are no fault of the logs.
proof fn lemma_race_order(p: nat, e0: EventExecution, e1: EventExecution)
    requires
        p < 2,
    ensures
        comm_ordered(race_deployment(), race_run(p, e0, e1)),
        ops_name_events(race_run(p, e0, e1)),
        early_parts_apart(race_deployment(), race_run(p, e0, e1)),
{
    let (d, r) = (race_deployment(), race_run(p, e0, e1));
    lemma_race_run(p, e0, e1);
    lemma_race_logged(p, e0, e1);
    lemma_race_events(p, e0, e1);
    assert(comm_ordered(d, r)) by {
        reveal(comm_ordered);
        assert forall|e: EventRef| is_event(d, r, e) implies #[trigger] comm_of(
            d,
            r,
            e,
        ) is None by {
            assert(e == at(e.step, 0));
            assert(event_of(d, r, at(e.step, 0)).launches == seq![race_launch(plan_at(p, e.step))]);
        }
    }
    assert(ops_name_events(r)) by {
        reveal(ops_name_events);
    }
    assert(early_parts_apart(d, r)) by {
        reveal(early_parts_apart);
        reveal(part_logged);
        reveal(op_present);
    }
}

/// No work is the host's: both calls run on GPU 1.
proof fn lemma_race_no_host(p: nat, e0: EventExecution, e1: EventExecution)
    requires
        p < 2,
    ensures
        host_order_ok(race_deployment(), race_run(p, e0, e1)),
        host_waits_ran(race_deployment(), race_run(p, e0, e1)),
        host_parts_logged(race_deployment(), race_run(p, e0, e1)),
        !op_on_host(race_deployment(), race_run(p, e0, e1).trace.ops[0]),
        !op_on_host(race_deployment(), race_run(p, e0, e1).trace.ops[1]),
{
    let (d, r) = (race_deployment(), race_run(p, e0, e1));
    lemma_race_plans();
    lemma_race_run(p, e0, e1);
    lemma_race_logged(p, e0, e1);
    lemma_race_call(p, e0, e1, 0);
    lemma_race_call(p, e0, e1, 1);
    assert(!op_on_host(d, r.trace.ops[0]) && !op_on_host(d, r.trace.ops[1])) by {
        reveal(op_on_host);
        assert(d.plans[p as int] == race_plan(p) && d.plans[0] == race_plan(0));
        assert(race_contract(0).events[0].launches[0].device == dev(1) && race_contract(
            p,
        ).events[0].launches[0].device == dev(1));
    }
    assert forall|i: int, x: DeviceId|
        0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(
            x,
        ) implies !is_host(d.devices, x) by {
        assert(op_ref(r.trace.ops[i]) == at(i as nat, 0));
    }
    reveal(host_order_ok);
    reveal(knew_done);
    reveal(host_waits_ran);
    reveal(host_parts_logged);
}

// ---------------------------------------------------------------- The plans are sound
/// The devices are listed, and device 0 is a host.
proof fn lemma_race_devices()
    ensures
        devices_ok(race_deployment()),
{
    reveal(race_deployment);
    reveal(devices_ok);
    let d = race_deployment();
    assert(d.devices[0].kind is Host);
    assert forall|q: int, u: int, j: int, l: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() && 0 <= l < contract_of(d, q as nat, u).events[j].launches.len() implies {
        let launch = #[trigger] contract_of(d, q as nat, u).events[j].launches[l];
        launch.device.0 < d.devices.len() && (launch.peer matches Some(h) ==> h.0 < d.devices.len())
    } by {
        assert(d.plans[q] == race_plan(q as nat));
        assert(contract_of(d, q as nat, u).events[j].launches[l] == race_launch(q as nat));
    }
}

/// Plan `p`'s launch is handed every buffer that its contract names, each on its GPU or its peer.
proof fn lemma_race_launch_fits(p: nat)
    requires
        p < 2,
    ensures
        event_launches_ok(race_deployment().devices, cut_frame(), race_contract(p).events[0]),
        event_on_devices(cut_frame(), race_contract(p).events[0]),
{
    lemma_race_plans();
    let (f, e) = (cut_frame(), race_contract(p).events[0]);
    let l = e.launches[0];
    assert(l == race_launch(p) && l.device == dev(1));
    assert(buffer_device(f, BufferId(0)) == dev(1) && buffer_device(f, BufferId(1)) == dev(2));
    lemma_race_touches(p, BufferId(0));
    lemma_race_touches(p, BufferId(1));
    assert(launched_on(e, dev(1)));
    assert forall|x: BufferId| #[trigger] event_touches(e, x) implies slot_names(e, f, x)
        && may_touch(e, buffer_device(f, x)) by {
        reveal(slot_names);
        lemma_race_touches(p, x);
        let s = if p == 1 && x == BufferId(0) {
            1int
        } else {
            0int
        };
        assert(l.slots[s] is Ptr && reaches(l, buffer_device(f, x)));
    }
    lemma_touch_accesses(e, BufferId(0));
    if p == 1 {
        lemma_touch_accesses(e, BufferId(1));
    }
    reveal(event_launches_ok);
    reveal(launches_span_devices);
    reveal(launch_terms_static);
}

/// Every access of plan `p`'s call is in the frame.
pub(crate) proof fn lemma_race_in_frame(p: nat, args: Args, m: Mem)
    requires
        p < 2,
        args_ok(race_deployment(), p, args),
    ensures
        event_within_buffers(race_deployment(), p, 0, 0, args, m),
{
    let d = race_deployment();
    lemma_race_plans();
    lemma_cut_units();
    assert(d.plans[p as int] == race_plan(p));
    assert(args_ok(cut_deployment(), 0, args));
    let e = race_contract(p).events[0];
    lemma_cut_view(args, m, 0, true);
    lemma_cut_view(args, m, 1, false);
    assert(e.writes.len() == 1 && e.writes[0] == ex_view(0, true));
    assert(cut_frame().buffers.contains_key(BufferId(0)) && cut_frame().buffers.contains_key(
        BufferId(1),
    ));
    assert(views_write_bytes(m, args, e.writes) =~= buffer_bytes(args, cut_frame(), BufferId(0)));
    if p == 0 {
        lemma_no_views(m, args, e.reads);
    } else {
        assert(e.reads.len() == 1 && e.reads[0] == ex_view(1, false));
        assert(views_footprint(m, args, e.reads) =~= buffer_bytes(args, cut_frame(), BufferId(1)));
    }
}

/// So the plans are sound.
proof fn lemma_race_seal()
    ensures
        seal_physical(race_deployment()),
{
    let d = race_deployment();
    lemma_race_plans();
    lemma_race_devices();
    lemma_race_quiet(0, arbitrary(), arbitrary());
    lemma_race_launch_fits(0);
    lemma_race_launch_fits(1);
    assert(d.plans[0] == race_plan(0) && d.plans[1] == race_plan(1));
    assert(joints_plain(d)) by {
        reveal(joints_plain);
        assert forall|q: nat, u: int, j: int| #[trigger]
            plan_event(d, q, u, j) && q < d.plans.len() implies contract_of(
            d,
            q,
            u,
        ).events[j].launches.len() <= 1 by {
            assert(d.plans[q as int] == race_plan(q));
        }
    }
    assert(collectives_call_every_device(d)) by {
        assert forall|q: nat, u: int, j: int| #[trigger]
            plan_event(d, q, u, j) && q < d.plans.len() implies one_launch_each(
            contract_of(d, q, u).events[j],
        ) && event_comm(contract_of(d, q, u).events[j]) is None by {
            assert(d.plans[q as int] == race_plan(q));
            lemma_lone_launch(contract_of(d, q, u).events[j]);
        }
        lemma_comms_whole(d, ISet::empty());
    }
    assert(events_touch_own_devices(d)) by {
        assert forall|q: int, u: int, j: int|
            0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
                d,
                q as nat,
                u,
            ).events.len() implies event_on_devices(
            d.plans[q].frame,
            #[trigger] contract_of(d, q as nat, u).events[j],
        ) && event_launches_ok(
            d.devices,
            d.plans[q].frame,
            contract_of(d, q as nat, u).events[j],
        ) by {
            assert(d.plans[q] == race_plan(q as nat) && u == 0 && j == 0);
            assert(contract_of(d, q as nat, 0) == race_contract(q as nat));
        }
    }
    assert forall|q: nat, args: Args, m: Mem|
        q < d.plans.len() && args_ok(d, q, args) implies #[trigger] event_within_buffers(
        d,
        q,
        0,
        0,
        args,
        m,
    ) by {
        lemma_race_in_frame(q, args, m);
    }
    lemma_lone_sealed(d);
}

// ---------------------------------------------------------------- The arguments
/// Plan `p`'s one write is of the target, and it names no other buffer that shares a byte with it.
proof fn lemma_race_writes_apart(p: nat)
    requires
        p < 2,
    ensures
        writes_apart(race_deployment(), p, cut_args()),
{
    lemma_race_plans();
    lemma_race_args_fit();
    lemma_cut_buffer(cut_args(), 0);
    lemma_cut_buffer(cut_args(), 1);
    let d = race_deployment();
    assert(d.plans[p as int] == race_plan(p));
    assert forall|b: BufferId| #[trigger] unit_touches(race_contract(p), b) implies b.0 < 2 by {
        lemma_race_touches(p, b);
    }
    assert forall|b: BufferId| #[trigger] events_write(race_contract(p), b) implies b == BufferId(
        0,
    ) by {
        assert(race_contract(p).events[0].writes[0] == ex_view(0, true));
    }
    reveal(writes_apart);
}

/// A record whose arguments fit its plan, and whose one unit has its contract's one event, is
/// right.
proof fn lemma_one_unit_args(d: Deployment, st: PlanInvocation)
    requires
        args_ok(d, st.plan, st.args),
        writes_apart(d, st.plan, st.args),
        st.units.len() == 1 && st.units[0].events.len() == contract_of(d, st.plan, 0).events.len(),
    ensures
        invocation_args_ok(d, st),
{
}

/// So a record of plan `q` is right.
proof fn lemma_race_step_args(q: nat, e: EventExecution)
    requires
        q < 2,
    ensures
        invocation_args_ok(race_deployment(), race_invocation(q, e)),
{
    lemma_race_plans();
    lemma_race_args_fit();
    lemma_race_writes_apart(q);
    assert(race_deployment().plans[q as int] == race_plan(q));
    lemma_one_unit_args(race_deployment(), race_invocation(q, e));
}

/// Both records run over the two buffers, in memory the run was given.
proof fn lemma_race_memory(p: nat, e0: EventExecution, e1: EventExecution)
    requires
        p < 2,
    ensures
        addresses_apart(race_deployment(), race_run(p, e0, e1)),
        buffers_aligned_in_allocations(race_deployment(), race_run(p, e0, e1)),
{
    let (d, r) = (race_deployment(), race_run(p, e0, e1));
    lemma_race_plans();
    lemma_race_run(p, e0, e1);
    assert(d.plans[0] == race_plan(0) && d.plans[p as int] == race_plan(p));
    assert(over_cut_frame(d, r));
    lemma_frame_addresses(d, r);
    lemma_frame_given(d, r);
}

/// The arguments of a run of two records are right when each record's are and its memory is.
proof fn lemma_two_records_args(d: Deployment, r: Run)
    requires
        r.invocations.len() == 2,
        invocation_args_ok(d, r.invocations[0]) && invocation_args_ok(d, r.invocations[1]),
        addresses_apart(d, r),
        buffers_aligned_in_allocations(d, r),
    ensures
        invocations_args_ok(d, r),
{
}

/// So the arguments of the run are right.
proof fn lemma_race_args(p: nat, e0: EventExecution, e1: EventExecution)
    requires
        p < 2,
    ensures
        invocations_args_ok(race_deployment(), race_run(p, e0, e1)),
{
    lemma_race_run(p, e0, e1);
    lemma_race_step_args(0, e0);
    lemma_race_step_args(p, e1);
    lemma_race_memory(p, e0, e1);
    lemma_two_records_args(race_deployment(), race_run(p, e0, e1));
}

/// **Every condition of the device rows but `contracts_apart` holds.**
proof fn lemma_race_rules(p: nat, e0: EventExecution, e1: EventExecution)
    requires
        p < 2,
    ensures
        submission_prefix_rules(race_deployment(), race_run(p, e0, e1)),
        invocations_args_ok(race_deployment(), race_run(p, e0, e1)),
        seal_physical(race_deployment()),
{
    lemma_race_entries(p, e0, e1);
    lemma_race_slots(p, e0, e1);
    lemma_race_quiet(p, e0, e1);
    lemma_quiet_rules(race_deployment(), race_run(p, e0, e1));
    lemma_race_order(p, e0, e1);
    lemma_race_no_host(p, e0, e1);
    lemma_race_seal();
    lemma_race_args(p, e0, e1);
    lemma_race_plans();
    lemma_first_written_kept(race_deployment(), race_run(p, e0, e1));
    assert(submission_prefix_rules(race_deployment(), race_run(p, e0, e1))) by {
        reveal(submission_prefix_rules);
    }
    lemma_race_run(p, e0, e1);
}

/// **And `contracts_apart` does not hold**, read of each call on its own past: both calls write the
/// target, at every memory, and nothing orders them.
proof fn lemma_race_past_races(p: nat, e0: EventExecution, e1: EventExecution)
    requires
        p < 2,
    ensures
        !contracts_apart(race_deployment(), past_run(race_deployment(), race_run(p, e0, e1))),
{
    let (d, r, x) = (race_deployment(), race_run(p, e0, e1), cut_base(0));
    let pr = past_run(d, r);
    lemma_race_plans();
    lemma_race_run(p, e0, e1);
    lemma_race_quiet(p, e0, e1);
    lemma_quiet_unordered(d, r);
    lemma_race_target(0, past_mem(d, r, 0));
    lemma_race_target(p, past_mem(d, r, 1));
    assert(contract_of(d, 0, 0) == race_contract(0) && contract_of(d, p, 0) == race_contract(p))
        by {
        assert(d.plans[0] == race_plan(0) && d.plans[p as int] == race_plan(p));
    }
    assert(contract_writes(d, pr, 0).contains(x) && contract_writes(d, pr, 1).contains(x));
    assert(contract_consults(d, pr, 1).contains(x));
    lemma_past_hb(d, r, 0, 1);
    lemma_past_hb(d, r, 1, 0);
    assert(ops_unordered(d, pr, 0, 1));
    reveal(contracts_apart);
}

// ---------------------------------------------------------------- The controls
/// **`device_trace_wf_ok` does not speak of a race.** Record 1's call started from a memory that
/// record 0's did not leave: with two calls at once there is no such memory.
proof fn control_race_device_trace_wf(p: nat, e0: EventExecution, e1: EventExecution)
    requires
        p < 2,
        e0.m1 != e1.m0,
    ensures
        ({
            let (d, r) = (race_deployment(), race_run(p, e0, e1));
            &&& submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
            &&& !back_to_back(d, r)
            &&& device_trace_wf_ok(d, r)
        }),
{
    let (d, r) = (race_deployment(), race_run(p, e0, e1));
    lemma_race_rules(p, e0, e1);
    lemma_race_past_races(p, e0, e1);
    lemma_race_whole(d, past_run(d, r));
    lemma_race_run(p, e0, e1);
    assert(!back_to_back(d, r)) by {
        reveal(back_to_back);
        let i: int = 0;
        assert(r.trace.ops[i].event.m1 == e0.m1 && r.trace.ops[i + 1].event.m0 == e1.m0);
    }
    reveal(unfinished_in_parts);
}

/// **`device_safe` does not speak of a race.** Record 0's call left its contract (`e0` is no event
/// of it), as a call may whose index word another one overwrites.
proof fn control_race_device_safe(p: nat, e0: EventExecution, e1: EventExecution)
    requires
        p < 2,
        !event_ok(race_contract(0).events[0], cut_args(), e0),
    ensures
        ({
            let (d, r) = (race_deployment(), race_run(p, e0, e1));
            &&& submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
            &&& !op_engine_built(d, r.trace.ops[0]) && !op_event_ok(d, r, 0)
            &&& device_safe(d, r)
        }),
{
    let (d, r) = (race_deployment(), race_run(p, e0, e1));
    lemma_race_rules(p, e0, e1);
    lemma_race_past_races(p, e0, e1);
    lemma_race_whole(d, past_run(d, r));
    lemma_race_quiet(p, e0, e1);
    lemma_quiet_unordered(d, r);
    lemma_race_run(p, e0, e1);
    lemma_race_plans();
    lemma_race_not_ours();
    assert(race_deployment().plans[0] == race_plan(0));
    reveal(device_safe);
}

/// The kernel's unit is no host work.
proof fn lemma_race_not_ours()
    ensures
        !unit_host_built(race_deployment(), 0, 0),
{
    lemma_race_plans();
    assert(race_deployment().plans[0] == race_plan(0));
    assert(race_contract(0).events[0].launches[0].device == dev(1));
}

/// **`device_ok` does not speak of a race.** Record 0's call finished with values that its contract
/// does not allow, as a call may that reads a byte twice while another one writes it. Nothing but
/// `contracts_apart` excuses the unit: a kernel ran it, it finished, its op loaded what the record
/// holds and is what the record replays, and the record has the plan's shape.
proof fn control_race_device_ok(sem: Sem, p: nat, e0: EventExecution, e1: EventExecution)
    requires
        p < 2,
        !meets_frame(race_contract(0), sem.codecs, race_invocation(0, e0).units[0]),
        e0.m1 == apply(e0.m0, e0),
    ensures
        ({
            let (d, r) = (race_deployment(), race_run(p, e0, e1));
            &&& submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
            &&& !unit_engine_built(d, r, 0, 0) && unit_finished(r, 0, 0)
            &&& unit_ops_agree(r, 0, 0) && invocation_shape_ok(d, r.invocations[0])
            &&& !meets_frame(
                contract_of(d, r.invocations[0].plan, 0),
                sem.codecs,
                r.invocations[0].units[0],
            )
            &&& device_ok(sem, d, r)
        }),
{
    let (d, r) = (race_deployment(), race_run(p, e0, e1));
    lemma_race_rules(p, e0, e1);
    lemma_race_past_races(p, e0, e1);
    lemma_race_whole(d, past_run(d, r));
    lemma_race_run(p, e0, e1);
    lemma_race_plans();
    lemma_race_not_ours();
    assert(d.plans[0] == race_plan(0));
    assert(unit_finished(r, 0, 0)) by {
        reveal(unit_finished);
        reveal(event_finished);
        assert(r.trace.ops[0].step == 0);
    }
    assert(!unit_staged(r, 0, 0)) by {
        reveal(unit_staged);
        assert(r.trace.ops[1].step == 1 && r.trace.ops[0].staged is None);
    }
    assert(unit_ops_agree(r, 0, 0)) by {
        reveal(unit_ops_agree);
        assert(r.trace.ops[0].event == e0 && r.invocations[0].units[0].events[0] == e0);
        assert(r.trace.ops[1].step == 1);
    }
}

/// Every GPU part of the run's calls ran a logged entry: what the launch half of
/// `device_ran_logged_calls` says.
proof fn lemma_race_launch_half(e0: EventExecution, e1: EventExecution)
    ensures
        ({
            let (d, r) = (race_deployment(), race_run(1, e0, e1));
            forall|i: int, x: DeviceId|
                0 <= i < r.trace.ops.len() && #[trigger] parts(
                    d,
                    r,
                    op_ref(r.trace.ops[i]),
                ).contains(x) && !is_host(d.devices, x) ==> exists|n: int| #[trigger]
                    logged(r.logs, x, n, op_ref(r.trace.ops[i])) && entry_ran(
                        d,
                        r,
                        x,
                        n,
                        r.trace.ops[i],
                    )
        }),
{
    let (d, r) = (race_deployment(), race_run(1, e0, e1));
    lemma_race_run(1, e0, e1);
    assert forall|i: int, x: DeviceId|
        0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(x)
            && !is_host(d.devices, x) implies exists|n: int| #[trigger]
        logged(r.logs, x, n, op_ref(r.trace.ops[i])) && entry_ran(d, r, x, n, r.trace.ops[i]) by {
        lemma_race_call(1, e0, e1, i as nat);
        assert(op_ref(r.trace.ops[i]) == at(i as nat, 0) && x == dev(1));
        lemma_race_ran(e0, e1, i as nat);
    }
}

/// With a race in a run whose calls nothing orders, the launch half is all of
/// `device_ran_logged_calls`: the row speaks at the end of the trace alone, and there the two calls
/// race.
proof fn lemma_staged_half_silent(d: Deployment, r: Run)
    requires
        !contracts_apart(d, past_run(d, r)),
        forall|i: int, n: int| !#[trigger] hb(d, run_fences(r), r.trace, i, n),
        forall|i: int, x: DeviceId|
            0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(x)
                && !is_host(d.devices, x) ==> exists|n: int| #[trigger]
                logged(r.logs, x, n, op_ref(r.trace.ops[i])) && entry_ran(
                    d,
                    r,
                    x,
                    n,
                    r.trace.ops[i],
                ),
    ensures
        device_ran_logged_calls(d, r),
{
    lemma_race_whole(d, past_run(d, r));
}

/// The upload of the run finished, on a GPU, and did not leave its staged bytes.
proof fn lemma_race_upload_broken(e0: EventExecution, e1: EventExecution)
    requires
        !staged_ok(race_op(1, 1, e1)),
    ensures
        ({
            let (d, r) = (race_deployment(), race_run(1, e0, e1));
            !op_on_host(d, r.trace.ops[1]) && finished(r.trace.ops[1]) && !staged_ok(r.trace.ops[1])
        }),
{
    lemma_race_run(1, e0, e1);
    lemma_race_no_host(1, e0, e1);
}

/// **The staged half of `device_ran_logged_calls` does not speak of a race.** The upload finished,
/// and what it left is not its staged bytes (`e1` breaks `staged_ok`), as when the kernel's bytes
/// came last. Each call still ran its entry, which the row does say of this run.
proof fn control_race_staged_upload(e0: EventExecution, e1: EventExecution)
    requires
        !staged_ok(race_op(1, 1, e1)),
    ensures
        ({
            let (d, r) = (race_deployment(), race_run(1, e0, e1));
            &&& submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
            &&& !op_on_host(d, r.trace.ops[1]) && finished(r.trace.ops[1]) && !staged_ok(
                r.trace.ops[1],
            )
            &&& device_ran_logged_calls(d, r)
        }),
{
    lemma_race_rules(1, e0, e1);
    lemma_race_past_races(1, e0, e1);
    lemma_race_upload_broken(e0, e1);
    lemma_race_launch_half(e0, e1);
    lemma_race_quiet(1, e0, e1);
    lemma_quiet_unordered(race_deployment(), race_run(1, e0, e1));
    lemma_staged_half_silent(race_deployment(), race_run(1, e0, e1));
}

/// Record `k`'s call ran its entry.
proof fn lemma_race_ran(e0: EventExecution, e1: EventExecution, k: nat)
    requires
        k < 2,
    ensures
        ({
            let (d, r) = (race_deployment(), race_run(1, e0, e1));
            logged(r.logs, dev(1), k as int, op_ref(r.trace.ops[k as int])) && entry_ran(
                d,
                r,
                dev(1),
                k as int,
                r.trace.ops[k as int],
            )
        }),
{
    let (d, r) = (race_deployment(), race_run(1, e0, e1));
    lemma_race_run(1, e0, e1);
    lemma_race_logged(1, e0, e1);
    lemma_race_events(1, e0, e1);
    lemma_race_alone(k);
    assert(event_of(d, r, at(k, 0)).launches == seq![race_launch(k)]);
    assert(r.logs[dev(1)][k as int] == race_entry(k, k) && r.trace.ops[k as int].sent[0]
        == race_call(k));
    reveal(entry_ran);
    reveal(calls_received);
}

} // verus!
