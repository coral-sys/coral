//! **What a call with a false integer fact takes from the row about launches, and what it leaves**,
//! of an upload. A small run that keeps every rule of ours, in which GPU 1 runs a kernel whose one
//! integer fact is false (`never`), so that call may write anywhere.
//!
//! *An upload and the kernel* (`upload_kernel_run`). `device_ran_logged_calls` says of the upload
//! that its call carried the bytes its entry holds, whatever the kernel did. That it stored those
//! bytes and no other place is said only where the upload had ended before the false call started.
#[cfg(verus_keep_ghost)]
use crate::no_kept_uploads::lemma_first_written_kept;
#[cfg(verus_keep_ghost)]
use crate::control_fixture::*;
#[cfg(verus_keep_ghost)]
use crate::collective_controls::*;
#[cfg(verus_keep_ghost)]
use crate::race_controls::lemma_race_args_fit;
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
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
// `UploadAndKernel` stays in the crate under plain cargo, so the types of its fields are named
// without the ghost flag.
use coral_spec::execution::kernel_contract::EventExecution;
use coral_spec::execution::memory::{DeviceId, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::plan_edges::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- An upload and a false call
/// The upload's launch: GPU 1 copies buffer 1, the staging slot on the second host row, into
/// buffer 0.
spec fn upload_launch() -> Launch {
    let ptr = |b: nat| ArgSlot::Ptr { buffer: BufferId(b), offset: ex_const(0) };
    Launch { slots: seq![ptr(1), ptr(0)], ..ex_launch(1, Some(dev(2))) }
}

/// Unit 0 is the upload; unit 1 is GPU 1's kernel, which names no buffer and asks the false fact
/// when `f`.
spec fn upload_kernel_contract(f: bool, u: nat) -> KernelContract {
    if u == 0 {
        ex_contract(seq![upload_launch()], seq![ex_view(1, false)], seq![ex_view(0, true)])
    } else if f {
        false_kernel()
    } else {
        cut_contract(1)
    }
}

/// One plan of the two units, which it leaves unordered, on a host, a GPU and a second host row.
#[verifier::opaque]
spec fn upload_kernel_deployment(f: bool) -> Deployment {
    Deployment {
        contracts: IMap::new(
            |c: ContractId| c.0 < 2,
            |c: ContractId| upload_kernel_contract(f, c.0),
        ),
        plans: seq![
            ExecutionPlan {
                units: Seq::new(
                    2,
                    |u: int|
                        Unit { contract: ContractId(u as nat), binding: arbitrary(), stream: 0 },
                ),
                streams: 1,
                sync: ISet::empty(),
                entry: seq![never()],
                exit: Seq::empty(),
                frame: cut_frame(),
            },
        ],
        devices: seq![
            ex_device(DeviceKind::Host, 0),
            ex_device(DeviceKind::Device { backend: seq!['g'] }, 0),
            ex_device(DeviceKind::Host, 1),
        ],
        ..cut_deployment()
    }
}

/// What the host staged: four bytes for buffer 0.
spec fn staged_four() -> Mem {
    Mem { bytes: IMap::new(|x: Addr| byte_range(cut_base(0), 4).contains(x), |x: Addr| 1u8) }
}

/// Unit `u`'s call: the upload gets the addresses of its two buffers, the kernel gets no word.
spec fn upload_kernel_call(u: nat) -> Sent {
    let ptr = |b: nat| SlotWord::Ptr(Some(cut_base(b)));
    if u == 0 {
        Sent { words: seq![ptr(1), ptr(0)], ..bare_call() }
    } else {
        cut_call(1, 1)
    }
}

/// Unit `u`'s entry in GPU 1's log: the upload on stream 0 with the staged bytes, the kernel on
/// stream `s`.
spec fn upload_kernel_entry(s: nat, u: nat) -> Submission {
    Submission::Op {
        at: at(0, u),
        num: 3 + u,
        stream: if u == 0 {
            0
        } else {
            s
        },
        sent: seq![upload_kernel_call(u)],
        staged: if u == 0 {
            Some(staged_four())
        } else {
            None
        },
        waits: ISet::empty(),
        known: ISet::empty(),
    }
}

/// What is free in the run: the kernel's stream (0: after the upload; else nothing orders the two),
/// where the upload still runs, the bytes its call carried, and what the two calls did.
#[expect(dead_code, reason = "only proofs make one, and plain cargo erases them")]
ghost struct UploadAndKernel {
    /// The kernel's stream.
    pub s: nat,
    /// Where the upload has not finished.
    pub running: ISet<DeviceId>,
    /// The bytes the upload's call carried.
    pub staged: Option<Mem>,
    /// What the upload did.
    pub e0: EventExecution,
    /// What the kernel did.
    pub e1: EventExecution,
}

/// What unit `u` did.
spec fn did(b: UploadAndKernel, u: int) -> EventExecution {
    if u == 0 {
        b.e0
    } else {
        b.e1
    }
}

/// Unit `u`'s call in the trace.
spec fn upload_kernel_op(b: UploadAndKernel, u: int) -> DeviceOp {
    let o = DeviceOp {
        sent: IMap::empty().insert(0, upload_kernel_call(u as nat)),
        ..ran(u as nat, did(b, u))
    };
    if u == 0 {
        DeviceOp { staged: b.staged, unfinished: b.running, ..o }
    } else {
        o
    }
}

/// The run.
#[verifier::opaque]
spec fn upload_kernel_run(b: UploadAndKernel) -> Run {
    Run {
        invocations: seq![
            PlanInvocation {
                args: cut_args(),
                units: Seq::new(
                    2,
                    |u: int|
                        UnitEvent {
                            args: cut_args(),
                            events: seq![did(b, u)],
                            body_values: IMap::empty(),
                        },
                ),
                ..copy_invocation()
            },
        ],
        trace: DeviceTrace { mem0: b.e0.m0, ops: Seq::new(2, |u: int| upload_kernel_op(b, u)) },
        given: cut_given(),
        ..run_of(
            IMap::empty().insert(
                dev(1),
                seq![upload_kernel_entry(b.s, 0), upload_kernel_entry(b.s, 1)],
            ),
        )
    }
}

/// What the plan is.
proof fn lemma_upload_kernel_plan(f: bool)
    ensures
        ({
            let d = upload_kernel_deployment(f);
            &&& d.plans.len() == 1 && d.plans[0].units.len() == 2 && d.plans[0].frame == cut_frame()
                && d.plans[0].sync == ISet::<(nat, nat)>::empty()
            &&& d.devices.len() == 3 && d.devices[0].kind is Host && is_host(d.devices, dev(2))
                && !is_host(d.devices, dev(1))
            &&& no_values(d) && over_frame(d)
            &&& forall|u: int|
                0 <= u < 2 ==> #[trigger] contract_of(d, 0, u) == upload_kernel_contract(
                    f,
                    u as nat,
                ) && d.contracts.contains_key(d.plans[0].units[u].contract)
            &&& forall|u: int|
                0 <= u < 2 ==> (#[trigger] d.plans[0].units[u]).contract == ContractId(u as nat)
            &&& forall|c: ContractId| #[trigger]
                d.contracts.contains_key(c) ==> c.0 < 2 && d.contracts[c] == upload_kernel_contract(
                    f,
                    c.0,
                )
        }),
{
    reveal(upload_kernel_deployment);
    let d = upload_kernel_deployment(f);
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1)));
    assert(d.plans[0].entry[0] == never());
}

/// What the run is.
proof fn lemma_upload_kernel_run(b: UploadAndKernel)
    ensures
        ({
            let r = upload_kernel_run(b);
            &&& r.invocations.len() == 1 && r.invocations[0].plan == 0 && r.invocations[0].args
                == cut_args() && r.invocations[0].units.len() == 2
            &&& forall|u: int|
                0 <= u < 2 ==> (#[trigger] r.invocations[0].units[u]).events == seq![did(b, u)]
            &&& r.trace.mem0 == b.e0.m0 && r.trace.ops.len() == 2 && forall|u: int|
                0 <= u < 2 ==> #[trigger] r.trace.ops[u] == upload_kernel_op(b, u)
            &&& r.given == cut_given()
            &&& forall|x: DeviceId| #[trigger] r.logs.contains_key(x) <==> x == dev(1)
            &&& r.logs[dev(1)] == seq![upload_kernel_entry(b.s, 0), upload_kernel_entry(b.s, 1)]
        }),
{
    reveal(upload_kernel_run);
}

/// What its log holds and which events it has, each on GPU 1 alone.
proof fn lemma_upload_kernel_logs(f: bool, b: UploadAndKernel)
    ensures
        ({
            let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
            &&& forall|x: DeviceId, n: int, e: EventRef| #[trigger]
                logged(r.logs, x, n, e) <==> x == dev(1) && 0 <= n < 2 && e == at(0, n as nat)
            &&& forall|u: nat|
                u < 2 ==> is_event(d, r, #[trigger] at(0, u)) && event_of(d, r, at(0, u))
                    == upload_kernel_contract(f, u).events[0]
            &&& forall|e: EventRef| #[trigger]
                is_event(d, r, e) ==> e == at(0, e.unit) && e.unit < 2
            &&& forall|u: nat, x: DeviceId|
                u < 2 ==> (#[trigger] parts(d, r, at(0, u)).contains(x) <==> x == dev(1))
        }),
{
    lemma_upload_kernel_plan(f);
    lemma_upload_kernel_run(b);
    let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
    assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) <==> x == dev(1) && 0 <= n < 2 && e == at(0, n as nat) by {
        reveal(entry_has);
    }
    assert forall|u: nat| u < 2 implies is_event(d, r, #[trigger] at(0, u)) && event_of(
        d,
        r,
        at(0, u),
    ) == upload_kernel_contract(f, u).events[0] by {
        assert(r.invocations[0].units[u as int].events.len() == 1);
        assert(contract_of(d, 0, u as int) == upload_kernel_contract(f, u));
    }
    assert forall|u: nat, x: DeviceId| u < 2 implies (#[trigger] parts(d, r, at(0, u)).contains(x)
        <==> x == dev(1)) by {
        let ls = event_of(d, r, at(0, u)).launches;
        assert(ls == upload_kernel_contract(f, u).events[0].launches && ls.len() == 1
            && ls[0].device == dev(1));
    }
    assert forall|e: EventRef| #[trigger] is_event(d, r, e) implies e == at(0, e.unit) && e.unit
        < 2 by {
        assert(contract_of(d, 0, e.unit as int) == upload_kernel_contract(f, e.unit));
    }
}

/// The log is plain and the trace is one record.
proof fn lemma_upload_kernel_plain(f: bool, b: UploadAndKernel)
    ensures
        plain_logs(upload_kernel_deployment(f), upload_kernel_run(b)),
        one_record(upload_kernel_deployment(f), upload_kernel_run(b)),
{
    lemma_upload_kernel_plan(f);
    lemma_upload_kernel_run(b);
    lemma_upload_kernel_logs(f, b);
    let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
    assert forall|i: int| 0 <= i < 2 implies op_in_plan(d, #[trigger] r.trace.ops[i])
        && contract_of(d, 0, i).events.len() == 1 && op_ref(r.trace.ops[i]) == at(0, i as nat) by {
        assert(contract_of(d, 0, i) == upload_kernel_contract(f, i as nat));
    }
}

/// The upload is alone in its event.
proof fn lemma_upload_alone()
    ensures
        launches_on(seq![upload_launch()], dev(1)) == seq![0int],
{
    reveal_with_fuel(Seq::filter, 3);
    let (ls, ids) = (seq![upload_launch()], seq![0int]);
    assert(Seq::new(ls.len(), |i: int| i) =~= ids);
    assert(ids.drop_last() =~= Seq::<int>::empty());
    assert(launches_on(ls, dev(1)) =~= ids);
}

/// It gets the addresses of its two buffers.
proof fn lemma_upload_words(m: Mem)
    ensures
        received(upload_launch(), cut_args(), m) == upload_kernel_call(0).words && slot_words_valid(
            upload_kernel_call(0).words,
        ),
{
    reveal(received);
    reveal(slot_words_valid);
    reveal(slot_word_valid);
    assert(eval_affine(m, cut_args(), Seq::empty(), ex_const(0)) == Some(0int));
    assert(cut_args().base.contains_key(BufferId(0)) && cut_args().base.contains_key(BufferId(1)));
    assert(received(upload_launch(), cut_args(), m) =~= upload_kernel_call(0).words);
}

/// Each unit has one launch on GPU 1, and its call is the expected one.
proof fn lemma_upload_kernel_call(f: bool, b: UploadAndKernel, u: nat)
    requires
        u < 2,
    ensures
        ({
            let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
            &&& launches_on(event_of(d, r, at(0, u)).launches, dev(1)) == seq![0int]
            &&& calls_match_launches(d, r, at(0, u), dev(1), seq![upload_kernel_call(u)])
        }),
{
    reveal(calls_match_launches);
    reveal(sent_matches);
    lemma_upload_kernel_run(b);
    lemma_upload_kernel_logs(f, b);
    let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
    let m = did(b, u as int).m0;
    assert(r.invocations[0].units[u as int].events[0] == did(b, u as int));
    if u == 0 {
        lemma_upload_alone();
        lemma_upload_words(m);
        assert(event_of(d, r, at(0, 0)).launches == seq![upload_launch()]);
    } else {
        lemma_cut_launch(1, 1);
        lemma_cut_words(1, 1, m);
        assert(event_of(d, r, at(0, 1)).launches == cut_launches(1));
    }
    assert(sent_matches(d, r, at(0, u), 0, upload_kernel_call(u)));
}

/// The upload's contract writes buffer 0's four bytes, and the kernel's writes none.
proof fn lemma_upload_kernel_writes(f: bool, b: UploadAndKernel)
    ensures
        event_write_bytes(upload_kernel_deployment(f), upload_kernel_run(b), at(0, 0))
            == staged_four().bytes.dom(),
        event_write_bytes(upload_kernel_deployment(f), upload_kernel_run(b), at(0, 1)) == ISet::<
            Addr,
        >::empty(),
        is_upload(upload_kernel_deployment(f), upload_kernel_run(b), at(0, 0)),
{
    reveal(event_write_bytes);
    reveal(is_upload);
    lemma_upload_kernel_plan(f);
    lemma_upload_kernel_run(b);
    lemma_upload_kernel_logs(f, b);
    lemma_cut_fit();
    lemma_cut_view(cut_args(), b.e0.m0, 0, true);
    lemma_cut_buffer(cut_args(), 0);
    let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
    let e = event_of(d, r, at(0, 0));
    assert(r.invocations[0].units[0].events[0] == b.e0);
    assert(e.writes.len() == 1 && e.writes[0] == ex_view(0, true));
    assert(event_write_bytes(d, r, at(0, 0)) =~= staged_four().bytes.dom());
    assert(event_write_bytes(d, r, at(0, 1)) =~= ISet::<Addr>::empty());
    assert(e.launches.len() == 1 && e.launches[0] == upload_launch());
    assert(e.writes[0].write_units[0].buffer == BufferId(0));
    assert(cells_in(e.writes[0].write_units, BufferId(0)));
    assert(buffer_device(cut_frame(), BufferId(0)) == dev(1));
}

/// Unit `u`'s entry is right.
proof fn lemma_upload_kernel_entry(f: bool, b: UploadAndKernel, u: nat)
    requires
        u < 2,
    ensures
        entry_right(
            upload_kernel_deployment(f),
            upload_kernel_run(b),
            dev(1),
            upload_kernel_entry(b.s, u),
        ),
{
    lemma_upload_kernel_call(f, b, u);
    lemma_upload_kernel_logs(f, b);
    lemma_upload_kernel_writes(f, b);
    lemma_upload_kernel_plan(f);
    lemma_upload_kernel_run(b);
    reveal(entry_right);
    let k = contract_of(upload_kernel_deployment(f), 0, u as int);
}

/// So each entry is.
proof fn lemma_upload_kernel_submitted(f: bool, b: UploadAndKernel)
    ensures
        submitted_launches_ok(upload_kernel_deployment(f), upload_kernel_run(b)),
{
    let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
    lemma_upload_kernel_run(b);
    lemma_upload_kernel_entry(f, b, 0);
    lemma_upload_kernel_entry(f, b, 1);
    assert forall|x: DeviceId, n: int|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() implies entry_right(
        d,
        r,
        x,
        #[trigger] r.logs[x][n],
    ) by {
        assert(x == dev(1) && r.logs[x][n] == upload_kernel_entry(b.s, n as nat));
    }
    lemma_entries_right(d, r);
}

/// And the staged bytes are those that the upload writes.
proof fn lemma_upload_kernel_staged(f: bool, b: UploadAndKernel)
    ensures
        uploads_staged(upload_kernel_deployment(f), upload_kernel_run(b)),
{
    let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
    // Of the plan and the run nothing is asked here but the log's two entries.
    lemma_upload_kernel_run(b);
    lemma_upload_kernel_writes(f, b);
    assert(!is_upload(d, r, at(0, 1))) by {
        lemma_upload_kernel_logs(f, b);
        lemma_cut_no_upload(d, r, 1);
    }
    let (e0, e1) = (upload_kernel_entry(b.s, 0), upload_kernel_entry(b.s, 1));
    assert(r.logs[dev(1)].len() == 2 && r.logs[dev(1)][0] == e0 && r.logs[dev(1)][1] == e1);
    assert(e0->Op_at == at(0, 0) && e0->Op_staged == Some(staged_four()));
    assert(e1->Op_at == at(0, 1) && e1->Op_staged is None);
    reveal(uploads_staged);
}

/// Both.
proof fn lemma_upload_kernel_entries(f: bool, b: UploadAndKernel)
    ensures
        submitted_launches_ok(upload_kernel_deployment(f), upload_kernel_run(b)),
        uploads_staged(upload_kernel_deployment(f), upload_kernel_run(b)),
{
    lemma_upload_kernel_submitted(f, b);
    lemma_upload_kernel_staged(f, b);
}

/// No call writes the slot, and there is one upload.
proof fn lemma_upload_kernel_slots(f: bool, b: UploadAndKernel)
    ensures
        slots_kept(upload_kernel_deployment(f), upload_kernel_run(b)),
{
    let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
    lemma_upload_kernel_run(b);
    lemma_upload_kernel_logs(f, b);
    lemma_upload_kernel_writes(f, b);
    assert(!staged_at(r, dev(1), 1));
    assert(event_write_bytes(d, r, at(0, 1)).disjoint(host_bytes(d, r, at(0, 0))));
    reveal(slots_kept);
}

/// No edge of the plan and no communicator asks an order.
proof fn lemma_upload_kernel_edges(f: bool, b: UploadAndKernel)
    ensures
        plan_edges_logged(upload_kernel_deployment(f), upload_kernel_run(b)),
        comm_ordered(upload_kernel_deployment(f), upload_kernel_run(b)),
{
    lemma_upload_kernel_plan(f);
    lemma_upload_kernel_run(b);
    lemma_upload_kernel_logs(f, b);
    let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
    assert forall|e1: EventRef, e2: EventRef| !#[trigger] plan_edge(d, r, e1, e2) by {
        if plan_edge(d, r, e1, e2) {
            assert(event_of(d, r, at(0, e2.unit)).preds.len() == 0);
        }
    }
    assert forall|e: EventRef| is_event(d, r, e) implies #[trigger] comm_of(d, r, e) is None by {
        assert(event_of(d, r, at(0, e.unit)) == upload_kernel_contract(f, e.unit).events[0]);
    }
    reveal(plan_edges_logged);
    reveal(comm_ordered);
}

/// The log orders the two calls when they are on one stream, and nothing does when they are on two.
proof fn lemma_upload_kernel_line(f: bool, b: UploadAndKernel)
    ensures
        ({
            let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
            &&& fences_forward(r)
            &&& forall|i: int, i2: int| #[trigger]
                hb(d, run_fences(r), r.trace, i, i2) <==> b.s == 0 && i == 0 && i2 == 1
        }),
{
    let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
    lemma_upload_kernel_plain(f, b);
    lemma_plain_fences(d, r);
    lemma_upload_kernel_run(b);
    if b.s == 0 {
        assert(logged(r.logs, dev(1), 0, at(0, 0)) && logged(r.logs, dev(1), 1, at(0, 1))) by {
            lemma_upload_kernel_logs(f, b);
        }
        lemma_plain_line(d, r, dev(1), 0, 1, at(0, 0), at(0, 1));
        lemma_fence_before(d, r, 0, 1);
    }
    assert forall|i: int, i2: int| #[trigger] hb(d, run_fences(r), r.trace, i, i2) implies b.s == 0
        && i == 0 && i2 == 1 by {
        lemma_upload_kernel_forward(f);
        lemma_forward(d, r, i, i2);
        if b.s != 0 {
            lemma_upload_kernel_no_fence(f, b, i, i2);
        }
    }
}

/// So every order that is asked has its waits: both calls are on GPU 1.
proof fn lemma_upload_kernel_order(f: bool, b: UploadAndKernel)
    ensures
        waits_cover_hb(upload_kernel_deployment(f), upload_kernel_run(b)),
{
    let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
    lemma_upload_kernel_edges(f, b);
    lemma_upload_kernel_line(f, b);
    lemma_upload_kernel_plain(f, b);
    lemma_upload_kernel_forward(f);
    lemma_upload_kernel_logs(f, b);
    assert(r.trace.ops.len() == 2 && entry_stream(r.logs[dev(1)][0]) == Some(0nat) && entry_stream(
        r.logs[dev(1)][1],
    ) == Some(b.s)) by {
        lemma_upload_kernel_run(b);
    }
    lemma_plain_order(d, r);
}

/// On two streams there is no first step of a path.
proof fn lemma_upload_kernel_no_fence(f: bool, b: UploadAndKernel, i: int, i2: int)
    requires
        b.s != 0,
    ensures
        !hb(
            upload_kernel_deployment(f),
            run_fences(upload_kernel_run(b)),
            upload_kernel_run(b).trace,
            i,
            i2,
        ),
{
    lemma_upload_kernel_plan(f);
    lemma_upload_kernel_run(b);
    lemma_upload_kernel_logs(f, b);
    lemma_upload_kernel_plain(f, b);
    let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
    lemma_plain_fences(d, r);
    assert(entry_stream(r.logs[dev(1)][0]) == Some(0nat) && entry_stream(r.logs[dev(1)][1]) == Some(
        b.s,
    ));
    assert forall|x: DeviceId, e: EventRef, e2: EventRef|
        !#[trigger] stream_wait(r.logs, (e, x), (e2, x)) by {
        reveal(stream_wait);
    }
    if hb(d, run_fences(r), r.trace, i, i2) {
        let path = choose|path: Seq<int>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
                0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len()) && (forall|
                k: int,
            |
                #![trigger path[k]]
                0 <= k < path.len() - 1 ==> hb_edge(
                    d,
                    run_fences(r),
                    r.trace.ops[path[k]],
                    r.trace.ops[path[k + 1]],
                ));
        assert(0 <= path[0] < 2 && 0 <= path[1] < 2);
        assert(hb_edge(d, run_fences(r), r.trace.ops[path[0]], r.trace.ops[path[1]]));
        assert(contract_of(d, 0, path[1]).events[0].preds.len() == 0);
    }
}

/// Which buffers the upload uses: it reads the slot and writes buffer 0.
proof fn lemma_upload_touches(x: BufferId)
    ensures
        event_touches(upload_kernel_contract(true, 0).events[0], x) <==> x.0 < 2,
        unit_touches(upload_kernel_contract(true, 0), x) <==> x.0 < 2,
{
    reveal(unit_touches);
    let k = upload_kernel_contract(true, 0);
    let e = k.events[0];
    let (v, w) = (ex_view(0, true), ex_view(1, false));
    assert(e.writes[0] == v && e.reads[0] == w);
    assert(v.write_units[0].buffer == BufferId(0) && w.cells[0].buffer == BufferId(1));
    assert(cells_touch(v.write_units, BufferId(0)) && cells_touch(w.cells, BufferId(1)));
    assert(view_touches(e.writes[0], BufferId(0)) && view_touches(e.reads[0], BufferId(1)));
    assert(x.0 < 2 ==> x == BufferId(0) || x == BufferId(1));
    if event_touches(e, x) {
        assert(view_touches(v, x) || view_touches(w, x));
    }
    assert(k.events[0] == e);
}

/// The upload's launch is handed both its buffers, one on its GPU and one on its peer.
proof fn lemma_upload_launch(f: bool)
    ensures
        launched_right(upload_kernel_deployment(f).devices, upload_kernel_contract(f, 0)),
{
    lemma_upload_kernel_plan(f);
    let k = upload_kernel_contract(f, 0);
    assert(k == upload_kernel_contract(true, 0));
    let (fr, e) = (cut_frame(), k.events[0]);
    let l = e.launches[0];
    assert(l == upload_launch() && l.device == dev(1));
    assert(buffer_device(fr, BufferId(0)) == dev(1) && buffer_device(fr, BufferId(1)) == dev(2));
    lemma_upload_touches(BufferId(0));
    lemma_upload_touches(BufferId(1));
    assert(launched_on(e, dev(1)));
    assert forall|x: BufferId| #[trigger] event_touches(e, x) implies slot_names(e, fr, x)
        && may_touch(e, buffer_device(fr, x)) by {
        reveal(slot_names);
        lemma_upload_touches(x);
        let s = if x == BufferId(0) {
            1int
        } else {
            0int
        };
        assert(l.slots[s] is Ptr && reaches(l, buffer_device(fr, x)));
    }
    lemma_touch_accesses(e, BufferId(0));
    lemma_touch_accesses(e, BufferId(1));
    reveal(event_launches_ok);
    reveal(launches_span_devices);
    reveal(launch_terms_static);
}

/// Each unit fits, and the kernel names no byte.
proof fn lemma_upload_kernel_unit(f: bool, args: Args, m: Mem, u: int)
    requires
        args_ok(upload_kernel_deployment(f), 0, args),
        0 <= u < 2,
    ensures
        unit_fits(upload_kernel_deployment(f), args, m, u),
{
    lemma_upload_kernel_plan(f);
    let e = upload_kernel_contract(f, u as nat).events[0];
    assert(contract_of(upload_kernel_deployment(f), 0, u).events[0] == e);
    if u == 1 {
        lemma_bare_event(m, args, e);
    } else {
        lemma_same_frame(upload_kernel_deployment(f), args);
        lemma_cut_view(args, m, 0, true);
        lemma_cut_view(args, m, 1, false);
        assert(e.writes.len() == 1 && e.writes[0] == ex_view(0, true) && e.reads.len() == 1
            && e.reads[0] == ex_view(1, false));
        assert(cut_frame().buffers.contains_key(BufferId(0)) && cut_frame().buffers.contains_key(
            BufferId(1),
        ));
        assert(views_write_bytes(m, args, e.writes) =~= buffer_bytes(
            args,
            cut_frame(),
            BufferId(0),
        ));
        assert(views_footprint(m, args, e.reads) =~= buffer_bytes(args, cut_frame(), BufferId(1)));
        assert(views_index_words(args, e.reads) =~= ISet::<Addr>::empty() && views_index_words(
            args,
            e.writes,
        ) =~= ISet::<Addr>::empty());
        assert(asserts_footprint(m, args, e.int_pre) =~= ISet::<Addr>::empty());
        assert(asserts_footprint(m, args, e.int_post) =~= ISet::<Addr>::empty());
        assert(pre_tables(m, args, e) =~= ISet::<Addr>::empty());
    }
}

/// Each launch of the plan runs on a listed device, and its peer is listed.
proof fn lemma_upload_kernel_listed(f: bool, u: int, l: int)
    requires
        0 <= u < 2,
        0 <= l < upload_kernel_contract(f, u as nat).events[0].launches.len(),
    ensures
        ({
            let launch = upload_kernel_contract(f, u as nat).events[0].launches[l];
            launch.device.0 < 3 && (launch.peer matches Some(h) ==> h.0 < 3)
        }),
{
}

/// Every launch names a listed device.
proof fn lemma_upload_kernel_devices(f: bool)
    ensures
        devices_ok(upload_kernel_deployment(f)),
{
    // Hidden to keep the cost of this proof down.
    hide(upload_kernel_contract);
    let d = upload_kernel_deployment(f);
    lemma_upload_kernel_plan(f);
    assert(forall|i: int, j: int|
        0 <= i < j < 3 ==> #[trigger] d.devices[i] != #[trigger] d.devices[j]) by {
        reveal(upload_kernel_deployment);
    }
    assert(forall|i: int| 0 <= i < 3 ==> (#[trigger] d.devices[i]).node == 0) by {
        reveal(upload_kernel_deployment);
    }
    assert forall|q: int, u: int, j: int, l: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() && 0 <= l < contract_of(d, q as nat, u).events[j].launches.len() implies {
        let launch = #[trigger] contract_of(d, q as nat, u).events[j].launches[l];
        launch.device.0 < 3 && (launch.peer matches Some(h) ==> h.0 < 3)
    } by {
        assert(contract_of(d, 0, u) == upload_kernel_contract(f, u as nat));
        lemma_upload_kernel_listed(f, u, l);
    }
    reveal(devices_ok);
}

/// The plan runs forward.
proof fn lemma_upload_kernel_forward(f: bool)
    ensures
        plans_forward(upload_kernel_deployment(f)),
        plans_closed(upload_kernel_deployment(f)),
{
    lemma_upload_kernel_plan(f);
    let d = upload_kernel_deployment(f);
    assert forall|c: ContractId| #[trigger]
        d.contracts.contains_key(c) implies d.contracts[c].events.len() == 1
        && d.contracts[c].events[0].preds.len() == 0 by {}
}

/// So the plan is sound.
proof fn lemma_upload_kernel_seal(f: bool)
    ensures
        seal_physical(upload_kernel_deployment(f)),
{
    let d = upload_kernel_deployment(f);
    lemma_upload_kernel_plan(f);
    lemma_upload_kernel_devices(f);
    lemma_upload_kernel_forward(f);
    lemma_doubted_reaching(d);
    lemma_idle_reaching_values(d);
    assert(plan_accesses_safe(d)) by {
        assert forall|args: Args, m: Mem, u: int|
            0 <= u < 2 && args_ok(d, 0, args) implies #[trigger] unit_fits(d, args, m, u) by {
            lemma_upload_kernel_unit(f, args, m, u);
        }
        assert forall|u: int, j: int, u2: int, j2: int| #[trigger]
            plan_unordered(d, 0, u, j, u2, j2) implies u == 1 || u2 == 1 by {
            assert(contract_of(d, 0, u).events.len() == 1 && contract_of(d, 0, u2).events.len()
                == 1);
        }
        lemma_kernel_conflicts(d);
    }
    assert(events_touch_own_devices(d)) by {
        lemma_upload_launch(f);
        lemma_false_kernel_launch(d.devices);
        assert(contract_of(d, 0, 0) == upload_kernel_contract(f, 0) && contract_of(d, 0, 1)
            == upload_kernel_contract(f, 1));
        lemma_launches(d);
    }
    assert(joints_plain(d)) by {
        reveal(joints_plain);
        assert forall|q: nat, u: int, j: int| #[trigger]
            plan_event(d, q, u, j) && q < d.plans.len() implies contract_of(
            d,
            q,
            u,
        ).events[j].launches.len() <= 1 by {
            assert(contract_of(d, 0, u) == upload_kernel_contract(f, u as nat));
        }
    }
    assert(collectives_call_every_device(d)) by {
        assert forall|q: nat, u: int, j: int| #[trigger]
            plan_event(d, q, u, j) && q < d.plans.len() implies one_launch_each(
            contract_of(d, q, u).events[j],
        ) && event_comm(contract_of(d, q, u).events[j]) is None by {
            assert(contract_of(d, 0, u) == upload_kernel_contract(f, u as nat));
            lemma_lone_launch(contract_of(d, q, u).events[j]);
        }
        lemma_comms_whole(d, ISet::empty());
    }
    assert(plans_have_contracts(d)) by {
        assert forall|u: int| 0 <= u < 2 implies d.contracts.contains_key(
            #[trigger] d.plans[0].units[u].contract,
        ) by {
            let k = contract_of(d, 0, u);
        }
    }
}

/// The record's arguments fit, in the memory the run was given.
proof fn lemma_upload_kernel_args(f: bool, b: UploadAndKernel)
    ensures
        invocations_args_ok(upload_kernel_deployment(f), upload_kernel_run(b)),
{
    lemma_upload_kernel_plan(f);
    lemma_upload_kernel_run(b);
    lemma_frame_args(upload_kernel_deployment(f), upload_kernel_run(b));
}

/// The two calls share no byte: the kernel's contract names none.
proof fn lemma_upload_kernel_apart(f: bool, b: UploadAndKernel)
    ensures
        contracts_apart(
            upload_kernel_deployment(f),
            past_run(upload_kernel_deployment(f), upload_kernel_run(b)),
        ),
{
    let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
    let p = past_run(d, r);
    lemma_upload_kernel_plan(f);
    lemma_upload_kernel_run(b);
    let e = upload_kernel_contract(f, 1).events[0];
    assert(ev_of(d, r, 1) == e);
    lemma_bare_event(past_mem(d, r, 1), cut_args(), e);
    lemma_bare_event(p.trace.ops[1].event.m1, cut_args(), e);
    assert(contract_writes(d, p, 1) == ISet::<Addr>::empty());
    assert(contract_consults(d, p, 1) =~= ISet::<Addr>::empty());
    reveal(contracts_apart);
}

/// **Every condition of the device rows holds of this run**, whatever the two calls did.
proof fn lemma_upload_kernel_rules(f: bool, b: UploadAndKernel)
    ensures
        ({
            let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
            &&& submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
            &&& contracts_apart(d, past_run(d, r)) && collective_facts_hold(d, r)
        }),
{
    let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
    lemma_upload_kernel_seal(f);
    lemma_upload_kernel_args(f, b);
    lemma_upload_kernel_plain(f, b);
    lemma_plain_entries(d, r);
    lemma_one_record(d, r);
    lemma_upload_kernel_entries(f, b);
    lemma_upload_kernel_slots(f, b);
    lemma_upload_kernel_order(f, b);
    lemma_upload_kernel_line(f, b);
    lemma_upload_kernel_edges(f, b);
    lemma_upload_kernel_plan(f);
    lemma_first_written_kept(d, r);
    assert(submission_prefix_rules(d, r)) by {
        reveal(submission_prefix_rules);
    }
    lemma_param_facts(d, r);
    lemma_upload_kernel_apart(f, b);
}

/// The upload asks no fact; the kernel's is false when it asks one.
proof fn lemma_upload_kernel_cut(f: bool, b: UploadAndKernel)
    ensures
        ({
            let p = past_run(upload_kernel_deployment(f), upload_kernel_run(b));
            entry_facts_hold_below(upload_kernel_deployment(f), p, 1) && (entry_facts_hold_below(
                upload_kernel_deployment(f),
                p,
                2,
            ) <==> !f)
        }),
{
    let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
    lemma_upload_kernel_plan(f);
    lemma_upload_kernel_run(b);
    reveal(entry_facts_hold_below);
    assert(op_entry_facts_hold(d, past_run(d, r), 0)) by {
        assert(ev_of(d, r, 0) == upload_kernel_contract(f, 0).events[0]);
    }
    assert(ev_of(d, r, 1) == upload_kernel_contract(f, 1).events[0]);
    assert(op_entry_facts_hold(d, past_run(d, r), 1) <==> !f) by {
        if f {
            assert(ev_of(d, r, 1).int_pre[0] == never());
            lemma_never(past_mem(d, r, 1), cut_args());
        }
    }
}

/// Unit `u`'s call ran its entry: for the upload, exactly when it carried the bytes that the entry
/// holds.
proof fn lemma_upload_kernel_ran(f: bool, b: UploadAndKernel, u: nat)
    requires
        u < 2,
    ensures
        ({
            let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
            entry_ran(d, r, dev(1), u as int, r.trace.ops[u as int]) <==> (u == 0 ==> b.staged
                == Some(staged_four()))
        }),
{
    reveal(entry_ran);
    reveal(calls_received);
    lemma_upload_kernel_run(b);
    lemma_upload_kernel_call(f, b, u);
    let r = upload_kernel_run(b);
    assert(op_ref(r.trace.ops[u as int]) == at(0, u));
    assert(r.logs[dev(1)][u as int] == upload_kernel_entry(b.s, u) && r.trace.ops[u as int].sent[0]
        == upload_kernel_call(u));
}

/// The row asks of the upload's stores (`staged_op_ok`) at some cut: every condition holds, the
/// upload had ended before op `n` or `n` is the end, and no call with a false fact started before
/// `n`.
spec fn row_asks_of_upload(d: Deployment, r: Run) -> bool {
    engine_duties(d, r) && exists|n: int| #[trigger]
        part_before(d, r, 0, dev(1), n) && entry_facts_hold_below(d, past_run(d, r), n)
            && unordered_ops_apart_before(d, past_run(d, r), n)
}

/// **What `device_ran_logged_calls` comes to in this run**: the upload's call carried the bytes its
/// entry holds, and, where the row asks of its stores, it did with them what `staged_op_ok` says.
proof fn lemma_upload_kernel_row(f: bool, b: UploadAndKernel)
    ensures
        ({
            let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
            device_ran_logged_calls(d, r) <==> b.staged == Some(staged_four()) && (
            row_asks_of_upload(d, r) ==> staged_op_ok(r.trace.ops[0]))
        }),
{
    let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
    lemma_upload_kernel_rules(f, b);
    lemma_upload_kernel_plan(f);
    lemma_upload_kernel_run(b);
    lemma_upload_kernel_logs(f, b);
    lemma_upload_kernel_ran(f, b, 0);
    lemma_upload_kernel_ran(f, b, 1);
    let ops = r.trace.ops;
    assert(op_ref(ops[0]) == at(0, 0) && op_ref(ops[1]) == at(0, 1));
    assert(!op_on_host(d, ops[0])) by {
        reveal(op_on_host);
        assert(contract_of(d, 0, 0).events[0].launches == seq![upload_launch()]);
    }
    assert(staged_op_ok(ops[1])) by {
        reveal(staged_partial_ok);
        reveal(staged_ok);
    }
    assert(logged(r.logs, dev(1), 0, at(0, 0)) && logged(r.logs, dev(1), 1, at(0, 1)));
    if device_ran_logged_calls(d, r) {
        assert(parts(d, r, op_ref(ops[0])).contains(dev(1)));
        let n = choose|n: int| #[trigger]
            logged(r.logs, dev(1), n, op_ref(ops[0])) && entry_ran(d, r, dev(1), n, ops[0]);
        assert(n == 0);
    }
    if b.staged == Some(staged_four()) && (row_asks_of_upload(d, r) ==> staged_op_ok(ops[0])) {
        assert forall|i: int, x: DeviceId|
            0 <= i < ops.len() && #[trigger] parts(d, r, op_ref(ops[i])).contains(x) && !is_host(
                d.devices,
                x,
            ) implies exists|n: int| #[trigger]
            logged(r.logs, x, n, op_ref(ops[i])) && entry_ran(d, r, x, n, ops[i]) by {
            assert(x == dev(1) && logged(r.logs, x, i, op_ref(ops[i])) && entry_ran(
                d,
                r,
                x,
                i,
                ops[i],
            ));
        }
        assert forall|i: int, x: DeviceId, n: int|
            engine_duties(d, r) && #[trigger] part_before(d, r, i, x, n) && entry_facts_hold_below(
                d,
                past_run(d, r),
                n,
            ) && unordered_ops_apart_before(d, past_run(d, r), n) implies staged_op_ok(ops[i]) by {
            if i == 0 {
                assert(x == dev(1) && row_asks_of_upload(d, r));
            }
        }
    }
}

/// The upload's views read no word to know their places.
proof fn lemma_upload_plain(f: bool)
    ensures
        views_index_words(cut_args(), upload_kernel_contract(f, 0).events[0].reads) == ISet::<
            Addr,
        >::empty(),
        views_index_words(cut_args(), upload_kernel_contract(f, 0).events[0].writes) == ISet::<
            Addr,
        >::empty(),
{
    let e = upload_kernel_contract(f, 0).events[0];
    assert(e.writes.len() == 1 && e.writes[0] == ex_view(0, true) && e.reads.len() == 1
        && e.reads[0] == ex_view(1, false));
    lemma_race_args_fit();
    lemma_cut_view(cut_args(), arbitrary(), 0, true);
    lemma_cut_view(cut_args(), arbitrary(), 1, false);
    assert(views_index_words(cut_args(), e.reads) =~= ISet::<Addr>::empty() && views_index_words(
        cut_args(),
        e.writes,
    ) =~= ISet::<Addr>::empty());
}

/// So it may run on the copy stream.
proof fn lemma_upload_may_use_copy_stream(f: bool, b: UploadAndKernel)
    ensures
        may_use_copy_stream(
            upload_kernel_deployment(f),
            upload_kernel_run(b),
            dev(1),
            upload_kernel_run(b).logs[dev(1)][0],
        ),
{
    let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
    lemma_upload_kernel_plan(f);
    lemma_upload_kernel_run(b);
    lemma_upload_kernel_logs(f, b);
    lemma_upload_plain(f);
    assert(event_of(d, r, at(0, 0)) == upload_kernel_contract(f, 0).events[0] && event_of(
        d,
        r,
        at(0, 0),
    ).launches == seq![upload_launch()]);
}

/// The kernel is on the steps' stream, and the upload on the copies': one of the two streams that
/// `at_most_two_streams` lets a GPU have.
proof fn lemma_upload_kernel_streams(f: bool, b: UploadAndKernel)
    ensures
        at_most_two_streams(upload_kernel_deployment(f), upload_kernel_run(b)),
{
    let (d, r) = (upload_kernel_deployment(f), upload_kernel_run(b));
    lemma_upload_kernel_run(b);
    lemma_upload_may_use_copy_stream(f, b);
    assert(two_streams(d, r, dev(1), b.s, 0)) by {
        reveal(two_streams);
    }
    reveal(at_most_two_streams);
}

/// So the duties hold.
proof fn lemma_upload_kernel_duties(f: bool, b: UploadAndKernel)
    ensures
        engine_duties(upload_kernel_deployment(f), upload_kernel_run(b)),
        forall|n: int| #[trigger]
            unordered_ops_apart_before(
                upload_kernel_deployment(f),
                past_run(upload_kernel_deployment(f), upload_kernel_run(b)),
                n,
            ),
{
    lemma_upload_kernel_rules(f, b);
    lemma_upload_kernel_streams(f, b);
    lemma_unordered_ops_apart_before(
        upload_kernel_deployment(f),
        past_run(upload_kernel_deployment(f), upload_kernel_run(b)),
    );
    lemma_upload_kernel_plan(f);
    lemma_upload_kernel_run(b);
}

/// **An upload beside a call with a false integer fact**, on two streams: nothing orders the two.
/// Of the upload the row says that its call carried the bytes the log entry holds, and no more:
/// nothing of which bytes it stored or what they left, whether it still runs or has finished
/// (`b.e0` is free). The false call may have written the target, or the slot's copy on its way.
proof fn control_upload_beside_a_false_call(b: UploadAndKernel)
    requires
        b.s == 1,
    ensures
        ({
            let (d, r) = (upload_kernel_deployment(true), upload_kernel_run(b));
            &&& engine_duties(d, r) && !hb(d, run_fences(r), r.trace, 0, 1)
                && !entry_facts_hold_below(d, past_run(d, r), 2)
            &&& device_ran_logged_calls(d, r) <==> b.staged == Some(staged_four())
        }),
{
    let (d, r) = (upload_kernel_deployment(true), upload_kernel_run(b));
    lemma_upload_kernel_duties(true, b);
    lemma_upload_kernel_line(true, b);
    lemma_upload_kernel_cut(true, b);
    lemma_upload_kernel_run(b);
    lemma_upload_kernel_row(true, b);
    assert(!row_asks_of_upload(d, r));
}

/// **The same upload finished before the false call started**, on one stream. Now the row says of
/// it all it says of any: its call carried the entry's bytes, it loaded nothing, and it stored
/// exactly those bytes (`staged_op_ok`).
proof fn control_upload_before_a_false_call(b: UploadAndKernel)
    requires
        b.s == 0,
        b.running == ISet::<DeviceId>::empty(),
    ensures
        ({
            let (d, r) = (upload_kernel_deployment(true), upload_kernel_run(b));
            &&& engine_duties(d, r) && hb(d, run_fences(r), r.trace, 0, 1)
                && !entry_facts_hold_below(d, past_run(d, r), 2)
            &&& finished(r.trace.ops[0])
            &&& device_ran_logged_calls(d, r) <==> b.staged == Some(staged_four()) && staged_op_ok(
                r.trace.ops[0],
            )
        }),
{
    let (d, r) = (upload_kernel_deployment(true), upload_kernel_run(b));
    lemma_upload_kernel_duties(true, b);
    lemma_upload_kernel_line(true, b);
    lemma_upload_kernel_cut(true, b);
    lemma_upload_kernel_run(b);
    lemma_upload_kernel_logs(true, b);
    lemma_upload_kernel_row(true, b);
    assert(ev_of(d, r, 0).launches.len() == 1) by {
        lemma_upload_kernel_plan(true);
    }
    assert(hb(d, run_fences(r), r.trace, 0, 1));
    assert(op_ref(r.trace.ops[0]) == at(0, 0));
    assert(part_before(d, r, 0, dev(1), 1));
    assert(row_asks_of_upload(d, r));
}

/// **An upload beside a call that meets its facts**: the row speaks of the upload, in either order.
proof fn example_upload_beside_a_good_call(b: UploadAndKernel)
    ensures
        ({
            let (d, r) = (upload_kernel_deployment(false), upload_kernel_run(b));
            &&& engine_duties(d, r) && entry_facts_hold_below(d, past_run(d, r), 2)
            &&& device_ran_logged_calls(d, r) <==> b.staged == Some(staged_four()) && staged_op_ok(
                r.trace.ops[0],
            )
        }),
{
    let (d, r) = (upload_kernel_deployment(false), upload_kernel_run(b));
    lemma_upload_kernel_duties(false, b);
    lemma_upload_kernel_cut(false, b);
    lemma_upload_kernel_run(b);
    lemma_upload_kernel_logs(false, b);
    lemma_upload_kernel_row(false, b);
    assert(op_ref(r.trace.ops[0]) == at(0, 0));
    assert(part_before(d, r, 0, dev(1), 2));
    assert(row_asks_of_upload(d, r));
}

} // verus!
