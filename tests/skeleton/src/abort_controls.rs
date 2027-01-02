//! **The run of a session that began an abort** (assumption `device-runs`, "Which runs"): its logs
//! are whole, whatever came after the abort, and its trace leaves out the GPU work that had not
//! started when the session's flag went up. Here GPU 1 has its half of an all-reduce and after it,
//! on the same stream, the kernel of a second record. GPU 2 was handed its half too, but that half
//! never started. So the all-reduce is no op of the trace. After the abort the kernel runs all the
//! same and stores outside its contract, and the driver calls it complete. A host unit runs after
//! that.
//!
//! The run is accepted when the trace leaves the kernel out and no call holds a `Done` of it. It is
//! refused by `device_waits_ran` when the kernel stands in the trace, and by
//! `completion_reports_truthful` when a call held a `Done` of it. (With both halves started and GPU
//! 2's still running, the all-reduce is an unfinished op of the trace:
//! `example_half_done_collective`.)
#[cfg(verus_keep_ghost)]
use crate::no_kept_uploads::lemma_cards_kept;
#[cfg(verus_keep_ghost)]
use crate::control_fixture::*;
#[cfg(verus_keep_ghost)]
use crate::host_race_run::*;
#[cfg(verus_keep_ghost)]
use crate::run_prefix_controls::*;
#[cfg(verus_keep_ghost)]
use crate::submit_controls::*;
#[cfg(verus_keep_ghost)]
use crate::vendor_assumption_controls::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::lone_controls::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::plan_edges::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

mod completion_prefix;

verus! {

// ---------------------------------------------------------------- The plans
/// Plan `q`'s one contract: the all-reduce of GPUs 1 and 2, the kernel on GPU 1, which names no
/// buffer, and work of the host.
spec fn aborted_contract(q: nat) -> KernelContract {
    if q == 2 {
        ex_contract(seq![ex_launch(0, None)], Seq::empty(), Seq::empty())
    } else {
        cut_contract(q)
    }
}

/// Three plans of one unit each, on the host and GPUs 1 and 2. Opaque: read through
/// `lemma_aborted_plans`.
#[verifier::opaque]
spec fn aborted_deployment() -> Deployment {
    Deployment {
        contracts: IMap::new(|c: ContractId| c.0 < 3, |c: ContractId| aborted_contract(c.0)),
        plans: seq![lone_plan(0), lone_plan(1), lone_plan(2)],
        ..cut_deployment()
    }
}

/// What the deployment is.
proof fn lemma_aborted_plans()
    ensures
        ({
            let d = aborted_deployment();
            &&& d.plans.len() == 3 && d.devices == cut_deployment().devices && lone_plans(d)
            &&& forall|q: int|
                0 <= q < 3 ==> (#[trigger] d.plans[q]) == lone_plan(q as nat) && contract_of(
                    d,
                    q as nat,
                    0,
                ) == aborted_contract(q as nat) && d.contracts.contains_key(ContractId(q as nat))
            &&& is_host(d.devices, dev(0)) && !is_host(d.devices, dev(1)) && !is_host(
                d.devices,
                dev(2),
            )
        }),
{
    reveal(aborted_deployment);
    reveal(lone_plans);
    let d = aborted_deployment();
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1))
        && d.contracts.contains_key(ContractId(2)));
}

/// The host's work names no buffer and sits on the host.
proof fn lemma_host_sits()
    ensures
        event_on_devices(cut_frame(), aborted_contract(2).events[0]),
        event_launches_ok(cut_deployment().devices, cut_frame(), aborted_contract(2).events[0]),
        cites_its_events(aborted_contract(2)) && peers_copy_only(aborted_contract(2)),
{
    let e = aborted_contract(2).events[0];
    assert(e.launches == seq![ex_launch(0, None)] && e.reads.len() == 0 && e.writes.len() == 0);
    reveal(event_launches_ok);
    reveal(launches_span_devices);
    reveal(launch_terms_static);
    assert(launches_on_host(cut_deployment().devices, e)) by {
        reveal(launches_on_host);
        assert(is_host(cut_deployment().devices, e.launches[0].device));
    }
}

/// `d` runs the three contracts, each alone in its plan, on the devices of `cut_deployment`.
spec fn three_plans(d: Deployment) -> bool {
    &&& d.plans.len() == 3 && d.devices == cut_deployment().devices
    &&& forall|q: int|
        0 <= q < 3 ==> (#[trigger] d.plans[q]) == lone_plan(q as nat) && contract_of(d, q as nat, 0)
            == aborted_contract(q as nat)
}

/// Contract `q` sits on its devices.
spec fn contract_sits(q: nat) -> bool {
    let k = aborted_contract(q);
    &&& cites_its_events(k) && peers_copy_only(k) && k.events.len() == 1
        && k.events[0].launches.len() > 0
    &&& event_on_devices(cut_frame(), k.events[0]) && event_launches_ok(
        cut_deployment().devices,
        cut_frame(),
        k.events[0],
    )
}

/// The two contracts of the GPUs sit in `cut_deployment` already.
proof fn lemma_contract_sits(q: nat)
    requires
        q < 3,
    ensures
        contract_sits(q),
{
    if q == 2 {
        lemma_host_sits();
    } else {
        lemma_cut_event_launches(q);
        let k = cut_contract(q);
        assert(k.events.len() == 1 && k.events[0].launches == cut_launches(q) && cut_launches(
            q,
        ).len() > 0);
        assert(k.inputs.len() == 0 && k.body.len() == 0 && k.outputs.len() == 0);
        assert(cites_its_events(k) && peers_copy_only(k));
    }
}

/// So every launch of the three plans does.
proof fn lemma_launches_sit(d: Deployment)
    requires
        three_plans(d),
        forall|q: nat| q < 3 ==> #[trigger] contract_sits(q),
    ensures
        events_touch_own_devices(d),
{
    assert forall|q: int, u: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() implies u == 0 && contract_sits(
        q as nat,
    ) && #[trigger] contract_of(d, q as nat, u) == aborted_contract(q as nat) && d.plans[q].frame
        == cut_frame() by {
        assert(d.plans[q] == lone_plan(q as nat));
    }
}

/// Each launch names one of the three devices, and no peer.
proof fn lemma_launch_listed(q: nat, l: int)
    requires
        q < 3,
        0 <= l < aborted_contract(q).events[0].launches.len(),
    ensures
        aborted_contract(q).events[0].launches[l].device.0 < 3 && aborted_contract(
            q,
        ).events[0].launches[l].peer is None,
{
}

/// So the devices are listed.
proof fn lemma_devices_listed(d: Deployment)
    requires
        three_plans(d),
    ensures
        devices_ok(d),
{
    reveal(devices_ok);
    let ds = d.devices;
    assert(ds.len() == 3 && ds[0].kind is Host && ds[1].kind is Device && ds[2].kind is Device
        && ds[1].ordinal != ds[2].ordinal);
    assert(ds[0].node == 0 && ds[1].node == 0 && ds[2].node == 0);
    assert forall|q: int, u: int, j: int, l: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() && 0 <= l < contract_of(d, q as nat, u).events[j].launches.len() implies {
        let launch = #[trigger] contract_of(d, q as nat, u).events[j].launches[l];
        launch.device.0 < 3 && launch.peer is None
    } by {
        assert(d.plans[q] == lone_plan(q as nat));
        assert(u == 0 && aborted_contract(q as nat).events.len() == 1);
        lemma_launch_listed(q as nat, l);
    }
    assert forall|q: int, a: AllocId|
        0 <= q < d.plans.len() && #[trigger] d.plans[q].frame.allocs.contains_key(
            a,
        ) implies d.plans[q].frame.allocs[a].device.0 < 3 by {
        assert(d.plans[q] == lone_plan(q as nat));
    }
}

/// What an event of the three plans is.
proof fn lemma_which_event(d: Deployment, q: nat, u: int, j: int)
    requires
        three_plans(d),
        plan_event(d, q, u, j) && q < d.plans.len(),
    ensures
        q < 3 && u == 0 && j == 0 && contract_of(d, q, u) == aborted_contract(q),
{
    assert(d.plans[q as int] == lone_plan(q));
}

/// The all-reduce states no fact and its views read no word.
proof fn lemma_aborted_joints(d: Deployment)
    requires
        three_plans(d),
    ensures
        joints_plain(d),
{
    reveal(joints_plain);
    reveal(joint_plain);
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() implies joint_plain(
        d,
        q,
        contract_of(d, q, u).events[j],
    ) by {
        lemma_which_event(d, q, u, j);
        lemma_no_index_words(aborted_contract(q).events[0].reads);
        lemma_no_index_words(aborted_contract(q).events[0].writes);
    }
}

/// It has one launch on each GPU, and no other call names a communicator.
proof fn lemma_aborted_comms(d: Deployment)
    requires
        three_plans(d),
    ensures
        collectives_call_every_device(d),
{
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() implies {
        let e = contract_of(d, q, u).events[j];
        one_launch_each(e) && (event_comm(e) is Some ==> forall|x: DeviceId| #[trigger]
            launched_on(e, x) <==> cut_gpus().contains(x))
    } by {
        lemma_which_event(d, q, u, j);
        if q == 2 {
            lemma_lone_launch(aborted_contract(2).events[0]);
        } else {
            lemma_cut_whole(cut_contract(q).events[0], q);
        }
    }
    lemma_comms_whole(d, cut_gpus());
}

/// Every access lies in the frame.
proof fn lemma_aborted_frame(d: Deployment, q: nat, args: Args, m: Mem)
    requires
        three_plans(d),
        q < 3 && args_ok(d, q, args),
    ensures
        event_within_buffers(d, q, 0, 0, args, m),
{
    lemma_cut_units();
    assert(d.plans[q as int] == lone_plan(q));
    assert(args_ok(cut_deployment(), 0, args));
    assert(frame_bytes(d, q, args) =~= frame_bytes(cut_deployment(), 0, args));
    if q < 2 {
        lemma_cut_unit(args, m, q);
    } else {
        lemma_no_views(m, args, aborted_contract(2).events[0].reads);
    }
}

/// So the three plans are sealed.
proof fn lemma_aborted_seal()
    ensures
        seal_physical(aborted_deployment()),
{
    let d = aborted_deployment();
    lemma_aborted_plans();
    assert(three_plans(d));
    assert forall|q: nat| q < 3 implies #[trigger] contract_sits(q) by {
        lemma_contract_sits(q);
    }
    lemma_launches_sit(d);
    lemma_devices_listed(d);
    lemma_aborted_joints(d);
    lemma_aborted_comms(d);
    assert forall|q: nat, args: Args, m: Mem|
        q < d.plans.len() && args_ok(d, q, args) implies #[trigger] event_within_buffers(
        d,
        q,
        0,
        0,
        args,
        m,
    ) by {
        lemma_aborted_frame(d, q, args, m);
    }
    lemma_lone_sealed(d);
}

// ---------------------------------------------------------------- The run
/// A byte of GPU 1 that no buffer has.
spec fn stray() -> Addr {
    Addr { device: dev(1), offset: 4096 }
}

/// Memory once the kernel stored there.
spec fn strayed() -> Mem {
    Mem { bytes: IMap::empty().insert(stray(), 1u8) }
}

/// The kernel of record 1, which ran after the abort, on words that no all-reduce left.
spec fn queued_op() -> DeviceOp {
    let event = EventExecution {
        m0: empty_memory(),
        m1: strayed(),
        loads: ISet::empty(),
        stores: only(stray()),
    };
    DeviceOp { step: 1, plan: 1, ..ran(0, event) }
}

/// The host's work of record 2, over the memory `m`.
spec fn host_op(m: Mem) -> DeviceOp {
    DeviceOp {
        step: 2,
        plan: 2,
        ..ran(0, EventExecution { m0: m, m1: m, loads: ISet::empty(), stores: ISet::empty() })
    }
}

/// The call of record `k` on device `g`.
spec fn aborted_call(k: nat, g: nat) -> Sent {
    if k == 2 {
        Sent { comm: comm_at(aborted_contract(2).events[0].launches, 0), ..bare_call() }
    } else {
        cut_call(k, g)
    }
}

/// Device `g`'s entry for record `k`, numbered `num`.
spec fn aborted_entry(k: nat, g: nat, num: nat, known: ISet<Know>) -> Submission {
    Submission::Op {
        at: at(k, 0),
        num,
        stream: 0,
        sent: seq![aborted_call(k, g)],
        staged: None,
        waits: ISet::empty(),
        known,
    }
}

/// What the host's call held: with `completion_known`, that the driver called the kernel complete.
spec fn host_known(completion_known: bool) -> ISet<Know> {
    if completion_known {
        only(Know::Done(sid(), 4, at(1, 0), dev(1)))
    } else {
        ISet::empty()
    }
}

/// The run, whose logs are whole. `queued`: the trace lists the kernel, which had not started when
/// the flag went up. `completion_known`: the host's call held a `Done` of it. Opaque: read through
/// `lemma_aborted_run`.
#[verifier::opaque]
spec fn aborted_run(queued: bool, completion_known: bool) -> Run {
    Run {
        invocations: seq![
            invocation_for(0, cut_args()),
            invocation_for(1, cut_args()),
            invocation_for(2, cut_args()),
        ],
        trace: DeviceTrace {
            mem0: empty_memory(),
            ops: if queued {
                seq![queued_op(), host_op(strayed())]
            } else {
                seq![host_op(empty_memory())]
            },
        },
        given: cut_given(),
        ..run_of(
            two_logs(
                seq![aborted_entry(0, 1, 3, ISet::empty()), aborted_entry(1, 1, 4, ISet::empty())],
                seq![aborted_entry(0, 2, 3, ISet::empty())],
            ).insert(dev(0), seq![aborted_entry(2, 0, 5, host_known(completion_known))]),
        )
    }
}

/// What the logs, the records and the trace hold.
proof fn lemma_aborted_run(queued: bool, completion_known: bool)
    ensures
        ({
            let (d, r) = (aborted_deployment(), aborted_run(queued, completion_known));
            &&& r.sid == sid() && r.given == cut_given() && r.invocations.len() == 3
            &&& forall|k: int|
                0 <= k < 3 ==> #[trigger] r.invocations[k] == invocation_for(k as nat, cut_args())
            &&& forall|x: DeviceId| #[trigger]
                r.logs.contains_key(x) <==> x == dev(0) || x == dev(1) || x == dev(2)
            &&& forall|x: DeviceId, n: int|
                r.logs.contains_key(x) && 0 <= n < r.logs[x].len() ==> (
                #[trigger] r.logs[x][n] matches Submission::Op { waits, staged, .. } && waits
                    == ISet::<Wait>::empty() && staged is None)
            &&& r.logs[dev(1)] == seq![
                aborted_entry(0, 1, 3, ISet::empty()),
                aborted_entry(1, 1, 4, ISet::empty()),
            ]
            &&& r.logs[dev(2)] == seq![aborted_entry(0, 2, 3, ISet::empty())]
            &&& r.logs[dev(0)] == seq![aborted_entry(2, 0, 5, host_known(completion_known))]
            &&& r.trace.mem0 == empty_memory() && r.trace.ops == if queued {
                seq![queued_op(), host_op(strayed())]
            } else {
                seq![host_op(empty_memory())]
            }
            &&& forall|x: DeviceId, n: int, e: EventRef| #[trigger]
                logged(r.logs, x, n, e) <==> (x == dev(1) && 0 <= n < 2 && e == at(n as nat, 0))
                    || (x == dev(2) && n == 0 && e == at(0, 0)) || (x == dev(0) && n == 0 && e
                    == at(2, 0))
            &&& forall|x: DeviceId, n: int, k: Know| #[trigger]
                knew(r, x, n, k) <==> completion_known && x == dev(0) && n == 0 && k == Know::Done(
                    sid(),
                    4,
                    at(1, 0),
                    dev(1),
                )
            &&& forall|e: EventRef| #[trigger]
                is_event(d, r, e) <==> e == at(e.step, 0) && e.step < 3
            &&& forall|k: nat|
                k < 3 ==> event_of(d, r, #[trigger] at(k, 0)) == aborted_contract(k).events[0]
        }),
{
    reveal(aborted_run);
    reveal(entry_has);
    lemma_aborted_plans();
    let (d, r) = (aborted_deployment(), aborted_run(queued, completion_known));
    assert(r.invocations[0].plan == 0 && r.invocations[1].plan == 1 && r.invocations[2].plan == 2);
    assert(d.plans[0] == lone_plan(0) && d.plans[1] == lone_plan(1) && d.plans[2] == lone_plan(2));
}

/// Record `k` was handed to device `g`.
spec fn handed(k: nat, g: nat) -> bool {
    (k == 0 && (g == 1 || g == 2)) || (k == 1 && g == 1) || (k == 2 && g == 0)
}

/// Its call there is what its one launch there expects, and no other device has a part of it.
proof fn lemma_aborted_call(queued: bool, completion_known: bool, k: nat, g: nat)
    requires
        handed(k, g),
    ensures
        calls_match_launches(
            aborted_deployment(),
            aborted_run(queued, completion_known),
            at(k, 0),
            dev(g),
            seq![aborted_call(k, g)],
        ),
        parts(aborted_deployment(), aborted_run(queued, completion_known), at(k, 0)).contains(
            dev(g),
        ),
{
    reveal(calls_match_launches);
    reveal(sent_matches);
    lemma_aborted_run(queued, completion_known);
    let (d, r) = (aborted_deployment(), aborted_run(queued, completion_known));
    let ls = event_of(d, r, at(k, 0)).launches;
    let l = if g == 2 {
        1int
    } else {
        0int
    };
    assert(r.invocations[k as int] == invocation_for(k, cut_args()));
    assert(r.invocations[k as int].units[0].events[0].m0 == empty_memory());
    assert(ls[l].device == dev(g));
    if k == 2 {
        lemma_one_on(ls);
        lemma_no_words(ls[0], cut_args());
    } else {
        assert(ls == cut_launches(k));
        lemma_cut_launch(k, g);
        lemma_cut_words(k, g, empty_memory());
    }
    assert(sent_matches(d, r, at(k, 0), l, aborted_call(k, g)));
}

/// The devices of each record's event.
proof fn lemma_aborted_parts(queued: bool, completion_known: bool)
    ensures
        ({
            let (d, r) = (aborted_deployment(), aborted_run(queued, completion_known));
            forall|k: nat, x: DeviceId|
                k < 3 ==> (#[trigger] parts(d, r, at(k, 0)).contains(x) <==> handed(k, x.0))
        }),
{
    lemma_aborted_run(queued, completion_known);
    let (d, r) = (aborted_deployment(), aborted_run(queued, completion_known));
    assert forall|k: nat, x: DeviceId| k < 3 implies (#[trigger] parts(d, r, at(k, 0)).contains(x)
        <==> handed(k, x.0)) by {
        let ls = event_of(d, r, at(k, 0)).launches;
        if handed(k, x.0) {
            assert(x == dev(x.0));
            lemma_aborted_call(queued, completion_known, k, x.0);
        }
        assert(k == 0 ==> ls.len() == 2 && ls[0].device == dev(1) && ls[1].device == dev(2));
        assert(k == 1 ==> ls.len() == 1 && ls[0].device == dev(1));
        assert(k == 2 ==> ls.len() == 1 && ls[0].device == dev(0));
    }
}

/// Every entry is right, in order and once, and what a call held names a real entry.
proof fn lemma_aborted_entries(queued: bool, completion_known: bool)
    ensures
        submitted_launches_ok(aborted_deployment(), aborted_run(queued, completion_known)),
        submissions_at_most_once(aborted_run(queued, completion_known)) && logs_ordered(
            aborted_run(queued, completion_known),
        ) && tokens_ok(aborted_run(queued, completion_known)),
        waits_named(aborted_deployment(), aborted_run(queued, completion_known))
            && waits_backed_by_tokens(aborted_deployment(), aborted_run(queued, completion_known)),
        replays_match(aborted_deployment(), aborted_run(queued, completion_known)),
{
    reveal(submissions_at_most_once);
    reveal(logs_ordered);
    reveal(tokens_ok);
    reveal(waits_named);
    reveal(waits_backed_by_tokens);
    reveal(replays_match);
    reveal(replay_ok);
    lemma_aborted_plans();
    lemma_aborted_run(queued, completion_known);
    lemma_aborted_call(queued, completion_known, 0, 1);
    lemma_aborted_call(queued, completion_known, 0, 2);
    lemma_aborted_call(queued, completion_known, 1, 1);
    lemma_aborted_call(queued, completion_known, 2, 0);
    let r = aborted_run(queued, completion_known);
    assert(submissions_at_most_once(r) && logs_ordered(r));
    let done = Know::Done(sid(), 4, at(1, 0), dev(1));
    assert(logged(r.logs, dev(1), 1, at(1, 0)) && entry_num(r.logs[dev(1)][1]) == 4);
    assert(entry_num(r.logs[dev(1)][0]) == 3 && entry_num(r.logs[dev(0)][0]) == 5);
    assert forall|x: DeviceId, n: int, n2: int|
        r.logs.contains_key(x) && 0 <= n < n2 < r.logs[x].len() implies entry_num(
        #[trigger] r.logs[x][n],
    ) < entry_num(#[trigger] r.logs[x][n2]) by {
        assert(x == dev(1) && n == 0 && n2 == 1);
    }
    assert forall|x: DeviceId, n: int, k: Know| #[trigger] knew(r, x, n, k) implies (match k {
        Know::Submitted(s, num, e, y) => false,
        Know::Done(s, num, e, y) => s == r.sid && num < entry_num(r.logs[x][n]) && y == dev(1)
            && num == 4 && e == at(1, 0),
    }) by {
        assert(k == done && x == dev(0) && n == 0);
    }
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
        ) implies ref_lt(e, e2) by {
        assert(x == dev(0) && e == at(1, 0) && e2 == at(2, 0));
    }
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
        assert(y == dev(1) && num == 4 && e == at(1, 0));
        assert(n0 == 1 && e2 == at(1, 0));
    }
    assert(tokens_ok(r));
}

/// On GPU 1's stream the kernel waits for its half of the all-reduce. Nothing else waits.
proof fn lemma_aborted_waits(
    queued: bool,
    completion_known: bool,
    a: (EventRef, DeviceId),
    b: (EventRef, DeviceId),
)
    ensures
        ({
            let logs = aborted_run(queued, completion_known).logs;
            let one = a == (at(0, 0), dev(1)) && b == (at(1, 0), dev(1));
            &&& waits_for(logs, a, b) <==> one
            &&& device_order_wait(logs, a, b) <==> one
        }),
{
    reveal(waits_for);
    reveal(wait_kind);
    reveal(captured_wait);
    reveal(device_wait);
    reveal(host_seen_wait);
    lemma_aborted_run(queued, completion_known);
    let logs = aborted_run(queued, completion_known).logs;
    let one = a == (at(0, 0), dev(1)) && b == (at(1, 0), dev(1));
    assert(stream_wait(logs, a, b) <==> one) by {
        reveal(stream_wait);
        if one {
            assert(logged(logs, a.1, 0, a.0) && logged(logs, b.1, 1, b.0));
            assert(entry_stream(logs[a.1][0]) == entry_stream(logs[a.1][1]));
        }
    }
    assert(!captured_wait(logs, a, b) && !device_wait(logs, a, b) && !host_seen_wait(logs, a, b));
}

/// The all-reduce is no op, so nothing orders two ops of the trace.
proof fn lemma_aborted_unordered(queued: bool, completion_known: bool)
    ensures
        ({
            let (d, r) = (aborted_deployment(), aborted_run(queued, completion_known));
            forall|i: int, i2: int| !#[trigger] hb(d, submitted_waits(r.logs), r.trace, i, i2)
        }),
{
    lemma_aborted_plans();
    lemma_aborted_run(queued, completion_known);
    reveal(submitted_waits);
    let (d, r) = (aborted_deployment(), aborted_run(queued, completion_known));
    let (f, t) = (submitted_waits(r.logs), r.trace);
    assert forall|x: (EventRef, DeviceId), y: (EventRef, DeviceId)| #[trigger]
        waits_for(r.logs, x, y) implies x.0 == at(0, 0) by {
        lemma_aborted_waits(queued, completion_known, x, y);
    }
    assert(forall|j: int|
        0 <= j < t.ops.len() ==> (#[trigger] t.ops[j]).step != 0 && t.ops[j].unit == 0
            && t.ops[j].local == 0);
    assert forall|j: int, j2: int| 0 <= j < t.ops.len() && 0 <= j2 < t.ops.len() implies !hb_edge(
        d,
        f,
        #[trigger] t.ops[j],
        #[trigger] t.ops[j2],
    ) by {
        let q = t.ops[j2].plan;
        assert(d.plans[q as int] == lone_plan(q) && contract_of(d, q, 0).events[0].preds.len()
            == 0);
    }
    assert forall|i: int, i2: int| !#[trigger] hb(d, f, t, i, i2) by {
        if hb(d, f, t, i, i2) {
            let path = choose|path: Seq<int>|
                #![trigger path.len(), path[0]]
                path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
                    0 <= k < path.len() ==> 0 <= #[trigger] path[k] < t.ops.len()) && (forall|
                    k: int,
                |
                    #![trigger path[k]]
                    0 <= k < path.len() - 1 ==> hb_edge(d, f, t.ops[path[k]], t.ops[path[k + 1]]));
            assert(hb_edge(d, f, t.ops[path[0]], t.ops[path[1]]));
        }
    }
}

/// So the waits cover what the plans order, which is nothing, and point forward.
proof fn lemma_aborted_order(queued: bool, completion_known: bool)
    ensures
        waits_cover_hb(aborted_deployment(), aborted_run(queued, completion_known))
            && fences_forward(aborted_run(queued, completion_known)),
{
    lemma_aborted_plans();
    lemma_aborted_run(queued, completion_known);
    lemma_aborted_unordered(queued, completion_known);
    let (d, r) = (aborted_deployment(), aborted_run(queued, completion_known));
    assert forall|x: (EventRef, DeviceId), y: (EventRef, DeviceId)| #[trigger]
        waits_for(r.logs, x, y) implies x.0 == at(0, 0) && y.0 == at(1, 0) by {
        lemma_aborted_waits(queued, completion_known, x, y);
    }
    assert(plan_edges_logged(d, r)) by {
        reveal(plan_edges_logged);
        assert forall|e1: EventRef, e2: EventRef| !#[trigger] plan_edge(d, r, e1, e2) by {
            if plan_edge(d, r, e1, e2) {
                let q = r.invocations[e2.step as int].plan;
                assert(r.invocations[e2.step as int] == invocation_for(e2.step, cut_args()));
                assert(d.plans[q as int] == lone_plan(q) && contract_of(
                    d,
                    q,
                    0,
                ).events[0].preds.len() == 0);
            }
        }
    }
    reveal(ordered_parts_have_waits);
    reveal(run_fences);
    reveal(submitted_waits);
}

/// The trace's ops alone.
proof fn lemma_aborted_ops(queued: bool, completion_known: bool)
    ensures
        aborted_run(queued, completion_known).trace.ops == if queued {
            seq![queued_op(), host_op(strayed())]
        } else {
            seq![host_op(empty_memory())]
        },
{
    reveal(aborted_run);
}

/// An op whose event has no view and no fact names no byte. `d` and `r` are any.
proof fn lemma_names_none(d: Deployment, r: Run, i: int)
    requires
        ({
            let o = r.trace.ops[i];
            let e = contract_of(d, o.plan, o.unit as int).events[o.local as int];
            e.reads.len() == 0 && e.writes.len() == 0 && e.int_pre.len() == 0 && e.int_post.len()
                == 0
        }),
    ensures
        contract_consults(d, r, i) == ISet::<Addr>::empty(),
{
    let o = r.trace.ops[i];
    let e = contract_of(d, o.plan, o.unit as int).events[o.local as int];
    lemma_no_views(o.event.m0, r.invocations[o.step as int].args, e.reads);
    lemma_no_views(o.event.m0, r.invocations[o.step as int].args, e.writes);
    assert(contract_consults(d, r, i) =~= ISet::<Addr>::empty());
}

/// The contracts of the trace's ops name no byte.
proof fn lemma_aborted_consults(queued: bool, completion_known: bool)
    ensures
        forall|i: int|
            0 <= i < aborted_run(queued, completion_known).trace.ops.len()
                ==> #[trigger] contract_consults(
                aborted_deployment(),
                aborted_run(queued, completion_known),
                i,
            ) == ISet::<Addr>::empty(),
{
    let (d, r) = (aborted_deployment(), aborted_run(queued, completion_known));
    lemma_aborted_plans();
    lemma_aborted_ops(queued, completion_known);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies #[trigger] contract_consults(d, r, i)
        == ISet::<Addr>::empty() by {
        let (o, k) = (
            r.trace.ops[i],
            if queued && i == 0 {
                1nat
            } else {
                2
            },
        );
        assert(o.plan == k && o.unit == 0 && o.local == 0);
        assert(contract_of(d, k, 0) == aborted_contract(k));
        lemma_names_none(d, r, i);
    }
}

/// Where no op's contract names a byte, nothing that was handed over can spoil one. `d` and `r` are
/// any.
proof fn lemma_no_early_part_conflict(d: Deployment, r: Run)
    requires
        forall|i: int|
            0 <= i < r.trace.ops.len() ==> #[trigger] contract_consults(d, r, i) == ISet::<
                Addr,
            >::empty(),
    ensures
        early_parts_apart(d, r),
{
    reveal(early_parts_apart);
}

/// The trace's ops name events of the records.
proof fn lemma_aborted_names(queued: bool, completion_known: bool)
    ensures
        ops_name_events(aborted_run(queued, completion_known)),
{
    reveal(aborted_run);
    reveal(ops_name_events);
}

/// What was handed over and is in no op of the trace keeps off what the contracts of the ops name,
/// which is nothing.
proof fn lemma_aborted_early(queued: bool, completion_known: bool)
    ensures
        ops_name_events(aborted_run(queued, completion_known)) && early_parts_apart(
            aborted_deployment(),
            aborted_run(queued, completion_known),
        ),
{
    lemma_aborted_names(queued, completion_known);
    lemma_aborted_consults(queued, completion_known);
    lemma_no_early_part_conflict(aborted_deployment(), aborted_run(queued, completion_known));
}

/// The host's log has its one unit, whose op is in the trace. No call is an upload, and there is
/// one collective.
proof fn lemma_aborted_host(queued: bool, completion_known: bool)
    ensures
        ({
            let (d, r) = (aborted_deployment(), aborted_run(queued, completion_known));
            &&& uploads_staged(d, r) && slots_kept(d, r) && comm_ordered(d, r)
            &&& host_order_ok(d, r) && host_waits_ran(d, r) && host_parts_logged(d, r)
        }),
{
    lemma_aborted_plans();
    lemma_aborted_run(queued, completion_known);
    lemma_aborted_parts(queued, completion_known);
    reveal(knew_done);
    reveal(host_order_ok);
    reveal(host_waits_ran);
    reveal(host_parts_logged);
    let (d, r) = (aborted_deployment(), aborted_run(queued, completion_known));
    assert(op_ref(r.trace.ops[r.trace.ops.len() - 1]) == at(2, 0) && (queued ==> op_ref(
        r.trace.ops[0],
    ) == at(1, 0)));
    assert forall|e: EventRef| is_event(d, r, e) implies !#[trigger] is_upload(d, r, e) by {
        assert(e == at(e.step, 0));
        assert(event_of(d, r, e) == aborted_contract(e.step).events[0]);
        reveal(is_upload);
    }
    assert(uploads_staged(d, r)) by {
        reveal(uploads_staged);
    }
    assert(slots_kept(d, r)) by {
        reveal(slots_kept);
    }
    assert(host_order_ok(d, r) && host_waits_ran(d, r));
    assert(host_parts_logged(d, r)) by {
        assert forall|i: int, x: DeviceId|
            0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(x)
                && is_host(d.devices, x) implies exists|n: int| #[trigger]
            logged(r.logs, x, n, op_ref(r.trace.ops[i])) by {
            let k = r.trace.ops[i].step;
            assert(op_ref(r.trace.ops[i]) == at(k, 0) && handed(k, x.0) && x == dev(x.0));
            assert(k == 2 && logged(r.logs, dev(0), 0, at(2, 0)));
        }
    }
    assert(comm_ordered(d, r)) by {
        reveal(comm_ordered);
        assert forall|e: EventRef|
            is_event(d, r, e) && #[trigger] comm_of(d, r, e) is Some implies e == at(0, 0) by {
            assert(e == at(e.step, 0));
        }
    }
}

/// The records' arguments fit, in memory that the run was given.
proof fn lemma_aborted_args(queued: bool, completion_known: bool)
    ensures
        invocations_args_ok(aborted_deployment(), aborted_run(queued, completion_known)),
{
    lemma_aborted_plans();
    lemma_aborted_run(queued, completion_known);
    lemma_cut_units();
    let (d, r) = (aborted_deployment(), aborted_run(queued, completion_known));
    lemma_cut_record_args(
        PlanInvocation {
            units: Seq::new(3, |u: int| invocation_for(0, cut_args()).units[0]),
            ..invocation_for(0, cut_args())
        },
    );
    assert(over_cut_frame(d, r));
    lemma_frame_addresses(d, r);
    lemma_frame_given(d, r);
    assert forall|k: int| 0 <= k < r.invocations.len() implies invocation_args_ok(
        d,
        #[trigger] r.invocations[k],
    ) by {
        assert(r.invocations[k] == invocation_for(k as nat, cut_args()) && d.plans[k] == lone_plan(
            k as nat,
        ));
        assert(args_ok(d, k as nat, cut_args()));
        reveal(writes_apart);
        assert forall|b: BufferId, x: Addr| #[trigger]
            buffer_bytes(cut_args(), cut_frame(), b).contains(x) implies b.0 < 2 && x.device == dev(
            b.0 + 1,
        ) by {
            lemma_cut_numbers(b, x);
        }
    }
}

/// So the engine kept every rule of its own, whatever the trace lists and the host was told.
proof fn lemma_aborted_rules(queued: bool, completion_known: bool)
    ensures
        submission_prefix_rules(aborted_deployment(), aborted_run(queued, completion_known)),
        invocations_args_ok(aborted_deployment(), aborted_run(queued, completion_known))
            && seal_physical(aborted_deployment()),
{
    reveal(submission_prefix_rules);
    lemma_aborted_entries(queued, completion_known);
    lemma_aborted_order(queued, completion_known);
    lemma_aborted_early(queued, completion_known);
    lemma_aborted_host(queued, completion_known);
    lemma_aborted_args(queued, completion_known);
    lemma_aborted_seal();
    lemma_aborted_plans();
    lemma_cards_kept(aborted_deployment(), aborted_run(queued, completion_known));
}

// ---------------------------------------------------------------- What the rows say of it
/// Without the kernel in the trace, no op of it waits on a GPU's part, and it has no part on a GPU.
proof fn lemma_only_host_ran(completion_known: bool)
    ensures
        device_respects_waits(aborted_deployment(), aborted_run(false, completion_known)),
        ({
            let (d, r) = (aborted_deployment(), aborted_run(false, completion_known));
            &&& r.trace.ops.len() == 1 && op_ref(r.trace.ops[0]) == at(2, 0)
            &&& forall|x: DeviceId| #[trigger]
                parts(d, r, op_ref(r.trace.ops[0])).contains(x) ==> x == dev(0)
        }),
{
    lemma_aborted_run(false, completion_known);
    lemma_aborted_parts(false, completion_known);
    let (d, r) = (aborted_deployment(), aborted_run(false, completion_known));
    assert(op_ref(r.trace.ops[0]) == at(2, 0));
    assert forall|x: DeviceId| #[trigger] parts(d, r, at(2, 0)).contains(x) implies x == dev(0) by {
        assert(handed(2, x.0) && x == dev(x.0));
    }
    assert forall|a: (EventRef, DeviceId), b: (EventRef, DeviceId)| #[trigger]
        device_order_wait(r.logs, a, b) implies b.0 == at(1, 0) by {
        lemma_aborted_waits(false, completion_known, a, b);
    }
    reveal(device_waits_ran);
}

/// **The run after an abort is accepted**: whole logs, a trace without the all-reduce and without
/// the kernel after it, and the host's work that ran after the abort. All five formulas of
/// assumption `device-runs` hold of it.
proof fn example_run_after_an_abort()
    ensures
        ({
            let (d, r) = (aborted_deployment(), aborted_run(false, false));
            &&& submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
            &&& device_trace_logged(d, r) && device_ran_logged_calls(d, r) && device_respects_waits(
                d,
                r,
            ) && completion_reports_truthful(d, r) && device_trace_wf_ok(d, r)
        }),
{
    lemma_aborted_plans();
    lemma_aborted_rules(false, false);
    lemma_aborted_run(false, false);
    lemma_only_host_ran(false);
    let (d, r) = (aborted_deployment(), aborted_run(false, false));
    let o = r.trace.ops[0];
    assert(r.trace.ops.len() == 1 && op_ref(o) == at(2, 0));
    assert(op_on_host(d, o)) by {
        reveal(op_on_host);
        assert(contract_of(d, o.plan, o.unit as int).events[0].launches[0].device == dev(0));
    }
    assert(device_trace_logged(d, r)) by {
        reveal(device_trace_logged);
        reveal(op_logged);
        assert(logged(r.logs, dev(0), 0, op_ref(o)));
    }
    assert(completion_reports_truthful(d, r)) by {
        reveal(completion_reports_truthful);
        reveal(knew_done);
    }
    assert(device_trace_wf_ok(d, r)) by {
        reveal(back_to_back);
        reveal(unfinished_in_parts);
    }
    assert(device_ran_logged_calls(d, r)) by {
        assert forall|i: int, x: DeviceId|
            0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(
                x,
            ) implies is_host(d.devices, x) by {
            assert(i == 0 && x == dev(0));
        }
    }
}

/// **Refused: the kernel queued behind the aborted all-reduce stands in the trace.** On its stream
/// it starts only after GPU 1's half has finished, and the all-reduce is in no trace, since GPU 2's
/// half never started.
proof fn control_queued_behind_an_abort_in_the_trace()
    ensures
        ({
            let (d, r) = (aborted_deployment(), aborted_run(true, false));
            submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
                && !device_waits_ran(d, r) && !device_respects_waits(d, r)
        }),
{
    lemma_aborted_plans();
    lemma_aborted_rules(true, false);
    lemma_aborted_run(true, false);
    let (d, r) = (aborted_deployment(), aborted_run(true, false));
    reveal(device_waits_ran);
    assert(op_ref(r.trace.ops[0]) == at(1, 0));
    lemma_aborted_waits(true, false, (at(0, 0), dev(1)), (op_ref(r.trace.ops[0]), dev(1)));
    assert(device_order_wait(r.logs, (at(0, 0), dev(1)), (op_ref(r.trace.ops[0]), dev(1))));
}

/// **Refused: a call held a `Done` of that kernel**, as it would if a wait that came back after the
/// flag went up were believed. The kernel is in no trace.
proof fn control_done_after_an_abort()
    ensures
        ({
            let (d, r) = (aborted_deployment(), aborted_run(false, true));
            submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
                && device_respects_waits(d, r) && !completion_reports_truthful(d, r)
        }),
{
    lemma_aborted_plans();
    lemma_aborted_rules(false, true);
    lemma_aborted_run(false, true);
    lemma_only_host_ran(true);
    let (d, r) = (aborted_deployment(), aborted_run(false, true));
    reveal(completion_reports_truthful);
    reveal(knew_done);
    assert(op_ref(r.trace.ops[0]) == at(2, 0) && r.trace.ops.len() == 1);
    assert(knew(r, dev(0), 0, Know::Done(r.sid, 4, at(1, 0), dev(1))));
    assert(knew_done(r, dev(0), 0, at(1, 0), dev(1)));
}

} // verus!
