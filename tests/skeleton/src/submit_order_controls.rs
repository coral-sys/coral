//! One refused run for each rule about order in the submission logs: the order and completeness of
//! the entries, waits that point backward, and the waits the plan's own order asks for.
#[cfg(verus_keep_ghost)]
use crate::control_fixture::*;
#[cfg(verus_keep_ghost)]
use crate::run_prefix_controls::*;
#[cfg(verus_keep_ghost)]
use crate::submit_controls::*;
#[cfg(verus_keep_ghost)]
use crate::vendor_assumption_controls::apart_deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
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
use coral_spec::execution::run::plan_edges::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::meet_proof::lemma_joints_meet;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Order and completeness of the
// logs
/// A log that hands over unit 1 before unit 0 is refused.
proof fn control_log_out_of_order()
    ensures
        !logs_ordered(
            run_of(
                two_logs(
                    seq![
                        op_entry(at(0, 1), 3, ISet::empty(), ISet::empty()),
                        op_entry(at(0, 0), 4, ISet::empty(), ISet::empty()),
                    ],
                    Seq::empty(),
                ),
            ),
        ),
{
    reveal(logs_ordered);
    reveal(entry_has);
    let one = seq![
        op_entry(at(0, 1), 3, ISet::empty(), ISet::empty()),
        op_entry(at(0, 0), 4, ISet::empty(), ISet::empty()),
    ];
    let r = run_of(two_logs(one, Seq::empty()));
    assert(logged(r.logs, dev(1), 0, at(0, 1)) && logged(r.logs, dev(1), 1, at(0, 0)));
}

/// Handing one part over twice is refused.
proof fn control_part_submitted_twice()
    ensures
        !submissions_at_most_once(
            run_of(
                two_logs(
                    seq![
                        op_entry(at(0, 0), 3, ISet::empty(), ISet::empty()),
                        op_entry(at(0, 0), 4, ISet::empty(), ISet::empty()),
                    ],
                    Seq::empty(),
                ),
            ),
        ),
{
    reveal(submissions_at_most_once);
    reveal(entry_has);
    let one = seq![
        op_entry(at(0, 0), 3, ISet::empty(), ISet::empty()),
        op_entry(at(0, 0), 4, ISet::empty(), ISet::empty()),
    ];
    let r = run_of(two_logs(one, Seq::empty()));
    assert(logged(r.logs, dev(1), 0, at(0, 0)) && logged(r.logs, dev(1), 1, at(0, 0)));
}

/// A record whose copy no log holds is not complete.
proof fn control_part_left_out()
    ensures
        !invocations_complete(
            copy_deployment(0, seq![1]),
            copy_run(seq![op_entry(at(0, 0), 3, ISet::empty(), ISet::empty())]),
            1,
        ),
{
    reveal(invocations_complete);
    reveal(entry_has);
    let log = seq![op_entry(at(0, 0), 3, ISet::empty(), ISet::empty())];
    lemma_copy_event(0, seq![1], log, 1);
    let (d, r) = (copy_deployment(0, seq![1]), copy_run(log));
    assert(event_of(d, r, at(1, 0)).launches[0].device == dev(1));
    assert(parts(d, r, at(1, 0)).contains(dev(1)));
    assert(at(1, 0) == EventRef { step: 1int as nat, unit: 0int as nat, local: 0int as nat });
}

/// GPU 1's part of unit 0 waits on the device for GPU 2's part of unit 1, a later event that was
/// handed over first. Its token is good, every wait is backed by one and the logs are in order, so
/// none of those three rules refuses it; `fences_forward` does. Such a wait can hang a device.
proof fn control_backward_wait(d: Deployment)
    ensures
        ({
            let known = only(Know::Submitted(sid(), 3, at(0, 1), dev(2)));
            let one = seq![op_entry(at(0, 0), 4, only(Wait::Device(at(0, 1), dev(2))), known)];
            let r = run_of(
                two_logs(one, seq![op_entry(at(0, 1), 3, ISet::empty(), ISet::empty())]),
            );
            tokens_ok(r) && waits_backed_by_tokens(d, r) && logs_ordered(r) && !fences_forward(r)
                && !submission_prefix_rules(d, r)
        }),
{
    reveal(tokens_ok);
    reveal(waits_backed_by_tokens);
    reveal(logs_ordered);
    reveal(entry_has);
    let k = Know::Submitted(sid(), 3, at(0, 1), dev(2));
    let w = Wait::Device(at(0, 1), dev(2));
    let one = seq![op_entry(at(0, 0), 4, only(w), only(k))];
    let r = run_of(two_logs(one, seq![op_entry(at(0, 1), 3, ISet::empty(), ISet::empty())]));
    assert(entry_known(r.logs[dev(2)][0]) == ISet::<Know>::empty() && entry_waits(r.logs[dev(2)][0])
        == ISet::<Wait>::empty());
    assert(entry_known(r.logs[dev(1)][0]) == only(k) && entry_waits(r.logs[dev(1)][0]) == only(w));
    assert(logged(r.logs, dev(2), 0, at(0, 1)) && logged(r.logs, dev(1), 0, at(0, 0)));
    assert forall|x: DeviceId, n: int, k2: Know| #[trigger] knew(r, x, n, k2) implies x == dev(1)
        && n == 0 && k2 == k by {}
    assert(knew(r, dev(1), 0, k));
    let (a, b) = ((at(0, 1), dev(2)), (at(0, 0), dev(1)));
    assert(device_wait(r.logs, a, b)) by {
        reveal(device_wait);
        assert(logged(r.logs, b.1, 0, b.0));
        assert(only(w).contains(w));
        assert(entry_waits(r.logs[b.1][0]).contains(Wait::Device(a.0, a.1)));
    }
    assert(waits_for(r.logs, a, b)) by {
        reveal(waits_for);
        reveal(wait_kind);
    }
    assert(run_fences(r).contains((at(0, 1), at(0, 0)))) by {
        reveal(run_fences);
        reveal(submitted_waits);
        let p = (a.0, b.0);
        assert(waits_for(r.logs, (p.0, dev(2)), (p.1, dev(1))));
    }
    assert(r.sid == sid() && entry_num(r.logs[dev(2)][0]) == 3 && entry_num(r.logs[dev(1)][0])
        == 4);
    assert forall|x: DeviceId, n: int, k2: Know| #[trigger] knew(r, x, n, k2) implies (match k2 {
        Know::Submitted(s, num, e, y) => s == r.sid && num < entry_num(r.logs[x][n]) && exists|
            n0: int,
        | #[trigger]
            logged(r.logs, y, n0, e) && entry_num(r.logs[y][n0]) == num,
        Know::Done(s, num, e, y) => false,
    }) by {
        assert(k2 == k && x == dev(1) && n == 0);
        match k2 {
            Know::Submitted(s, num, e, y) => {
                assert(y == dev(2) && e == at(0, 1) && num == 3 && s == sid());
                assert(logged(r.logs, y, 0, e) && entry_num(r.logs[y][0]) == num);
            },
            _ => {},
        }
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
        knew(r, x, n, Know::Submitted(s, num, e, y)) && #[trigger] logged(r.logs, y, n0, e2)
            && entry_num(r.logs[y][n0]) == num implies knew(
        r,
        x,
        n,
        Know::Submitted(s, num, e2, y),
    ) by {
        assert(Know::Submitted(s, num, e, y) == k);
        assert(n0 == 0 && e2 == at(0, 1));
    }
    assert(tokens_ok(r));
    assert(waits_backed_by_tokens(d, r));
    assert(logs_ordered(r));
    assert(!fences_forward(r));
    reveal(submission_prefix_rules);
}

// ---------------------------------------------------------------- Order the plan asks for
/// One plan of two units, each a joint event of GPUs 1 and 2 on communicator 0, the first before
/// the second.
pub(crate) open spec fn joint_deployment() -> Deployment {
    Deployment {
        contracts: IMap::new(
            |c: ContractId| c.0 == 0,
            |c: ContractId|
                scratch_kernel(
                    seq![
                        slot_launch(1, seq![0, 1, 2], Some(CommId(0))),
                        slot_launch(2, seq![0, 1, 2], Some(CommId(0))),
                    ],
                ),
        ),
        plans: seq![
            ExecutionPlan {
                units: seq![
                    Unit { contract: ContractId(0), binding: arbitrary(), stream: 0 },
                    Unit { contract: ContractId(0), binding: arbitrary(), stream: 0 },
                ],
                streams: 1,
                sync: only((0, 1)),
                entry: Seq::empty(),
                exit: Seq::empty(),
                frame: copy_frame(),
            },
        ],
        ..copy_deployment(0, seq![1])
    }
}

/// One record of that plan, both of whose events ran, and logs that hold nothing.
pub(crate) open spec fn joint_run() -> Run {
    let ran = |u: nat|
        DeviceOp {
            step: 0,
            plan: 0,
            unit: u,
            local: 0,
            sent: IMap::empty(),
            staged: None,
            event: arbitrary(),
            unfinished: ISet::empty(),
        };
    let unit = UnitEvent {
        args: arbitrary(),
        events: seq![arbitrary()],
        body_values: IMap::empty(),
    };
    Run {
        invocations: seq![PlanInvocation { units: seq![unit, unit], ..copy_invocation() }],
        trace: DeviceTrace { mem0: arbitrary(), ops: seq![ran(0), ran(1)] },
        ..run_of(IMap::empty())
    }
}

/// Empty logs give no part anything to wait for.
pub(crate) proof fn lemma_no_wait(a: (EventRef, DeviceId), b: (EventRef, DeviceId))
    ensures
        !waits_for(IMap::<DeviceId, SubmitLog>::empty(), a, b),
{
    reveal(waits_for);
    reveal(wait_kind);
    reveal(stream_wait);
    reveal(captured_wait);
    reveal(device_wait);
    reveal(host_seen_wait);
}

/// So no part path starts anywhere.
pub(crate) proof fn lemma_no_path(a: (EventRef, DeviceId), b: (EventRef, DeviceId))
    ensures
        !part_path(IMap::<DeviceId, SubmitLog>::empty(), a, b),
{
    let logs = IMap::<DeviceId, SubmitLog>::empty();
    if part_path(logs, a, b) {
        let path = choose|path: Seq<(EventRef, DeviceId)>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == a && path.last() == b && forall|k: int|
                0 <= k < path.len() - 1 ==> #[trigger] part_link(logs, path, k);
        assert(part_link(logs, path, 0));
        lemma_no_wait(path[0], path[1]);
    }
}

/// Two collectives on one communicator, handed to two GPUs on two streams each with no wait between
/// them: the two GPUs could pair them the wrong way round. Refused.
proof fn control_collectives_unordered()
    ensures
        !comm_ordered(joint_deployment(), joint_apart()),
{
    reveal(comm_ordered);
    reveal(entry_has);
    let (d, r) = (joint_deployment(), joint_apart());
    let (e1, e2) = (at(0, 0), at(0, 1));
    assert(d.contracts.contains_key(ContractId(0)));
    assert(is_event(d, r, e1) && is_event(d, r, e2));
    assert(event_of(d, r, e1).launches[0].device == dev(1) && event_of(d, r, e2).launches[0].device
        == dev(1));
    assert(parts(d, r, e1).contains(dev(1)) && parts(d, r, e2).contains(dev(1)));
    assert(e1 != e2);
    assert(logged(r.logs, dev(1), 0, e1) && logged(r.logs, dev(1), 1, e2));
    lemma_part_logged(r.logs, (e1, dev(1)), 0);
    lemma_part_logged(r.logs, (e2, dev(1)), 1);
    assert(comm_of(d, r, e1) == Some(CommId(0)) && comm_of(d, r, e2) == Some(CommId(0)));
    lemma_apart_no_wait();
    lemma_no_path_without_waits(r.logs, (e1, dev(1)), (e2, dev(1)));
    if call_path(r.logs, (e1, dev(1)), (e2, dev(1))) {
        lemma_calls_part_path(r.logs, (e1, dev(1)), (e2, dev(1)));
    }
    assert(!is_host(d.devices, dev(1)));
}

/// On two streams with no wait, no part waits for another.
proof fn lemma_apart_no_wait()
    ensures
        forall|a: (EventRef, DeviceId), b: (EventRef, DeviceId)|
            !#[trigger] waits_for(joint_apart().logs, a, b),
{
    let logs = joint_apart().logs;
    assert forall|a: (EventRef, DeviceId), b: (EventRef, DeviceId)|
        !#[trigger] waits_for(logs, a, b) by {
        reveal(entry_has);
        reveal(waits_for);
        reveal(wait_kind);
        reveal(stream_wait);
        reveal(captured_wait);
        reveal(device_wait);
        reveal(host_seen_wait);
        assert(!stream_wait(logs, a, b) && !captured_wait(logs, a, b) && !device_wait(logs, a, b)
            && !host_seen_wait(logs, a, b));
    }
}

/// `joint_run` with both parts of both events handed over, each GPU's two entries on two streams.
spec fn joint_apart() -> Run {
    let entry = |u: nat|
        Submission::Op {
            at: at(0, u),
            num: 3 + u,
            stream: u,
            sent: Seq::empty(),
            staged: None,
            waits: ISet::empty(),
            known: ISet::empty(),
        };
    Run { logs: two_logs(seq![entry(0), entry(1)], seq![entry(0), entry(1)]), ..joint_run() }
}

/// A part whose log has an entry for it was handed over.
pub(crate) proof fn lemma_part_logged(
    logs: IMap<DeviceId, SubmitLog>,
    p: (EventRef, DeviceId),
    n: int,
)
    requires
        logged(logs, p.1, n, p.0),
    ensures
        part_logged(logs, p),
{
    reveal(part_logged);
}

/// Logs without a wait have no path of parts.
pub(crate) proof fn lemma_no_path_without_waits(
    logs: IMap<DeviceId, SubmitLog>,
    a: (EventRef, DeviceId),
    b: (EventRef, DeviceId),
)
    requires
        forall|x: (EventRef, DeviceId), y: (EventRef, DeviceId)| !#[trigger] waits_for(logs, x, y),
    ensures
        !part_path(logs, a, b),
{
    if part_path(logs, a, b) {
        let path = choose|path: Seq<(EventRef, DeviceId)>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == a && path.last() == b && forall|k: int|
                0 <= k < path.len() - 1 ==> #[trigger] part_link(logs, path, k);
        assert(part_link(logs, path, 0));
    }
}

/// Unit 0 before unit 1 is an edge of the plan: a sync edge between two events that meet.
proof fn lemma_joint_edge(r: Run)
    requires
        r.invocations == joint_run().invocations,
    ensures
        plan_edge(joint_deployment(), r, at(0, 0), at(0, 1)),
{
    let d = joint_deployment();
    assert(d.contracts.contains_key(ContractId(0)));
    assert(d.plans[0].sync.contains((0, 1)));
    assert(r.invocations[0].units[0].events.len() == 1 && r.invocations[0].units[1].events.len()
        == 1);
    let (e0, e1) = (contract_of(d, 0, 0).events[0], contract_of(d, 0, 1).events[0]);
    assert(events_meet(d.plans[0].frame, e0, e1)) by {
        reveal(share_card);
        assert(e0.launches[0].device == DeviceId(1) && e1.launches[0].device == DeviceId(1));
        assert(launched_on(e0, DeviceId(1)) && may_touch(e1, DeviceId(1)));
        lemma_joints_meet(d.plans[0].frame, e0, e1);
    }
}

/// A plan edge that no submitted wait covers is refused, once the later event is handed over on
/// every device. In a deployment made from plan data, two units on one plan stream have such an
/// edge (`direct`, in the plan's `data.rs`), so a fill and its upload on one plan stream, the
/// upload waiting for nothing, are refused here. `submitted_launches_ok` does not compare an
/// entry's stream with its unit's.
proof fn control_plan_edge_not_waited()
    ensures
        !plan_edges_logged(joint_deployment(), joint_apart()),
        !waits_cover_hb(joint_deployment(), joint_apart()),
{
    reveal(plan_edges_logged);
    let (d, r) = (joint_deployment(), joint_apart());
    let (e1, e2) = (at(0, 0), at(0, 1));
    lemma_joint_edge(r);
    assert(fully_logged(d, r, e2)) by {
        reveal(fully_logged);
        reveal(entry_has);
        assert(d.contracts.contains_key(ContractId(0)));
        assert forall|x: DeviceId| #[trigger] parts(d, r, e2).contains(x) implies exists|n: int|
         #[trigger]
            logged(r.logs, x, n, e2) by {
            assert(x == dev(1) || x == dev(2));
            assert(logged(r.logs, x, 1, e2));
        }
    }
    lemma_apart_no_wait();
    if fence_chain(run_fences(r), e1, e2) {
        reveal(fence_chain);
        reveal(run_fences);
        reveal(submitted_waits);
        let f = run_fences(r);
        let p = choose|p: Seq<EventRef>|
            #![trigger p.len(), p[0]]
            p.len() >= 2 && p[0] == e1 && p.last() == e2 && forall|k: int|
                0 <= k < p.len() - 1 ==> #[trigger] f.contains((p[k], p[k + 1]));
        let k0 = 0int;
        let (a, b) = (p[k0], p[k0 + 1]);
        assert(f.contains((a, b)));
        let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger] waits_for(r.logs, (a, x), (b, y));
        assert(!waits_for(r.logs, (a, x), (b, y)));
    }
}

/// `joint_run` with both parts of both events handed over. GPU 1 has them on one stream; GPU 2 has
/// unit 1 on stream `s`.
pub(crate) open spec fn joint_logged(s: nat) -> Run {
    let entry = |u: nat, stream: nat|
        Submission::Op {
            at: at(0, u),
            num: 3 + u,
            stream,
            sent: Seq::empty(),
            staged: None,
            waits: ISet::empty(),
            known: ISet::empty(),
        };
    Run {
        logs: two_logs(seq![entry(0, 0), entry(1, 0)], seq![entry(0, 0), entry(1, s)]),
        ..joint_run()
    }
}

/// Two entries of one log on one stream make the later part wait for the earlier one.
pub(crate) proof fn lemma_same_stream(
    logs: IMap<DeviceId, SubmitLog>,
    a: (EventRef, DeviceId),
    b: (EventRef, DeviceId),
    n1: int,
    n2: int,
)
    requires
        a.1 == b.1,
        n1 < n2,
        logged(logs, a.1, n1, a.0),
        logged(logs, b.1, n2, b.0),
        entry_stream(logs[a.1][n1]) == entry_stream(logs[a.1][n2]),
    ensures
        waits_for(logs, a, b),
{
    reveal(waits_for);
    reveal(wait_kind);
    reveal(stream_wait);
}

/// Two parts on one GPU need an order.
pub(crate) proof fn lemma_same_gpu(
    d: Deployment,
    r: Run,
    a: (EventRef, DeviceId),
    b: (EventRef, DeviceId),
)
    requires
        a.1 == b.1,
        !is_host(d.devices, a.1),
    ensures
        order_meet(d, r, a, b),
{
    reveal(order_meet);
    assert(touches(d, r, a.0, a.1).contains(a.1) && touches(d, r, b.0, b.1).contains(a.1));
}

/// What the logs of `joint_logged` hold: entry `u` of each GPU's log is unit `u`.
pub(crate) proof fn lemma_joint_logged(s: nat)
    ensures
        forall|x: DeviceId, n: int, e: EventRef| #[trigger]
            logged(joint_logged(s).logs, x, n, e) <==> (x == dev(1) || x == dev(2)) && 0 <= n < 2
                && e == at(0, n as nat),
{
    reveal(entry_has);
}

/// Unit 0 comes before unit 1 on GPU 1's stream. On GPU 2 they are on two streams, so nothing
/// orders them there, and both use its memory. Both parts are in GPU 2's log, so the rule asks for
/// a path, and the order through GPU 1 does not give one: refused.
proof fn control_ordered_on_other_part_only()
    ensures
        !ordered_parts_have_waits(joint_deployment(), joint_logged(1)),
{
    reveal(ordered_parts_have_waits);
    reveal(submitted_waits);
    lemma_joint_logged(1);
    let (d, r) = (joint_deployment(), joint_logged(1));
    let (a, b) = (at(0, 0), at(0, 1));
    assert(logged(r.logs, dev(1), 0, a) && logged(r.logs, dev(1), 1, b));
    assert(entry_stream(r.logs[dev(1)][0]) == Some(0nat) && entry_stream(r.logs[dev(1)][1]) == Some(
        0nat,
    ));
    lemma_same_stream(r.logs, (a, dev(1)), (b, dev(1)), 0, 1);
    assert(op_ref(r.trace.ops[0]) == a && op_ref(r.trace.ops[1]) == b);
    let f = submitted_waits(r.logs);
    assert(f.contains((a, b)));
    assert(hb(d, f, r.trace, 0, 1)) by {
        let path = seq![0int, 1int];
        assert(path.len() == 2 && path[0] == 0 && path.last() == 1);
        assert(hb_edge(d, f, r.trace.ops[path[0]], r.trace.ops[path[1]]));
    }
    assert(d.contracts.contains_key(ContractId(0)));
    assert(event_of(d, r, a).launches[1].device == dev(2) && event_of(d, r, b).launches[1].device
        == dev(2));
    assert(parts(d, r, a).contains(dev(2)) && parts(d, r, b).contains(dev(2)));
    assert(!is_host(d.devices, dev(2)));
    lemma_same_gpu(d, r, (a, dev(2)), (b, dev(2)));
    assert(logged(r.logs, dev(2), 0, a) && logged(r.logs, dev(2), 1, b));
    lemma_part_logged(r.logs, (a, dev(2)), 0);
    lemma_part_logged(r.logs, (b, dev(2)), 1);
    lemma_joint_no_path();
}

/// One record of `cut_deployment` when the submission of its first all-reduce failed before GPU 2
/// got its part: GPU 1 has both all-reduces on one stream, GPU 2 has the second only. Both are in
/// the trace.
spec fn first_half_handed(event: EventExecution) -> Run {
    let unit = UnitEvent { args: cut_args(), events: seq![event], body_values: IMap::empty() };
    let entry = |u: nat, num: nat| op_entry(at(0, u), num, ISet::empty(), ISet::empty());
    Run {
        invocations: seq![
            PlanInvocation { args: cut_args(), units: seq![unit, unit, unit], ..copy_invocation() },
        ],
        trace: DeviceTrace { mem0: event.m0, ops: seq![ran(0, event), ran(2, event)] },
        ..run_of(two_logs(seq![entry(0, 3), entry(2, 5)], seq![entry(2, 5)]))
    }
}

/// What its logs hold, its one wait, and that happens-before orders the two all-reduces and nothing
/// else.
proof fn lemma_first_half(event: EventExecution)
    ensures
        ({
            let (d, r, a, b) = (cut_deployment(), first_half_handed(event), at(0, 0), at(0, 2));
            &&& forall|x: DeviceId, n: int, e: EventRef| #[trigger]
                logged(r.logs, x, n, e) <==> (x == dev(1) && ((n == 0 && e == a) || (n == 1 && e
                    == b))) || (x == dev(2) && n == 0 && e == b)
            &&& waits_for(r.logs, (a, dev(1)), (b, dev(1)))
            &&& forall|x: (EventRef, DeviceId), y: (EventRef, DeviceId)| #[trigger]
                waits_for(r.logs, x, y) ==> x == (a, dev(1)) && y == (b, dev(1))
            &&& event_of(d, r, a).launches == cut_launches(0) && event_of(d, r, b).launches
                == cut_launches(2)
            &&& forall|i: int, i2: int| #[trigger]
                hb(d, submitted_waits(r.logs), r.trace, i, i2) <==> i == 0 && i2 == 1
        }),
{
    let (d, r) = (cut_deployment(), first_half_handed(event));
    let (a, b) = (at(0, 0), at(0, 2));
    let f = submitted_waits(r.logs);
    lemma_cut_units();
    assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) <==> (x == dev(1) && ((n == 0 && e == a) || (n == 1 && e == b)))
            || (x == dev(2) && n == 0 && e == b) by {
        reveal(entry_has);
    }
    assert(logged(r.logs, dev(1), 0, a) && logged(r.logs, dev(1), 1, b));
    lemma_same_stream(r.logs, (a, dev(1)), (b, dev(1)), 0, 1);
    assert forall|x: (EventRef, DeviceId), y: (EventRef, DeviceId)| #[trigger]
        waits_for(r.logs, x, y) implies x == (a, dev(1)) && y == (b, dev(1)) by {
        reveal(waits_for);
        reveal(wait_kind);
        reveal(stream_wait);
        reveal(captured_wait);
        reveal(device_wait);
        reveal(host_seen_wait);
        assert(!captured_wait(r.logs, x, y) && !device_wait(r.logs, x, y) && !host_seen_wait(
            r.logs,
            x,
            y,
        ));
    }
    assert(contract_of(d, 0, 0) == cut_contract(0) && contract_of(d, 0, 2) == cut_contract(2));
    assert(op_ref(r.trace.ops[0]) == a && op_ref(r.trace.ops[1]) == b);
    assert forall|e1: EventRef, e2: EventRef| #[trigger]
        f.contains((e1, e2)) <==> e1 == a && e2 == b by {
        reveal(submitted_waits);
        let p = (e1, e2);
        if f.contains(p) {
            let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger]
                waits_for(r.logs, (p.0, x), (p.1, y));
            assert((p.0, x) == (a, dev(1)) && (p.1, y) == (b, dev(1)));
        }
        if p == (a, b) {
            assert(waits_for(r.logs, (p.0, dev(1)), (p.1, dev(1))));
        }
    }
    assert forall|i: int, i2: int| 0 <= i < 2 && 0 <= i2 < 2 implies (hb_edge(
        d,
        f,
        #[trigger] r.trace.ops[i],
        #[trigger] r.trace.ops[i2],
    ) <==> i == 0 && i2 == 1) by {
        assert(contract_of(d, 0, r.trace.ops[i].unit as int).events[0].preds.len() == 0);
    }
    lemma_two_op_hb(d, f, r.trace);
}

/// When the one direct edge of a trace of two ops leads from the first to the second,
/// happens-before is that edge.
pub(crate) proof fn lemma_two_op_hb(d: Deployment, f: Fences, t: DeviceTrace)
    requires
        t.ops.len() == 2,
        forall|i: int, i2: int|
            0 <= i < 2 && 0 <= i2 < 2 ==> (hb_edge(d, f, #[trigger] t.ops[i], #[trigger] t.ops[i2])
                <==> i == 0 && i2 == 1),
    ensures
        forall|i: int, i2: int| #[trigger] hb(d, f, t, i, i2) <==> i == 0 && i2 == 1,
{
    assert(hb(d, f, t, 0, 1)) by {
        let path = seq![0int, 1int];
        assert(path.len() == 2 && path[0] == 0 && path.last() == 1);
        assert(hb_edge(d, f, t.ops[path[0]], t.ops[path[1]]));
    }
    assert forall|i: int, i2: int| #[trigger] hb(d, f, t, i, i2) implies i == 0 && i2 == 1 by {
        let path = choose|path: Seq<int>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
                0 <= k < path.len() ==> 0 <= #[trigger] path[k] < t.ops.len()) && (forall|k: int|
                #![trigger path[k]]
                0 <= k < path.len() - 1 ==> hb_edge(d, f, t.ops[path[k]], t.ops[path[k + 1]]));
        assert(hb_edge(d, f, t.ops[path[0]], t.ops[path[1]]));
        if path.len() > 2 {
            assert(hb_edge(d, f, t.ops[path[1]], t.ops[path[2]]));
        }
    }
}

/// **A collective handed to GPU 1 only needs no wait on GPU 2.** The first all-reduce comes before
/// the second, through GPU 1. Its part on GPU 2 was never handed over, so the rule asks nothing of
/// that part: accepted. A rule that asked it of every part, handed over or not, would refuse this
/// run: the other lines are its condition without its conclusion.
proof fn control_part_never_handed_over(event: EventExecution)
    ensures
        ({
            let (d, r, a, b) = (
                cut_deployment(),
                first_half_handed(event),
                (at(0, 0), dev(2)),
                (at(0, 2), dev(2)),
            );
            &&& ordered_parts_have_waits(d, r)
            &&& !part_logged(r.logs, a) && part_logged(r.logs, b)
            &&& hb(d, submitted_waits(r.logs), r.trace, 0, 1) && op_ref(r.trace.ops[0]) == a.0
                && op_ref(r.trace.ops[1]) == b.0
            &&& parts(d, r, a.0).contains(a.1) && parts(d, r, b.0).contains(b.1) && order_meet(
                d,
                r,
                a,
                b,
            )
            &&& !part_path(r.logs, a, b)
        }),
{
    let (d, r) = (cut_deployment(), first_half_handed(event));
    let (a, b): ((EventRef, DeviceId), (EventRef, DeviceId)) = (
        (at(0, 0), dev(2)),
        (at(0, 2), dev(2)),
    );
    let (a1, b1): ((EventRef, DeviceId), (EventRef, DeviceId)) = (
        (at(0, 0), dev(1)),
        (at(0, 2), dev(1)),
    );
    lemma_first_half(event);
    lemma_one_step(r.logs, a1, b1);
    assert(op_ref(r.trace.ops[0]) == a.0 && op_ref(r.trace.ops[1]) == b.0);
    assert(logged(r.logs, b.1, 0, b.0));
    lemma_part_logged(r.logs, b, 0);
    assert forall|x: DeviceId| #[trigger] part_logged(r.logs, (a.0, x)) implies x == dev(1) by {
        reveal(part_logged);
        let p = (a.0, x);
        let n = choose|n: int| #[trigger] logged(r.logs, p.1, n, p.0);
    }
    let (la, lb) = (event_of(d, r, a.0).launches, event_of(d, r, b.0).launches);
    assert(la.len() == 2 && la[1].device == dev(2) && lb.len() == 2 && lb[1].device == dev(2));
    assert(la[0].peer is None && la[1].peer is None && lb[0].peer is None && lb[1].peer is None);
    lemma_same_gpu(d, r, a, b);
    assert forall|x: DeviceId, y: DeviceId| #[trigger]
        order_meet(d, r, (a.0, x), (b.0, y)) implies x == y by {
        lemma_cut_order_meet(r, (a.0, x), (b.0, y));
        assert(touches(d, r, a.0, x) =~= only(x));
        assert(touches(d, r, b.0, y) =~= only(y));
    }
    assert(ordered_parts_have_waits(d, r)) by {
        reveal(ordered_parts_have_waits);
    }
    if part_path(r.logs, a, b) {
        let path = choose|path: Seq<(EventRef, DeviceId)>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == a && path.last() == b && forall|k: int|
                0 <= k < path.len() - 1 ==> #[trigger] part_link(r.logs, path, k);
        assert(part_link(r.logs, path, 0));
        assert(waits_for(r.logs, path[0], path[1]));
    }
}

/// No path leaves unit 0's part on GPU 2.
pub(crate) proof fn lemma_joint_no_path()
    ensures
        !part_path(joint_logged(1).logs, (at(0, 0), dev(2)), (at(0, 1), dev(2))),
{
    reveal(waits_for);
    reveal(wait_kind);
    reveal(stream_wait);
    reveal(captured_wait);
    reveal(device_wait);
    reveal(host_seen_wait);
    lemma_joint_logged(1);
    let logs = joint_logged(1).logs;
    let (a, b) = ((at(0, 0), dev(2)), (at(0, 1), dev(2)));
    if part_path(logs, a, b) {
        let path = choose|path: Seq<(EventRef, DeviceId)>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == a && path.last() == b && forall|k: int|
                0 <= k < path.len() - 1 ==> #[trigger] part_link(logs, path, k);
        assert(part_link(logs, path, 0));
        let c = path[1];
        assert(!stream_wait(logs, a, c)) by {
            if stream_wait(logs, a, c) {
                let (n1, n2) = choose|n1: int, n2: int|
                    n1 < n2 && #[trigger] logged(logs, a.1, n1, a.0) && #[trigger] logged(
                        logs,
                        c.1,
                        n2,
                        c.0,
                    ) && entry_stream(logs[a.1][n1]) == entry_stream(logs[a.1][n2]);
                assert(n1 == 0 && n2 == 1);
            }
        }
        assert(!captured_wait(logs, a, c));
        assert(!device_wait(logs, a, c));
        assert(!host_seen_wait(logs, a, c));
    }
}

/// With unit 1 on GPU 2's first stream too, the missing path is there.
proof fn example_ordered_on_both_parts()
    ensures
        part_path(joint_logged(0).logs, (at(0, 0), dev(2)), (at(0, 1), dev(2))),
{
    lemma_joint_logged(0);
    let logs = joint_logged(0).logs;
    let path = seq![(at(0, 0), dev(2)), (at(0, 1), dev(2))];
    assert(logged(logs, dev(2), 0, at(0, 0)) && logged(logs, dev(2), 1, at(0, 1)));
    assert(entry_stream(logs[dev(2)][0]) == Some(0nat) && entry_stream(logs[dev(2)][1]) == Some(
        0nat,
    ));
    lemma_same_stream(logs, path[0], path[1], 0, 1);
    assert(path.len() == 2 && path[0] == (at(0, 0), dev(2)) && path.last() == (at(0, 1), dev(2)));
    assert forall|k: int| 0 <= k < path.len() - 1 implies #[trigger] part_link(logs, path, k) by {
        assert(k == 0);
    }
}

// ---------------------------------------------------------------- A part waited on ran
/// GPU 1's log holds unit 0 then unit 1 on one stream, and only unit 1's op is in the trace:
/// `device_waits_ran` refuses it (the stream lets unit 1 start only once unit 0 has finished, so
/// unit 0 is in the trace before it).
proof fn control_stream_second_without_first()
    ensures
        !device_waits_ran(
            joint_deployment(),
            Run {
                logs: two_logs(
                    seq![
                        op_entry(at(0, 0), 3, ISet::empty(), ISet::empty()),
                        op_entry(at(0, 1), 4, ISet::empty(), ISet::empty()),
                    ],
                    Seq::empty(),
                ),
                trace: DeviceTrace { mem0: arbitrary(), ops: seq![joint_run().trace.ops[1]] },
                ..joint_run()
            },
        ),
{
    reveal(device_waits_ran);
    reveal(stream_wait);
    reveal(entry_has);
    let d = joint_deployment();
    let one = seq![
        op_entry(at(0, 0), 3, ISet::empty(), ISet::empty()),
        op_entry(at(0, 1), 4, ISet::empty(), ISet::empty()),
    ];
    let r = Run {
        logs: two_logs(one, Seq::empty()),
        trace: DeviceTrace { mem0: arbitrary(), ops: seq![joint_run().trace.ops[1]] },
        ..joint_run()
    };
    assert(op_ref(r.trace.ops[0]) == at(0, 1));
    assert(logged(r.logs, dev(1), 0, at(0, 0)) && logged(r.logs, dev(1), 1, at(0, 1)));
    let (a, b) = ((at(0, 0), dev(1)), (at(0, 1), dev(1)));
    assert(stream_wait(r.logs, a, b)) by {
        assert(logged(r.logs, a.1, 0, a.0) && logged(r.logs, b.1, 1, b.0));
        assert(entry_stream(r.logs[a.1][0]) == entry_stream(r.logs[a.1][1]));
    }
    assert(device_order_wait(r.logs, (at(0, 0), dev(1)), (op_ref(r.trace.ops[0]), dev(1))));
    assert(!is_host(d.devices, dev(1)));
}

/// Unit 1 of a two-unit plan is host work (`apart_deployment(0)`) and its op is in the trace; unit
/// 0, on GPU 1, was never handed over. The host's log holds `entries`.
spec fn host_ran(entries: SubmitLog) -> Run {
    Run {
        logs: IMap::empty().insert(dev(0), entries),
        trace: DeviceTrace { mem0: arbitrary(), ops: seq![joint_run().trace.ops[1]] },
        ..joint_run()
    }
}

/// **A record that failed halfway keeps both facts about host work**: the host unit ran and is
/// logged, and the record's GPU call was never made. Had the host's log not named the work that
/// ran, `host_parts_logged` would refuse the run.
proof fn control_host_work_not_logged(logged_too: bool)
    ensures
        ({
            let entries = if logged_too {
                seq![op_entry(at(0, 1), 3, ISet::empty(), ISet::empty())]
            } else {
                Seq::empty()
            };
            let (d, r) = (apart_deployment(0), host_ran(entries));
            host_waits_ran(d, r) && (host_parts_logged(d, r) <==> logged_too)
        }),
{
    reveal(host_waits_ran);
    reveal(host_parts_logged);
    reveal(entry_has);
    let entries = if logged_too {
        seq![op_entry(at(0, 1), 3, ISet::empty(), ISet::empty())]
    } else {
        Seq::empty()
    };
    let (d, r) = (apart_deployment(0), host_ran(entries));
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1)));
    let e = at(0, 1);
    assert(op_ref(r.trace.ops[0]) == e);
    assert(event_of(d, r, e).launches == seq![ex_launch(0, None)]);
    assert(event_of(d, r, e).launches[0].device == dev(0));
    assert(parts(d, r, op_ref(r.trace.ops[0])).contains(dev(0)) && is_host(d.devices, dev(0)));
    if logged_too {
        assert(logged(r.logs, dev(0), 0, e));
    }
}

/// The host's log holds unit 0 then unit 1, and only unit 1's op is in the trace: `host_waits_ran`
/// refuses it (a host entry is made only after the work before it returned).
proof fn control_host_second_without_first()
    ensures
        !host_waits_ran(
            apart_deployment(0),
            host_ran(
                seq![
                    op_entry(at(0, 0), 3, ISet::empty(), ISet::empty()),
                    op_entry(at(0, 1), 4, ISet::empty(), ISet::empty()),
                ],
            ),
        ),
{
    reveal(host_waits_ran);
    reveal(entry_has);
    let r = host_ran(
        seq![
            op_entry(at(0, 0), 3, ISet::empty(), ISet::empty()),
            op_entry(at(0, 1), 4, ISet::empty(), ISet::empty()),
        ],
    );
    assert(op_ref(r.trace.ops[0]) == at(0, 1));
    assert(logged(r.logs, dev(0), 0, at(0, 0)) && logged(
        r.logs,
        dev(0),
        1,
        op_ref(r.trace.ops[0]),
    ));
    assert(is_host(apart_deployment(0).devices, dev(0)));
}

} // verus!
