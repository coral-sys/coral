//! Refused runs for the rules of the submission record (`coral_spec::execution::run`'s
//! `submission_prefix_rules` and the contract's `event_launches_ok`), beside accepted ones: the
//! smallest log, contract or graph that breaks only that rule.
#[cfg(verus_keep_ghost)]
use crate::control_fixture::{ex_const, ex_contract, ex_launch, ex_linear, ex_table, ex_view};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Logs
/// The first event of unit `unit` of record `step`.
pub(crate) open spec fn at(step: nat, unit: nat) -> EventRef {
    EventRef { step, unit, local: 0 }
}

/// The host is device 0, the GPUs are 1 and 2.
pub(crate) open spec fn dev(n: nat) -> DeviceId {
    DeviceId(n)
}

/// The run's session.
pub(crate) open spec fn sid() -> SessionId {
    7
}

/// An entry for occurrence `e`, numbered `num`, with these waits and tokens.
pub(crate) open spec fn op_entry(
    e: EventRef,
    num: nat,
    waits: ISet<Wait>,
    known: ISet<Know>,
) -> Submission {
    Submission::Op { at: e, num, stream: 0, sent: Seq::empty(), staged: None, waits, known }
}

/// A run with these logs; nothing else of it is known.
pub(crate) open spec fn run_of(logs: IMap<DeviceId, SubmitLog>) -> Run {
    Run { logs, sid: sid(), ..arbitrary() }
}

/// GPU 1's log is `one` and GPU 2's is `two`.
pub(crate) open spec fn two_logs(one: SubmitLog, two: SubmitLog) -> IMap<DeviceId, SubmitLog> {
    IMap::empty().insert(dev(1), one).insert(dev(2), two)
}

/// One set element.
pub(crate) open spec fn only<A>(a: A) -> ISet<A> {
    ISet::empty().insert(a)
}

// ---------------------------------------------------------------- Tokens
/// GPU 2 runs unit 1 after it was told that GPU 1's part of unit 0 is done: accepted.
proof fn example_tokens_ok()
    ensures
        tokens_ok(
            run_of(
                two_logs(
                    seq![op_entry(at(0, 0), 3, ISet::empty(), ISet::empty())],
                    seq![
                        op_entry(
                            at(0, 1),
                            4,
                            ISet::empty(),
                            only(Know::Done(sid(), 3, at(0, 0), dev(1))),
                        ),
                    ],
                ),
            ),
        ),
{
    reveal(tokens_ok);
    reveal(entry_has);
    let one = seq![op_entry(at(0, 0), 3, ISet::empty(), ISet::empty())];
    let two = seq![
        op_entry(at(0, 1), 4, ISet::empty(), only(Know::Done(sid(), 3, at(0, 0), dev(1)))),
    ];
    let r = run_of(two_logs(one, two));
    assert(logged(r.logs, dev(1), 0, at(0, 0)));
    assert forall|x: DeviceId, n: int, k: Know| #[trigger] knew(r, x, n, k) implies x == dev(2) && n
        == 0 && k == Know::Done(sid(), 3, at(0, 0), dev(1)) by {
        if x == dev(1) {
            assert(entry_known(one[0]) == ISet::<Know>::empty());
        }
    }
    assert(r.sid == sid());
    assert forall|x: DeviceId, n: int, k: Know| #[trigger] knew(r, x, n, k) implies (match k {
        Know::Submitted(s, num, e, y) => false,
        Know::Done(s, num, e, y) => s == r.sid && num < entry_num(r.logs[x][n]) && y == dev(1)
            && num == 3 && e == at(0, 0),
    }) by {}
    assert(entry_num(r.logs[dev(1)][0]) == 3);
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
        assert(x == dev(2) && n2 == 0 && e2 == at(0, 1));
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
        assert(y == dev(1) && n0 == 0 && e2 == at(0, 0));
    }
}

/// GPU 1 replays a graph holding units 0 and 1 as its entry 3; GPU 2's call holds `Done` for both:
/// accepted.
proof fn example_token_for_whole_entry()
    ensures
        tokens_ok(
            run_of(
                two_logs(
                    seq![replay_two(3)],
                    seq![op_entry(at(0, 2), 4, ISet::empty(), done_both())],
                ),
            ),
        ),
{
    reveal(tokens_ok);
    reveal(entry_has);
    let (one, two) = (seq![replay_two(3)], seq![op_entry(at(0, 2), 4, ISet::empty(), done_both())]);
    let r = run_of(two_logs(one, two));
    assert(r.logs[dev(1)] == one);
    let l = r.logs[dev(1)][0]->Replay_launches;
    assert(r.logs[dev(1)][0] == replay_two(3));
    assert(l.len() == 2 && l[0].0 == at(0, 0) && l[1].0 == at(0, 1));
    assert(logged(r.logs, dev(1), 0, at(0, 0)) && logged(r.logs, dev(1), 0, at(0, 1)));
    assert forall|x: DeviceId, n: int, k: Know| #[trigger] knew(r, x, n, k) implies x == dev(2) && n
        == 0 && (k == Know::Done(sid(), 3, at(0, 0), dev(1)) || k == Know::Done(
        sid(),
        3,
        at(0, 1),
        dev(1),
    )) by {
        if x == dev(1) {
            assert(entry_known(one[0]) == ISet::<Know>::empty());
        }
    }
    assert(entry_num(r.logs[dev(1)][0]) == 3 && entry_num(r.logs[dev(2)][0]) == 4 && r.sid
        == sid());
    assert forall|x: DeviceId, n: int, k: Know| #[trigger] knew(r, x, n, k) implies (match k {
        Know::Submitted(s, num, e, y) => false,
        Know::Done(s, num, e, y) => s == r.sid && num < entry_num(r.logs[x][n]) && exists|n0: int|
         #[trigger]
            logged(r.logs, y, n0, e) && entry_num(r.logs[y][n0]) == num,
    }) by {
        match k {
            Know::Done(s, num, e, y) => {
                assert(logged(r.logs, y, 0, e) && entry_num(r.logs[y][0]) == num);
            },
            _ => {},
        }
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
        assert(x == dev(2) && n2 == 0 && e2 == at(0, 2));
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
        assert(y == dev(1) && n0 == 0);
        let j = choose|j: int| 0 <= j < l.len() && (#[trigger] l[j]).0 == e2;
        assert(e2 == at(0, 0) || e2 == at(0, 1));
    }
}

/// A token is about a whole entry: GPU 2's call holds `Done` for unit 0 of GPU 1's replay entry 3,
/// not for its unit 1. Refused.
proof fn control_token_for_part_of_entry()
    ensures
        !tokens_ok(
            run_of(
                two_logs(
                    seq![replay_two(3)],
                    seq![
                        op_entry(
                            at(0, 2),
                            4,
                            ISet::empty(),
                            only(Know::Done(sid(), 3, at(0, 0), dev(1))),
                        ),
                    ],
                ),
            ),
        ),
{
    reveal(tokens_ok);
    reveal(entry_has);
    let two = seq![
        op_entry(at(0, 2), 4, ISet::empty(), only(Know::Done(sid(), 3, at(0, 0), dev(1)))),
    ];
    let r = run_of(two_logs(seq![replay_two(3)], two));
    assert(r.logs[dev(1)] == seq![replay_two(3)]);
    let l = r.logs[dev(1)][0]->Replay_launches;
    assert(r.logs[dev(1)][0] == replay_two(3));
    assert(l.len() == 2 && l[1].0 == at(0, 1));
    assert(knew(r, dev(2), 0, Know::Done(sid(), 3, at(0, 0), dev(1))));
    assert(logged(r.logs, dev(1), 0, at(0, 1)) && entry_num(r.logs[dev(1)][0]) == 3);
    assert(!knew(r, dev(2), 0, Know::Done(sid(), 3, at(0, 1), dev(1))));
}

/// One replay of a graph holding units 0 and 1, numbered `num`, with no waits or tokens.
pub(crate) open spec fn replay_two(num: nat) -> Submission {
    Submission::Replay {
        launches: seq![(at(0, 0), 0nat), (at(0, 1), 0nat)],
        num,
        stream: 0,
        graph: 0,
        node_of: seq![0nat, 1nat],
        edges: ISet::empty(),
        waits: ISet::empty(),
        known: ISet::empty(),
    }
}

/// `Done` for both units of GPU 1's entry 3.
pub(crate) open spec fn done_both() -> ISet<Know> {
    only(Know::Done(sid(), 3, at(0, 0), dev(1))).insert(Know::Done(sid(), 3, at(0, 1), dev(1)))
}

/// A call may not hold a token whose number is not below its own entry's: the numbers would order
/// nothing.
proof fn control_token_number_not_smaller()
    ensures
        !tokens_ok(
            run_of(
                two_logs(
                    seq![op_entry(at(0, 0), 4, ISet::empty(), ISet::empty())],
                    seq![
                        op_entry(
                            at(0, 1),
                            4,
                            ISet::empty(),
                            only(Know::Done(sid(), 4, at(0, 0), dev(1))),
                        ),
                    ],
                ),
            ),
        ),
{
    reveal(tokens_ok);
    let one = seq![op_entry(at(0, 0), 4, ISet::empty(), ISet::empty())];
    let two = seq![
        op_entry(at(0, 1), 4, ISet::empty(), only(Know::Done(sid(), 4, at(0, 0), dev(1)))),
    ];
    let r = run_of(two_logs(one, two));
    assert(knew(r, dev(2), 0, Know::Done(sid(), 4, at(0, 0), dev(1))));
}

/// A token of another session is refused.
proof fn control_token_of_another_session()
    ensures
        !tokens_ok(
            run_of(
                two_logs(
                    seq![op_entry(at(0, 0), 3, ISet::empty(), ISet::empty())],
                    seq![
                        op_entry(
                            at(0, 1),
                            4,
                            ISet::empty(),
                            only(Know::Done(8, 3, at(0, 0), dev(1))),
                        ),
                    ],
                ),
            ),
        ),
{
    reveal(tokens_ok);
    let one = seq![op_entry(at(0, 0), 3, ISet::empty(), ISet::empty())];
    let two = seq![op_entry(at(0, 1), 4, ISet::empty(), only(Know::Done(8, 3, at(0, 0), dev(1))))];
    let r = run_of(two_logs(one, two));
    assert(knew(r, dev(2), 0, Know::Done(8, 3, at(0, 0), dev(1))));
}

/// A token about a part that no log holds is refused: GPU 1 was never handed unit 0.
proof fn control_part_never_submitted()
    ensures
        !tokens_ok(
            run_of(
                two_logs(
                    Seq::empty(),
                    seq![
                        op_entry(
                            at(0, 1),
                            4,
                            ISet::empty(),
                            only(Know::Submitted(sid(), 3, at(0, 0), dev(1))),
                        ),
                    ],
                ),
            ),
        ),
{
    reveal(tokens_ok);
    let two = seq![
        op_entry(at(0, 1), 4, ISet::empty(), only(Know::Submitted(sid(), 3, at(0, 0), dev(1)))),
    ];
    let r = run_of(two_logs(Seq::empty(), two));
    assert(knew(r, dev(2), 0, Know::Submitted(sid(), 3, at(0, 0), dev(1))));
    assert(r.logs[dev(1)].len() == 0);
}

/// A call for unit 0 may not hold `Done` for the later unit 1, not even when it waits on nothing.
proof fn control_done_of_later_event()
    ensures
        !tokens_ok(
            run_of(
                two_logs(
                    seq![op_entry(at(0, 1), 3, ISet::empty(), ISet::empty())],
                    seq![
                        op_entry(
                            at(0, 0),
                            4,
                            ISet::empty(),
                            only(Know::Done(sid(), 3, at(0, 1), dev(1))),
                        ),
                    ],
                ),
            ),
        ),
{
    reveal(tokens_ok);
    reveal(entry_has);
    let one = seq![op_entry(at(0, 1), 3, ISet::empty(), ISet::empty())];
    let two = seq![
        op_entry(at(0, 0), 4, ISet::empty(), only(Know::Done(sid(), 3, at(0, 1), dev(1)))),
    ];
    let r = run_of(two_logs(one, two));
    assert(knew(r, dev(2), 0, Know::Done(sid(), 3, at(0, 1), dev(1))));
    assert(logged(r.logs, dev(2), 0, at(0, 0)));
}

// ---------------------------------------------------------------- Waits
/// A device wait whose ticket the call did not hold is refused, for any deployment.
proof fn control_device_wait_without_ticket(d: Deployment)
    ensures
        !waits_backed_by_tokens(
            d,
            run_of(
                two_logs(
                    seq![op_entry(at(0, 0), 3, ISet::empty(), ISet::empty())],
                    seq![
                        op_entry(at(0, 1), 4, only(Wait::Device(at(0, 0), dev(1))), ISet::empty()),
                    ],
                ),
            ),
        ),
{
    reveal(waits_backed_by_tokens);
    let one = seq![op_entry(at(0, 0), 3, ISet::empty(), ISet::empty())];
    let two = seq![op_entry(at(0, 1), 4, only(Wait::Device(at(0, 0), dev(1))), ISet::empty())];
    let r = run_of(two_logs(one, two));
    assert(entry_waits(r.logs[dev(2)][0]).contains(Wait::Device(at(0, 0), dev(1))));
    assert(entry_known(r.logs[dev(2)][0]) == ISet::<Know>::empty());
}

/// Unit 0 is a joint event of GPUs 1 and 2. A call on GPU 2 that waits for GPU 1's part with `Done`
/// for that part only is refused: the other part may still run.
proof fn control_done_of_one_part(d: Deployment, steps: Seq<PlanInvocation>)
    requires
        ({
            let r = Run { invocations: steps, ..run_of(IMap::empty()) };
            parts(d, r, at(0, 0)).contains(dev(1)) && parts(d, r, at(0, 0)).contains(dev(2))
        }),
    ensures
        !waits_backed_by_tokens(
            d,
            Run {
                invocations: steps,
                ..run_of(
                    two_logs(
                        seq![op_entry(at(0, 0), 3, ISet::empty(), ISet::empty())],
                        seq![
                            op_entry(at(0, 0), 3, ISet::empty(), ISet::empty()),
                            op_entry(
                                at(0, 1),
                                4,
                                only(Wait::HostObserved(at(0, 0), dev(1))),
                                only(Know::Done(sid(), 3, at(0, 0), dev(1))),
                            ),
                        ],
                    ),
                )
            },
        ),
{
    reveal(waits_backed_by_tokens);
    reveal(complete);
    reveal(knew_done);
    let one = seq![op_entry(at(0, 0), 3, ISet::empty(), ISet::empty())];
    let known = only(Know::Done(sid(), 3, at(0, 0), dev(1)));
    let two = seq![
        op_entry(at(0, 0), 3, ISet::empty(), ISet::empty()),
        op_entry(at(0, 1), 4, only(Wait::HostObserved(at(0, 0), dev(1))), known),
    ];
    let r = Run { invocations: steps, ..run_of(two_logs(one, two)) };
    let r0 = Run { invocations: steps, ..run_of(IMap::empty()) };
    assert(parts(d, r, at(0, 0)) =~= parts(d, r0, at(0, 0)));
    assert(entry_waits(r.logs[dev(2)][1]).contains(Wait::HostObserved(at(0, 0), dev(1))));
    assert(entry_known(r.logs[dev(2)][1]) == known);
    assert(!knew_done(r, dev(2), 1, at(0, 0), dev(2)));
    assert(!done_at(r, dev(2), 1).contains((sid(), at(0, 0), dev(2))));
}

/// A GPU's upload, unit 1, that waits on the host's table builder, unit 0, without its `Done`:
/// refused.
proof fn control_wait_on_host_without_done(d: Deployment, steps: Seq<PlanInvocation>)
    requires
        parts(d, Run { invocations: steps, ..run_of(IMap::empty()) }, at(0, 0)).contains(dev(0)),
    ensures
        !waits_backed_by_tokens(
            d,
            Run {
                invocations: steps,
                ..run_of(
                    IMap::empty().insert(
                        dev(0),
                        seq![op_entry(at(0, 0), 3, ISet::empty(), ISet::empty())],
                    ).insert(
                        dev(1),
                        seq![
                            op_entry(
                                at(0, 1),
                                4,
                                only(Wait::HostObserved(at(0, 0), dev(0))),
                                ISet::empty(),
                            ),
                        ],
                    ),
                )
            },
        ),
{
    reveal(waits_backed_by_tokens);
    reveal(complete);
    reveal(knew_done);
    let host = seq![op_entry(at(0, 0), 3, ISet::empty(), ISet::empty())];
    let gpu = seq![
        op_entry(at(0, 1), 4, only(Wait::HostObserved(at(0, 0), dev(0))), ISet::empty()),
    ];
    let r = Run {
        invocations: steps,
        ..run_of(IMap::empty().insert(dev(0), host).insert(dev(1), gpu))
    };
    let r0 = Run { invocations: steps, ..run_of(IMap::empty()) };
    assert(parts(d, r, at(0, 0)) =~= parts(d, r0, at(0, 0)));
    assert(entry_waits(r.logs[dev(1)][0]).contains(Wait::HostObserved(at(0, 0), dev(0))));
    assert(entry_known(r.logs[dev(1)][0]) == ISet::<Know>::empty());
    assert(!done_at(r, dev(1), 0).contains((sid(), at(0, 0), dev(0))));
}

/// One plan of two units: unit 0 runs on device `a` and unit 1 on device `b`.
pub(crate) open spec fn pair_deployment(a: nat, b: nat) -> Deployment {
    Deployment {
        contracts: IMap::new(
            |c: ContractId| c.0 < 2,
            |c: ContractId|
                ex_contract(
                    seq![
                        ex_launch(
                            if c.0 == 0 {
                                a
                            } else {
                                b
                            },
                            None,
                        ),
                    ],
                    Seq::empty(),
                    Seq::empty(),
                ),
        ),
        plans: seq![
            ExecutionPlan {
                units: seq![
                    Unit { contract: ContractId(0), binding: arbitrary(), stream: 0 },
                    Unit { contract: ContractId(1), binding: arbitrary(), stream: 0 },
                ],
                streams: 1,
                sync: ISet::empty(),
                entry: Seq::empty(),
                exit: Seq::empty(),
                frame: copy_frame(),
            },
        ],
        ..copy_deployment(0, seq![1])
    }
}

/// One record of that plan. Each device was handed its unit; unit 1's entry waits on `w` and holds
/// the tokens `known`.
pub(crate) open spec fn pair_run(a: nat, b: nat, w: Wait, known: ISet<Know>) -> Run {
    let unit = UnitEvent {
        args: arbitrary(),
        events: seq![arbitrary()],
        body_values: IMap::empty(),
    };
    let logs = IMap::empty().insert(
        dev(a),
        seq![op_entry(at(0, 0), 3, ISet::empty(), ISet::empty())],
    ).insert(dev(b), seq![op_entry(at(0, 1), 4, only(w), known)]);
    Run {
        invocations: seq![PlanInvocation { units: seq![unit, unit], ..copy_invocation() }],
        ..run_of(logs)
    }
}

/// When unit 1 waits for unit 0 on its device, only two things can be wrong: the wait is a device
/// wait on the host, or the host waits on a device. Everything else about the wait is right.
pub(crate) proof fn lemma_pair_waits(a: nat, b: nat, w: Wait)
    requires
        a < 2,
        b < 2,
        a != b,
        wait_ref(w) == at(0, 0),
        wait_dev(w) == dev(a),
    ensures
        waits_named(pair_deployment(a, b), pair_run(a, b, w, ISet::empty())) <==> ((w is Device
            ==> a != 0) && (b == 0 ==> w is HostObserved)),
{
    reveal(waits_named);
    reveal(entry_has);
    let (d, r) = (pair_deployment(a, b), pair_run(a, b, w, ISet::empty()));
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1)));
    assert(is_event(d, r, at(0, 0)));
    assert(event_of(d, r, at(0, 0)).launches[0].device == dev(a));
    assert(parts(d, r, at(0, 0)).contains(dev(a)));
    assert(logged(r.logs, dev(a), 0, at(0, 0)));
    assert(entry_waits(r.logs[dev(b)][0]).contains(w));
    assert(entry_waits(r.logs[dev(a)][0]) == ISet::<Wait>::empty());
    assert(is_host(d.devices, dev(0)) && !is_host(d.devices, dev(1)));
    assert forall|x: DeviceId, n: int, w2: Wait|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() && #[trigger] entry_waits(
            r.logs[x][n],
        ).contains(w2) implies x == dev(b) && w2 == w by {}
}

/// Unit 0 is host work and unit 1 a kernel. The kernel's entry may wait for the host's observation
/// of unit 0, and may not name it in a device wait: host work has no ticket.
proof fn control_device_wait_names_host()
    ensures
        waits_named(
            pair_deployment(0, 1),
            pair_run(0, 1, Wait::HostObserved(at(0, 0), dev(0)), ISet::empty()),
        ),
        !waits_named(
            pair_deployment(0, 1),
            pair_run(0, 1, Wait::Device(at(0, 0), dev(0)), ISet::empty()),
        ),
{
    lemma_pair_waits(0, 1, Wait::HostObserved(at(0, 0), dev(0)));
    lemma_pair_waits(0, 1, Wait::Device(at(0, 0), dev(0)));
}

/// Unit 0 is a kernel and unit 1 host work. The host may wait for its own observation of unit 0,
/// and may not wait on the device: nothing holds our own thread back but what it was told is done.
proof fn control_host_entry_waits_on_device()
    ensures
        waits_named(
            pair_deployment(1, 0),
            pair_run(1, 0, Wait::HostObserved(at(0, 0), dev(1)), ISet::empty()),
        ),
        !waits_named(
            pair_deployment(1, 0),
            pair_run(1, 0, Wait::Device(at(0, 0), dev(1)), ISet::empty()),
        ),
{
    lemma_pair_waits(1, 0, Wait::HostObserved(at(0, 0), dev(1)));
    lemma_pair_waits(1, 0, Wait::Device(at(0, 0), dev(1)));
}

/// The host's note that it saw unit 0 complete, before GPU 2 is handed unit 1, needs `Done` for
/// every part of unit 0.
proof fn control_saw_without_done(d: Deployment)
    ensures
        !waits_backed_by_tokens(
            d,
            run_of(
                two_logs(
                    seq![op_entry(at(0, 0), 3, ISet::empty(), ISet::empty())],
                    seq![
                        Submission::Saw { refs: only(at(0, 0)), num: 4, known: ISet::empty() },
                        op_entry(at(0, 1), 5, ISet::empty(), ISet::empty()),
                    ],
                ),
            ),
        ),
{
    reveal(waits_backed_by_tokens);
    reveal(complete);
    reveal(knew_done);
    let one = seq![op_entry(at(0, 0), 3, ISet::empty(), ISet::empty())];
    let two = seq![
        Submission::Saw { refs: only(at(0, 0)), num: 4, known: ISet::empty() },
        op_entry(at(0, 1), 5, ISet::empty(), ISet::empty()),
    ];
    let r = run_of(two_logs(one, two));
    assert(entry_saw(r.logs[dev(2)][0]).contains(at(0, 0)));
    assert(entry_known(r.logs[dev(2)][0]) == ISet::<Know>::empty());
    if complete(d, r, r.sid, done_at(r, dev(2), 0), at(0, 0)) {
        let x = event_of(d, r, at(0, 0)).launches[0].device;
        assert(parts(d, r, at(0, 0)).contains(x));
        assert(done_at(r, dev(2), 0).contains((r.sid, at(0, 0), x)));
    }
}

/// The host may not note an occurrence that no log holds.
proof fn control_saw_never_submitted()
    ensures
        !logs_ordered(
            run_of(
                two_logs(
                    seq![Submission::Saw { refs: only(at(0, 0)), num: 4, known: ISet::empty() }],
                    Seq::empty(),
                ),
            ),
        ),
{
    reveal(logs_ordered);
    reveal(entry_has);
    let one = seq![Submission::Saw { refs: only(at(0, 0)), num: 4, known: ISet::empty() }];
    let r = run_of(two_logs(one, Seq::empty()));
    assert(entry_saw(r.logs[dev(1)][0]).contains(at(0, 0)));
    assert forall|x: DeviceId, n: int| !#[trigger] logged(r.logs, x, n, at(0, 0)) by {}
}

// ---------------------------------------------------------------- Host work
/// Unit `u` of record 0 as the trace ran it.
pub(crate) open spec fn ran(u: nat, event: EventExecution) -> DeviceOp {
    DeviceOp {
        step: 0,
        plan: 0,
        unit: u,
        local: 0,
        sent: IMap::empty(),
        staged: None,
        event,
        unfinished: ISet::empty(),
    }
}

/// The host's log holds unit 0 and then unit 1; a trace that ran them the other way round is
/// refused.
proof fn control_host_log_out_of_order(
    d: Deployment,
    m0: Mem,
    e0: EventExecution,
    e1: EventExecution,
)
    requires
        d.devices == ex_table(),
    ensures
        ({
            let log = seq![
                op_entry(at(0, 0), 3, ISet::empty(), ISet::empty()),
                op_entry(at(0, 1), 4, ISet::empty(), ISet::empty()),
            ];
            !host_order_ok(
                d,
                Run {
                    trace: DeviceTrace { mem0: m0, ops: seq![ran(1, e1), ran(0, e0)] },
                    ..run_of(IMap::empty().insert(dev(0), log))
                },
            )
        }),
{
    reveal(host_order_ok);
    reveal(entry_has);
    let log = seq![
        op_entry(at(0, 0), 3, ISet::empty(), ISet::empty()),
        op_entry(at(0, 1), 4, ISet::empty(), ISet::empty()),
    ];
    let r = Run {
        trace: DeviceTrace { mem0: m0, ops: seq![ran(1, e1), ran(0, e0)] },
        ..run_of(IMap::empty().insert(dev(0), log))
    };
    assert(is_host(d.devices, dev(0)));
    assert(logged(r.logs, dev(0), 0, op_ref(r.trace.ops[1])) && logged(
        r.logs,
        dev(0),
        1,
        op_ref(r.trace.ops[0]),
    ));
}

/// The run of `pair_run` whose unit 1 holds `Done` for unit 0, and whose trace ran unit `first`
/// first.
pub(crate) open spec fn pair_traced(
    a: nat,
    b: nat,
    first: nat,
    m0: Mem,
    e0: EventExecution,
    e1: EventExecution,
) -> Run {
    let ops = if first == 0 {
        seq![ran(0, e0), ran(1, e1)]
    } else {
        seq![ran(1, e1), ran(0, e0)]
    };
    let known = only(Know::Done(sid(), 3, at(0, 0), dev(a)));
    Run {
        trace: DeviceTrace { mem0: m0, ops },
        ..pair_run(a, b, Wait::HostObserved(at(0, 0), dev(a)), known)
    }
}

/// Unit 0 is host work, and unit 1 was handed to a GPU with the host's own `Done` for it: only the
/// trace that ran unit 0 first is accepted. (A `Done` for a device's part, in a host entry too, is
/// `completion_reports_truthful`'s.)
proof fn control_host_done_too_early(first: nat, m0: Mem, e0: EventExecution, e1: EventExecution)
    requires
        first < 2,
    ensures
        host_order_ok(pair_deployment(0, 1), pair_traced(0, 1, first, m0, e0, e1)) <==> first == 0,
{
    reveal(host_order_ok);
    reveal(entry_has);
    reveal(knew_done);
    reveal(complete);
    let (d, r) = (pair_deployment(0, 1), pair_traced(0, 1, first, m0, e0, e1));
    let k = Know::Done(sid(), 3, at(0, 0), dev(0));
    assert(is_host(d.devices, dev(0)) && !is_host(d.devices, dev(1)));
    assert(r.logs[dev(0)] == seq![op_entry(at(0, 0), 3, ISet::empty(), ISet::empty())]);
    assert(entry_known(r.logs[dev(0)][0]) == ISet::<Know>::empty());
    assert(entry_known(r.logs[dev(1)][0]) == only(k));
    assert forall|x: DeviceId, n: int, k2: Know| #[trigger] knew(r, x, n, k2) implies x == dev(1)
        && n == 0 && k2 == k by {}
    if first == 0 {
        assert(op_ref(r.trace.ops[0]) == at(0, 0) && op_ref(r.trace.ops[1]) == at(0, 1));
    } else {
        assert(d.contracts.contains_key(ContractId(0)));
        assert(is_event(d, r, at(0, 0)));
        assert(event_of(d, r, at(0, 0)).launches == seq![ex_launch(0, None)]);
        assert(knew(r, dev(1), 0, k));
        assert(knew_done(r, dev(1), 0, at(0, 0), dev(0)));
        assert(complete(d, r, r.sid, done_at(r, dev(1), 0), at(0, 0)));
        assert(op_ref(r.trace.ops[1]) == at(0, 0) && op_ref(r.trace.ops[0]) == at(0, 1));
        assert(logged(r.logs, dev(1), 0, op_ref(r.trace.ops[0])));
    }
}

/// Host work that changes a byte outside its stores is refused by `host_back_to_back`.
/// `host_order_ok`, which is about the order of host work, does not speak of memory.
proof fn control_host_writes_outside(d: Deployment, m0: Mem, e0: EventExecution)
    requires
        op_on_host(d, ran(0, e0)),
        !same_outside(e0.m0, e0.m1, e0.stores),
    ensures
        !host_back_to_back(
            d,
            Run { trace: DeviceTrace { mem0: m0, ops: seq![ran(0, e0)] }, ..run_of(IMap::empty()) },
        ),
{
    reveal(host_back_to_back);
    let r = Run { trace: DeviceTrace { mem0: m0, ops: seq![ran(0, e0)] }, ..run_of(IMap::empty()) };
    assert(op_on_host(d, r.trace.ops[0]));
}

// ---------------------------------------------------------------- Launch words
/// Eight buffers of four bytes, each in its own allocation: 0 to 3 on device 1 and 4 to 7 on
/// device 2.
pub(crate) open spec fn slot_frame() -> ArgFrame {
    ArgFrame {
        params: IMap::empty(),
        allocs: IMap::new(
            |a: AllocId| a.0 < 8,
            |a: AllocId| AllocFrame { device: DeviceId(1 + a.0 / 4), tiles: seq![ex_linear(4)] },
        ),
        buffers: IMap::new(
            |b: BufferId| b.0 < 8,
            |b: BufferId| BufferFrame { alloc: AllocId(b.0), first: 0, count: 1 },
        ),
    }
}

/// A launch on device `n` with these pointer slots and this communicator.
pub(crate) open spec fn slot_launch(n: nat, buffers: Seq<nat>, comm: Option<CommId>) -> Launch {
    Launch {
        slots: buffers.map_values(
            |b: nat| ArgSlot::Ptr { buffer: BufferId(b), offset: ex_const(0) },
        ),
        comm,
        ..ex_launch(n, None)
    }
}

/// Reads buffer 0; writes buffer 1, its output, and buffer 2, its scratch.
pub(crate) open spec fn scratch_kernel(launches: Seq<Launch>) -> KernelContract {
    ex_contract(launches, seq![ex_view(0, false)], seq![ex_view(1, true), ex_view(2, true)])
}

/// The kernel touches buffers 0, 1 and 2 and no other.
pub(crate) proof fn lemma_scratch_touches(launches: Seq<Launch>, b: BufferId)
    ensures
        event_touches(scratch_kernel(launches).events[0], b) <==> b.0 < 3,
        unit_touches(scratch_kernel(launches), b) <==> b.0 < 3,
{
    reveal(unit_touches);
    let e = scratch_kernel(launches).events[0];
    assert(view_touches(e.reads[0], b) <==> b == BufferId(0)) by {
        assert(e.reads[0].cells[0].buffer == BufferId(0));
        assert(cells_touch(e.reads[0].cells, BufferId(0)));
    }
    assert(view_touches(e.writes[0], b) <==> b == BufferId(1)) by {
        assert(e.writes[0].write_units[0].buffer == BufferId(1));
        assert(cells_touch(e.writes[0].write_units, BufferId(1)));
    }
    assert(view_touches(e.writes[1], b) <==> b == BufferId(2)) by {
        assert(e.writes[1].write_units[0].buffer == BufferId(2));
        assert(cells_touch(e.writes[1].write_units, BufferId(2)));
    }
}

/// A kernel that is handed its input, its output and its scratch buffer is accepted.
proof fn example_scratch_slot()
    ensures
        ({
            let k = scratch_kernel(seq![slot_launch(1, seq![0, 1, 2], None)]);
            event_launches_ok(ex_table(), slot_frame(), k.events[0])
        }),
{
    reveal(event_launches_ok);
    reveal(launches_span_devices);
    reveal(slot_names);
    reveal(launch_terms_static);
    let ls = seq![slot_launch(1, seq![0, 1, 2], None)];
    let k = scratch_kernel(ls);
    assert forall|b: BufferId| #[trigger] event_touches(k.events[0], b) implies slot_names(
        k.events[0],
        slot_frame(),
        b,
    ) by {
        lemma_scratch_touches(ls, b);
        assert(k.events[0].launches[0].slots[b.0 as int] is Ptr);
    }
    assert forall|s: int| 0 <= s < 3 implies event_accesses(
        k.events[0],
        #[trigger] k.events[0].launches[0].slots[s]->Ptr_buffer,
    ) by {
        lemma_scratch_touches(ls, BufferId(s as nat));
        coral_theorems::execution::plan_verifier::lemma_touch_accesses(
            k.events[0],
            BufferId(s as nat),
        );
    }
}

/// The same kernel without a slot for its scratch buffer is refused: the call would never say where
/// the scratch is.
proof fn control_cited_buffer_missing_slot()
    ensures
        ({
            let k = scratch_kernel(seq![slot_launch(1, seq![0, 1], None)]);
            !event_launches_ok(ex_table(), slot_frame(), k.events[0])
        }),
{
    reveal(event_launches_ok);
    reveal(slot_names);
    reveal(launches_on_host);
    let ls = seq![slot_launch(1, seq![0, 1], None)];
    let k = scratch_kernel(ls);
    lemma_scratch_touches(ls, BufferId(2));
    assert(!is_host(ex_table(), k.events[0].launches[0].device));
    assert(!slot_names(k.events[0], slot_frame(), BufferId(2)));
}

/// A slot that points into a buffer the kernel does not touch is refused.
proof fn control_slot_into_foreign_buffer()
    ensures
        ({
            let k = scratch_kernel(seq![slot_launch(1, seq![0, 1, 2, 3], None)]);
            !event_launches_ok(ex_table(), slot_frame(), k.events[0])
        }),
{
    reveal(event_launches_ok);
    let ls = seq![slot_launch(1, seq![0, 1, 2, 3], None)];
    let k = scratch_kernel(ls);
    lemma_scratch_touches(ls, BufferId(3));
    if event_accesses(k.events[0], BufferId(3)) {
        coral_theorems::execution::plan_verifier::lemma_access_touches(k.events[0], BufferId(3));
    }
    assert(!event_states(k.events[0], BufferId(3))) by {
        reveal(event_states);
    }
    assert(k.events[0].launches[0].slots[3]->Ptr_buffer == BufferId(3));
}

/// A joint event of GPUs 1 and 2 with these communicators: each reads and writes its own device's
/// two buffers.
pub(crate) open spec fn pair_collective(
    one: Option<CommId>,
    two: Option<CommId>,
) -> KernelContract {
    ex_contract(
        seq![slot_launch(1, seq![0, 1], one), slot_launch(2, seq![4, 5], two)],
        seq![ex_view(0, false), ex_view(4, false)],
        seq![ex_view(1, true), ex_view(5, true)],
    )
}

/// A joint event is accepted when both launches name one communicator, and only then: none, or two
/// different ones, are refused.
proof fn control_collective_comms(one: Option<CommId>, two: Option<CommId>)
    ensures
        event_launches_ok(ex_table(), slot_frame(), pair_collective(one, two).events[0])
            <==> one is Some && one == two,
{
    reveal(event_launches_ok);
    reveal(launches_span_devices);
    reveal(launch_terms_static);
    reveal(slot_names);
    reveal(unit_touches);
    let (k, f) = (pair_collective(one, two), slot_frame());
    let e = k.events[0];
    assert(e.launches[0].device != e.launches[1].device);
    assert(e.launches[0].comm == one && e.launches[1].comm == two);
    assert forall|b: nat, w: bool, x: BufferId| #[trigger]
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
    assert(reads_and_writes_on(f, e, dev(1)) && reads_and_writes_on(f, e, dev(2))) by {
        reveal(reads_and_writes_on);
        assert(view_touches(e.reads[0], BufferId(0)) && view_touches(e.reads[1], BufferId(4)));
        assert(e.writes[0].write_units[0].buffer == BufferId(1) && e.writes[1].write_units[0].buffer
            == BufferId(5));
        assert(cells_in(e.writes[0].write_units, BufferId(1)) && cells_in(
            e.writes[1].write_units,
            BufferId(5),
        ));
    }
    assert(view_touches(e.reads[0], BufferId(0)) && view_touches(e.reads[1], BufferId(4)));
    assert(view_touches(e.writes[0], BufferId(1)) && view_touches(e.writes[1], BufferId(5)));
    coral_theorems::execution::plan_verifier::lemma_touch_accesses(e, BufferId(0));
    coral_theorems::execution::plan_verifier::lemma_touch_accesses(e, BufferId(1));
    coral_theorems::execution::plan_verifier::lemma_touch_accesses(e, BufferId(4));
    coral_theorems::execution::plan_verifier::lemma_touch_accesses(e, BufferId(5));
    assert forall|b: BufferId| #[trigger] event_touches(e, b) implies slot_names(e, f, b) by {
        let l = (b.0 / 4) as int;
        assert(e.launches[l].slots[(b.0 % 4) as int] is Ptr);
    }
}

/// A broadcast is refused: GPU 1 reads its buffer and writes nothing, GPU 2 writes its buffer and
/// reads nothing. GPU 1's part may finish before GPU 2's has started, which the vendor rows on
/// joint events do not allow for.
proof fn control_one_way_collective()
    ensures
        ({
            let ls = seq![
                slot_launch(1, seq![0], Some(CommId(0))),
                slot_launch(2, seq![5], Some(CommId(0))),
            ];
            let k = ex_contract(ls, seq![ex_view(0, false)], seq![ex_view(5, true)]);
            !event_launches_ok(ex_table(), slot_frame(), k.events[0])
        }),
{
    reveal(event_launches_ok);
    reveal(launches_span_devices);
    reveal(reads_and_writes_on);
    let ls = seq![
        slot_launch(1, seq![0], Some(CommId(0))),
        slot_launch(2, seq![5], Some(CommId(0))),
    ];
    let k = ex_contract(ls, seq![ex_view(0, false)], seq![ex_view(5, true)]);
    let e = k.events[0];
    assert(e.launches[0].device != e.launches[1].device);
    assert(e.writes[0].write_units[0].buffer == BufferId(5) && e.writes[0].write_units.len() == 1);
    assert(buffer_device(slot_frame(), BufferId(5)) == dev(2));
    assert(!reads_and_writes_on(slot_frame(), e, e.launches[0].device));
}

/// An address, a four-byte number and a zero are words a call may receive.
proof fn example_words_ok()
    ensures
        slot_words_valid(
            seq![
                SlotWord::Ptr(Some(Addr { device: dev(1), offset: 64 })),
                SlotWord::Scalar(Some(12), 4),
                SlotWord::Null,
            ],
        ),
{
    reveal(slot_words_valid);
    reveal(slot_word_valid);
}

/// An undefined address or number, a negative address, an address past 64 bits, a number too large
/// for its width, and a slot of no width are refused.
proof fn control_slot_words()
    ensures
        !slot_words_valid(seq![SlotWord::Ptr(None)]),
        !slot_words_valid(seq![SlotWord::Scalar(None, 4)]),
        !slot_words_valid(seq![SlotWord::Ptr(Some(Addr { device: dev(1), offset: -1 }))]),
        !slot_words_valid(
            seq![SlotWord::Ptr(Some(Addr { device: dev(1), offset: 0x1_0000_0000_0000_0000 }))],
        ),
        !slot_words_valid(seq![SlotWord::Scalar(Some(0x1_0000_0000), 4)]),
        !slot_words_valid(seq![SlotWord::Scalar(Some(1), 0)]),
{
    reveal(slot_words_valid);
    reveal(slot_word_valid);
    assert(!slot_word_valid(seq![SlotWord::Ptr(None)][0]));
    assert(!slot_word_valid(seq![SlotWord::Scalar(None, 4)][0]));
    assert(!slot_word_valid(seq![SlotWord::Ptr(Some(Addr { device: dev(1), offset: -1 }))][0]));
    assert(!slot_word_valid(
        seq![SlotWord::Ptr(Some(Addr { device: dev(1), offset: 0x1_0000_0000_0000_0000 }))][0],
    ));
    assert(!slot_word_valid(seq![SlotWord::Scalar(Some(0x1_0000_0000), 4)][0]));
    assert(!slot_word_valid(seq![SlotWord::Scalar(Some(1), 0)][0]));
}

// ---------------------------------------------------------------- Replayed graphs
/// A run whose GPU 1 replays graph 0 once: `launches` on `node_of`, claiming `edges`, against the
/// read-back `c`.
pub(crate) open spec fn replay_run(
    launches: Seq<(EventRef, nat)>,
    node_of: Seq<nat>,
    edges: ISet<(EventRef, EventRef)>,
    c: RecordedGraph,
) -> Run {
    let entry = Submission::Replay {
        launches,
        num: 3,
        stream: 0,
        graph: 0,
        node_of,
        edges,
        waits: ISet::empty(),
        known: ISet::empty(),
    };
    Run {
        captured: IMap::empty().insert((dev(1), 0), c),
        ..run_of(two_logs(seq![entry], Seq::empty()))
    }
}

/// No node of a graph without edges comes after another.
pub(crate) proof fn lemma_no_edge(c: RecordedGraph, a: nat, b: nat)
    requires
        c.edges == ISet::<(nat, nat)>::empty(),
    ensures
        !node_before(c, a, b),
{
    reveal(node_before);
    if node_before(c, a, b) {
        let path = choose|path: Seq<nat>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == a && path.last() == b && forall|k: int|
                0 <= k < path.len() - 1 ==> #[trigger] node_link(c, path, k);
        assert(node_link(c, path, 0));
    }
}

/// Two launches of one event on one GPU, in a graph that does not order their nodes, are refused.
proof fn control_second_launch_unordered(d: Deployment, nodes: Seq<Sent>)
    requires
        nodes.len() == 2,
    ensures
        !replays_match(
            d,
            replay_run(
                seq![(at(0, 0), 0), (at(0, 0), 1)],
                seq![0, 1],
                ISet::empty(),
                RecordedGraph { nodes, edges: ISet::empty(), library: ISet::empty() },
            ),
        ),
{
    reveal(replays_match);
    reveal(replay_ok);
    let c = RecordedGraph { nodes, edges: ISet::empty(), library: ISet::empty() };
    let launches: Seq<(EventRef, nat)> = seq![(at(0, 0), 0), (at(0, 0), 1)];
    let r = replay_run(launches, seq![0, 1], ISet::empty(), c);
    assert(r.logs[dev(1)][0] is Replay);
    assert(launches[0].0 == launches[1].0);
    lemma_no_edge(c, 0, 1);
}

/// **A launch beside a collective in one graph is refused**, though the entry claims no order of
/// the two and nothing else asks for one.
proof fn control_launch_beside_a_collective(d: Deployment, nodes: Seq<Sent>)
    requires
        nodes.len() == 2,
        nodes[0].comm is None && nodes[1].comm is Some,
    ensures
        !replays_match(
            d,
            replay_run(
                seq![(at(0, 0), 0), (at(0, 1), 0)],
                seq![0, 1],
                ISet::empty(),
                RecordedGraph { nodes, edges: ISet::empty(), library: ISet::empty() },
            ),
        ),
{
    reveal(replays_match);
    reveal(replay_ok);
    let c = RecordedGraph { nodes, edges: ISet::empty(), library: ISet::empty() };
    let r = replay_run(seq![(at(0, 0), 0), (at(0, 1), 0)], seq![0, 1], ISet::empty(), c);
    assert(r.logs[dev(1)][0] is Replay);
    if replays_match(d, r) {
        assert(nothing_beside_a_collective(c));
        reveal(nothing_beside_a_collective);
        assert(node_before(c, 0, 1));
        lemma_no_edge(c, 0, 1);
    }
}

/// **Two calls of a vendor's library with no order between them in one graph are refused**, though
/// neither is a collective, the entry claims no order of the two and nothing else asks for one.
proof fn control_library_calls_side_by_side(d: Deployment, c: RecordedGraph)
    requires
        c.nodes.len() == 2 && c.edges == ISet::<(nat, nat)>::empty(),
        c.library.contains(0) && c.library.contains(1),
    ensures
        !replays_match(
            d,
            replay_run(seq![(at(0, 0), 0), (at(0, 1), 0)], seq![0, 1], ISet::empty(), c),
        ),
{
    reveal(replays_match);
    reveal(replay_ok);
    let r = replay_run(seq![(at(0, 0), 0), (at(0, 1), 0)], seq![0, 1], ISet::empty(), c);
    assert(r.logs[dev(1)][0] is Replay);
    if replays_match(d, r) {
        assert(library_calls_in_line(c));
        reveal(library_calls_in_line);
        assert(node_before(c, 0, 1));
        lemma_no_edge(c, 0, 1);
    }
}

/// Two launches on one node are refused.
proof fn control_two_ops_one_node(d: Deployment, c: RecordedGraph)
    requires
        c.nodes.len() == 2,
    ensures
        !replays_match(
            d,
            replay_run(seq![(at(0, 0), 0), (at(0, 1), 0)], seq![1, 1], ISet::empty(), c),
        ),
{
    reveal(replays_match);
    reveal(replay_ok);
    let node_of: Seq<nat> = seq![1, 1];
    let r = replay_run(seq![(at(0, 0), 0), (at(0, 1), 0)], node_of, ISet::empty(), c);
    assert(r.logs[dev(1)][0] is Replay);
    assert(node_of[0] == node_of[1]);
}

/// A graph with a node that no launch of the entry explains is refused.
proof fn control_unexplained_node(d: Deployment, c: RecordedGraph)
    requires
        c.nodes.len() == 2,
    ensures
        !replays_match(d, replay_run(seq![(at(0, 0), 0)], seq![0], ISet::empty(), c)),
{
    reveal(replays_match);
    reveal(replay_ok);
    let r = replay_run(seq![(at(0, 0), 0)], seq![0], ISet::empty(), c);
    assert(r.logs[dev(1)][0] is Replay);
}

/// An entry that claims unit 0 before unit 1, when the graph has no edge between their nodes, is
/// refused.
proof fn control_replay_edge_not_in_graph(d: Deployment, nodes: Seq<Sent>)
    requires
        nodes.len() == 2,
    ensures
        !replays_match(
            d,
            replay_run(
                seq![(at(0, 0), 0), (at(0, 1), 0)],
                seq![0, 1],
                only((at(0, 0), at(0, 1))),
                RecordedGraph { nodes, edges: ISet::empty(), library: ISet::empty() },
            ),
        ),
{
    reveal(replays_match);
    reveal(replay_ok);
    let c = RecordedGraph { nodes, edges: ISet::empty(), library: ISet::empty() };
    let launches: Seq<(EventRef, nat)> = seq![(at(0, 0), 0), (at(0, 1), 0)];
    let edges = only((at(0, 0), at(0, 1)));
    let r = replay_run(launches, seq![0, 1], edges, c);
    assert(r.logs[dev(1)][0] is Replay);
    lemma_no_edge(c, 0, 1);
    match r.logs[dev(1)][0] {
        Submission::Replay { launches: l, edges: claimed, node_of, .. } => {
            assert(claimed.contains((l[0].0, l[1].0)));
            assert(node_of[0] == 0 && node_of[1] == 1);
        },
        _ => {},
    }
}

/// A read-back graph with an edge to a node it does not have is refused.
proof fn control_edge_past_last_node(d: Deployment, nodes: Seq<Sent>)
    requires
        nodes.len() == 1,
    ensures
        !replays_match(
            d,
            replay_run(
                seq![(at(0, 0), 0)],
                seq![0],
                ISet::empty(),
                RecordedGraph { nodes, edges: only((0, 1)), library: ISet::empty() },
            ),
        ),
{
    reveal(replays_match);
    reveal(replay_ok);
    let c = RecordedGraph { nodes, edges: only((0, 1)), library: ISet::empty() };
    let r = replay_run(seq![(at(0, 0), 0)], seq![0], ISet::empty(), c);
    assert(r.logs[dev(1)][0] is Replay);
    assert(c.edges.contains((0, 1)));
}

// ---------------------------------------------------------------- Host copies
/// Buffer 1 is on GPU 1 and every other buffer is on the host, four bytes each.
pub(crate) open spec fn copy_frame() -> ArgFrame {
    ArgFrame {
        params: IMap::empty(),
        allocs: IMap::new(
            |a: AllocId| a.0 < 4,
            |a: AllocId|
                AllocFrame {
                    device: if a.0 == 1 {
                        dev(1)
                    } else {
                        dev(0)
                    },
                    tiles: seq![ex_linear(4)],
                },
        ),
        buffers: IMap::new(
            |b: BufferId| b.0 < 4,
            |b: BufferId| BufferFrame { alloc: AllocId(b.0), first: 0, count: 1 },
        ),
    }
}

/// One plan of one unit: a copy on GPU 1 with the host as its peer, from buffer `from` to the
/// buffers `to`.
pub(crate) open spec fn copy_deployment(from: nat, to: Seq<nat>) -> Deployment {
    Deployment {
        reference_graph: arbitrary(),
        cert: arbitrary(),
        contracts: IMap::new(
            |c: ContractId| c.0 == 0,
            |c: ContractId|
                ex_contract(
                    seq![ex_launch(1, Some(dev(0)))],
                    seq![ex_view(from, false)],
                    to.map_values(|b: nat| ex_view(b, true)),
                ),
        ),
        plans: seq![
            ExecutionPlan {
                units: seq![Unit { contract: ContractId(0), binding: arbitrary(), stream: 0 }],
                streams: 1,
                sync: ISet::empty(),
                entry: Seq::empty(),
                exit: Seq::empty(),
                frame: copy_frame(),
            },
        ],
        devices: ex_table(),
    }
}

/// A record that runs that plan once.
pub(crate) open spec fn copy_invocation() -> PlanInvocation {
    PlanInvocation {
        steps: Seq::empty(),
        plan: 0,
        args: copy_args(),
        names: IMap::empty(),
        units: seq![
            UnitEvent { args: copy_args(), events: seq![arbitrary()], body_values: IMap::empty() },
        ],
    }
}

/// Every buffer starts at offset 0 of its device's memory, so the host buffers share their bytes.
pub(crate) open spec fn copy_args() -> Args {
    Args {
        ints: IMap::empty(),
        base: IMap::new(
            |b: BufferId| b.0 < 4,
            |b: BufferId|
                Addr {
                    device: if b.0 == 1 {
                        dev(1)
                    } else {
                        dev(0)
                    },
                    offset: 0,
                },
        ),
    }
}

/// Three such records, and GPU 1's log.
pub(crate) open spec fn copy_run(log: SubmitLog) -> Run {
    Run {
        invocations: seq![copy_invocation(), copy_invocation(), copy_invocation()],
        ..run_of(IMap::empty().insert(dev(1), log))
    }
}

/// The copy of record `k` is the plan's one event.
pub(crate) proof fn lemma_copy_event(from: nat, to: Seq<nat>, log: SubmitLog, k: nat)
    requires
        k < 2,
    ensures
        ({
            let (d, r) = (copy_deployment(from, to), copy_run(log));
            &&& is_event(d, r, at(k, 0))
            &&& event_of(d, r, at(k, 0)).launches == seq![ex_launch(1, Some(dev(0)))]
            &&& event_of(d, r, at(k, 0)).writes == to.map_values(|b: nat| ex_view(b, true))
        }),
{
    let (d, r) = (copy_deployment(from, to), copy_run(log));
    assert(r.invocations[k as int] == copy_invocation());
    assert(d.contracts.contains_key(ContractId(0)));
}

/// A copy that writes the GPU buffer is an upload, also when it lists a host buffer beside it.
pub(crate) proof fn lemma_is_upload(from: nat, to: Seq<nat>, log: SubmitLog, k: nat, w: int)
    requires
        k < 2,
        0 <= w < to.len(),
        to[w] == 1,
    ensures
        is_upload(copy_deployment(from, to), copy_run(log), at(k, 0)),
{
    reveal(is_upload);
    lemma_copy_event(from, to, log, k);
    let (d, r) = (copy_deployment(from, to), copy_run(log));
    let e = event_of(d, r, at(k, 0));
    assert(e.writes[w].write_units[0].buffer == BufferId(1));
    assert(cells_in(e.writes[w].write_units, BufferId(1)));
    assert(buffer_device(copy_frame(), BufferId(1)) == dev(1));
    assert(is_host(d.devices, dev(0)) && !is_host(d.devices, dev(1)));
}

/// An upload whose bytes the host did not stage is refused, of record 0 (the weight load) as of a
/// later one.
proof fn control_upload_not_staged(k: nat)
    requires
        k < 2,
    ensures
        !uploads_staged(
            copy_deployment(0, seq![1]),
            copy_run(seq![op_entry(at(k, 0), 3, ISet::empty(), ISet::empty())]),
        ),
{
    reveal(uploads_staged);
    let log = seq![op_entry(at(k, 0), 3, ISet::empty(), ISet::empty())];
    lemma_copy_event(0, seq![1], log, k);
    lemma_is_upload(0, seq![1], log, k, 0);
    assert(copy_run(log).logs[dev(1)][0] is Op);
}

/// Listing a host buffer among the writes does not turn an upload into a readback: still refused
/// when not staged.
proof fn control_extra_host_write()
    ensures
        !uploads_staged(
            copy_deployment(0, seq![2, 1]),
            copy_run(seq![op_entry(at(1, 0), 3, ISet::empty(), ISet::empty())]),
        ),
{
    reveal(uploads_staged);
    let log = seq![op_entry(at(1, 0), 3, ISet::empty(), ISet::empty())];
    lemma_copy_event(0, seq![2, 1], log, 1);
    lemma_is_upload(0, seq![2, 1], log, 1, 1);
    assert(copy_run(log).logs[dev(1)][0] is Op);
}

/// A replay may not hold an upload, of any record: a captured graph cannot stage new bytes.
proof fn control_upload_in_replay(k: nat)
    requires
        k < 2,
    ensures
        ({
            let entry = Submission::Replay {
                launches: seq![(at(k, 0), 0)],
                num: 3,
                stream: 0,
                graph: 0,
                node_of: seq![0],
                edges: ISet::empty(),
                waits: ISet::empty(),
                known: ISet::empty(),
            };
            !uploads_staged(copy_deployment(0, seq![1]), copy_run(seq![entry]))
        }),
{
    reveal(uploads_staged);
    let launches: Seq<(EventRef, nat)> = seq![(at(k, 0), 0)];
    let entry = Submission::Replay {
        launches,
        num: 3,
        stream: 0,
        graph: 0,
        node_of: seq![0],
        edges: ISet::empty(),
        waits: ISet::empty(),
        known: ISet::empty(),
    };
    lemma_is_upload(0, seq![1], seq![entry], k, 0);
    match copy_run(seq![entry]).logs[dev(1)][0] {
        Submission::Replay { launches: l, .. } => {
            assert(l[0].0 == at(k, 0));
        },
        _ => {},
    }
}

/// A readback writes host buffers only, so it is no upload and needs no staged bytes, whatever its
/// record's row count.
proof fn example_readback_not_upload()
    ensures
        !is_upload(
            copy_deployment(1, seq![2]),
            copy_run(seq![op_entry(at(1, 0), 3, ISet::empty(), ISet::empty())]),
            at(1, 0),
        ),
        uploads_staged(
            copy_deployment(1, seq![2]),
            copy_run(seq![op_entry(at(1, 0), 3, ISet::empty(), ISet::empty())]),
        ),
{
    reveal(uploads_staged);
    reveal(is_upload);
    let log = seq![op_entry(at(1, 0), 3, ISet::empty(), ISet::empty())];
    lemma_copy_event(1, seq![2], log, 1);
    let (d, r) = (copy_deployment(1, seq![2]), copy_run(log));
    let e = event_of(d, r, at(1, 0));
    assert(e.writes.len() == 1 && e.writes[0].write_units.len() == 1
        && e.writes[0].write_units[0].buffer == BufferId(2));
    assert(buffer_device(copy_frame(), BufferId(2)) == dev(0));
    assert(is_host(d.devices, dev(0)));
}

/// A staged upload is the engine's work: wrong staged bytes break `host_built_ok`, never a vendor
/// row.
pub(crate) proof fn lemma_staged_upload_is_ours(d: Deployment, o: DeviceOp)
    requires
        o.staged is Some,
    ensures
        op_engine_built(d, o),
{
}

/// An upload of occurrence `e` whose bytes `b` the host staged, handed over with no token.
pub(crate) open spec fn staged_entry(e: EventRef, num: nat, b: Mem) -> Submission {
    Submission::Op {
        at: e,
        num,
        stream: 0,
        sent: Seq::empty(),
        staged: Some(b),
        waits: ISet::empty(),
        known: ISet::empty(),
    }
}

/// Record 2's upload reuses the staging bytes of record 1's without `Done` for it: refused,
/// whatever record 1's entry `first` says it staged.
proof fn control_slot_rewritten_before_done(
    d: Deployment,
    steps: Seq<PlanInvocation>,
    first: Submission,
    b: Mem,
)
    requires
        entry_has(first, at(1, 0)),
        ({
            let r = Run { invocations: steps, ..run_of(IMap::empty()) };
            is_upload(d, r, at(1, 0)) && !host_bytes(d, r, at(1, 0)).disjoint(
                host_bytes(d, r, at(2, 0)),
            )
        }),
    ensures
        !slots_kept(
            d,
            Run {
                invocations: steps,
                ..run_of(IMap::empty().insert(dev(1), seq![first, staged_entry(at(2, 0), 4, b)]))
            },
        ),
{
    reveal(knew_or_later);
    reveal(slots_kept);
    reveal(host_bytes);
    reveal(is_upload);
    reveal(knew_done);
    reveal(entry_has);
    let r = Run {
        invocations: steps,
        ..run_of(IMap::empty().insert(dev(1), seq![first, staged_entry(at(2, 0), 4, b)]))
    };
    let r0 = Run { invocations: steps, ..run_of(IMap::empty()) };
    assert(host_bytes(d, r, at(1, 0)) =~= host_bytes(d, r0, at(1, 0)));
    assert(host_bytes(d, r, at(2, 0)) =~= host_bytes(d, r0, at(2, 0)));
    assert(is_upload(d, r, at(1, 0)));
    assert(logged(r.logs, dev(1), 0, at(1, 0)) && logged(r.logs, dev(1), 1, at(2, 0)));
    assert(staged_at(r, dev(1), 1));
    assert(entry_known(r.logs[dev(1)][1]) == ISet::<Know>::empty());
}

/// An upload is staged in bytes that an earlier occurrence may write, such as a readback into the
/// same slot, without `Done` for that occurrence: refused.
proof fn control_slot_still_being_written(d: Deployment, steps: Seq<PlanInvocation>, b: Mem)
    requires
        ({
            let r = Run { invocations: steps, ..run_of(IMap::empty()) };
            is_event(d, r, at(0, 0)) && !event_write_bytes(d, r, at(0, 0)).disjoint(
                host_bytes(d, r, at(1, 0)),
            )
        }),
    ensures
        !slots_kept(
            d,
            Run {
                invocations: steps,
                ..run_of(IMap::empty().insert(dev(1), seq![staged_entry(at(1, 0), 3, b)]))
            },
        ),
{
    reveal(knew_or_later);
    reveal(slots_kept);
    reveal(host_bytes);
    reveal(complete);
    reveal(knew_done);
    reveal(entry_has);
    let r = Run {
        invocations: steps,
        ..run_of(IMap::empty().insert(dev(1), seq![staged_entry(at(1, 0), 3, b)]))
    };
    let r0 = Run { invocations: steps, ..run_of(IMap::empty()) };
    assert(host_bytes(d, r, at(1, 0)) =~= host_bytes(d, r0, at(1, 0)));
    assert(is_event(d, r, at(0, 0)));
    assert(logged(r.logs, dev(1), 0, at(1, 0)) && staged_at(r, dev(1), 0));
    assert(entry_known(r.logs[dev(1)][0]) == ISet::<Know>::empty());
    if complete(d, r, r.sid, done_at(r, dev(1), 0), at(0, 0)) {
        let x = event_of(d, r, at(0, 0)).launches[0].device;
        assert(parts(d, r, at(0, 0)).contains(x));
        assert(done_at(r, dev(1), 0).contains((r.sid, at(0, 0), x)));
    }
    reveal(event_write_bytes);
    assert(event_write_bytes(d, r, at(0, 0)) =~= event_write_bytes(d, r0, at(0, 0)));
}

/// The host's own later work may not write the bytes a staged upload reads without `Done` for it.
proof fn control_host_work_writes_slot(d: Deployment, steps: Seq<PlanInvocation>, b: Mem)
    requires
        ({
            let r = Run { invocations: steps, ..run_of(IMap::empty()) };
            !event_write_bytes(d, r, at(2, 0)).disjoint(host_bytes(d, r, at(1, 0)))
        }),
    ensures
        ({
            let host = seq![op_entry(at(2, 0), 4, ISet::empty(), ISet::empty())];
            let logs = IMap::empty().insert(dev(1), seq![staged_entry(at(1, 0), 3, b)]).insert(
                dev(0),
                host,
            );
            !slots_kept(d, Run { invocations: steps, ..run_of(logs) })
        }),
{
    reveal(knew_or_later);
    reveal(slots_kept);
    reveal(host_bytes);
    reveal(knew_done);
    reveal(entry_has);
    let host = seq![op_entry(at(2, 0), 4, ISet::empty(), ISet::empty())];
    let logs = IMap::empty().insert(dev(1), seq![staged_entry(at(1, 0), 3, b)]).insert(
        dev(0),
        host,
    );
    let r = Run { invocations: steps, ..run_of(logs) };
    let r0 = Run { invocations: steps, ..run_of(IMap::empty()) };
    assert(host_bytes(d, r, at(1, 0)) =~= host_bytes(d, r0, at(1, 0)));
    reveal(event_write_bytes);
    assert(event_write_bytes(d, r, at(2, 0)) =~= event_write_bytes(d, r0, at(2, 0)));
    assert(logged(r.logs, dev(1), 0, at(1, 0)) && logged(r.logs, dev(0), 0, at(2, 0)));
    assert(staged_at(r, dev(1), 0));
    assert(entry_known(r.logs[dev(0)][0]) == ISet::<Know>::empty());
}

// ---------------------------------------------------------------- What each entry says
/// The copy of record 0 as handed to stream `stream`, with the one call its launch expects: no
/// words and no grid.
pub(crate) open spec fn stream_entry(stream: nat) -> Submission {
    Submission::Op {
        at: at(0, 0),
        num: 3,
        stream,
        sent: seq![
            Sent {
                code: Seq::empty(),
                words: Seq::empty(),
                grid: Seq::empty(),
                block: Seq::empty(),
                comm: None,
            },
        ],
        staged: None,
        waits: ISet::empty(),
        known: ISet::empty(),
    }
}

/// The unit's plan stream is 0. The same entry is accepted on device stream 0 and on device stream
/// 1: which stream of the device carries a plan stream is the runner's choice (the order is
/// `waits_cover_hb`'s).
proof fn control_any_device_stream()
    ensures
        submitted_launches_ok(copy_deployment(0, seq![1]), copy_run(seq![stream_entry(0)])),
        submitted_launches_ok(copy_deployment(0, seq![1]), copy_run(seq![stream_entry(1)])),
{
    lemma_stream_entry_on(0);
    lemma_stream_entry_on(1);
}

/// On stream 0 every part of the entry is right.
pub(crate) proof fn lemma_stream_entry()
    ensures
        submitted_launches_ok(copy_deployment(0, seq![1]), copy_run(seq![stream_entry(0)])),
{
    lemma_stream_entry_on(0);
}

/// On any device stream every part of the entry is right.
pub(crate) proof fn lemma_stream_entry_on(s: nat)
    ensures
        submitted_launches_ok(copy_deployment(0, seq![1]), copy_run(seq![stream_entry(s)])),
{
    reveal(calls_match_launches);
    reveal(sent_matches);
    reveal(received);
    reveal(slot_words_valid);
    reveal_with_fuel(Seq::filter, 3);
    let log = seq![stream_entry(s)];
    let (d, r) = (copy_deployment(0, seq![1]), copy_run(log));
    lemma_copy_event(0, seq![1], log, 0);
    assert(d.contracts.contains_key(ContractId(0)));
    let ls = event_of(d, r, at(0, 0)).launches;
    assert(ls[0].device == dev(1));
    assert(parts(d, r, at(0, 0)).contains(dev(1)));
    let ids = Seq::new(1, |i: int| i);
    assert(Seq::new(ls.len(), |i: int| i) =~= ids);
    assert(ids.drop_last() =~= Seq::<int>::empty());
    assert(launches_on(ls, dev(1)) =~= seq![0int]);
    let m = r.invocations[0].units[0].events[0].m0;
    assert(received(ls[0], r.invocations[0].args, m) =~= Seq::<SlotWord>::empty());
    let call = Sent {
        code: Seq::empty(),
        words: Seq::empty(),
        grid: Seq::empty(),
        block: Seq::empty(),
        comm: None,
    };
    assert(sent_matches(d, r, at(0, 0), 0, call));
    assert(calls_match_launches(d, r, at(0, 0), dev(1), seq![call]));
}

/// A device that has no part of the occurrence may not hold an entry for it.
proof fn control_entry_on_foreign_device()
    ensures
        !submitted_launches_ok(
            copy_deployment(0, seq![1]),
            Run {
                logs: IMap::empty().insert(
                    dev(2),
                    seq![op_entry(at(0, 0), 3, ISet::empty(), ISet::empty())],
                ),
                ..copy_run(Seq::empty())
            },
        ),
{
    let (d, log) = (
        copy_deployment(0, seq![1]),
        seq![op_entry(at(0, 0), 3, ISet::empty(), ISet::empty())],
    );
    let r = Run { logs: IMap::empty().insert(dev(2), log), ..copy_run(Seq::empty()) };
    assert(r.logs[dev(2)][0] is Op);
    assert(r.invocations[0] == copy_invocation());
    assert(d.contracts.contains_key(ContractId(0)));
    assert(event_of(d, r, at(0, 0)).launches == seq![ex_launch(1, Some(dev(0)))]);
    assert(!parts(d, r, at(0, 0)).contains(dev(2)));
}

/// A call that received other code or other words than its launch gives, or ran on another
/// communicator, as another rank or in a group of another size (or on one its launch does not name,
/// or on none where its launch names one), is refused.
proof fn control_wrong_call(d: Deployment, r: Run, e: EventRef, l: int, s: Sent)
    requires
        s.code != event_of(d, r, e).launches[l].digest || s.comm != comm_at(
            event_of(d, r, e).launches,
            l,
        ) || s.words != received(
            event_of(d, r, e).launches[l],
            r.invocations[e.step as int].args,
            r.invocations[e.step as int].units[e.unit as int].events[e.local as int].m0,
        ),
    ensures
        !sent_matches(d, r, e, l, s),
{
    reveal(sent_matches);
}

/// The host replays no captured graph.
proof fn control_replay_on_host()
    ensures
        ({
            let entry = Submission::Replay {
                launches: Seq::empty(),
                num: 3,
                stream: 0,
                graph: 0,
                node_of: Seq::empty(),
                edges: ISet::empty(),
                waits: ISet::empty(),
                known: ISet::empty(),
            };
            !submitted_launches_ok(
                copy_deployment(0, seq![1]),
                run_of(IMap::empty().insert(dev(0), seq![entry])),
            )
        }),
{
    let entry = Submission::Replay {
        launches: Seq::empty(),
        num: 3,
        stream: 0,
        graph: 0,
        node_of: Seq::empty(),
        edges: ISet::empty(),
        waits: ISet::empty(),
        known: ISet::empty(),
    };
    let r = run_of(IMap::empty().insert(dev(0), seq![entry]));
    assert(r.logs[dev(0)][0] is Replay);
    assert(is_host(ex_table(), dev(0)));
}

// ---------------------------------------------------------------- What the vendor rows rest on
/// Arguments that break the frame or put two buffers of a unit on shared bytes make the vendor rows
/// say nothing: the fault is ours, in `invocations_args_ok`.
pub(crate) proof fn lemma_vendor_rows_need_good_args(sem: Sem, d: Deployment, r: Run)
    requires
        !invocations_args_ok(d, r),
    ensures
        device_safe(d, r),
        device_ok(sem, d, r),
        device_respects_waits(d, r),
        device_trace_wf_ok(d, r),
        device_ran_logged_calls(d, r),
{
    reveal(device_safe);
}

} // verus!
