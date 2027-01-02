//! Controls for `completion_prefix_good`: a later step on a stream cannot report completion
//! (`Done`) when an earlier step in its stream/wait prefix never ran or stood unfinished.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "spec and proof items, erased by plain cargo")
)]
use super::*;

verus! {

/// Helper: if a host call holds `Done` for `b`, `a` reaches `b` along the stream-order / wait
/// prefix, and every trace op for `a.0` either does not exist or leaves `a.1` unfinished, then
/// `completion_prefix_good(d, r)` is false. Kept separate so the solver does not unfold the whole
/// example deployment alongside `completion_prefix_good`.
proof fn lemma_completion_prefix_refused(
    d: Deployment,
    r: Run,
    host: DeviceId,
    n: int,
    a: Part,
    b: Part,
)
    requires
        submission_prefix_rules(d, r),
        invocations_args_ok(d, r),
        seal_physical(d),
        knew_done(r, host, n, b.0, b.1),
        !is_host(d.devices, b.1),
        device_prefix_path(d, r.logs, a, b),
        forall|i: int|
            0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == a.0
                ==> r.trace.ops[i].unfinished.contains(a.1),
    ensures
        !completion_prefix_good(d, r),
{
    reveal(completion_prefix_good);
    if completion_prefix_good(d, r) {
        let (ia, _ib) = choose|ia: int, ib: int|
            0 <= ia <= ib < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[ia]) == a.0
                && !r.trace.ops[ia].unfinished.contains(a.1) && op_ref(#[trigger] r.trace.ops[ib])
                == b.0 && !r.trace.ops[ib].unfinished.contains(b.1) && (a == b || ia < ib)
                && forall|n2: int, i2: int|
                (b.1 == host || complete(d, r, r.sid, done_at(r, host, n), b.0)) && n <= n2 && 0
                    <= i2 < r.trace.ops.len() && #[trigger] logged(
                    r.logs,
                    host,
                    n2,
                    op_ref(r.trace.ops[i2]),
                ) ==> ib < i2;
        assert(r.trace.ops[ia].unfinished.contains(a.1));
    }
}

/// Helper: a two-element device order wait edge `device_order_wait(logs, a, b)` between non-host
/// devices gives `device_prefix_path(d, logs, a, b)`.
proof fn lemma_edge_is_prefix_path(d: Deployment, logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part)
    requires
        device_order_wait(logs, a, b),
        !is_host(d.devices, a.1),
        !is_host(d.devices, b.1),
    ensures
        device_prefix_path(d, logs, a, b),
{
    reveal(device_prefix_path);
    let path = seq![a, b];
    assert(path.len() == 2 && path[0] == a && path.last() == b);
    assert(device_prefix_link(d, logs, path, 0));
}

/// Helper: in `aborted_run(true, true)`, host entry 0 holds `Done` for `(at(1, 0), dev(1))` and
/// `(at(0, 0), dev(1))` lies in its device/stream dependency prefix.
proof fn lemma_aborted_done_prefix()
    ensures
        ({
            let (d, r) = (aborted_deployment(), aborted_run(true, true));
            let a: Part = (at(0, 0), dev(1));
            let b: Part = (at(1, 0), dev(1));
            &&& knew_done(r, dev(0), 0, b.0, b.1)
            &&& !is_host(d.devices, b.1)
            &&& device_prefix_path(d, r.logs, a, b)
        }),
{
    lemma_aborted_plans();
    lemma_aborted_run(true, true);
    let (d, r) = (aborted_deployment(), aborted_run(true, true));
    let a: Part = (at(0, 0), dev(1));
    let b: Part = (at(1, 0), dev(1));
    assert(knew(r, dev(0), 0, Know::Done(r.sid, 4, b.0, b.1)));
    assert(knew_done(r, dev(0), 0, b.0, b.1)) by {
        reveal(knew_done);
    }
    lemma_aborted_waits(true, true, a, b);
    lemma_edge_is_prefix_path(d, r.logs, a, b);
}

/// Helper: replacing only `trace` preserves `sent_matches`.
proof fn lemma_same_non_trace_sent_matches(
    d: Deployment,
    base: Run,
    trace: DeviceTrace,
    e: EventRef,
    l: int,
    s: Sent,
)
    requires
        sent_matches(d, base, e, l, s),
    ensures
        sent_matches(d, Run { trace, ..base }, e, l, s),
{
    reveal(sent_matches);
}

/// Helper 1a: replacing only `trace` preserves `invocations_args_ok`, uniqueness, log order and
/// wait naming.
proof fn lemma_same_non_trace_args(d: Deployment, base: Run, trace: DeviceTrace)
    requires
        submission_prefix_rules(d, base),
        invocations_args_ok(d, base),
    ensures
        ({
            let r = Run { trace, ..base };
            &&& invocations_args_ok(d, r)
            &&& submissions_at_most_once(r)
            &&& logs_ordered(r)
            &&& waits_named(d, r)
        }),
{
    reveal(submission_prefix_rules);
    let r = Run { trace, ..base };
    assert(addresses_apart(d, r)) by {
        reveal(addresses_apart);
    }
    assert(buffers_aligned_in_allocations(d, r)) by {
        reveal(buffers_aligned_in_allocations);
        reveal(in_one_allocation);
        assert forall|k: int, b: BufferId|
            0 <= k < r.invocations.len() && #[trigger] is_placed_device_buffer(d, r, k, b) implies {
            let f = d.plans[r.invocations[k].plan as int].frame;
            let args = r.invocations[k].args;
            let (a, e) = buffer_span(args, f, f.buffers[b])->Some_0;
            in_one_allocation(
                r,
                args.base[b].device,
                args.base[b].offset,
                args.base[b].offset + (e - a),
            )
        } by {
            assert(is_placed_device_buffer(d, base, k, b));
            let f = d.plans[r.invocations[k].plan as int].frame;
            let args = r.invocations[k].args;
            let (a, e) = buffer_span(args, f, f.buffers[b])->Some_0;
            let dev = args.base[b].device;
            let lo = args.base[b].offset;
            let hi = args.base[b].offset + (e - a);
            let g = choose|g: int|
                0 <= g < base.given.len() && #[trigger] base.given[g].0 == dev && base.given[g].1
                    <= lo && hi <= base.given[g].1 + base.given[g].2;
            assert(r.given[g] == base.given[g]);
        }
    }
    assert(submissions_at_most_once(r)) by {
        reveal(submissions_at_most_once);
    }
    assert(logs_ordered(r)) by {
        reveal(logs_ordered);
    }
    assert(waits_named(d, r)) by {
        reveal(waits_named);
    }
}

/// Helper 1b: replacing only `trace` preserves `submitted_launches_ok` and `replays_match` when
/// every log entry is `Submission::Op`.
proof fn lemma_same_non_trace_op_entries(d: Deployment, base: Run, trace: DeviceTrace)
    requires
        submission_prefix_rules(d, base),
        forall|dev: DeviceId, n: int|
            base.logs.contains_key(dev) && 0 <= n < base.logs[dev].len()
                ==> #[trigger] base.logs[dev][n] is Op,
    ensures
        ({
            let r = Run { trace, ..base };
            &&& submitted_launches_ok(d, r)
            &&& replays_match(d, r)
        }),
{
    reveal(submission_prefix_rules);
    let r = Run { trace, ..base };
    assert(submitted_launches_ok(d, r)) by {
        reveal(calls_match_launches);
        reveal(is_upload);
        assert forall|dev: DeviceId, n: int|
            r.logs.contains_key(dev) && 0 <= n
                < r.logs[dev].len() implies match #[trigger] r.logs[dev][n] {
            Submission::Op { at, sent, staged, .. } => {
                &&& is_event(d, r, at)
                &&& d.contracts.contains_key(
                    plan_unit(d, r.invocations[at.step as int].plan, at.unit as int).contract,
                )
                &&& parts(d, r, at).contains(dev)
                &&& calls_match_launches(d, r, at, dev, sent)
                &&& staged is Some ==> is_upload(d, r, at)
            },
            _ => true,
        } by {
            assert(base.logs[dev][n] == r.logs[dev][n]);
            match r.logs[dev][n] {
                Submission::Op { at, sent, staged, .. } => {
                    assert(parts(d, base, at) =~= parts(d, r, at));
                    let idx = launches_on(event_of(d, r, at).launches, dev);
                    assert forall|t: int| 0 <= t < sent.len() implies sent_matches(
                        d,
                        r,
                        at,
                        idx[t],
                        #[trigger] sent[t],
                    ) by {
                        lemma_same_non_trace_sent_matches(d, base, trace, at, idx[t], sent[t]);
                    }
                    if staged is Some {
                        assert(is_upload(d, base, at));
                    }
                },
                _ => {},
            }
        }
    }
    assert(replays_match(d, r)) by {
        reveal(replays_match);
        reveal(replay_ok);
        assert forall|dev: DeviceId, n: int|
            r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() implies replay_ok(
            d,
            r,
            dev,
            #[trigger] r.logs[dev][n],
        ) by {
            assert(base.logs[dev][n] == r.logs[dev][n]);
        }
    }
}

/// Helper 2/3: replacing only `trace` preserves collective, upload and token rules.
proof fn lemma_same_non_trace_uploads_and_tokens(d: Deployment, base: Run, trace: DeviceTrace)
    requires
        submission_prefix_rules(d, base),
    ensures
        ({
            let r = Run { trace, ..base };
            &&& comm_ordered(d, r)
            &&& uploads_staged(d, r)
            &&& tokens_ok(r)
        }),
{
    reveal(submission_prefix_rules);
    let r = Run { trace, ..base };
    assert(comm_ordered(d, r)) by {
        reveal(comm_ordered);
        assert forall|e1: EventRef, e2: EventRef, y: DeviceId|
            ref_lt(e1, e2) && is_event(d, r, e1) && is_event(d, r, e2) && comm_of(d, r, e1) is Some
                && comm_of(d, r, e1) == comm_of(d, r, e2) && #[trigger] parts(d, r, e1).contains(y)
                && #[trigger] parts(d, r, e2).contains(y) && !is_host(d.devices, y) && part_logged(
                r.logs,
                (e2, y),
            ) implies part_logged(r.logs, (e1, y)) && call_path(r.logs, (e1, y), (e2, y)) by {
            assert(parts(d, base, e1).contains(y) && parts(d, base, e2).contains(y));
        }
    }
    assert(uploads_staged(d, r)) by {
        reveal(uploads_staged);
        reveal(is_upload);
        reveal(event_write_bytes);
        assert forall|dev: DeviceId, n: int|
            r.logs.contains_key(dev) && 0 <= n
                < r.logs[dev].len() implies match #[trigger] r.logs[dev][n] {
            Submission::Op { at, staged, .. } => is_event(d, r, at) && (staged is Some || is_upload(
                d,
                r,
                at,
            )) ==> match staged {
                Some(b) => b.bytes.dom() == event_write_bytes(d, r, at),
                None => false,
            },
            Submission::Replay { launches: at, .. } => forall|j: int|
                0 <= j < at.len() ==> !is_upload(d, r, (#[trigger] at[j]).0),
            Submission::Saw { .. } => true,
        } by {
            assert(base.logs[dev][n] == r.logs[dev][n]);
            match r.logs[dev][n] {
                Submission::Op { at, .. } => {
                    assert(event_write_bytes(d, r, at) =~= event_write_bytes(d, base, at));
                },
                _ => {},
            }
        }
    }
    assert(tokens_ok(r)) by {
        reveal(tokens_ok);
        assert forall|dev: DeviceId, n: int, n2: int|
            r.logs.contains_key(dev) && 0 <= n < n2 < r.logs[dev].len() implies entry_num(
            #[trigger] r.logs[dev][n],
        ) < entry_num(#[trigger] r.logs[dev][n2]) by {
            assert(base.logs[dev][n] == r.logs[dev][n] && base.logs[dev][n2] == r.logs[dev][n2]);
        }
        assert forall|dev: DeviceId, n: int, k: Know| #[trigger]
            knew(r, dev, n, k) implies match k {
            Know::Submitted(s, num, e, x) => s == r.sid && num < entry_num(r.logs[dev][n])
                && exists|n0: int| #[trigger]
                logged(r.logs, x, n0, e) && entry_num(r.logs[x][n0]) == num,
            Know::Done(s, num, e, x) => s == r.sid && num < entry_num(r.logs[dev][n]) && exists|
                n0: int,
            | #[trigger]
                logged(r.logs, x, n0, e) && entry_num(r.logs[x][n0]) == num,
        } by {
            assert(knew(base, dev, n, k));
        }
        assert forall|
            dev: DeviceId,
            n: int,
            n2: int,
            s: SessionId,
            num: nat,
            e: EventRef,
            x: DeviceId,
            e2: EventRef,
        | #[trigger]
            knew(r, dev, n, Know::Done(s, num, e, x)) && n <= n2 && #[trigger] logged(
                r.logs,
                dev,
                n2,
                e2,
            ) implies ref_lt(e, e2) by {
            assert(knew(base, dev, n, Know::Done(s, num, e, x)));
        }
        assert forall|
            dev: DeviceId,
            n: int,
            s: SessionId,
            num: nat,
            e: EventRef,
            x: DeviceId,
            n0: int,
            e2: EventRef,
        | #[trigger]
            knew(r, dev, n, Know::Submitted(s, num, e, x)) && #[trigger] logged(r.logs, x, n0, e2)
                && entry_num(r.logs[x][n0]) == num implies knew(
            r,
            dev,
            n,
            Know::Submitted(s, num, e2, x),
        ) by {
            assert(knew(base, dev, n, Know::Submitted(s, num, e, x)));
            assert(knew(base, dev, n, Know::Submitted(s, num, e2, x)));
        }
        assert forall|
            dev: DeviceId,
            n: int,
            s: SessionId,
            num: nat,
            e: EventRef,
            x: DeviceId,
            n0: int,
            e2: EventRef,
        | #[trigger]
            knew(r, dev, n, Know::Done(s, num, e, x)) && #[trigger] logged(r.logs, x, n0, e2)
                && entry_num(r.logs[x][n0]) == num implies knew(
            r,
            dev,
            n,
            Know::Done(s, num, e2, x),
        ) by {
            assert(knew(base, dev, n, Know::Done(s, num, e, x)));
            assert(knew(base, dev, n, Know::Done(s, num, e2, x)));
        }
    }
}

/// Helper 3/3: replacing only `trace` preserves plan-edge and fence rules.
proof fn lemma_same_non_trace_waits_and_fences(d: Deployment, base: Run, trace: DeviceTrace)
    requires
        submission_prefix_rules(d, base),
    ensures
        ({
            let r = Run { trace, ..base };
            &&& plan_edges_logged(d, r)
            &&& fences_forward(r)
        }),
{
    reveal(submission_prefix_rules);
    let r = Run { trace, ..base };
    assert(run_fences(r) == run_fences(base)) by {
        reveal(run_fences);
    }
    assert(plan_edges_logged(d, r)) by {
        reveal(plan_edges_logged);
        reveal(fully_logged);
        assert forall|e1: EventRef, e2: EventRef| #[trigger]
            plan_edge(d, r, e1, e2) && fully_logged(d, r, e2) implies fence_chain(
            run_fences(r),
            e1,
            e2,
        ) by {
            assert(parts(d, r, e2) =~= parts(d, base, e2));
            assert(plan_edge(d, base, e1, e2) && fully_logged(d, base, e2));
        }
    }
    assert(fences_forward(r));
}

/// Helper: prepending the unfinished earlier all-reduce op to `aborted_run(true, true)` keeps the
/// host, naming and early-part conjuncts of `submission_prefix_rules`.
proof fn lemma_unfinished_earlier_host_and_early(r: Run, earlier: DeviceOp)
    requires
        ({
            let base = aborted_run(true, true);
            &&& earlier.step == 0 && earlier.plan == 0 && earlier.unit == 0 && earlier.local == 0
            &&& base.trace.ops.len() == 2
            &&& r == (Run {
                trace: DeviceTrace {
                    ops: seq![earlier, base.trace.ops[0], base.trace.ops[1]],
                    ..base.trace
                },
                ..base
            })
        }),
    ensures
        ({
            let d = aborted_deployment();
            &&& ops_name_events(r)
            &&& host_order_ok(d, r)
            &&& host_waits_ran(d, r)
            &&& host_parts_logged(d, r)
            &&& early_parts_apart(d, r)
        }),
{
    lemma_aborted_plans();
    lemma_aborted_run(true, true);
    lemma_aborted_ops(true, true);
    lemma_aborted_parts(true, true);
    let d = aborted_deployment();
    assert(r.trace.ops.len() == 3 && op_ref(r.trace.ops[0]) == at(0, 0) && op_ref(r.trace.ops[1])
        == at(1, 0) && op_ref(r.trace.ops[2]) == at(2, 0));
    assert(ops_name_events(r)) by {
        reveal(ops_name_events);
        assert(r.invocations[0] == invocation_for(0, cut_args()));
        assert(r.invocations[1] == invocation_for(1, cut_args()));
        assert(r.invocations[2] == invocation_for(2, cut_args()));
    }
    assert(host_order_ok(d, r)) by {
        reveal(host_order_ok);
        reveal(knew_done);
    }
    assert(host_waits_ran(d, r)) by {
        reveal(host_waits_ran);
    }
    assert(host_parts_logged(d, r)) by {
        reveal(host_parts_logged);
        assert forall|i: int, dev_x: DeviceId|
            0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(
                dev_x,
            ) && is_host(d.devices, dev_x) implies exists|n: int| #[trigger]
            logged(r.logs, dev_x, n, op_ref(r.trace.ops[i])) by {
            let k = r.trace.ops[i].step;
            assert(op_ref(r.trace.ops[i]) == at(k, 0) && handed(k, dev_x.0) && dev_x == dev(
                dev_x.0,
            ));
            assert(k == 2 && logged(r.logs, dev(0), 0, at(2, 0)));
        }
    }
    assert(early_parts_apart(d, r)) by {
        reveal(early_parts_apart);
        reveal(part_logged);
        reveal(op_present);
        assert forall|e: EventRef, x: DeviceId| #[trigger]
            part_logged(r.logs, (e, x)) implies op_present(r, e) by {
            let n = choose|n: int| #[trigger] logged(r.logs, x, n, e);
            assert(logged(aborted_run(true, true).logs, x, n, e));
            if e == at(0, 0) {
                assert(op_ref(r.trace.ops[0]) == e);
            } else if e == at(1, 0) {
                assert(op_ref(r.trace.ops[1]) == e);
            } else {
                assert(op_ref(r.trace.ops[2]) == e);
            }
        }
    }
}

/// Helper: for `aborted_run(true, true)` with replaced trace, every log entry is an unstaged `Op`
/// with empty waits, giving `kept_uploads_ok`, `slots_kept`, `waits_backed_by_tokens`,
/// `submitted_launches_ok` and `replays_match`.
proof fn lemma_unfinished_earlier_kept_slots_and_waits(trace: DeviceTrace)
    ensures
        ({
            let d = aborted_deployment();
            let base = aborted_run(true, true);
            let r = Run { trace, ..base };
            &&& kept_uploads_ok(d, r)
            &&& slots_kept(d, r)
            &&& waits_backed_by_tokens(d, r)
            &&& submitted_launches_ok(d, r)
            &&& replays_match(d, r)
        }),
{
    lemma_aborted_plans();
    lemma_aborted_run(true, true);
    lemma_aborted_rules(true, true);
    let d = aborted_deployment();
    let base = aborted_run(true, true);
    let r = Run { trace, ..base };
    lemma_same_non_trace_op_entries(d, base, trace);
    lemma_cards_kept(d, r);
    assert(slots_kept(d, r)) by {
        reveal(slots_kept);
    }
    assert(waits_backed_by_tokens(d, r)) by {
        reveal(waits_backed_by_tokens);
    }
}

/// Helper: prepending the unfinished earlier all-reduce op to `aborted_run(true, true)` preserves
/// `submission_prefix_rules`, `invocations_args_ok`, `seal_physical` and `knew_done`.
proof fn lemma_unfinished_earlier_rules(r: Run, earlier: DeviceOp)
    requires
        ({
            let base = aborted_run(true, true);
            &&& earlier.step == 0 && earlier.plan == 0 && earlier.unit == 0 && earlier.local == 0
            &&& base.trace.ops.len() == 2
            &&& r == (Run {
                trace: DeviceTrace {
                    ops: seq![earlier, base.trace.ops[0], base.trace.ops[1]],
                    ..base.trace
                },
                ..base
            })
        }),
    ensures
        ({
            let d = aborted_deployment();
            &&& submission_prefix_rules(d, r)
            &&& invocations_args_ok(d, r)
            &&& seal_physical(d)
            &&& knew_done(r, dev(0), 0, at(1, 0), dev(1))
        }),
{
    lemma_aborted_rules(true, true);
    lemma_aborted_done_prefix();
    let d = aborted_deployment();
    let base = aborted_run(true, true);
    let trace = r.trace;
    assert(r == (Run { trace, ..base }));
    lemma_same_non_trace_args(d, base, trace);
    lemma_unfinished_earlier_kept_slots_and_waits(trace);
    lemma_same_non_trace_uploads_and_tokens(d, base, trace);
    lemma_same_non_trace_waits_and_fences(d, base, trace);
    lemma_unfinished_earlier_host_and_early(r, earlier);
    lemma_unfinished_earlier_waits(r, earlier);
    reveal(submission_prefix_rules);
    assert(knew_done(r, dev(0), 0, at(1, 0), dev(1))) by {
        reveal(knew_done);
        let num = choose|num: nat| #[trigger]
            knew(base, dev(0), 0, Know::Done(base.sid, num, at(1, 0), dev(1)));
        assert(knew(r, dev(0), 0, Know::Done(r.sid, num, at(1, 0), dev(1))));
    }
}

/// Helper: in the 3-op unfinished-earlier run, the only `hb_edge` is from op 0 to op 1.
proof fn lemma_unfinished_earlier_hb_edges(r: Run, earlier: DeviceOp)
    requires
        ({
            let base = aborted_run(true, true);
            &&& earlier.step == 0 && earlier.plan == 0 && earlier.unit == 0 && earlier.local == 0
            &&& base.trace.ops.len() == 2
            &&& r == (Run {
                trace: DeviceTrace {
                    ops: seq![earlier, base.trace.ops[0], base.trace.ops[1]],
                    ..base.trace
                },
                ..base
            })
        }),
    ensures
        forall|j: int, j2: int|
            0 <= j < r.trace.ops.len() && 0 <= j2 < r.trace.ops.len() && hb_edge(
                aborted_deployment(),
                submitted_waits(r.logs),
                #[trigger] r.trace.ops[j],
                #[trigger] r.trace.ops[j2],
            ) ==> j == 0 && j2 == 1,
{
    lemma_aborted_plans();
    lemma_aborted_run(true, true);
    let d = aborted_deployment();
    reveal(submitted_waits);
    let f = submitted_waits(r.logs);
    assert(r.trace.ops.len() == 3 && op_ref(r.trace.ops[0]) == at(0, 0) && op_ref(r.trace.ops[1])
        == at(1, 0) && op_ref(r.trace.ops[2]) == at(2, 0));
    assert forall|j: int, j2: int|
        0 <= j < r.trace.ops.len() && 0 <= j2 < r.trace.ops.len() && hb_edge(
            d,
            f,
            #[trigger] r.trace.ops[j],
            #[trigger] r.trace.ops[j2],
        ) implies j == 0 && j2 == 1 by {
        let q = r.trace.ops[j2].plan;
        assert(d.plans[q as int] == lone_plan(q) && contract_of(d, q, 0).events[0].preds.len()
            == 0);
        let e1 = op_ref(r.trace.ops[j]);
        let e2 = op_ref(r.trace.ops[j2]);
        let (d1, d2) = choose|d1: DeviceId, d2: DeviceId| waits_for(r.logs, (e1, d1), (e2, d2));
        lemma_aborted_waits(true, true, (e1, d1), (e2, d2));
    }
}

/// Helper: for `aborted_run(true, true)` with the unfinished earlier op, any `order_meet` between
/// a part of step 0 and GPU 1's part of step 1 forces `d1 == dev(1)`.
proof fn lemma_unfinished_earlier_meet_is_dev1(r: Run, d1: DeviceId)
    requires
        r.invocations == aborted_run(true, true).invocations,
        parts(aborted_deployment(), r, at(0, 0)).contains(d1),
        order_meet(aborted_deployment(), r, (at(0, 0), d1), (at(1, 0), dev(1))),
    ensures
        d1 == dev(1),
{
    lemma_aborted_plans();
    lemma_aborted_run(true, true);
    lemma_aborted_parts(true, true);
    let d = aborted_deployment();
    assert(handed(0, d1.0) && d1 == dev(d1.0));
    assert(host_write_bytes(d, r, at(0, 0)) =~= ISet::empty() && host_write_bytes(d, r, at(1, 0))
        =~= ISet::empty()) by {
        reveal(host_write_bytes);
        reveal(event_writes_buffer);
        assert(event_of(d, r, at(0, 0)) == aborted_contract(0).events[0]);
        assert(event_of(d, r, at(1, 0)) == aborted_contract(1).events[0]);
    }
    reveal(order_meet);
    if d1 == dev(2) {
        assert(event_of(d, r, at(0, 0)) == aborted_contract(0).events[0]);
        assert(event_of(d, r, at(1, 0)) == aborted_contract(1).events[0]);
        assert forall|x: DeviceId| #[trigger] touches(d, r, at(0, 0), dev(2)).contains(x) implies x
            == dev(2) by {}
        assert forall|x: DeviceId| #[trigger] touches(d, r, at(1, 0), dev(1)).contains(x) implies x
            == dev(1) by {}
    }
}

/// Helper: prepending the unfinished earlier all-reduce op to `aborted_run(true, true)` keeps
/// `ordered_parts_have_waits`.
proof fn lemma_unfinished_earlier_waits(r: Run, earlier: DeviceOp)
    requires
        ({
            let base = aborted_run(true, true);
            &&& earlier.step == 0 && earlier.plan == 0 && earlier.unit == 0 && earlier.local == 0
            &&& base.trace.ops.len() == 2
            &&& r == (Run {
                trace: DeviceTrace {
                    ops: seq![earlier, base.trace.ops[0], base.trace.ops[1]],
                    ..base.trace
                },
                ..base
            })
        }),
    ensures
        ordered_parts_have_waits(aborted_deployment(), r),
{
    lemma_aborted_plans();
    lemma_aborted_run(true, true);
    lemma_aborted_parts(true, true);
    lemma_unfinished_earlier_hb_edges(r, earlier);
    let d = aborted_deployment();
    assert(r.trace.ops.len() == 3 && op_ref(r.trace.ops[0]) == at(0, 0) && op_ref(r.trace.ops[1])
        == at(1, 0) && op_ref(r.trace.ops[2]) == at(2, 0));
    reveal(ordered_parts_have_waits);
    let f = submitted_waits(r.logs);
    assert forall|i: int, i2: int, d1: DeviceId, d2: DeviceId|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] hb(
            d,
            f,
            r.trace,
            i,
            i2,
        ) && parts(d, r, op_ref(r.trace.ops[i])).contains(d1) && parts(
            d,
            r,
            op_ref(r.trace.ops[i2]),
        ).contains(d2) && part_logged(r.logs, (op_ref(r.trace.ops[i]), d1)) && part_logged(
            r.logs,
            (op_ref(r.trace.ops[i2]), d2),
        ) && #[trigger] order_meet(
            d,
            r,
            (op_ref(r.trace.ops[i]), d1),
            (op_ref(r.trace.ops[i2]), d2),
        ) implies part_path(
        r.logs,
        (op_ref(r.trace.ops[i]), d1),
        (op_ref(r.trace.ops[i2]), d2),
    ) by {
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
        assert(hb_edge(d, f, r.trace.ops[path[0]], r.trace.ops[path[1]]));
        assert(path[0] == 0 && path[1] == 1);
        if path.len() > 2 {
            assert(hb_edge(d, f, r.trace.ops[path[1]], r.trace.ops[path[2]]));
        }
        assert(i == 0 && i2 == 1);
        assert(handed(1, d2.0) && d2 == dev(d2.0) && d2 == dev(1));
        lemma_unfinished_earlier_meet_is_dev1(r, d1);
        lemma_aborted_waits(true, true, (at(0, 0), dev(1)), (at(1, 0), dev(1)));
        let p = seq![(at(0, 0), dev(1)), (at(1, 0), dev(1))];
        assert(p.len() == 2 && p[0] == (at(0, 0), dev(1)) && p.last() == (at(1, 0), dev(1)));
        assert(waits_for(r.logs, p[0], p[1]));
        reveal(part_path);
    }
}

/// **Refused by `completion_prefix_good`**: GPU 1's later kernel is in the trace and a host call
/// holds `Done` for it, while the earlier all-reduce on the same stream never ran (is missing from
/// the trace). Even though the later kernel itself finished in the trace, the all-before-good
/// completion duty refuses the run because its stream prefix did not finish good.
proof fn control_completion_prefix_refuses_missing_earlier_step()
    ensures
        ({
            let (d, r) = (aborted_deployment(), aborted_run(true, true));
            submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
                && !completion_prefix_good(d, r)
        }),
{
    lemma_aborted_rules(true, true);
    lemma_aborted_ops(true, true);
    lemma_aborted_done_prefix();
    let (d, r) = (aborted_deployment(), aborted_run(true, true));
    let a: Part = (at(0, 0), dev(1));
    let b: Part = (at(1, 0), dev(1));
    // Trace ops are only `at(1, 0)` and `at(2, 0)`; `a.0 = at(0, 0)` is absent.
    assert(r.trace.ops.len() == 2 && op_ref(r.trace.ops[0]) == at(1, 0) && op_ref(r.trace.ops[1])
        == at(2, 0));
    lemma_completion_prefix_refused(d, r, dev(0), 0, a, b);
}

/// **Refused by `completion_prefix_good`**: the earlier all-reduce on GPU 1's stream stands in the
/// trace as unfinished on GPU 1 (`unfinished.contains(dev(1))`), while the later kernel on the same
/// stream finished and a host call holds `Done` for it. The all-before-good duty refuses the run.
proof fn control_completion_prefix_refuses_unfinished_earlier_step()
    ensures
        ({
            let d = aborted_deployment();
            let base = aborted_run(true, true);
            let event = EventExecution {
                m0: empty_memory(),
                m1: empty_memory(),
                loads: ISet::empty(),
                stores: ISet::empty(),
            };
            let earlier = DeviceOp {
                step: 0,
                plan: 0,
                unfinished: ISet::empty().insert(dev(1)),
                ..ran(0, event)
            };
            let r = Run {
                trace: DeviceTrace {
                    ops: seq![earlier, base.trace.ops[0], base.trace.ops[1]],
                    ..base.trace
                },
                ..base
            };
            submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
                && !completion_prefix_good(d, r)
        }),
{
    lemma_aborted_ops(true, true);
    lemma_aborted_done_prefix();
    let d = aborted_deployment();
    let base = aborted_run(true, true);
    let event = EventExecution {
        m0: empty_memory(),
        m1: empty_memory(),
        loads: ISet::empty(),
        stores: ISet::empty(),
    };
    let earlier = DeviceOp {
        step: 0,
        plan: 0,
        unfinished: ISet::empty().insert(dev(1)),
        ..ran(0, event)
    };
    let trace = DeviceTrace {
        ops: seq![earlier, base.trace.ops[0], base.trace.ops[1]],
        ..base.trace
    };
    let r = Run { trace, ..base };
    lemma_unfinished_earlier_rules(r, earlier);
    let a: Part = (at(0, 0), dev(1));
    let b: Part = (at(1, 0), dev(1));
    assert(r.trace.ops.len() == 3 && op_ref(r.trace.ops[0]) == a.0
        && r.trace.ops[0].unfinished.contains(a.1) && op_ref(r.trace.ops[1]) == at(1, 0) && op_ref(
        r.trace.ops[2],
    ) == at(2, 0));
    lemma_completion_prefix_refused(d, r, dev(0), 0, a, b);
}

} // verus!
