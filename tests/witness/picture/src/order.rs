//! **The order of the run**: what the two logs hold, that every two operations are ordered by a
//! wait of the logs, and that the rules of a submitter (`submission_prefix_rules`) hold of them.
use crate::{data::*, events::*, run::*, views::*};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::plan_edges::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the logs hold
/// The number of operation `i`'s entry in its row's log.
pub open spec fn entry_no(i: nat) -> int {
    if i == 6 {
        0
    } else {
        i as int
    }
}

/// Operation `i` is logged.
pub proof fn lemma_log_has(i: nat)
    requires
        i < n_calls(),
    ensures
        logged(run().logs, row_of(i), entry_no(i), ref_of(i)) && run().logs[row_of(i)][entry_no(i)]
            == entry_at_log(i),
{
    reveal(entry_has);
}

/// So is every part of every operation.
pub proof fn lemma_parts_logged()
    ensures
        forall|i: int, x: DeviceId|
            0 <= i < n_calls() && #[trigger] parts(
                deployment(),
                run(),
                op_ref(run().trace.ops[i]),
            ).contains(x) ==> logged(run().logs, x, entry_no(i as nat), op_ref(run().trace.ops[i]))
                && run().logs[x][entry_no(i as nat)] == entry_at_log(i as nat),
{
    lemma_ops();
    assert forall|i: int, x: DeviceId|
        0 <= i < n_calls() && #[trigger] parts(
            deployment(),
            run(),
            op_ref(run().trace.ops[i]),
        ).contains(x) implies logged(run().logs, x, entry_no(i as nat), op_ref(run().trace.ops[i]))
        && run().logs[x][entry_no(i as nat)] == entry_at_log(i as nat) by {
        lemma_log_has(i as nat);
    }
}

/// The operation of entry `n` of row `x`'s log.
pub open spec fn logged_op(x: DeviceId, n: int) -> nat {
    if x == gpu() {
        n as nat
    } else {
        6
    }
}

/// The operation of a name.
pub open spec fn op_of(e: EventRef) -> nat {
    call_no(e.step, e.unit)
}

/// **What the logs hold, entry by entry**: each entry is one operation's, names it and nothing
/// else, and the only tokens that a call held are the host's, of the ends of the GPU's six calls.
pub proof fn lemma_logs()
    ensures
        forall|x: DeviceId, n: int|
            run().logs.contains_key(x) && 0 <= n < run().logs[x].len()
                ==> #[trigger] run().logs[x][n] == entry_at_log(logged_op(x, n)) && logged_op(x, n)
                < n_calls() && x == row_of(logged_op(x, n)) && n == entry_no(logged_op(x, n)),
        forall|x: DeviceId, n: int, e: EventRef| #[trigger]
            logged(run().logs, x, n, e) ==> run().logs.contains_key(x) && 0 <= n
                < run().logs[x].len() && e == ref_of(logged_op(x, n)) && op_of(e) == logged_op(x, n)
                && op_of(e) < n_calls() && x == row_of(op_of(e)) && n == entry_no(op_of(e)),
        forall|x: DeviceId, n: int, k: Know| #[trigger]
            knew(run(), x, n, k) <==> x == host() && n == 0 && k is Done && k->Done_1 < 6 && k
                == Know::Done(0, k->Done_1, ref_of(k->Done_1), gpu()),
        forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
            knew_done(run(), x, n, e, y) ==> x == host() && n == 0 && op_of(e) < 6 && e == ref_of(
                op_of(e),
            ) && y == gpu(),
{
    reveal(entry_has);
    let r = run();
    assert forall|x: DeviceId, n: int, k: Know| #[trigger]
        knew(r, x, n, k) <==> x == host() && n == 0 && k is Done && k->Done_1 < 6 && k
            == Know::Done(0, k->Done_1, ref_of(k->Done_1), gpu()) by {}
    assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
        knew_done(r, x, n, e, y) implies x == host() && n == 0 && op_of(e) < 6 && e == ref_of(
        op_of(e),
    ) && y == gpu() by {
        reveal(knew_done);
        let num = choose|num: nat| #[trigger] knew(r, x, n, Know::Done(r.sid, num, e, y));
    }
}

// ---------------------------------------------------------------- Waits
/// **Of two operations the later one waits for the earlier one.**
pub proof fn lemma_waits(i: nat, j: nat)
    requires
        i < j < n_calls(),
    ensures
        waits_for(run().logs, (ref_of(i), row_of(i)), (ref_of(j), row_of(j))),
        run_fences(run()).contains((ref_of(i), ref_of(j))) && submitted_waits(run().logs).contains(
            (ref_of(i), ref_of(j)),
        ),
        part_path(run().logs, (ref_of(i), row_of(i)), (ref_of(j), row_of(j))),
{
    let (l, a, b): (_, Part, Part) = (run().logs, (ref_of(i), row_of(i)), (ref_of(j), row_of(j)));
    lemma_log_has(i);
    lemma_log_has(j);
    if j < 6 {
        assert(stream_wait(l, a, b)) by {
            reveal(stream_wait);
            assert(logged(l, a.1, i as int, a.0) && logged(l, b.1, j as int, b.0));
        }
    } else {
        assert(host_seen_wait(l, a, b)) by {
            reveal(host_seen_wait);
            assert(entry_waits(l[b.1][0]).contains(Wait::HostObserved(ref_of(i), gpu())));
            assert(logged(l, b.1, 0, b.0));
        }
    }
    assert(waits_for(l, a, b)) by {
        reveal(waits_for);
        reveal(wait_kind);
    }
    reveal(submitted_waits);
    reveal(run_fences);
    assert(waits_for(l, ((ref_of(i), ref_of(j)).0, a.1), ((ref_of(i), ref_of(j)).1, b.1)));
    let path = seq![a, b];
    assert(part_link(l, path, 0));
    assert(path.len() >= 2 && path[0] == a && path.last() == b);
}

/// Who waits comes later.
pub proof fn lemma_waits_order(a: Part, b: Part)
    requires
        waits_for(run().logs, a, b),
    ensures
        op_of(a.0) < op_of(b.0) < n_calls() && a.0 == ref_of(op_of(a.0)) && b.0 == ref_of(
            op_of(b.0),
        ) && a.1 == row_of(op_of(a.0)) && b.1 == row_of(op_of(b.0)),
{
    let l = run().logs;
    lemma_logs();
    reveal(waits_for);
    reveal(wait_kind);
    reveal(stream_wait);
    reveal(captured_wait);
    reveal(device_wait);
    if !stream_wait(l, a, b) {
        reveal(host_seen_wait);
        let w = Wait::HostObserved(a.0, a.1);
        let n = choose|n: int| #[trigger]
            logged(l, b.1, n, b.0) && (entry_waits(l[b.1][n]).contains(w) || exists|n0: int|
                0 <= n0 < n && #[trigger] entry_saw(l[b.1][n0]).contains(a.0));
        let j = choose|j: nat| j < 6 && w == Wait::HostObserved(#[trigger] ref_of(j), gpu());
    }
}

/// A fence goes forward.
pub proof fn lemma_fence_order(e: EventRef, e2: EventRef)
    requires
        run_fences(run()).contains((e, e2)),
    ensures
        ref_lt(e, e2),
{
    reveal(run_fences);
    reveal(submitted_waits);
    let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger]
        waits_for(run().logs, ((e, e2).0, x), ((e, e2).1, y));
    lemma_waits_order((e, x), (e2, y));
}

/// Between two operations there is an edge.
proof fn lemma_edge(i: int, j: int)
    requires
        0 <= i < j < n_calls(),
    ensures
        hb_edge(deployment(), run_fences(run()), run().trace.ops[i], run().trace.ops[j])
            && run().trace.ops.len() == n_calls(),
{
    lemma_op(i as nat);
    lemma_op(j as nat);
    lemma_waits(i as nat, j as nat);
}

/// One edge is a path, in any trace.
proof fn lemma_edge_is_path(d: Deployment, f: Fences, t: DeviceTrace, i: int, j: int)
    requires
        0 <= i < t.ops.len() && 0 <= j < t.ops.len() && hb_edge(d, f, t.ops[i], t.ops[j]),
    ensures
        hb(d, f, t, i, j),
{
    let path = seq![i, j];
    assert(path.len() >= 2 && path[0] == i && path.last() == j);
}

/// **An operation happens before each later one.**
pub proof fn lemma_before(i: int, j: int)
    requires
        0 <= i < j < n_calls(),
    ensures
        hb(deployment(), run_fences(run()), run().trace, i, j),
{
    lemma_edge(i, j);
    lemma_edge_is_path(deployment(), run_fences(run()), run().trace, i, j);
}

/// An edge of the plan goes forward too.
proof fn lemma_planned_order(i: nat, j: nat)
    requires
        i < n_calls() && j < n_calls() && record_of(i) == record_of(j),
        deployment().plans[record_of(i) as int].sync.contains((unit_of(i), unit_of(j))),
    ensures
        i < j,
{
    lemma_plans();
}

/// One edge goes forward.
proof fn lemma_edge_order(i: int, j: int)
    requires
        0 <= i < n_calls() && 0 <= j < n_calls(),
        hb_edge(deployment(), run_fences(run()), run().trace.ops[i], run().trace.ops[j]),
    ensures
        i < j,
{
    lemma_op(i as nat);
    lemma_op(j as nat);
    lemma_ref_order(i as nat, j as nat);
    if run_fences(run()).contains((ref_of(i as nat), ref_of(j as nat))) {
        lemma_fence_order(ref_of(i as nat), ref_of(j as nat));
    } else {
        lemma_no_facts(i as nat, mem(0), args());
        lemma_planned_order(i as nat, j as nat);
    }
}

/// A path goes forward if every edge does, in any trace.
proof fn lemma_path_order(d: Deployment, f: Fences, t: DeviceTrace, path: Seq<int>, n: int)
    requires
        1 <= n < path.len(),
        forall|a: int, b: int|
            0 <= a < t.ops.len() && 0 <= b < t.ops.len() && #[trigger] hb_edge(
                d,
                f,
                t.ops[a],
                t.ops[b],
            ) ==> a < b,
        forall|k: int| 0 <= k < path.len() ==> 0 <= #[trigger] path[k] < t.ops.len(),
        forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(d, f, t.ops[path[k]], t.ops[path[k + 1]]),
    ensures
        path[0] < path[n],
    decreases n,
{
    assert(hb_edge(d, f, t.ops[path[n - 1]], t.ops[path[n - 1 + 1]]));
    if n > 1 {
        lemma_path_order(d, f, t, path, n - 1);
    }
}

/// So who happens before comes first, in any trace whose edges go forward.
proof fn lemma_forward(d: Deployment, f: Fences, t: DeviceTrace, i: int, j: int)
    requires
        hb(d, f, t, i, j),
        forall|a: int, b: int|
            0 <= a < t.ops.len() && 0 <= b < t.ops.len() && #[trigger] hb_edge(
                d,
                f,
                t.ops[a],
                t.ops[b],
            ) ==> a < b,
    ensures
        0 <= i < j < t.ops.len(),
{
    let path = choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == i && path.last() == j && (forall|k: int|
            0 <= k < path.len() ==> 0 <= #[trigger] path[k] < t.ops.len()) && (forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(d, f, t.ops[path[k]], t.ops[path[k + 1]]));
    lemma_path_order(d, f, t, path, path.len() - 1);
}

/// Every edge of the run goes forward.
proof fn lemma_edges_forward()
    ensures
        run().trace.ops.len() == n_calls(),
        forall|a: int, b: int|
            0 <= a < n_calls() && 0 <= b < n_calls() && #[trigger] hb_edge(
                deployment(),
                run_fences(run()),
                run().trace.ops[a],
                run().trace.ops[b],
            ) ==> a < b,
{
    assert forall|a: int, b: int|
        0 <= a < n_calls() && 0 <= b < n_calls() && #[trigger] hb_edge(
            deployment(),
            run_fences(run()),
            run().trace.ops[a],
            run().trace.ops[b],
        ) implies a < b by {
        lemma_edge_order(a, b);
    }
    lemma_ops();
}

/// **Who happens before comes first.**
pub proof fn lemma_before_order(i: int, j: int)
    requires
        hb(deployment(), run_fences(run()), run().trace, i, j),
    ensures
        0 <= i < j < n_calls(),
{
    lemma_edges_forward();
    lemma_forward(deployment(), run_fences(run()), run().trace, i, j);
}

// ---------------------------------------------------------------- What each call received
/// The one launch of a call is on its own row.
pub proof fn lemma_one_launch(i: nat)
    requires
        i < n_calls(),
    ensures
        launches_on(call(i).launches, row_of(i)) == seq![0int],
{
    lemma_launch(i);
    reveal_with_fuel(Seq::filter, 2);
}

/// Every word of a call has a value that its width holds.
proof fn lemma_words(i: nat)
    requires
        i < n_calls(),
    ensures
        slot_words_valid(sent(i).words),
{
    reveal(slot_words_valid);
    reveal(slot_word_valid);
    reveal(received);
    let ws = sent(i).words;
    assert forall|k: int| 0 <= k < ws.len() implies slot_word_valid(#[trigger] ws[k]) by {
        lemma_slots(i);
        let s = slots_of(i)[k];
        lemma_flat(mem(i), args(), Seq::empty(), constant_linear(0));
        lemma_flat(mem(i), args(), Seq::empty(), constant_linear(1));
        lemma_constant_linear_value(args(), Seq::empty(), 0);
        lemma_constant_linear_value(args(), Seq::empty(), 1);
        if let ArgSlot::Ptr { buffer, offset } = s {
            lemma_uses(i, buffer.0);
        }
    }
}

/// **A call received what its plan asks for.**
pub proof fn lemma_sent(i: nat)
    requires
        i < n_calls(),
    ensures
        calls_match_launches(deployment(), run(), ref_of(i), row_of(i), seq![sent(i)]),
        deployment().contracts.contains_key(
            plan_unit(
                deployment(),
                run().invocations[ref_of(i).step as int].plan,
                ref_of(i).unit as int,
            ).contract,
        ),
{
    lemma_op(i);
    lemma_one_launch(i);
    lemma_launch(i);
    lemma_words(i);
    reveal(sent_matches);
    reveal(calls_match_launches);
}

/// No operation uploads anything, and nothing is staged.
pub proof fn lemma_no_upload(e: EventRef)
    requires
        is_event(deployment(), run(), e),
    ensures
        !is_upload(deployment(), run(), e),
{
    let i = lemma_ref(e);
    lemma_op(i);
    lemma_launch(i);
    reveal(is_upload);
    assert forall|b: BufferId|
        i == 5 && cells_in(#[trigger] call(i).writes[0].write_units, b) implies is_host(
        devices(),
        buffer_device(frame(), b),
    ) by {
        lemma_view_buffer(output_at(5), b);
    }
}

/// Call `i` of the run is an event of one card, whose one launch was sent as the log says; it
/// uploads nothing and speaks to no other card.
spec fn call_as_logged(d: Deployment, r: Run, i: nat) -> bool {
    is_event(d, r, ref_of(i)) && !is_upload(d, r, ref_of(i)) && comm_of(d, r, ref_of(i)) is None
        && parts(d, r, ref_of(i)).contains(row_of(i)) && calls_match_launches(
        d,
        r,
        ref_of(i),
        row_of(i),
        seq![sent(i)],
    ) && d.contracts.contains_key(
        plan_unit(d, r.invocations[ref_of(i).step as int].plan, ref_of(i).unit as int).contract,
    )
}

/// So is each of them.
proof fn lemma_call_as_logged(i: nat)
    requires
        i < n_calls(),
    ensures
        call_as_logged(deployment(), run(), i),
{
    lemma_op(i);
    lemma_launch(i);
    lemma_sent(i);
    lemma_no_upload(ref_of(i));
}

/// No event of the run speaks to another card, so none is out of order there.
proof fn lemma_no_talk()
    ensures
        comm_ordered(deployment(), run()),
{
    let (d, r) = (deployment(), run());
    reveal(comm_ordered);
    assert forall|e: EventRef, y: DeviceId|
        is_event(d, r, e) && #[trigger] parts(d, r, e).contains(y) implies comm_of(
        d,
        r,
        e,
    ) is None by {
        let i = lemma_ref(e);
        lemma_call_as_logged(i);
    }
}

/// What was handed over is what the plan launches.
proof fn lemma_launches_submitted()
    ensures
        submitted_launches_ok(deployment(), run()),
{
    let (d, r) = (deployment(), run());
    lemma_logs();
    assert forall|i: nat| i < n_calls() implies is_event(d, r, #[trigger] ref_of(i)) && !is_upload(
        d,
        r,
        ref_of(i),
    ) && comm_of(d, r, ref_of(i)) is None && parts(d, r, ref_of(i)).contains(row_of(i))
        && calls_match_launches(d, r, ref_of(i), row_of(i), seq![sent(i)])
        && d.contracts.contains_key(
        plan_unit(d, r.invocations[ref_of(i).step as int].plan, ref_of(i).unit as int).contract,
    ) by {
        lemma_call_as_logged(i);
    }
}

/// No call is handed over twice, and each log is in order.
proof fn lemma_logs_in_order()
    ensures
        submissions_at_most_once(run()) && logs_ordered(run()),
{
    lemma_logs();
    reveal(submissions_at_most_once);
    reveal(logs_ordered);
}

/// No log replays a recorded plan that is not the one asked for.
proof fn lemma_replays_right()
    ensures
        replays_match(deployment(), run()),
{
    let (d, r) = (deployment(), run());
    lemma_logs();
    assert forall|i: nat| i < n_calls() implies is_event(d, r, #[trigger] ref_of(i)) && !is_upload(
        d,
        r,
        ref_of(i),
    ) && comm_of(d, r, ref_of(i)) is None && parts(d, r, ref_of(i)).contains(row_of(i))
        && calls_match_launches(d, r, ref_of(i), row_of(i), seq![sent(i)])
        && d.contracts.contains_key(
        plan_unit(d, r.invocations[ref_of(i).step as int].plan, ref_of(i).unit as int).contract,
    ) by {
        lemma_call_as_logged(i);
    }
    reveal(replays_match);
    reveal(replay_ok);
}

/// Nothing is uploaded, so nothing is out of place in a staging slot.
proof fn lemma_no_uploads()
    ensures
        uploads_staged(deployment(), run()) && kept_uploads_ok(deployment(), run()) && slots_kept(
            deployment(),
            run(),
        ),
{
    let (d, r) = (deployment(), run());
    lemma_logs();
    assert forall|i: nat| i < n_calls() implies is_event(d, r, #[trigger] ref_of(i)) && !is_upload(
        d,
        r,
        ref_of(i),
    ) && comm_of(d, r, ref_of(i)) is None && parts(d, r, ref_of(i)).contains(row_of(i))
        && calls_match_launches(d, r, ref_of(i), row_of(i), seq![sent(i)])
        && d.contracts.contains_key(
        plan_unit(d, r.invocations[ref_of(i).step as int].plan, ref_of(i).unit as int).contract,
    ) by {
        lemma_call_as_logged(i);
    }
    reveal(uploads_staged);
    reveal(kept_uploads_ok);
    reveal(kept_upload);
    reveal(slots_kept);
}

// ---------------------------------------------------------------- The rules
/// The rules about the entries.
proof fn lemma_entry_rules()
    ensures
        submitted_launches_ok(deployment(), run()) && submissions_at_most_once(run())
            && logs_ordered(run()) && replays_match(deployment(), run()),
        uploads_staged(deployment(), run()) && kept_uploads_ok(deployment(), run()) && slots_kept(
            deployment(),
            run(),
        ) && comm_ordered(deployment(), run()),
{
    lemma_launches_submitted();
    lemma_logs_in_order();
    lemma_replays_right();
    lemma_no_uploads();
    lemma_no_talk();
}

/// **The tokens that a call held are of entries that stand in the logs before it.**
proof fn lemma_tokens()
    ensures
        tokens_ok(run()),
{
    let r = run();
    lemma_logs();
    reveal(tokens_ok);
    assert forall|x: DeviceId, n: int, k: Know| #[trigger] knew(r, x, n, k) implies k->Done_0
        == r.sid && k->Done_1 < entry_num(r.logs[x][n]) && exists|n0: int| #[trigger]
        logged(r.logs, k->Done_3, n0, k->Done_2) && entry_num(r.logs[k->Done_3][n0])
            == k->Done_1 by {
        let j = k->Done_1;
        lemma_log_has(j);
        lemma_log_has(6);
        assert(logged(r.logs, k->Done_3, j as int, k->Done_2));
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
        assert(e == ref_of(num) && e2 == ref_of(6));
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
        knew(r, x, n, Know::Submitted(s, num, e, y)) && #[trigger] logged(
            r.logs,
            y,
            n0,
            e2,
        ) implies false by {}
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
        assert(r.logs[y][n0] == entry_at_log(logged_op(y, n0)));
        assert(e2 == e);
    }
}

/// The rules about the waits and the tokens.
proof fn lemma_wait_rules()
    ensures
        waits_named(deployment(), run()) && tokens_ok(run()) && waits_backed_by_tokens(
            deployment(),
            run(),
        ) && fences_forward(run()),
{
    lemma_plans();
    let (d, r) = (deployment(), run());
    lemma_logs();
    // A wait is the host's, for the end of a call of the GPU, which it held.
    assert forall|x: DeviceId, n: int, w: Wait|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() && #[trigger] entry_waits(
            r.logs[x][n],
        ).contains(w) implies x == host() && n == 0 && op_of(wait_ref(w)) < 6 && w
        == Wait::HostObserved(ref_of(op_of(wait_ref(w))), gpu()) && is_event(d, r, wait_ref(w))
        && parts(d, r, wait_ref(w)).contains(wait_dev(w)) && logged(
        r.logs,
        wait_dev(w),
        entry_no(op_of(wait_ref(w))),
        wait_ref(w),
    ) && complete(d, r, r.sid, done_at(r, x, n), wait_ref(w)) by {
        let j = choose|j: nat| j < 6 && w == Wait::HostObserved(#[trigger] ref_of(j), gpu());
        lemma_op(j);
        lemma_launch(j);
        lemma_log_has(j);
        assert(knew(r, host(), 0, Know::Done(0, j, ref_of(j), gpu())));
        assert(knew_done(r, host(), 0, ref_of(j), gpu())) by {
            reveal(knew_done);
        }
        reveal(complete);
    }
    reveal(waits_named);
    reveal(waits_backed_by_tokens);
    lemma_tokens();
    assert forall|e: EventRef, e2: EventRef| #[trigger]
        run_fences(r).contains((e, e2)) implies ref_lt(e, e2) by {
        lemma_fence_order(e, e2);
    }
}

/// An edge of a plan goes forward.
proof fn lemma_plan_edge(e1: EventRef, e2: EventRef)
    requires
        plan_edge(deployment(), run(), e1, e2),
    ensures
        op_of(e1) < op_of(e2) < n_calls() && e1 == ref_of(op_of(e1)) && e2 == ref_of(op_of(e2)),
{
    let i = lemma_ref(e1);
    let j = lemma_ref(e2);
    lemma_op(i);
    lemma_op(j);
    assert(contract(j).events[0].preds.len() == 0);
}

/// One fence is a chain of fences, in any logs.
proof fn lemma_one_fence(f: Fences, e1: EventRef, e2: EventRef)
    requires
        f.contains((e1, e2)),
    ensures
        fence_chain(f, e1, e2),
{
    reveal(fence_chain);
    let p = seq![e1, e2];
    assert(f.contains((p[0], p[1])));
    assert(p.len() >= 2 && p[0] == e1 && p.last() == e2);
}

/// The logs wait wherever a plan has an edge.
proof fn lemma_edges_logged()
    ensures
        plan_edges_logged(deployment(), run()),
{
    let (d, r) = (deployment(), run());
    reveal(plan_edges_logged);
    assert forall|e1: EventRef, e2: EventRef| #[trigger]
        plan_edge(d, r, e1, e2) && fully_logged(d, r, e2) implies fence_chain(
        run_fences(r),
        e1,
        e2,
    ) by {
        lemma_plan_edge(e1, e2);
        lemma_waits(op_of(e1), op_of(e2));
        lemma_one_fence(run_fences(r), e1, e2);
    }
}

/// And wherever the memory asks for an order.
proof fn lemma_cover()
    ensures
        waits_cover_hb(deployment(), run()),
{
    let (d, r) = (deployment(), run());
    lemma_edges_logged();
    lemma_ops();
    reveal(ordered_parts_have_waits);
    assert(run_fences(r) == submitted_waits(r.logs)) by {
        reveal(run_fences);
    }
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
        lemma_before_order(i, i2);
        lemma_waits(i as nat, i2 as nat);
    }
}

/// **What the host did stands in its log, in order.**
pub proof fn lemma_host_rules()
    ensures
        host_order_ok(deployment(), run()) && host_waits_ran(deployment(), run())
            && host_parts_logged(deployment(), run()),
{
    lemma_plans();
    let (d, r) = (deployment(), run());
    lemma_logs();
    reveal(host_order_ok);
    reveal(host_waits_ran);
    reveal(host_parts_logged);
    lemma_ops();
    lemma_parts_logged();
}

/// Each operation is one event of the records, and each event has its operation.
pub proof fn lemma_names()
    ensures
        ops_name_events(run()) && early_parts_apart(deployment(), run()),
{
    lemma_plans();
    let (d, r) = (deployment(), run());
    lemma_ops();
    reveal(ops_name_events);
    reveal(early_parts_apart);
    assert forall|e: EventRef| is_event(d, r, e) implies #[trigger] op_present(r, e) by {
        let i = lemma_ref(e);
        reveal(op_present);
        assert(op_ref(r.trace.ops[i as int]) == e);
    }
}

/// **The submitter's rules hold.**
pub proof fn lemma_rules()
    ensures
        submission_prefix_rules(deployment(), run()),
{
    lemma_entry_rules();
    lemma_wait_rules();
    lemma_cover();
    lemma_host_rules();
    lemma_names();
    reveal(submission_prefix_rules);
}

// ---------------------------------------------------------------- What the driver said, and the
// order of the GPU
/// **The tokens that the host held are true.**
pub proof fn lemma_true_order()
    ensures
        completion_reports_truthful(deployment(), run()),
{
    lemma_plans();
    let (d, r) = (deployment(), run());
    lemma_ops();
    lemma_logs();
    // The operation of a name stands in the trace at its number.
    assert forall|e: EventRef| op_of(e) < n_calls() && e == ref_of(op_of(e)) implies op_ref(
        #[trigger] r.trace.ops[op_of(e) as int],
    ) == e by {}
    reveal(completion_reports_truthful);
    assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
        knew_done(r, x, n, e, y) implies exists|i: int|
        0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(y) by {
        assert(op_ref(r.trace.ops[op_of(e) as int]) == e);
    }
}

/// **And the GPU ran in the order of its log.**
pub proof fn lemma_device_order()
    ensures
        device_respects_waits(deployment(), run()),
{
    lemma_plans();
    let (d, r) = (deployment(), run());
    lemma_ops();
    assert forall|a: Part, b: Part| #[trigger] device_order_wait(r.logs, a, b) implies op_of(a.0)
        < op_of(b.0) < n_calls() && a.0 == ref_of(op_of(a.0)) by {
        reveal(waits_for);
        reveal(wait_kind);
        lemma_waits_order(a, b);
    }
    reveal(device_waits_ran);
    assert forall|i2: int, e: EventRef, d1: DeviceId, d2: DeviceId|
        0 <= i2 < r.trace.ops.len() && #[trigger] device_order_wait(
            r.logs,
            (e, d1),
            (op_ref(r.trace.ops[i2]), d2),
        ) implies exists|i: int|
        0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(d1) by {
        assert(op_ref(r.trace.ops[op_of(e) as int]) == e);
    }
}

} // verus!
