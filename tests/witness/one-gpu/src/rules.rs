//! **What the devices did with what was submitted**, of every run like the example's
//! (`like::run_like`): each call that a row made is its plan's, the trace runs in the order of the
//! logs, each op kept to its contract's bytes, and a completion that a call held is of an event
//! that had finished. Every lemma takes the plans as `plans::runs_on` states them, and of the logs
//! what `like::logs_fit` says.
#[cfg(verus_keep_ghost)]
use {
    coral_spec::execution::plan_verifier::*, coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*, coral_spec::execution::run::*,
    coral_spec::execution::run::past_run::*, super::like::*, super::plans::*, super::run::*,
    super::stated::lemma_run_decides, super::world::*,
};
#[cfg(verus_keep_ghost)]
use {
    coral_theorems::execution::run::*,
    coral_theorems::execution::run::past_run::*,
    coral_spec::execution::host::{kept_slots_truthful, HostWorkEntry},
    coral_spec::execution::run::host_static::*,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Order
/// An earlier event has an earlier name, and no two events have one name.
pub proof fn lemma_ref_order(i: nat, i2: nat)
    requires
        i < n_events(),
        i2 < n_events(),
    ensures
        ref_lt(ref_of(i), ref_of(i2)) <==> i < i2,
        ref_of(i) == ref_of(i2) <==> i == i2,
{
}

/// Every op of the trace is its event, and finished.
pub proof fn lemma_op_done(i: int)
    requires
        0 <= i < run_device_trace().ops.len(),
    ensures
        i < n_events() && op_ref(run_device_trace().ops[i]) == ref_of(i as nat)
            && run_device_trace().ops[i].unfinished == ISet::<DeviceId>::empty(),
{
    lemma_run_device_trace();
    lemma_op_event(i as nat);
}

/// Event `e` of the run has its op, which finished.
proof fn lemma_op_of(e: EventRef, x: DeviceId) -> (i: int)
    requires
        run_part(e, x),
    ensures
        0 <= i < run_device_trace().ops.len() && op_ref(run_device_trace().ops[i]) == e
            && run_device_trace().ops[i].unfinished == ISet::<DeviceId>::empty(),
{
    lemma_run_device_trace();
    lemma_unit_at(e.step, e.unit);
    lemma_op_done(index_of(e) as int);
    index_of(e) as int
}

/// Two ops are in the order of their events.
proof fn lemma_op_order(i: int, i2: int)
    requires
        0 <= i < run_device_trace().ops.len() && 0 <= i2 < run_device_trace().ops.len(),
    ensures
        ref_lt(op_ref(run_device_trace().ops[i]), op_ref(run_device_trace().ops[i2])) <==> i < i2,
        op_ref(run_device_trace().ops[i]) == op_ref(run_device_trace().ops[i2]) <==> i == i2,
{
    lemma_op_done(i);
    lemma_op_done(i2);
    lemma_ref_order(i as nat, i2 as nat);
}

// ---------------------------------------------------------------- What the calls were
/// The one launch of an event of one launch is on its own row.
proof fn lemma_one_launch(ls: Seq<Launch>, x: DeviceId)
    requires
        ls.len() == 1 && ls[0].device == x,
    ensures
        launches_on(ls, x) == seq![0int],
{
    let all = Seq::new(ls.len(), |i: int| i);
    assert(all =~= Seq::<int>::empty().push(0int));
    let keep = |i: int| ls[i].device == x;
    assert(all.drop_last() =~= Seq::<int>::empty());
    reveal_with_fuel(Seq::filter, 2);
    assert(all.filter(keep) =~= seq![0int]);
}

/// Every word of a call has a value that its width holds, and no call is a collective's.
proof fn lemma_words_ok(j: nat)
    requires
        j < n_events(),
    ensures
        slot_words_valid(sent_of(j).words) && sent_of(j).comm is None,
{
    reveal(slot_words_valid);
    reveal(slot_word_valid);
    lemma_event_at(j);
    let ws = sent_of(j).words;
    assert forall|k: int| 0 <= k < ws.len() implies slot_word_valid(#[trigger] ws[k]) by {
        assert(k == 0 || k == 1 || k == 2 || k == 3 || k == 4 || k == 5);
    }
}

/// The call of event `j`, as its entry has it, is what its launch asks for.
proof fn lemma_sent(d: Deployment, r: Run, j: nat)
    requires
        runs_on(d) && steps_like(r),
        j < n_events(),
    ensures
        calls_match_launches(d, r, ref_of(j), row_of(j), part_sent(j)),
        d.contracts.contains_key(plan_unit(d, plan_of(record_of(j)), unit_of(j) as int).contract),
{
    hide(sent_of);
    lemma_event_in(d, r, j);
    lemma_one_launch(event_in(d, j).launches, row_of(j));
    assert(event_right(d, j));
    reveal(event_right);
    lemma_words_ok(j);
    reveal(sent_matches);
    reveal(calls_match_launches);
    let l = event_in(d, j).launches[0];
    assert(received(l, run_args(record_of(j)), run_mem(j)) == sent_of(j).words);
    assert(comm_at(event_in(d, j).launches, 0) is None);
    assert(sent_matches(d, r, ref_of(j), 0, sent_of(j)));
}

/// The call of one entry is its plan's.
proof fn lemma_submitted_one(d: Deployment, r: Run, x: DeviceId, at: EventRef)
    requires
        runs_on(d) && run_like(r),
        run_part(at, x),
    ensures
        is_event(d, r, at) && parts(d, r, at).contains(x) && calls_match_launches(
            d,
            r,
            at,
            x,
            part_sent(index_of(at)),
        ),
        d.contracts.contains_key(
            plan_unit(d, r.invocations[at.step as int].plan, at.unit as int).contract,
        ),
        staged_of(index_of(at)) is Some ==> is_upload(d, r, at),
{
    let j = index_of(at);
    lemma_unit_at(at.step, at.unit);
    assert(at == ref_of(j));
    lemma_event_in(d, r, j);
    lemma_uploads(d, r, j);
    lemma_sent(d, r, j);
}

/// **Each entry is its plan's**: the event is one of the record's, on its own row, and the call
/// received what the plan asks for. A note names events of one record.
pub proof fn lemma_submitted(d: Deployment, r: Run)
    requires
        runs_on(d) && run_like(r),
    ensures
        submitted_launches_ok(d, r),
{
    reveal(items_there);
    reveal(items_whole);
    reveal(logs_fit);
    assert forall|x: DeviceId, n: int|
        #![trigger r.logs[x][n]]
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() implies entry_right(
        d,
        r,
        x,
        r.logs[x][n],
    ) by {
        assert(entry_fits(r, r.logs[x][n], x));
        match r.logs[x][n] {
            Submission::Op { at, .. } => lemma_submitted_one(d, r, x, at),
            Submission::Replay { .. } => lemma_submitted_replay(d, r, x, r.logs[x][n]),
            Submission::Saw { .. } => {},
        }
    }
}

/// Item `q` of a replay's list is the one launch of its event, on row `x`, of record `k`.
#[verifier::opaque]
spec fn item_right(d: Deployment, r: Run, x: DeviceId, q: (EventRef, nat), k: nat) -> bool {
    &&& is_event(d, r, q.0) && d.contracts.contains_key(
        plan_unit(d, r.invocations[q.0.step as int].plan, q.0.unit as int).contract,
    )
    &&& q.1 == 0 && event_of(d, r, q.0).launches.len() == 1 && event_of(
        d,
        r,
        q.0,
    ).launches[0].device == x && q.0.step == k
}

/// An item that fits (`replays_event`) is right (`item_right`).
proof fn lemma_item_right(d: Deployment, r: Run, x: DeviceId, q: (EventRef, nat), k: nat)
    requires
        runs_on(d) && run_like(r),
        replays_event(q, x, k),
    ensures
        item_right(d, r, x, q, k),
{
    reveal(item_right);
    let j = index_of(q.0);
    lemma_submitted_one(d, r, x, q.0);
    lemma_unit_at(q.0.step, q.0.unit);
    assert(q.0 == ref_of(j));
    lemma_event_in(d, r, j);
}

/// Each item of a replay's list is a launch of an event of one record, on row `x`. Opaque, as
/// `items_whole` is: each of the two, open beside the other, gives it new terms without end.
#[verifier::opaque]
spec fn items_there(d: Deployment, r: Run, x: DeviceId, at: Seq<(EventRef, nat)>) -> bool {
    forall|j: int|
        0 <= j < at.len() ==> is_event(d, r, (#[trigger] at[j]).0) && d.contracts.contains_key(
            plan_unit(d, r.invocations[at[j].0.step as int].plan, at[j].0.unit as int).contract,
        ) && at[j].1 < event_of(d, r, at[j].0).launches.len() && event_of(
            d,
            r,
            at[j].0,
        ).launches[at[j].1 as int].device == x && at[j].0.step == at[0].0.step
}

/// Each launch of these events on row `x` is an item.
#[verifier::opaque]
spec fn items_whole(d: Deployment, r: Run, x: DeviceId, at: Seq<(EventRef, nat)>) -> bool {
    forall|j: int, l: int|
        0 <= j < at.len() && 0 <= l < event_of(d, r, at[j].0).launches.len() && #[trigger] event_of(
            d,
            r,
            at[j].0,
        ).launches[l].device == x ==> exists|j2: int|
            0 <= j2 < at.len() && #[trigger] at[j2] == (at[j].0, l as nat)
}

/// Items that are all right satisfy `items_there`.
proof fn lemma_items_there(d: Deployment, r: Run, x: DeviceId, at: Seq<(EventRef, nat)>)
    requires
        forall|i: int| 0 <= i < at.len() ==> item_right(d, r, x, #[trigger] at[i], at[0].0.step),
    ensures
        items_there(d, r, x, at),
{
    reveal(items_there);
    assert forall|j: int| 0 <= j < at.len() implies is_event(d, r, (#[trigger] at[j]).0)
        && d.contracts.contains_key(
        plan_unit(d, r.invocations[at[j].0.step as int].plan, at[j].0.unit as int).contract,
    ) && at[j].1 < event_of(d, r, at[j].0).launches.len() && event_of(
        d,
        r,
        at[j].0,
    ).launches[at[j].1 as int].device == x && at[j].0.step == at[0].0.step by {
        assert(item_right(d, r, x, at[j], at[0].0.step));
        reveal(item_right);
    }
}

/// They also satisfy `items_whole`, since an event has one launch.
proof fn lemma_items_whole(d: Deployment, r: Run, x: DeviceId, at: Seq<(EventRef, nat)>)
    requires
        forall|i: int| 0 <= i < at.len() ==> item_right(d, r, x, #[trigger] at[i], at[0].0.step),
    ensures
        items_whole(d, r, x, at),
{
    reveal(items_whole);
    assert forall|j: int, l: int|
        0 <= j < at.len() && 0 <= l < event_of(d, r, at[j].0).launches.len() && #[trigger] event_of(
            d,
            r,
            at[j].0,
        ).launches[l].device == x implies exists|j2: int|
        0 <= j2 < at.len() && #[trigger] at[j2] == (at[j].0, l as nat) by {
        assert(at[j].1 == 0 && event_of(d, r, at[j].0).launches.len() == 1) by {
            assert(item_right(d, r, x, at[j], at[0].0.step));
            reveal(item_right);
        }
        assert(at[j] == (at[j].0, l as nat));
    }
}

/// So a replay that fits is right: its order and its edges stand in `replay_fits` as they are
/// asked.
proof fn lemma_submitted_replay(d: Deployment, r: Run, x: DeviceId, s: Submission)
    requires
        runs_on(d) && run_like(r),
        replay_fits(r, s, x),
    ensures
        entry_right(d, r, x, s),
{
    let at = s->Replay_launches;
    assert forall|i: int| 0 <= i < at.len() implies item_right(
        d,
        r,
        x,
        #[trigger] at[i],
        at[0].0.step,
    ) by {
        assert(replays_event(at[i], x, at[0].0.step));
        lemma_item_right(d, r, x, at[i], at[0].0.step);
    }
    lemma_items_there(d, r, x, at);
    lemma_items_whole(d, r, x, at);
}

/// What `submitted_launches_ok` asks of an entry.
spec fn entry_right(d: Deployment, r: Run, x: DeviceId, s: Submission) -> bool {
    match s {
        Submission::Op { at, sent, staged, .. } => {
            &&& is_event(d, r, at) && parts(d, r, at).contains(x) && calls_match_launches(
                d,
                r,
                at,
                x,
                sent,
            )
            &&& d.contracts.contains_key(
                plan_unit(d, r.invocations[at.step as int].plan, at.unit as int).contract,
            )
            &&& staged is Some ==> is_upload(d, r, at)
        },
        Submission::Saw { refs, .. } => forall|e: EventRef, e2: EventRef| #[trigger]
            refs.contains(e) && #[trigger] refs.contains(e2) ==> e.step == e2.step,
        Submission::Replay { launches: at, edges, .. } => {
            &&& !is_host(d.devices, x) && items_there(d, r, x, at) && items_whole(d, r, x, at)
            &&& forall|j: int, j2: int|
                0 <= j < j2 < at.len() ==> ref_lt((#[trigger] at[j]).0, (#[trigger] at[j2]).0) || (
                at[j].0 == at[j2].0 && at[j].1 < at[j2].1)
            &&& forall|e: EventRef, e2: EventRef| #[trigger]
                edges.contains((e, e2)) ==> ref_lt(e, e2) && entry_has(s, e) && entry_has(s, e2)
        },
    }
}

/// Op `j` ran what the entry of its event holds.
proof fn lemma_entry_ran(d: Deployment, r: Run, j: nat, n: int)
    requires
        runs_on(d) && run_like(r),
        j < n_events(),
        logged(r.logs, row_of(j), n, ref_of(j)),
    ensures
        entry_ran(d, r, row_of(j), n, run_op(j)),
{
    lemma_op_event(j);
    lemma_event_in(d, r, j);
    lemma_event_at(j);
    lemma_like_entry(r, row_of(j), n, ref_of(j));
    lemma_one_launch(event_in(d, j).launches, row_of(j));
    reveal(entry_ran);
    reveal(calls_received);
    assert(run_op(j).sent.contains_key(0) && run_op(j).sent[0] == part_sent(j)[0]);
    if let Submission::Replay { launches: at, graph, node_of, .. } = r.logs[row_of(j)][n] {
        let x = row_of(j);
        assert(replay_received(r, x, graph, node_of, at, run_op(j))) by {
            reveal(replay_received);
            assert forall|i: int|
                0 <= i < at.len() && (#[trigger] at[i]).0 == op_ref(run_op(j)) implies i
                < node_of.len() && node_of[i] < r.captured[(x, graph)].nodes.len() && run_op(
                j,
            ).sent.contains_key(at[i].1) && run_op(j).sent[at[i].1] == r.captured[(
                x,
                graph,
            )].nodes[node_of[i] as int] by {
                assert(replays_event(at[i], x, at[0].0.step));
                assert(node_of[i] < r.captured[(x, graph)].nodes.len());
            }
        }
    }
}

/// **Each op of the trace is its log entry's**, and an upload stored what the host staged.
pub proof fn lemma_ops_ran(d: Deployment, r: Run)
    requires
        runs_on(d) && run_like(r),
    ensures
        device_ran_logged_calls(d, r) && device_trace_logged(d, r),
{
    assert forall|i: int, x: DeviceId|
        0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(
            x,
        ) implies exists|n: int| #[trigger]
        logged(r.logs, x, n, op_ref(r.trace.ops[i])) && entry_ran(d, r, x, n, r.trace.ops[i]) by {
        lemma_op_done(i);
        lemma_op_event(i as nat);
        lemma_event_in(d, r, i as nat);
        let n = lemma_like_logged(r, i as nat);
        lemma_entry_ran(d, r, i as nat, n);
        assert(logged(r.logs, x, n, op_ref(r.trace.ops[i])));
    }
    assert forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() implies staged_partial_ok(r.trace.ops[i]) && staged_ok(
        r.trace.ops[i],
    ) by {
        lemma_op_done(i);
        lemma_op_event(i as nat);
        lemma_staged(i as nat);
    }
    reveal(device_ran_logged_calls);
    lemma_device_trace_logged(d, r);
}

/// Each op is logged, with its record's plan, and no two are one event.
proof fn lemma_device_trace_logged(d: Deployment, r: Run)
    requires
        run_like(r),
    ensures
        device_trace_logged(d, r),
{
    reveal(device_trace_logged);
    reveal(op_logged);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies #[trigger] op_logged(r, i) by {
        lemma_op_done(i);
        let n = lemma_like_logged(r, i as nat);
        assert(logged(r.logs, row_of(i as nat), n, op_ref(r.trace.ops[i])));
    }
    assert forall|i: int|
        0 <= i < r.trace.ops.len() && (#[trigger] r.trace.ops[i]).step
            < r.invocations.len() implies r.trace.ops[i].plan
        == r.invocations[r.trace.ops[i].step as int].plan by {
        lemma_op_done(i);
        lemma_op_event(i as nat);
    }
    assert forall|i: int, i2: int| 0 <= i < i2 < r.trace.ops.len() implies op_ref(
        #[trigger] r.trace.ops[i],
    ) != op_ref(#[trigger] r.trace.ops[i2]) by {
        lemma_op_order(i, i2);
    }
}

/// An upload loaded nothing of the device and stored the staged bytes.
proof fn lemma_staged(j: nat)
    requires
        j < n_events(),
    ensures
        staged_partial_ok(run_op(j)) && staged_ok(run_op(j)),
{
    reveal(staged_ok);
    reveal(staged_partial_ok);
    if is_upload_at(j) {
        let b = staged_of(j)->0;
        assert(loads_of(j) =~= ISet::<Addr>::empty());
        assert(stores_of(j) =~= b.bytes.dom());
        assert forall|x: Addr| #[trigger] b.bytes.contains_key(x) implies run_mem(
            j + 1,
        ).bytes.contains_key(x) && run_mem(j + 1).bytes[x] == b.bytes[x] by {
            lemma_run_mem(j + 1, x);
        }
    }
}

// ---------------------------------------------------------------- The order that the rows ran in
/// An op whose completion entry `n` of row `x` knew comes before the op of that entry and of every
/// later one.
proof fn lemma_done_first(r: Run, x: DeviceId, n: int, n2: int, y: DeviceId, i: int, i2: int)
    requires
        run_like(r),
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len(),
        knew_done(r, x, n, op_ref(r.trace.ops[i]), y),
        n <= n2 && logged(r.logs, x, n2, op_ref(r.trace.ops[i2])),
    ensures
        i < i2 && !r.trace.ops[i].unfinished.contains(y),
{
    reveal(logs_fit);
    lemma_op_done(i);
    lemma_op_order(i, i2);
}

/// A completion that an entry knew is of an op of the trace, which finished.
proof fn lemma_done_there(r: Run, x: DeviceId, n: int, e: EventRef, y: DeviceId) -> (i: int)
    requires
        run_like(r),
        knew_done(r, x, n, e, y),
    ensures
        0 <= i < r.trace.ops.len() && op_ref(r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(y),
{
    reveal(logs_fit);
    lemma_op_of(e, y)
}

/// Two entries of one log, in order, are two ops in order.
proof fn lemma_log_first(r: Run, x: DeviceId, n: int, n2: int, i: int, i2: int)
    requires
        run_like(r),
        n < n2 && 0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len(),
        logged(r.logs, x, n, op_ref(r.trace.ops[i])) && logged(
            r.logs,
            x,
            n2,
            op_ref(r.trace.ops[i2]),
        ),
    ensures
        i < i2 && !r.trace.ops[i].unfinished.contains(x),
{
    reveal(logs_fit);
    lemma_op_done(i);
    lemma_op_order(i, i2);
}

/// **The trace is back to back.**
pub proof fn lemma_back_to_back(d: Deployment, r: Run)
    requires
        run_like(r),
    ensures
        device_trace_wf_ok(d, r) && back_to_back(d, r) && host_back_to_back(d, r),
{
    lemma_run_device_trace();
    reveal(back_to_back);
    reveal(host_back_to_back);
    assert(unfinished_in_parts(d, r)) by {
        reveal(unfinished_in_parts);
        assert forall|i: int| 0 <= i < r.trace.ops.len() implies (
        #[trigger] r.trace.ops[i]).unfinished.subset_of(parts(d, r, op_ref(r.trace.ops[i]))) by {
            lemma_op_done(i);
        }
    }
}

/// **Every completion held is true.**
pub proof fn lemma_known_true(d: Deployment, r: Run)
    requires
        run_like(r),
    ensures
        completion_reports_truthful(d, r),
{
    reveal(completion_reports_truthful);
    assert forall|x: DeviceId, n: int, n2: int, e: EventRef, y: DeviceId, i: int, i2: int|
     #[trigger]
        knew_done(r, x, n, e, y) && 0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len()
            && op_ref(#[trigger] r.trace.ops[i]) == e && n <= n2 && #[trigger] logged(
            r.logs,
            x,
            n2,
            op_ref(r.trace.ops[i2]),
        ) implies i < i2 && !r.trace.ops[i].unfinished.contains(y) by {
        lemma_done_first(r, x, n, n2, y, i, i2);
    }
    assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
        knew_done(r, x, n, e, y) implies exists|i: int|
        0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(y) by {
        let i = lemma_done_there(r, x, n, e, y);
        assert(op_ref(r.trace.ops[i]) == e);
    }
}

/// **The host rows ran in the order of their logs.**
pub proof fn lemma_host_order(d: Deployment, r: Run)
    requires
        run_like(r),
    ensures
        host_order_ok(d, r) && host_waits_ran(d, r),
{
    assert(host_order_ok(d, r)) by {
        reveal(host_order_ok);
        assert forall|x: DeviceId, n: int, n2: int, e: EventRef, y: DeviceId, i: int, i2: int|
         #[trigger]
            knew_done(r, x, n, e, y) && 0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len()
                && op_ref(#[trigger] r.trace.ops[i]) == e && n <= n2 && #[trigger] logged(
                r.logs,
                x,
                n2,
                op_ref(r.trace.ops[i2]),
            ) implies i < i2 && !r.trace.ops[i].unfinished.contains(y) by {
            lemma_done_first(r, x, n, n2, y, i, i2);
        }
        assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
            knew_done(r, x, n, e, y) implies exists|i: int|
            0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e
                && !r.trace.ops[i].unfinished.contains(y) by {
            let i = lemma_done_there(r, x, n, e, y);
            assert(op_ref(r.trace.ops[i]) == e);
        }
        assert forall|h: DeviceId, n: int, n2: int, i: int, i2: int|
            n < n2 && 0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len()
                && #[trigger] logged(r.logs, h, n, op_ref(r.trace.ops[i])) && #[trigger] logged(
                r.logs,
                h,
                n2,
                op_ref(r.trace.ops[i2]),
            ) implies i < i2 && !r.trace.ops[i].unfinished.contains(h) by {
            lemma_log_first(r, h, n, n2, i, i2);
        }
    }
    reveal(host_waits_ran);
    assert forall|h: DeviceId, n: int, n2: int, e: EventRef, i2: int|
        is_host(d.devices, h) && n < n2 && 0 <= i2 < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            n,
            e,
        ) && #[trigger] logged(r.logs, h, n2, op_ref(r.trace.ops[i2])) implies exists|i: int|
        0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(h) by {
        lemma_like_entry(r, h, n, e);
        let i = lemma_op_of(e, h);
        assert(op_ref(r.trace.ops[i]) == e);
        lemma_log_first(r, h, n, n2, i, i2);
    }
}

/// An op that waits, by a stream or a ticket, for event `e` comes after it.
proof fn lemma_device_first(r: Run, e: EventRef, x: DeviceId, i2: int, y: DeviceId) -> (i: int)
    requires
        run_like(r),
        0 <= i2 < r.trace.ops.len(),
        device_order_wait(r.logs, (e, x), (op_ref(r.trace.ops[i2]), y)),
    ensures
        0 <= i < i2 && op_ref(r.trace.ops[i]) == e && !r.trace.ops[i].unfinished.contains(x),
{
    let logs = r.logs;
    let a: Part = (e, x);
    let b: Part = (op_ref(r.trace.ops[i2]), y);
    if stream_wait(logs, a, b) {
        reveal(stream_wait);
        let (n1, n2) = choose|n1: int, n2: int|
            n1 < n2 && #[trigger] logged(logs, a.1, n1, a.0) && #[trigger] logged(
                logs,
                b.1,
                n2,
                b.0,
            ) && entry_stream(logs[a.1][n1]) == entry_stream(logs[a.1][n2]);
        lemma_like_entry(r, x, n1, e);
        let i = lemma_op_of(e, x);
        lemma_log_first(r, x, n1, n2, i, i2);
        i
    } else if captured_wait(logs, a, b) {
        reveal(captured_wait);
        let n = choose|n: int| #[trigger]
            logged(logs, a.1, n, a.0) && logged(logs, a.1, n, b.0) && entry_edges(
                logs[a.1][n],
            ).contains((a.0, b.0));
        lemma_like_entry(r, x, n, e);
        assert(ref_lt(e, b.0));
        let i = lemma_op_of(e, x);
        lemma_op_order(i, i2);
        i
    } else {
        reveal(device_wait);
        let n = choose|n: int| #[trigger]
            logged(logs, b.1, n, b.0) && entry_waits(logs[b.1][n]).contains(Wait::Device(a.0, a.1));
        assert(run_part(e, x) && ref_lt(e, b.0)) by {
            reveal(logs_fit);
        }
        let i = lemma_op_of(e, x);
        lemma_op_order(i, i2);
        i
    }
}

/// **The GPU ran in the order of its log.**
pub proof fn lemma_device_orders(d: Deployment, r: Run)
    requires
        run_like(r),
    ensures
        device_respects_waits(d, r),
{
    assert forall|i: int, i2: int, x: DeviceId, y: DeviceId|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] device_order_wait(
            r.logs,
            (op_ref(r.trace.ops[i]), x),
            (op_ref(r.trace.ops[i2]), y),
        ) implies i < i2 && !r.trace.ops[i].unfinished.contains(x) by {
        let i1 = lemma_device_first(r, op_ref(r.trace.ops[i]), x, i2, y);
        lemma_op_order(i, i1);
    }
    assert(device_waits_ran(d, r)) by {
        reveal(device_waits_ran);
        assert forall|i2: int, e: EventRef, x: DeviceId, y: DeviceId|
            0 <= i2 < r.trace.ops.len() && #[trigger] device_order_wait(
                r.logs,
                (e, x),
                (op_ref(r.trace.ops[i2]), y),
            ) implies exists|i: int|
            0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
                && !r.trace.ops[i].unfinished.contains(x) by {
            let i = lemma_device_first(r, e, x, i2, y);
            assert(op_ref(r.trace.ops[i]) == e);
        }
    }
}

// ---------------------------------------------------------------- To the end, and inside the
// contracts
/// **All records ran to the end**: each event is logged on its row, has its op, and the op
/// finished.
pub proof fn lemma_complete(d: Deployment, r: Run)
    requires
        runs_on(d) && run_like(r),
    ensures
        invocations_complete(d, r, last_record() as int),
{
    reveal(invocations_complete);
    assert forall|k: int, u: int, j: int|
        0 <= k <= last_record() && k < r.invocations.len() && 0 <= u < r.invocations[k].units.len()
            && 0 <= j < r.invocations[k].units[u].events.len() implies #[trigger] has_op(r, k, u, j)
        && ref_of(event_at(k as nat, u as nat)) == (EventRef {
        step: k as nat,
        unit: u as nat,
        local: j as nat,
    }) && event_at(k as nat, u as nat) < n_events() by {
        lemma_run_record(k as nat);
        assert(run_invocation(k as nat).units[u].events.len() == 1);
        lemma_unit_at(k as nat, u as nat);
        let i = event_at(k as nat, u as nat);
        lemma_op_event(i);
        reveal(has_op);
        assert(r.trace.ops[i as int].step == k && r.trace.ops[i as int].unit == u
            && r.trace.ops[i as int].local == j);
    }
    assert forall|k: int, u: int, j: int, x: DeviceId|
        0 <= k <= last_record() && k < r.invocations.len() && 0 <= u < r.invocations[k].units.len()
            && 0 <= j < r.invocations[k].units[u].events.len() && #[trigger] parts(
            d,
            r,
            EventRef { step: k as nat, unit: u as nat, local: j as nat },
        ).contains(x) implies exists|n: int| #[trigger]
        logged(r.logs, x, n, EventRef { step: k as nat, unit: u as nat, local: j as nat }) by {
        assert(has_op(r, k, u, j));
        let i = event_at(k as nat, u as nat);
        lemma_event_in(d, r, i);
        let n = lemma_like_logged(r, i);
        assert(logged(r.logs, x, n, EventRef { step: k as nat, unit: u as nat, local: j as nat }));
    }
    assert forall|i: int|
        0 <= i < r.trace.ops.len() && (#[trigger] r.trace.ops[i]).step
            <= last_record() implies finished(r.trace.ops[i]) by {
        lemma_op_done(i);
    }
}

/// **Each op stayed in its contract's event**, in the trace's memory, and is an event of its
/// record's plan.
pub proof fn lemma_in_events(d: Deployment, r: Run)
    requires
        runs_on(d) && run_like(r),
    ensures
        ops_in_events(d, r) && device_trace_ops_wf(d, r.trace),
        forall|i: int|
            0 <= i < r.trace.ops.len() ==> contract_of(
                d,
                (#[trigger] r.trace.ops[i]).plan,
                r.trace.ops[i].unit as int,
            ).events[r.trace.ops[i].local as int].launches.len() == 1,
{
    reveal(ops_in_events);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies #[trigger] op_event_ok(d, r, i)
        && op_in_plan(d, r.trace.ops[i]) && r.trace.ops[i].plan == plan_of(r.trace.ops[i].step)
        && contract_of(
        d,
        r.trace.ops[i].plan,
        r.trace.ops[i].unit as int,
    ).events[r.trace.ops[i].local as int].launches.len() == 1 by {
        let j = i as nat;
        lemma_op_done(i);
        lemma_op_event(j);
        lemma_event_in(d, r, j);
        lemma_mem_step(j);
        lemma_run_decides(j);
        lemma_event_bytes(d, j, run_mem(j));
        assert(event_right(d, j));
        reveal(event_right);
    }
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies op_in_plan(
        d,
        #[trigger] r.trace.ops[i],
    ) && r.trace.ops[i].plan == plan_of(r.trace.ops[i].step) && contract_of(
        d,
        r.trace.ops[i].plan,
        r.trace.ops[i].unit as int,
    ).events[r.trace.ops[i].local as int].launches.len() == 1 by {
        assert(op_event_ok(d, r, i));
    }
}

/// The trace runs in the order that the submitter's rules fix, once those hold.
pub proof fn lemma_in_order(d: Deployment, r: Run)
    requires
        runs_on(d) && run_like(r),
        engine_duties(d, r),
    ensures
        device_trace_linearizes_hb(d, r) && device_trace_wf(r.trace),
{
    lemma_back_to_back(d, r);
    lemma_device_trace_wf(d, r);
    lemma_device_orders(d, r);
    lemma_known_true(d, r);
    lemma_ops_ran(d, r);
    lemma_in_events(d, r);
    lemma_device_trace_linearizes_hb(d, r);
}

/// **Each op kept to its contract's bytes**, also read on its own past.
pub proof fn lemma_device_safe(d: Deployment, r: Run)
    requires
        runs_on(d) && run_like(r),
    ensures
        device_safe(d, r),
{
    if engine_duties(d, r) {
        lemma_in_order(d, r);
        lemma_in_events(d, r);
        lemma_safe_from_events(d, r);
    } else {
        reveal(device_safe);
    }
}

// ---------------------------------------------------------------- No slot goes back as a card left
// it
/// **`kept_slots_truthful`**: the host fills the slot of each upload in the event before it, so no
/// upload sends what a card had left there.
pub proof fn lemma_slots_truthful(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        runs_on(d) && run_like(r),
    ensures
        kept_slots_truthful(d, r, ran),
{
    assert forall|x: DeviceId, n: int, e: EventRef| !#[trigger] kept_upload(d, r, x, n, e) by {
        if kept_upload(d, r, x, n, e) {
            lemma_filled_here(d, r, x, n, e);
        }
    }
    lemma_none_sent_back(d, r, ran);
}

/// The slot of an upload is no kept source: host code of its own record names it.
proof fn lemma_filled_here(d: Deployment, r: Run, x: DeviceId, n: int, e: EventRef)
    requires
        runs_on(d) && run_like(r),
        kept_upload(d, r, x, n, e),
    ensures
        false,
{
    reveal(kept_upload);
    lemma_like_entry(r, x, n, e);
    let j = index_of(e);
    lemma_event_at(j);
    lemma_event_in(d, r, j);
    lemma_uploads(d, r, j);
    let (i, q) = ((j - 1) as nat, plan_of(record_of(j)));
    lemma_event_at(i);
    lemma_event_in(d, r, i);
    let b = choose|b: BufferId| #[trigger]
        kept_source(d, q, b) && event_touches(event_of(d, r, e), b);
    assert(event_right(d, j) && event_right(d, i));
    reveal(event_right);
    reveal(kept_source);
    reveal(copies_fit);
    let s = choose|s: ReadbackBuffer| #[trigger] copies_fit(d, q, b, s);
    assert(copies_only(d, q, b, s.dev, false));
    reveal(copies_only);
    reveal(names_host_buffer);
    let (u, l) = choose|u: int, l: int| #[trigger] names_host_buffer(d, q, u, l, b);
    assert(names_host_buffer(d, q, u, l, b));
    // The upload does not write it, so it is the slot, which the fill names too.
    assert(names_host_buffer(d, q, unit_of(j) as int, 0, b));
    assert(b.0 != written_buffer(j)) by {
        reveal(event_writes_buffer);
    }
    assert(b.0 == staging_buffer() && names_buffer(i, b.0) && record_of(i) == record_of(j));
    assert(names_host_buffer(d, q, unit_of(i) as int, 0, b));
    assert(driver_copy(d, event_in(d, i)) && is_host(d.devices, row_of(i)));
}

} // verus!
