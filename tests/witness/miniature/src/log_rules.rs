//! The miniature's submission record meets the submitter's rules (`submission_prefix_rules`): one
//! lemma per rule, over the logs of `log.rs` (a serial host). Most rules are about the log's shape
//! (entry numbers, one `Op` per part, `Saw` entries naming one record's earlier events, no waits,
//! no replays, nothing staged). The rules of order here need no more than that a log lists events
//! in trace order; `log_rows` has the rules that need what a `Saw` orders
//! (`log::lemma_b1_saw_wait`).
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
use crate::deployment::*;
use crate::layout::*;
use crate::log::*;
use crate::run::*;
use crate::run_with::*;
use crate::run_with_wf::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The run's submission side
/// The run carries the logs, the session and no captured graph.
pub proof fn lemma_b1_run_submission_fields(clean: bool)
    ensures
        b1_run_with(clean).logs == b1_logs(clean),
        b1_run_with(clean).sid == b1_sid(),
        b1_run_with(clean).captured == IMap::<(DeviceId, nat), RecordedGraph>::empty(),
{
    reveal(b1_run_with);
}

/// Trace op `n` of the run: its occurrence is an event of the run, run by contract event
/// `b1_ev_of(n)`, at the record's arguments and the memory before position `n`; it finished,
/// nothing was staged, and its calls are `b1_op_sent`.
pub proof fn lemma_b1_op_event(clean: bool, n: nat)
    requires
        n < b1_n_device_trace(),
    ensures
        ({
            let (d, r, e) = (b1_deployment(), b1_run_with(clean), b1_ref(n));
            &&& r.trace.ops.len() == b1_n_device_trace()
            &&& r.trace.ops[n as int] == b1_run_trace_op(clean, n)
            &&& op_ref(r.trace.ops[n as int]) == e
            &&& is_event(d, r, e)
            &&& event_of(d, r, e) == b1_ev_of(n)
            &&& r.invocations.len() == 4
            &&& e.step < 4
            &&& r.invocations[e.step as int].args == b1_args(e.step)
            &&& r.invocations[e.step as int].plan == b1_plan_idx(e.step)
            &&& r.invocations[e.step as int].units[e.unit as int].events[e.local as int].m0
                == b1_mem_at(clean, n)
            &&& finished(r.trace.ops[n as int])
            &&& r.trace.ops[n as int].sent == b1_op_sent(clean, n)
            &&& r.trace.ops[n as int].staged is None
            &&& r.trace.ops[n as int].plan == b1_plan_idx(e.step)
        }),
{
    reveal(b1_body0);
    reveal(b1_run_trace_op);
    reveal(b1_sidx);
    reveal(b1_srec);
    reveal(b1_st);
    let (d, r, e) = (b1_deployment(), b1_run_with(clean), b1_ref(n));
    lemma_b1_rw_op(clean, n);
    lemma_b1_run_with(clean);
    lemma_b1_op_ref(clean, n);
    let (k, u, j) = (e.step, e.unit, e.local);
    lemma_b1_unit_contract(k, u);
    assert(r.invocations[k as int] == b1_run_record(clean, k));
    assert(r.invocations[k as int].units[u as int] == b1_run_unit_event(clean, k, u));
    assert(r.invocations[k as int].units[u as int].events.len() == b1_ev_count(k, u));
}

// ---------------------------------------------------------------- Entries
/// The logs are those of devices 0 to 3, each of `5 * b1_n_device_trace()` entries.
pub proof fn lemma_b1_logs_dom(clean: bool, dev: DeviceId)
    ensures
        b1_logs(clean).contains_key(dev) <==> dev.0 < 4,
        dev.0 < 4 ==> b1_logs(clean)[dev].len() == 5 * b1_n_device_trace(),
{
    reveal(b1_logs);
}

/// Every entry's number is its position, and none waits.
pub proof fn lemma_b1_entry_num(clean: bool, dev: DeviceId, n: int)
    requires
        dev.0 < 4,
        0 <= n < 5 * b1_n_device_trace(),
    ensures
        entry_num(b1_logs(clean)[dev][n]) == n,
        entry_waits(b1_logs(clean)[dev][n]) == ISet::<Wait>::empty(),
        entry_edges(b1_logs(clean)[dev][n]) == ISet::<(EventRef, EventRef)>::empty(),
        !(b1_logs(clean)[dev][n] is Replay),
{
    reveal(b1_entry);
    lemma_b1_log_at(clean, dev, n);
}

/// The trace position whose `Op` entry `n` is.
pub proof fn lemma_b1_op_entry(clean: bool, dev: DeviceId, n: int, e: EventRef)
    requires
        logged(b1_logs(clean), dev, n, e),
    ensures
        n == 5 * (n / 5) + 4,
        (n / 5) < b1_n_device_trace(),
        e == b1_ref((n / 5) as nat),
        b1_on((n / 5) as nat, dev),
        dev.0 < 4,
        0 <= n < 5 * b1_n_device_trace(),
{
    lemma_b1_logged(clean, dev, n, e);
}

/// No part is handed over twice.
pub proof fn lemma_b1_submissions_once(clean: bool)
    ensures
        submissions_at_most_once(b1_run_with(clean)),
{
    reveal(submissions_at_most_once);
    lemma_b1_run_submission_fields(clean);
    let r = b1_run_with(clean);
    assert forall|dev: DeviceId, n: int, n2: int, e: EventRef| #[trigger]
        logged(r.logs, dev, n, e) && #[trigger] logged(r.logs, dev, n2, e) implies n == n2 by {
        lemma_b1_op_entry(clean, dev, n, e);
        lemma_b1_op_entry(clean, dev, n2, e);
        if n / 5 != n2 / 5 {
            lemma_b1_ref_inj((n / 5) as nat, (n2 / 5) as nat);
        }
    }
}

/// A `Saw` entry names earlier events of one record: an occurrence it holds is `b1_ref(j)` for `j`
/// before its op.
pub proof fn lemma_b1_saw_holds(clean: bool, dev: DeviceId, n: int, e: EventRef)
    requires
        dev.0 < 4,
        0 <= n < 5 * b1_n_device_trace(),
        entry_saw(b1_logs(clean)[dev][n]).contains(e),
    ensures
        exists|j: nat| j < (n / 5) as nat && #[trigger] b1_ref(j) == e && e.step == (n % 5) as nat,
{
    reveal(b1_entry);
    reveal(b1_srec);
    reveal(b1_st);
    reveal(b1_saw_refs);
    lemma_b1_log_at(clean, dev, n);
}

/// Each device's log lists its occurrences in submission order, and a `Saw` names earlier
/// occurrences that some log holds.
pub proof fn lemma_b1_logs_ordered(clean: bool)
    ensures
        logs_ordered(b1_run_with(clean)),
{
    reveal(logs_ordered);
    lemma_b1_run_submission_fields(clean);
    let r = b1_run_with(clean);
    assert forall|dev: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef|
        n1 < n2 && #[trigger] logged(r.logs, dev, n1, e1) && #[trigger] logged(
            r.logs,
            dev,
            n2,
            e2,
        ) implies ref_lt(e1, e2) by {
        lemma_b1_op_entry(clean, dev, n1, e1);
        lemma_b1_op_entry(clean, dev, n2, e2);
        lemma_b1_ref_lt((n1 / 5) as nat, (n2 / 5) as nat);
    }
    assert forall|dev: DeviceId, n: int, n2: int, e: EventRef, e2: EventRef|
        r.logs.contains_key(dev) && 0 <= n < n2 && #[trigger] entry_saw(r.logs[dev][n]).contains(e)
            && #[trigger] logged(r.logs, dev, n2, e2) implies ref_lt(e, e2) by {
        lemma_b1_op_entry(clean, dev, n2, e2);
        lemma_b1_saw_holds(clean, dev, n, e);
        let j = choose|j: nat|
            j < (n / 5) as nat && #[trigger] b1_ref(j) == e && e.step == (n % 5) as nat;
        lemma_b1_ref_lt(j, (n2 / 5) as nat);
    }
    assert forall|dev: DeviceId, n: int, e: EventRef|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && #[trigger] entry_saw(
            r.logs[dev][n],
        ).contains(e) implies exists|dev2: DeviceId, n2: int| #[trigger]
        logged(r.logs, dev2, n2, e) by {
        lemma_b1_logs_dom(clean, dev);
        assert(dev.0 < 4);
        lemma_b1_saw_holds(clean, dev, n, e);
        let j = choose|j: nat|
            j < (n / 5) as nat && #[trigger] b1_ref(j) == e && e.step == (n % 5) as nat;
        let x = lemma_b1_some_part(j);
        let n2 = 5 * j + 4;
        assert(n2 / 5 == j && n2 % 5 == 4) by {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                n2 as int,
                5,
                j as int,
                4,
            );
        }
        lemma_b1_logged(clean, x, n2 as int, e);
    }
}

/// No entry waits, so every wait is named (vacuously).
pub proof fn lemma_b1_waits_named(clean: bool)
    ensures
        waits_named(b1_deployment(), b1_run_with(clean)),
{
    reveal(waits_named);
    lemma_b1_run_submission_fields(clean);
    let r = b1_run_with(clean);
    assert forall|dev: DeviceId, n: int, w: Wait|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && #[trigger] entry_waits(
            r.logs[dev][n],
        ).contains(w) implies false by {
        lemma_b1_logs_dom(clean, dev);
        lemma_b1_entry_num(clean, dev, n);
    }
}

/// No entry is a replay.
pub proof fn lemma_b1_replays_match(clean: bool)
    ensures
        replays_match(b1_deployment(), b1_run_with(clean)),
{
    reveal(replays_match);
    reveal(replay_ok);
    lemma_b1_run_submission_fields(clean);
    let r = b1_run_with(clean);
    assert forall|dev: DeviceId, n: int|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() implies !(
    #[trigger] r.logs[dev][n] is Replay) by {
        lemma_b1_logs_dom(clean, dev);
        lemma_b1_entry_num(clean, dev, n);
    }
}

/// Nothing is staged.
pub proof fn lemma_b1_not_staged(clean: bool, dev: DeviceId, n: int)
    requires
        dev.0 < 4,
        0 <= n < 5 * b1_n_device_trace(),
    ensures
        !staged_at(b1_run_with(clean), dev, n),
{
    reveal(b1_entry);
    lemma_b1_run_submission_fields(clean);
    lemma_b1_log_at(clean, dev, n);
}

/// No staged entry, so no staging slot to keep.
pub proof fn lemma_b1_slots_kept(clean: bool)
    ensures
        slots_kept(b1_deployment(), b1_run_with(clean)),
{
    reveal(slots_kept);
    lemma_b1_run_submission_fields(clean);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    assert forall|dev: DeviceId, n: int, x: DeviceId, n2: int, e: EventRef, e2: EventRef|
     #[trigger]
        logged(r.logs, dev, n, e) && #[trigger] logged(r.logs, x, n2, e2) implies !staged_at(
        r,
        dev,
        n,
    ) && !staged_at(r, x, n2) by {
        lemma_b1_op_entry(clean, dev, n, e);
        lemma_b1_op_entry(clean, x, n2, e2);
        lemma_b1_not_staged(clean, dev, n);
        lemma_b1_not_staged(clean, x, n2);
    }
}

// ---------------------------------------------------------------- Tokens
/// The tokens a call held: only a `Saw` holds any, `Done` for every part of each earlier event it
/// names.
pub proof fn lemma_b1_knew(clean: bool, dev: DeviceId, n: int, kn: Know)
    requires
        knew(b1_run_with(clean), dev, n, kn),
    ensures
        dev.0 < 4,
        0 <= n < 5 * b1_n_device_trace(),
        n % 5 < 4,
        exists|j: nat, x: DeviceId|
            j < (n / 5) as nat && b1_ref(j).step == (n % 5) as nat && #[trigger] b1_on(j, x) && kn
                == Know::Done(b1_sid(), 5 * j + 4, b1_ref(j), x),
{
    reveal(b1_entry);
    reveal(b1_srec);
    reveal(b1_st);
    reveal(b1_saw_known);
    lemma_b1_run_submission_fields(clean);
    lemma_b1_logs_dom(clean, dev);
    lemma_b1_log_at(clean, dev, n);
}

/// Part `(b1_ref(j), x)` is logged on `x` at entry `5 j + 4`, whose number is that.
pub proof fn lemma_b1_part_entry(clean: bool, j: nat, x: DeviceId)
    requires
        j < b1_n_device_trace(),
        b1_on(j, x),
    ensures
        logged(b1_logs(clean), x, (5 * j + 4) as int, b1_ref(j)),
        entry_num(b1_logs(clean)[x][(5 * j + 4) as int]) == 5 * j + 4,
{
    lemma_b1_part_dev(j, x);
    let n = 5 * j + 4;
    assert(n / 5 == j && n % 5 == 4) by {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(n as int, 5, j as int, 4);
    }
    lemma_b1_logged(clean, x, n as int, b1_ref(j));
    lemma_b1_entry_num(clean, x, n as int);
}

/// The calls' order: entry numbers grow along each log, every token names a real earlier entry of
/// this session, and a `Done` is for an occurrence earlier than everything at or after the entry
/// holding it.
pub proof fn lemma_b1_tokens_ok(clean: bool)
    ensures
        tokens_ok(b1_run_with(clean)),
{
    reveal(tokens_ok);
    lemma_b1_run_submission_fields(clean);
    let r = b1_run_with(clean);
    assert forall|dev: DeviceId, n: int, n2: int|
        r.logs.contains_key(dev) && 0 <= n < n2 < r.logs[dev].len() implies entry_num(
        #[trigger] r.logs[dev][n],
    ) < entry_num(#[trigger] r.logs[dev][n2]) by {
        lemma_b1_logs_dom(clean, dev);
        lemma_b1_entry_num(clean, dev, n);
        lemma_b1_entry_num(clean, dev, n2);
    }
    assert forall|dev: DeviceId, n: int, kn: Know| #[trigger] knew(r, dev, n, kn) implies match kn {
        Know::Submitted(s, num, e, x) => s == r.sid && num < entry_num(r.logs[dev][n]) && exists|
            n0: int,
        | #[trigger]
            logged(r.logs, x, n0, e) && entry_num(r.logs[x][n0]) == num,
        Know::Done(s, num, e, x) => s == r.sid && num < entry_num(r.logs[dev][n]) && exists|n0: int|
         #[trigger]
            logged(r.logs, x, n0, e) && entry_num(r.logs[x][n0]) == num,
    } by {
        lemma_b1_knew(clean, dev, n, kn);
        let (j, x) = choose|j: nat, x: DeviceId|
            j < (n / 5) as nat && b1_ref(j).step == (n % 5) as nat && #[trigger] b1_on(j, x) && kn
                == Know::Done(b1_sid(), 5 * j + 4, b1_ref(j), x);
        lemma_b1_entry_num(clean, dev, n);
        lemma_b1_part_entry(clean, j, x);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n, 5);
        assert(5 * j + 4 < n);
        let n0 = (5 * j + 4) as int;
        assert(logged(r.logs, x, n0, b1_ref(j)) && entry_num(r.logs[x][n0]) == 5 * j + 4);
        assert(kn is Done);
        assert(kn->Done_0 == r.sid && kn->Done_1 < entry_num(r.logs[dev][n]));
        assert(logged(r.logs, kn->Done_3, n0, kn->Done_2) && entry_num(r.logs[kn->Done_3][n0])
            == kn->Done_1);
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
        lemma_b1_knew(clean, dev, n, Know::Done(s, num, e, x));
        let (j, x2) = choose|j: nat, x2: DeviceId|
            j < (n / 5) as nat && b1_ref(j).step == (n % 5) as nat && #[trigger] b1_on(j, x2)
                && Know::Done(s, num, e, x) == Know::Done(b1_sid(), 5 * j + 4, b1_ref(j), x2);
        lemma_b1_op_entry(clean, dev, n2, e2);
        lemma_b1_ref_lt(j, (n2 / 5) as nat);
    }
    // A token is about a whole entry: every token names an `Op` entry `5 j + 4`, which holds one
    // occurrence.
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
        lemma_b1_knew(clean, dev, n, Know::Submitted(s, num, e, x));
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
        lemma_b1_knew(clean, dev, n, Know::Done(s, num, e, x));
        let (j, x2) = choose|j: nat, x2: DeviceId|
            j < (n / 5) as nat && b1_ref(j).step == (n % 5) as nat && #[trigger] b1_on(j, x2)
                && Know::Done(s, num, e, x) == Know::Done(b1_sid(), 5 * j + 4, b1_ref(j), x2);
        lemma_b1_op_entry(clean, x, n0, e2);
        lemma_b1_entry_num(clean, x, n0);
        assert(n0 == 5 * j + 4);
        assert(e2 == e);
    }
}

/// A `Saw` at entry `n` of `dev`'s log holds `Done` for every part of each event it names, so the
/// event is complete.
pub proof fn lemma_b1_saw_complete(clean: bool, dev: DeviceId, n: int, e: EventRef)
    requires
        dev.0 < 4,
        0 <= n < 5 * b1_n_device_trace(),
        entry_saw(b1_logs(clean)[dev][n]).contains(e),
    ensures
        complete(
            b1_deployment(),
            b1_run_with(clean),
            b1_run_with(clean).sid,
            done_at(b1_run_with(clean), dev, n),
            e,
        ),
{
    reveal(b1_entry);
    reveal(b1_srec);
    reveal(b1_st);
    reveal(b1_saw_known);
    reveal(complete);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_submission_fields(clean);
    lemma_b1_saw_holds(clean, dev, n, e);
    let j = choose|j: nat|
        j < (n / 5) as nat && #[trigger] b1_ref(j) == e && e.step == (n % 5) as nat;
    lemma_b1_op_event(clean, j);
    lemma_b1_op_launch(j);
    lemma_b1_log_at(clean, dev, n);
    assert forall|x: DeviceId| #[trigger] parts(d, r, e).contains(x) implies done_at(
        r,
        dev,
        n,
    ).contains((r.sid, e, x)) by {
        reveal(knew_done);
        assert(b1_on(j, x));
        assert(b1_saw_known((n / 5) as nat, (n % 5) as nat).contains(
            Know::Done(b1_sid(), 5 * j + 4, b1_ref(j), x),
        ));
        assert(knew(r, dev, n, Know::Done(b1_sid(), 5 * j + 4, e, x)));
    }
}

/// Every wait has its token (there are no waits), and every `Saw` holds `Done` for every part it
/// names.
pub proof fn lemma_b1_waits_known(clean: bool)
    ensures
        waits_backed_by_tokens(b1_deployment(), b1_run_with(clean)),
{
    reveal(waits_backed_by_tokens);
    lemma_b1_run_submission_fields(clean);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    assert forall|dev: DeviceId, n: int, w: Wait|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && #[trigger] entry_waits(
            r.logs[dev][n],
        ).contains(w) implies false by {
        lemma_b1_logs_dom(clean, dev);
        lemma_b1_entry_num(clean, dev, n);
    }
    assert forall|dev: DeviceId, n: int, e: EventRef|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && #[trigger] entry_saw(
            r.logs[dev][n],
        ).contains(e) implies complete(d, r, r.sid, done_at(r, dev, n), e) by {
        lemma_b1_logs_dom(clean, dev);
        lemma_b1_saw_complete(clean, dev, n, e);
    }
}

} // verus!
