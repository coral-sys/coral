//! **The run's log meets the submission rules**: each device's log (serve_run's `dev_log`) hands
//! over every part of every event once, in submission order, each with the words its launches
//! receive, waiting on what its call held the completion of; the copies to the GPUs are staged.
//! That these waits are enough is `log_order`'s. One lemma a rule.
use crate::copy::*;
use crate::deploy::*;
use crate::ingress_copy::*;
#[cfg(verus_keep_ghost)]
use crate::log_order::*;
use crate::local::*;
use crate::sampler::*;
use crate::full::WeightCuts;
use crate::serve_run::*;
use crate::serve_trace::*;
#[cfg(verus_keep_ghost)]
use crate::log_entries::{
    lemma_log_ops_ran, lemma_log_submitted, lemma_log_upload_staged, lemma_log_uploads,
};
use crate::serve_witness::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::plan_edges::*;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::meet_proof::lemma_meet_shares_card;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The events and their parts
/// Event `j`'s reference names event `j` of the records, and its participants are the devices its
/// launches run on.
pub proof fn lemma_sub_event(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        j < 64,
    ensures
        is_event(wit_d(g1, p), wit_run(), op_ref(wit_op(j))),
        event_of(wit_d(g1, p), wit_run(), op_ref(wit_op(j))).launches == op_launches(j),
        forall|x: DeviceId| #[trigger]
            parts(wit_d(g1, p), wit_run(), op_ref(wit_op(j))).contains(x) <==> on_dev(j, x),
        ref_index(op_ref(wit_op(j))) == j,
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_sub_event_of(g1, p, j);
    assert forall|x: DeviceId| #[trigger]
        parts(d, r, op_ref(wit_op(j))).contains(x) <==> on_dev(j, x) by {
        if on_dev(j, x) {
            let l = choose|l: int|
                0 <= l < op_launches(j).len() && #[trigger] op_launches(j)[l].device == x;
            assert(launched_on(event_of(d, r, op_ref(wit_op(j))), x));
        }
        if launched_on(event_of(d, r, op_ref(wit_op(j))), x) {
            let l = choose|l: int|
                0 <= l < event_of(d, r, op_ref(wit_op(j))).launches.len() && (#[trigger] event_of(
                    d,
                    r,
                    op_ref(wit_op(j)),
                ).launches[l]).device == x;
            assert(op_launches(j)[l].device == x);
            lemma_witness_launch_listed(g1, p, j, l);
        }
    }
}

/// Event `j`'s reference names event `j` of the records, whose launches are event `j`'s.
pub proof fn lemma_sub_event_of(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        j < 64,
    ensures
        is_event(wit_d(g1, p), wit_run(), op_ref(wit_op(j))),
        event_of(wit_d(g1, p), wit_run(), op_ref(wit_op(j))).launches == op_launches(j),
        ref_index(op_ref(wit_op(j))) == j,
{
    let (d, r) = (wit_d(g1, p), wit_run());
    let q: nat = if j < 8 {
        0
    } else {
        1
    };
    lemma_wit_run();
    lemma_op_pos(j);
    let k = op_record(j);
    assert(r.invocations[k as int] == wit_invocation(k));
    lemma_witness_record(k, op_unit(j), op_local(j));
    lemma_witness_contract_of(g1, p, q, op_unit(j));
    lemma_witness_contract_events(g1, p, j);
    lemma_witness_unit_in(g1, p, j);
    assert(event_of(d, r, op_ref(wit_op(j))) == wit_contract(q, op_unit(j)).events[op_local(
        j,
    ) as int]);
}

/// A part of the run is event `ref_index(e)`'s part, logged at that position of its device's log.
pub proof fn lemma_sub_part(e: EventRef, x: DeviceId)
    requires
        run_part(e, x),
    ensures
        ref_index(e) < 64,
        e == op_ref(wit_op(ref_index(e))),
        on_dev(ref_index(e), x),
        logged(wit_run().logs, x, ref_index(e) as int, e),
        entry_num(wit_run().logs[x][ref_index(e) as int]) == ref_index(e),
{
    lemma_op_index(e.step, e.unit, e.local);
    lemma_wit_run();
    lemma_dev_log(x, ref_index(e));
    reveal(entry_has);
}

/// Devices 2 and 3 (the host threads) are the hosts.
pub proof fn lemma_sub_host(g1: OperatorGraph, p: WeightCuts, y: DeviceId)
    ensures
        is_host(wit_d(g1, p).devices, y) <==> is_host_row(y),
{
}

// ---------------------------------------------------------------- One rule at a time
/// Each log lists its parts in submission order; no `Saw` names anything.
pub proof fn lemma_sub_logs_ordered()
    ensures
        logs_ordered(wit_run()),
{
    let r = wit_run();
    lemma_wit_run();
    reveal(logs_ordered);
    assert forall|dev: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef|
        n1 < n2 && #[trigger] logged(r.logs, dev, n1, e1) && #[trigger] logged(
            r.logs,
            dev,
            n2,
            e2,
        ) implies ref_lt(e1, e2) by {
        lemma_logged_at(dev, n1, e1);
        lemma_logged_at(dev, n2, e2);
        lemma_op_ref_lt(n1 as nat, n2 as nat);
    }
    assert forall|dev: DeviceId, n: int, e: EventRef|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && #[trigger] entry_saw(
            r.logs[dev][n],
        ).contains(e) implies false by {
        lemma_dev_log(dev, 0);
        lemma_dev_log(dev, n as nat);
    }
}

/// No entry is a replay.
pub proof fn lemma_sub_replays(g1: OperatorGraph, p: WeightCuts)
    ensures
        replays_match(wit_d(g1, p), wit_run()),
{
    let r = wit_run();
    lemma_wit_run();
    reveal(replays_match);
    reveal(replay_ok);
    assert forall|dev: DeviceId, n: int|
        #![trigger r.logs[dev][n]]
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() implies !(
    r.logs[dev][n] is Replay) by {
        lemma_dev_log(dev, 0);
        lemma_dev_log(dev, n as nat);
    }
}

/// Every part is handed over once, at its event's position of its device's log.
pub proof fn lemma_sub_once(g1: OperatorGraph, p: WeightCuts)
    ensures
        submissions_at_most_once(wit_run()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    assert forall|dev: DeviceId, n: int, n2: int, e: EventRef| #[trigger]
        logged(r.logs, dev, n, e) && #[trigger] logged(r.logs, dev, n2, e) implies n == n2 by {
        lemma_logged_at(dev, n, e);
        lemma_logged_at(dev, n2, e);
        if n < n2 {
            lemma_witness_ops_distinct(n as nat, n2 as nat);
        } else if n2 < n {
            lemma_witness_ops_distinct(n2 as nat, n as nat);
        }
    }
    reveal(submissions_at_most_once);
}

/// **The three records ran to the end**: every part of each event is logged, each event has its
/// trace op, and no op is unfinished.
pub proof fn lemma_sub_complete(g1: OperatorGraph, p: WeightCuts)
    ensures
        invocations_complete(wit_d(g1, p), wit_run(), 2),
{
    let r = wit_run();
    lemma_sub_parts_logged(g1, p);
    lemma_sub_ops_finished();
    lemma_wit_run();
    lemma_witness_cover_all();
    assert forall|k2: int, u: int, j: int|
        0 <= k2 <= 2 && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len() && 0 <= j
            < r.invocations[k2].units[u].events.len() implies #[trigger] has_op(r, k2, u, j) by {
        assert(cover_ok(k2, u));
        let i = op_index(k2 as nat, u as nat, j as nat) as int;
        assert(j == 0 || j == 1);
        assert(r.trace.ops[i].step == k2 && r.trace.ops[i].unit == u && r.trace.ops[i].local == j);
        reveal(has_op);
    }
    reveal(invocations_complete);
}

/// Every part of every event of the three records is logged.
pub proof fn lemma_sub_parts_logged(g1: OperatorGraph, p: WeightCuts)
    ensures
        forall|k2: int, u: int, j: int, dev: DeviceId|
            0 <= k2 <= 2 && k2 < wit_run().invocations.len() && 0 <= u
                < wit_run().invocations[k2].units.len() && 0 <= j
                < wit_run().invocations[k2].units[u].events.len() && #[trigger] parts(
                wit_d(g1, p),
                wit_run(),
                EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
            ).contains(dev) ==> exists|n: int| #[trigger]
                logged(
                    wit_run().logs,
                    dev,
                    n,
                    EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
                ),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    assert forall|k: int, u: int, j: int, dev: DeviceId|
        0 <= k <= 2 && k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && 0 <= j
            < r.invocations[k].units[u].events.len() && #[trigger] parts(
            d,
            r,
            EventRef { step: k as nat, unit: u as nat, local: j as nat },
        ).contains(dev) implies exists|n: int| #[trigger]
        logged(r.logs, dev, n, EventRef { step: k as nat, unit: u as nat, local: j as nat }) by {
        let e = EventRef { step: k as nat, unit: u as nat, local: j as nat };
        assert(k == 0 || k == 1 || k == 2);
        assert(r.invocations[k] == wit_invocation(k as nat));
        lemma_witness_unit(k as nat, u as nat);
        lemma_op_index(k as nat, u as nat, j as nat);
        let i = ref_index(e);
        assert(e == op_ref(wit_op(i)));
        lemma_sub_event(g1, p, i);
        assert(run_part(e, dev));
        lemma_sub_part(e, dev);
    }
}

/// No op of the run is unfinished.
pub proof fn lemma_sub_ops_finished()
    ensures
        forall|i: int|
            0 <= i < wit_run().trace.ops.len() && (#[trigger] wit_run().trace.ops[i]).step <= 2
                ==> finished(wit_run().trace.ops[i]),
{
    let r = wit_run();
    lemma_wit_run();
    assert forall|i: int|
        0 <= i < r.trace.ops.len() && (#[trigger] r.trace.ops[i]).step <= 2 implies finished(
        r.trace.ops[i],
    ) by {
        assert(r.trace.ops[i] == wit_op(i as nat));
    }
}

/// Every op names an event of its record, and no two ops name one.
pub proof fn lemma_sub_names()
    ensures
        ops_name_events(wit_run()),
{
    lemma_witness_trace_matches();
    reveal(ops_name_events);
}

/// Every logged event has its trace op, so no early part is owed apartness.
pub proof fn lemma_sub_early(g1: OperatorGraph, p: WeightCuts)
    ensures
        early_parts_apart(wit_d(g1, p), wit_run()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    assert forall|e: EventRef, x: DeviceId| #[trigger]
        part_logged(r.logs, (e, x)) implies op_present(r, e) by {
        reveal(part_logged);
        let n = choose|n: int| #[trigger] logged(r.logs, x, n, e);
        lemma_wit_run();
        lemma_logged_at(x, n, e);
        assert(op_ref(r.trace.ops[n]) == e);
        reveal(op_present);
    }
    reveal(early_parts_apart);
}

/// A completion an entry held names an op of the trace, which is finished.
pub proof fn lemma_sub_done_present(g1: OperatorGraph, p: WeightCuts)
    ensures
        forall|dev: DeviceId, n: int, e: EventRef, x: DeviceId| #[trigger]
            knew_done(wit_run(), dev, n, e, x) ==> exists|i: int|
                0 <= i < wit_run().trace.ops.len() && op_ref(#[trigger] wit_run().trace.ops[i]) == e
                    && !wit_run().trace.ops[i].unfinished.contains(x),
{
    let r = wit_run();
    lemma_wit_run();
    assert forall|dev: DeviceId, n: int, e: EventRef, x: DeviceId| #[trigger]
        knew_done(r, dev, n, e, x) implies exists|i: int|
        0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(x) by {
        reveal(knew_done);
        let num = choose|num: nat| #[trigger] knew(r, dev, n, Know::Done(r.sid, num, e, x));
        lemma_knew(dev, n, Know::Done(r.sid, num, e, x));
        lemma_sub_done(g1, p, n as nat, dev, e, x);
        let i = ref_index(e) as int;
        assert(r.trace.ops[i] == wit_op(i as nat));
    }
}

/// Every wait names a part some log holds; device waits name GPU parts, and the host waits only as
/// an observer.
pub proof fn lemma_sub_waits_named(g1: OperatorGraph, p: WeightCuts)
    ensures
        waits_named(wit_d(g1, p), wit_run()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    reveal(waits_named);
    assert forall|dev: DeviceId, n: int, w: Wait|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && #[trigger] entry_waits(
            r.logs[dev][n],
        ).contains(w) implies is_event(d, r, wait_ref(w)) && parts(d, r, wait_ref(w)).contains(
        wait_dev(w),
    ) && (exists|n0: int| #[trigger] logged(r.logs, wait_dev(w), n0, wait_ref(w))) && (w is Device
        ==> !is_host(d.devices, wait_dev(w))) && (is_host(d.devices, dev)
        ==> w is HostObserved) by {
        lemma_dev_log(dev, 0);
        lemma_dev_log(dev, n as nat);
        assert(on_dev(n as nat, dev));
        assert(waits_of(n as nat, dev).contains(w));
        let (e, y) = (wait_ref(w), wait_dev(w));
        assert(run_part(e, y));
        lemma_sub_part(e, y);
        lemma_sub_event(g1, p, ref_index(e));
        lemma_sub_host(g1, p, y);
        lemma_sub_host(g1, p, dev);
    }
}

/// Entry numbers grow along each log; every token names an earlier entry of its part's log; a
/// completion names an event earlier than everything after it in the holding log.
pub proof fn lemma_sub_tokens(g1: OperatorGraph, p: WeightCuts)
    ensures
        tokens_ok(wit_run()),
{
    let r = wit_run();
    lemma_wit_run();
    lemma_sub_token_same(g1, p);
    reveal(tokens_ok);
    assert forall|dev: DeviceId, n: int, n2: int|
        r.logs.contains_key(dev) && 0 <= n < n2 < r.logs[dev].len() implies entry_num(
        #[trigger] r.logs[dev][n],
    ) < entry_num(#[trigger] r.logs[dev][n2]) by {
        lemma_dev_log(dev, 0);
        lemma_dev_log(dev, n as nat);
        lemma_dev_log(dev, n2 as nat);
    }
    assert forall|dev: DeviceId, n: int, k: Know| #[trigger] knew(r, dev, n, k) implies match k {
        Know::Submitted(s, num, e, x) => s == r.sid && num < entry_num(r.logs[dev][n]) && exists|
            n0: int,
        | #[trigger]
            logged(r.logs, x, n0, e) && entry_num(r.logs[x][n0]) == num,
        Know::Done(s, num, e, x) => s == r.sid && num < entry_num(r.logs[dev][n]) && exists|n0: int|
         #[trigger]
            logged(r.logs, x, n0, e) && entry_num(r.logs[x][n0]) == num,
    } by {
        lemma_sub_token(g1, p, dev, n, k);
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
        lemma_sub_done_later(g1, p, dev, n, n2, s, num, e, x, e2);
    }
}

/// A token names an entry by its number, so holding it for one occurrence at that entry is holding
/// it for each: entry `n0` of `x`'s log is event `n0`'s part, numbered `n0`, so the occurrence is
/// the token's own.
pub proof fn lemma_sub_token_same(g1: OperatorGraph, p: WeightCuts)
    ensures
        forall|
            dev: DeviceId,
            n: int,
            s: SessionId,
            num: nat,
            e: EventRef,
            x: DeviceId,
            n0: int,
            e2: EventRef,
        | #[trigger]
            knew(wit_run(), dev, n, Know::Submitted(s, num, e, x)) && #[trigger] logged(
                wit_run().logs,
                x,
                n0,
                e2,
            ) && entry_num(wit_run().logs[x][n0]) == num ==> knew(
                wit_run(),
                dev,
                n,
                Know::Submitted(s, num, e2, x),
            ),
        forall|
            dev: DeviceId,
            n: int,
            s: SessionId,
            num: nat,
            e: EventRef,
            x: DeviceId,
            n0: int,
            e2: EventRef,
        | #[trigger]
            knew(wit_run(), dev, n, Know::Done(s, num, e, x)) && #[trigger] logged(
                wit_run().logs,
                x,
                n0,
                e2,
            ) && entry_num(wit_run().logs[x][n0]) == num ==> knew(
                wit_run(),
                dev,
                n,
                Know::Done(s, num, e2, x),
            ),
{
    let r = wit_run();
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
        lemma_sub_token_names(g1, p, dev, n, Know::Submitted(s, num, e, x), x, n0, e2);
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
        lemma_sub_token_names(g1, p, dev, n, Know::Done(s, num, e, x), x, n0, e2);
    }
}

/// The occurrence a held token's number names is the token's own.
pub proof fn lemma_sub_token_names(
    g1: OperatorGraph,
    p: WeightCuts,
    dev: DeviceId,
    n: int,
    k: Know,
    x: DeviceId,
    n0: int,
    e2: EventRef,
)
    requires
        knew(wit_run(), dev, n, k),
        logged(wit_run().logs, x, n0, e2),
        match k {
            Know::Submitted(_, num, _, y) => y == x && entry_num(wit_run().logs[x][n0]) == num,
            Know::Done(_, num, _, y) => y == x && entry_num(wit_run().logs[x][n0]) == num,
        },
    ensures
        match k {
            Know::Submitted(_, _, e, _) => e == e2,
            Know::Done(_, _, e, _) => e == e2,
        },
{
    lemma_wit_run();
    lemma_logged_at(x, n0, e2);
    lemma_dev_log(x, n0 as nat);
    lemma_knew(dev, n, k);
    if let Know::Done(s, num, e, y) = k {
        lemma_sub_done(g1, p, n as nat, dev, e, x);
        assert(ref_index(e) == n0);
    }
}

/// What an entry knew is what its call held (`known_of`), and it is an event's entry or the last
/// note.
pub proof fn lemma_knew(dev: DeviceId, n: int, k: Know)
    requires
        knew(wit_run(), dev, n, k),
    ensures
        0 <= n < 65,
        n < 64 ==> on_dev(n as nat, dev),
        known_of(n as nat, dev).contains(k),
        k is Done,
        entry_num(wit_run().logs[dev][n]) == n,
{
    lemma_wit_run();
    lemma_dev_log(dev, 0);
    lemma_dev_log(dev, n as nat);
}

/// A completion an entry held is of an op before that entry's and every later entry's.
pub proof fn lemma_sub_done_later(
    g1: OperatorGraph,
    p: WeightCuts,
    dev: DeviceId,
    n: int,
    n2: int,
    s: SessionId,
    num: nat,
    e: EventRef,
    x: DeviceId,
    e2: EventRef,
)
    requires
        knew(wit_run(), dev, n, Know::Done(s, num, e, x)),
        n <= n2,
        logged(wit_run().logs, dev, n2, e2),
    ensures
        ref_lt(e, e2),
{
    lemma_wit_run();
    lemma_knew(dev, n, Know::Done(s, num, e, x));
    lemma_sub_done(g1, p, n as nat, dev, e, x);
    lemma_logged_at(dev, n2, e2);
    lemma_op_ref_lt(ref_index(e), n2 as nat);
}

/// A token an entry held is of the session and names a part logged earlier under its number.
pub proof fn lemma_sub_token(g1: OperatorGraph, p: WeightCuts, dev: DeviceId, n: int, k: Know)
    requires
        knew(wit_run(), dev, n, k),
    ensures
        match k {
            Know::Submitted(s, num, e, x) => s == wit_run().sid && num < entry_num(
                wit_run().logs[dev][n],
            ) && exists|n0: int| #[trigger]
                logged(wit_run().logs, x, n0, e) && entry_num(wit_run().logs[x][n0]) == num,
            Know::Done(s, num, e, x) => s == wit_run().sid && num < entry_num(
                wit_run().logs[dev][n],
            ) && exists|n0: int| #[trigger]
                logged(wit_run().logs, x, n0, e) && entry_num(wit_run().logs[x][n0]) == num,
        },
{
    lemma_wit_run();
    lemma_knew(dev, n, k);
    if let Know::Done(s, num, e, x) = k {
        lemma_sub_done(g1, p, n as nat, dev, e, x);
    }
}

/// A completion entry `n` of `dev`'s log holds names an earlier part of the run, logged at its
/// event's position.
pub proof fn lemma_sub_done(
    g1: OperatorGraph,
    p: WeightCuts,
    n: nat,
    dev: DeviceId,
    e: EventRef,
    x: DeviceId,
)
    requires
        n < 65,
        exists|s: SessionId, num: nat| #[trigger]
            known_of(n, dev).contains(Know::Done(s, num, e, x)),
    ensures
        run_part(e, x),
        ref_index(e) < n,
        e == op_ref(wit_op(ref_index(e))),
        logged(wit_run().logs, x, ref_index(e) as int, e),
        entry_num(wit_run().logs[x][ref_index(e) as int]) == ref_index(e),
{
    lemma_sub_part(e, x);
}

// ---------------------------------------------------------------- Order: an earlier event is an
// earlier op
/// Submission order on the run's events is their order in the trace.
pub proof fn lemma_sub_ref_order(i: nat, i2: nat)
    requires
        i < 64,
        i2 < 64,
        ref_lt(op_ref(wit_op(i)), op_ref(wit_op(i2))),
    ensures
        i < i2,
{
    if i2 < i {
        lemma_op_ref_lt(i2, i);
    }
}

/// Two trace positions with one reference are one position.
pub proof fn lemma_submission_ref_injective(i: nat, i2: nat)
    requires
        i < 64,
        i2 < 64,
        op_ref(wit_op(i)) == op_ref(wit_op(i2)),
    ensures
        i == i2,
{
    if i < i2 {
        lemma_witness_ops_distinct(i, i2);
    } else if i2 < i {
        lemma_witness_ops_distinct(i2, i);
    }
}

/// Every direct happens-before edge between two trace ops points forward in the trace.
pub proof fn lemma_sub_edge_forward(g1: OperatorGraph, p: WeightCuts, i: int, i2: int)
    requires
        0 <= i < 64,
        0 <= i2 < 64,
        hb_edge(
            wit_d(g1, p),
            run_fences(wit_run()),
            wit_run().trace.ops[i],
            wit_run().trace.ops[i2],
        ),
    ensures
        i < i2,
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_sub_op(i as nat);
    lemma_sub_op(i2 as nat);
    let (a, b) = (r.trace.ops[i], r.trace.ops[i2]);
    lemma_op_pos(i as nat);
    lemma_op_pos(i2 as nat);
    lemma_split_forward(g1, p, run_shape(), wit_codec());
    lemma_witness_fences_forward();
    if a.step == b.step && a.unit == b.unit && contract_of(
        d,
        a.plan,
        a.unit as int,
    ).events[b.local as int].preds.contains(EventId(a.local)) {
        lemma_sub_no_preds(g1, p, i, i2);
    } else if a.step == b.step && d.plans[a.plan as int].sync.contains((a.unit, b.unit)) {
        assert(a.unit < b.unit);
    } else {
        assert(run_fences(r).contains((op_ref(a), op_ref(b))));
        lemma_sub_ref_order(i as nat, i2 as nat);
    }
}

/// The trace has the run's 64 events.
pub proof fn lemma_sub_len()
    ensures
        wit_run().trace.ops.len() == 64,
{
    lemma_wit_run();
}

/// Trace op `j` is event `j`.
pub proof fn lemma_sub_op(j: nat)
    requires
        j < 64,
    ensures
        wit_run().trace.ops[j as int] == wit_op(j),
{
    lemma_wit_run();
}

/// No event of the run's contracts has a predecessor.
pub proof fn lemma_sub_no_preds(g1: OperatorGraph, p: WeightCuts, i: int, i2: int)
    requires
        0 <= i < 64,
        0 <= i2 < 64,
        wit_op(i as nat).unit == wit_op(i2 as nat).unit,
        wit_op(i as nat).step == wit_op(i2 as nat).step,
    ensures
        !contract_of(
            wit_d(g1, p),
            wit_op(i as nat).plan,
            wit_op(i as nat).unit as int,
        ).events[wit_op(i2 as nat).local as int].preds.contains(EventId(wit_op(i as nat).local)),
{
    let d = wit_d(g1, p);
    let (a, b) = (wit_op(i as nat), wit_op(i2 as nat));
    lemma_op_pos(i as nat);
    lemma_op_pos(i2 as nat);
    lemma_witness_contract_of(g1, p, a.plan, a.unit);
    lemma_split_have_contracts(g1, p, run_shape(), wit_codec());
    lemma_load_plan(wit_codec());
    lemma_serve_units(wit_codec());
    let c = wit_plan(a.plan).units[a.unit as int].contract;
    assert(d.plans[a.plan as int].units[a.unit as int].contract == c);
    lemma_contract_no_preds(wit_codec(), c);
    lemma_witness_contract_events(g1, p, i2 as nat);
    reveal(no_preds);
}

/// A happens-before path through trace ops is increasing.
pub proof fn lemma_sub_path(g1: OperatorGraph, p: WeightCuts, path: Seq<int>, n: int)
    requires
        2 <= n <= path.len(),
        forall|k: int| 0 <= k < path.len() ==> 0 <= #[trigger] path[k] < wit_run().trace.ops.len(),
        forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(
                wit_d(g1, p),
                run_fences(wit_run()),
                wit_run().trace.ops[path[k]],
                wit_run().trace.ops[path[k + 1]],
            ),
    ensures
        path[0] < path[n - 1],
    decreases n,
{
    lemma_sub_len();
    assert(hb_edge(
        wit_d(g1, p),
        run_fences(wit_run()),
        wit_run().trace.ops[path[n - 2]],
        wit_run().trace.ops[path[n - 1]],
    ));
    lemma_sub_edge_forward(g1, p, path[n - 2], path[n - 1]);
    if n > 2 {
        lemma_sub_path(g1, p, path, n - 1);
    }
}

/// Happens-before is trace order.
pub proof fn lemma_sub_hb_order(g1: OperatorGraph, p: WeightCuts, i: int, i2: int)
    requires
        hb(wit_d(g1, p), run_fences(wit_run()), wit_run().trace, i, i2),
    ensures
        i < i2,
{
    let path = choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
            0 <= k < path.len() ==> 0 <= #[trigger] path[k] < wit_run().trace.ops.len()) && (forall|
            k: int,
        |
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(
                wit_d(g1, p),
                run_fences(wit_run()),
                wit_run().trace.ops[path[k]],
                wit_run().trace.ops[path[k + 1]],
            ));
    lemma_sub_path(g1, p, path, path.len() as int);
}

// ---------------------------------------------------------------- More rules
/// **Every wait is backed by a token**: the completion of each part that the host saw. No entry
/// waits on a device.
pub proof fn lemma_sub_waits_known(g1: OperatorGraph, p: WeightCuts)
    ensures
        waits_backed_by_tokens(wit_d(g1, p), wit_run()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    reveal(waits_backed_by_tokens);
    assert forall|dev: DeviceId, n: int, e: EventRef, x: DeviceId|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && #[trigger] entry_waits(
            r.logs[dev][n],
        ).contains(Wait::Device(e, x)) implies exists|num: nat| #[trigger]
        knew(r, dev, n, Know::Submitted(r.sid, num, e, x)) by {
        lemma_dev_log(dev, 0);
        lemma_dev_log(dev, n as nat);
    }
    assert forall|dev: DeviceId, n: int, e: EventRef, x: DeviceId|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && #[trigger] entry_waits(
            r.logs[dev][n],
        ).contains(Wait::HostObserved(e, x)) implies if x == dev {
        knew_done(r, dev, n, e, dev)
    } else {
        complete(d, r, r.sid, done_at(r, dev, n), e)
    } by {
        lemma_sub_known_host(g1, p, dev, n, e, x);
    }
    assert forall|dev: DeviceId, n: int, e: EventRef|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && #[trigger] entry_saw(
            r.logs[dev][n],
        ).contains(e) implies complete(d, r, r.sid, done_at(r, dev, n), e) by {
        lemma_dev_log(dev, 0);
        lemma_dev_log(dev, n as nat);
    }
}

/// A host-seen wait's entry holds the completion of every part of the waited event.
pub proof fn lemma_sub_known_host(
    g1: OperatorGraph,
    p: WeightCuts,
    dev: DeviceId,
    n: int,
    e: EventRef,
    x: DeviceId,
)
    requires
        wit_run().logs.contains_key(dev),
        0 <= n < wit_run().logs[dev].len(),
        entry_waits(wit_run().logs[dev][n]).contains(Wait::HostObserved(e, x)),
    ensures
        knew_done(wit_run(), dev, n, e, x),
        complete(wit_d(g1, p), wit_run(), wit_run().sid, done_at(wit_run(), dev, n), e),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    lemma_dev_log(dev, 0);
    lemma_dev_log(dev, n as nat);
    lemma_sub_part(e, x);
    let i = ref_index(e);
    lemma_sub_event(g1, p, i);
    lemma_witness_has_part(g1, p, i);
    assert forall|y: DeviceId| #[trigger] parts(d, r, e).contains(y) implies knew_done(
        r,
        dev,
        n,
        e,
        y,
    ) by {
        assert(on_dev(i, y));
        assert(waits_of(n as nat, dev).contains(Wait::HostObserved(e, y)));
        assert(knew(r, dev, n, Know::Done(r.sid, i, e, y)));
        reveal(knew_done);
    }
    assert(parts(d, r, e).contains(x));
    reveal(knew_done);
    reveal(complete);
    assert forall|y: DeviceId| #[trigger] parts(d, r, e).contains(y) implies done_at(
        r,
        dev,
        n,
    ).contains((r.sid, e, y)) by {}
}

/// Host order, clause 1: an op a call held a completion for comes first.
pub proof fn lemma_sub_host_done(g1: OperatorGraph, p: WeightCuts)
    ensures
        forall|dev: DeviceId, n: int, n2: int, e: EventRef, x: DeviceId, i: int, i2: int|
         #[trigger]
            knew_done(wit_run(), dev, n, e, x) && 0 <= i < wit_run().trace.ops.len() && 0 <= i2
                < wit_run().trace.ops.len() && op_ref(#[trigger] wit_run().trace.ops[i]) == e && n
                <= n2 && #[trigger] logged(wit_run().logs, dev, n2, op_ref(wit_run().trace.ops[i2]))
                ==> i < i2 && !wit_run().trace.ops[i].unfinished.contains(x),
{
    lemma_wit_run();
    assert forall|dev: DeviceId, n: int, n2: int, e: EventRef, x: DeviceId, i: int, i2: int|
     #[trigger]
        knew_done(wit_run(), dev, n, e, x) && 0 <= i < wit_run().trace.ops.len() && 0 <= i2
            < wit_run().trace.ops.len() && op_ref(#[trigger] wit_run().trace.ops[i]) == e && n <= n2
            && #[trigger] logged(wit_run().logs, dev, n2, op_ref(wit_run().trace.ops[i2])) implies i
        < i2 && !wit_run().trace.ops[i].unfinished.contains(x) by {
        lemma_sub_done_order(g1, p, dev, n, e, x, i, n2, i2);
        assert(wit_run().trace.ops[i] == wit_op(i as nat));
    }
}

/// Host order, clause 2: a log runs in its order (the host's in particular).
pub proof fn lemma_sub_log_order()
    ensures
        forall|h: DeviceId, n: int, n2: int, i: int, i2: int|
            n < n2 && 0 <= i < wit_run().trace.ops.len() && 0 <= i2 < wit_run().trace.ops.len()
                && #[trigger] logged(wit_run().logs, h, n, op_ref(wit_run().trace.ops[i]))
                && #[trigger] logged(wit_run().logs, h, n2, op_ref(wit_run().trace.ops[i2])) ==> i
                < i2 && !wit_run().trace.ops[i].unfinished.contains(h),
{
    let r = wit_run();
    lemma_wit_run();
    assert forall|h: DeviceId, n: int, n2: int, i: int, i2: int|
        n < n2 && 0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            n,
            op_ref(r.trace.ops[i]),
        ) && #[trigger] logged(r.logs, h, n2, op_ref(r.trace.ops[i2])) implies i < i2
        && !r.trace.ops[i].unfinished.contains(h) by {
        lemma_logged_at(h, n, op_ref(r.trace.ops[i]));
        lemma_logged_at(h, n2, op_ref(r.trace.ops[i2]));
        assert(r.trace.ops[i] == wit_op(i as nat) && r.trace.ops[i2] == wit_op(i2 as nat));
        lemma_submission_ref_injective(i as nat, n as nat);
        lemma_submission_ref_injective(i2 as nat, n2 as nat);
    }
}

/// **Host work runs in its log's order, after every completion its call held.**
pub proof fn lemma_sub_host_order(g1: OperatorGraph, p: WeightCuts)
    ensures
        host_order_ok(wit_d(g1, p), wit_run()),
{
    hide(knew_done);
    hide(logged);
    hide(complete);
    lemma_sub_host_done(g1, p);
    lemma_sub_done_present(g1, p);
    lemma_sub_log_order();
    reveal(host_order_ok);
}

/// **A host op changes memory only at its stores** (`host_back_to_back`), as every op of the trace
/// does.
pub proof fn lemma_sub_host_back_to_back(g1: OperatorGraph, p: WeightCuts)
    ensures
        host_back_to_back(wit_d(g1, p), wit_run()),
{
    lemma_witness_device_trace_wf();
    reveal(host_back_to_back);
}

/// An op an entry's call holds a completion for comes before every op of that entry and the later
/// entries of its log.
pub proof fn lemma_sub_done_order(
    g1: OperatorGraph,
    p: WeightCuts,
    dev: DeviceId,
    n: int,
    e: EventRef,
    x: DeviceId,
    i: int,
    n2: int,
    i2: int,
)
    requires
        knew_done(wit_run(), dev, n, e, x),
        0 <= i < 64,
        0 <= i2 < 64,
        op_ref(wit_run().trace.ops[i]) == e,
        n <= n2,
        logged(wit_run().logs, dev, n2, op_ref(wit_run().trace.ops[i2])),
    ensures
        i < i2,
{
    let r = wit_run();
    lemma_wit_run();
    reveal(knew_done);
    let num = choose|num: nat| #[trigger] knew(r, dev, n, Know::Done(r.sid, num, e, x));
    lemma_knew(dev, n, Know::Done(r.sid, num, e, x));
    lemma_sub_done(g1, p, n as nat, dev, e, x);
    lemma_logged_at(dev, n2, op_ref(r.trace.ops[i2]));
    assert(r.trace.ops[i] == wit_op(i as nat) && r.trace.ops[i2] == wit_op(i2 as nat));
    lemma_submission_ref_injective(i as nat, ref_index(e));
    lemma_submission_ref_injective(i2 as nat, n2 as nat);
}

/// The devices' order rows hold of the run: a device-side wait runs after what it names, and a
/// completion a device's call held came before everything after it in that log.
pub proof fn lemma_sub_device_rows(g1: OperatorGraph, p: WeightCuts)
    ensures
        device_respects_waits(wit_d(g1, p), wit_run()),
        completion_reports_truthful(wit_d(g1, p), wit_run()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    assert forall|i: int, i2: int, d1: DeviceId, d2: DeviceId|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && !is_host(d.devices, d1)
            && !is_host(d.devices, d2) && #[trigger] device_order_wait(
            r.logs,
            (op_ref(r.trace.ops[i]), d1),
            (op_ref(r.trace.ops[i2]), d2),
        ) implies i < i2 by {
        let (a, b): (Part, Part) = ((op_ref(r.trace.ops[i]), d1), (op_ref(r.trace.ops[i2]), d2));
        assert(wait_kind(r.logs, a, b) is Some) by {
            reveal(wait_kind);
        }
        lemma_wait_forward(a.0, a.1, b.0, b.1);
        assert(r.trace.ops[i] == wit_op(i as nat) && r.trace.ops[i2] == wit_op(i2 as nat));
        lemma_sub_ref_order(i as nat, i2 as nat);
    }
    lemma_sub_complete(g1, p);
    assert(r.invocations.len() - 1 == 2);
    if submission_prefix_rules(d, r) {
        lemma_device_waits_ran_complete(d, r);
    }
    lemma_sub_host_done(g1, p);
    lemma_sub_done_present(g1, p);
    reveal(completion_reports_truthful);
}

/// **Every plan edge is a fence, and every ordered pair of parts that needs an order has a part
/// path**: one direct wait each.
pub proof fn lemma_sub_waits_cover(g1: OperatorGraph, p: WeightCuts)
    ensures
        waits_cover_hb(wit_d(g1, p), wit_run()),
{
    lemma_sub_edges_logged(g1, p);
    lemma_sub_parts_waited(g1, p);
}

/// Every plan edge has a chain of fences.
pub proof fn lemma_sub_edges_logged(g1: OperatorGraph, p: WeightCuts)
    ensures
        plan_edges_logged(wit_d(g1, p), wit_run()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    reveal(plan_edges_logged);
    assert forall|e1: EventRef, e2: EventRef| #[trigger]
        plan_edge(d, r, e1, e2) && fully_logged(d, r, e2) implies fence_chain(
        run_fences(r),
        e1,
        e2,
    ) by {
        lemma_sub_plan_edge(g1, p, e1, e2);
        let at = lemma_edge_linked(g1, p, ref_index(e1), ref_index(e2));
        lemma_linked_hb(g1, p, ref_index(e1), at.0, ref_index(e2), at.1);
    }
}

/// Every ordered pair of parts that may meet has a part path.
pub proof fn lemma_sub_parts_waited(g1: OperatorGraph, p: WeightCuts)
    ensures
        ordered_parts_have_waits(wit_d(g1, p), wit_run()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    assert(ordered_parts_have_waits(d, r)) by {
        reveal(ordered_parts_have_waits);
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
            lemma_sub_meet_path(g1, p, i, i2, d1, d2);
        }
    }
}

/// A plan edge joins two events of one record that share a device, the earlier one first.
pub proof fn lemma_sub_plan_edge(g1: OperatorGraph, p: WeightCuts, e1: EventRef, e2: EventRef)
    requires
        plan_edge(wit_d(g1, p), wit_run(), e1, e2),
    ensures
        ref_index(e1) < ref_index(e2) < 64,
        e1 == op_ref(wit_op(ref_index(e1))),
        e2 == op_ref(wit_op(ref_index(e2))),
        op_record(ref_index(e1)) == op_record(ref_index(e2)),
        share_card(op_event(ref_index(e1)), op_event(ref_index(e2))),
        plan_orders(ref_index(e1), ref_index(e2)),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_sub_is_event(g1, p, e1);
    lemma_sub_is_event(g1, p, e2);
    let (i, i2) = (ref_index(e1), ref_index(e2));
    lemma_sub_op(i);
    lemma_sub_op(i2);
    lemma_op_pos(i);
    lemma_op_pos(i2);
    lemma_op_event(g1, p, i);
    lemma_op_event(g1, p, i2);
    lemma_witness_op_event(i);
    lemma_witness_op_event(i2);
    let (a, b) = (r.trace.ops[i as int], r.trace.ops[i2 as int]);
    assert(op_ref(a) == e1 && op_ref(b) == e2);
    lemma_meet_shares_card(
        d.plans[r.invocations[e2.step as int].plan as int].frame,
        event_of(d, r, e1),
        event_of(d, r, e2),
    );
    assert(hb_edge(d, run_fences(r), a, b));
    lemma_sub_edge_forward(g1, p, i as int, i2 as int);
    if e1.unit == e2.unit {
        lemma_sub_no_preds(g1, p, i as int, i2 as int);
    }
    assert(d.plans[0].sync == load_sync() && d.plans[1].sync == serve_sync()) by {
        reveal(load_plan);
        reveal(serve_plan);
    }
}

/// Two parts of ordered events that need an order have a part path.
pub proof fn lemma_sub_meet_path(
    g1: OperatorGraph,
    p: WeightCuts,
    i: int,
    i2: int,
    d1: DeviceId,
    d2: DeviceId,
)
    requires
        0 <= i < 64,
        0 <= i2 < 64,
        hb(wit_d(g1, p), submitted_waits(wit_run().logs), wit_run().trace, i, i2),
        parts(wit_d(g1, p), wit_run(), op_ref(wit_run().trace.ops[i])).contains(d1),
        parts(wit_d(g1, p), wit_run(), op_ref(wit_run().trace.ops[i2])).contains(d2),
        order_meet(
            wit_d(g1, p),
            wit_run(),
            (op_ref(wit_run().trace.ops[i]), d1),
            (op_ref(wit_run().trace.ops[i2]), d2),
        ),
    ensures
        part_path(
            wit_run().logs,
            (op_ref(wit_run().trace.ops[i]), d1),
            (op_ref(wit_run().trace.ops[i2]), d2),
        ),
{
    let r = wit_run();
    lemma_wit_run();
    assert(run_fences(r) == submitted_waits(r.logs)) by {
        reveal(run_fences);
    }
    lemma_sub_hb_order(g1, p, i, i2);
    assert(r.trace.ops[i] == wit_op(i as nat) && r.trace.ops[i2] == wit_op(i2 as nat));
    lemma_sub_event(g1, p, i as nat);
    lemma_sub_event(g1, p, i2 as nat);
    lemma_meet_linked(g1, p, i as nat, d1, i2 as nat, d2);
    lemma_linked_path(g1, p, i as nat, d1, i2 as nat, d2);
}

/// Two collectives' parts on one GPU, the earlier event first: both are logged, on one stream.
proof fn lemma_sub_two_collectives(g1: OperatorGraph, p: WeightCuts, y: DeviceId, i1: nat, i2: nat)
    requires
        i1 < i2 < 64,
        run_part(op_ref(wit_op(i1)), y),
        run_part(op_ref(wit_op(i2)), y),
        op_launches(i1).len() > 0 && op_launches(i1)[0].comm is Some,
        op_launches(i2).len() > 0 && op_launches(i2)[0].comm is Some,
    ensures
        part_logged(wit_run().logs, (op_ref(wit_op(i1)), y)),
        call_path(wit_run().logs, (op_ref(wit_op(i1)), y), (op_ref(wit_op(i2)), y)),
{
    let logs = wit_run().logs;
    let (a, b): (Part, Part) = ((op_ref(wit_op(i1)), y), (op_ref(wit_op(i2)), y));
    lemma_wit_run();
    lemma_sub_event(g1, p, i1);
    lemma_sub_event(g1, p, i2);
    lemma_sub_part(a.0, y);
    lemma_sub_part(b.0, y);
    assert(logged(logs, a.1, i1 as int, a.0) && logged(logs, b.1, i2 as int, b.0));
    assert(part_logged(logs, a)) by {
        reveal(part_logged);
    }
    assert(entry_stream(logs[y][i1 as int]) == entry_stream(logs[y][i2 as int])) by {
        lemma_dev_log(y, i1);
        lemma_dev_log(y, i2);
    }
    assert(stream_wait(logs, a, b)) by {
        reveal(stream_wait);
    }
    lemma_stream_calls(logs, a, b);
}

/// A collective's part on a device, by its event's place in the run.
proof fn lemma_sub_collective_at(g1: OperatorGraph, p: WeightCuts, e: EventRef, y: DeviceId)
    requires
        is_event(wit_d(g1, p), wit_run(), e),
        comm_of(wit_d(g1, p), wit_run(), e) is Some,
        parts(wit_d(g1, p), wit_run(), e).contains(y),
    ensures
        ref_index(e) < 64 && e == op_ref(wit_op(ref_index(e))),
        run_part(e, y),
        op_launches(ref_index(e)).len() > 0 && op_launches(ref_index(e))[0].comm is Some,
{
    lemma_sub_is_event(g1, p, e);
    lemma_sub_event(g1, p, ref_index(e));
    lemma_wit_run();
}

/// The earlier of two events has the earlier place.
proof fn lemma_sub_place_lt(i1: nat, i2: nat)
    requires
        i1 < 64 && i2 < 64,
        ref_lt(op_ref(wit_op(i1)), op_ref(wit_op(i2))),
    ensures
        i1 < i2,
{
}

/// **Each GPU makes its collective calls in one order and skips none**: every part is logged at its
/// event's place, and all collectives are on one stream.
pub proof fn lemma_sub_comm(g1: OperatorGraph, p: WeightCuts)
    ensures
        comm_ordered(wit_d(g1, p), wit_run()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    reveal(comm_ordered);
    assert forall|e1: EventRef, e2: EventRef, y: DeviceId|
        #![trigger parts(d, r, e1).contains(y), parts(d, r, e2).contains(y)]
        ref_lt(e1, e2) && is_event(d, r, e1) && is_event(d, r, e2) && comm_of(d, r, e1) is Some
            && comm_of(d, r, e1) == comm_of(d, r, e2) && parts(d, r, e1).contains(y) && parts(
            d,
            r,
            e2,
        ).contains(y) && !is_host(d.devices, y) && part_logged(r.logs, (e2, y)) implies part_logged(
        r.logs,
        (e1, y),
    ) && call_path(r.logs, (e1, y), (e2, y)) by {
        let (i1, i2) = (ref_index(e1), ref_index(e2));
        lemma_sub_collective_at(g1, p, e1, y);
        lemma_sub_collective_at(g1, p, e2, y);
        lemma_sub_place_lt(i1, i2);
        lemma_sub_two_collectives(g1, p, y, i1, i2);
    }
}

/// An event of the records is event `ref_index(e)`.
pub proof fn lemma_sub_is_event(g1: OperatorGraph, p: WeightCuts, e: EventRef)
    requires
        is_event(wit_d(g1, p), wit_run(), e),
    ensures
        ref_index(e) < 64,
        e == op_ref(wit_op(ref_index(e))),
{
    let r = wit_run();
    lemma_wit_run();
    assert(e.step < 3);
    assert(r.invocations[e.step as int] == wit_invocation(e.step));
    lemma_witness_unit(e.step, e.unit);
    lemma_op_index(e.step, e.unit, e.local);
}

// ---------------------------------------------------------------- Staging slots
/// An entry knew the completion of each part that its call held.
pub proof fn lemma_sub_held(i: nat, dev: DeviceId, i2: nat, x: DeviceId)
    requires
        i < i2 < 65,
        i < 64,
        on_dev(i, dev),
        i2 < 64 ==> on_dev(i2, x),
        x.0 < 4,
        call_held(i2, x, i, dev),
    ensures
        knew_done(wit_run(), x, i2 as int, op_ref(wit_op(i)), dev),
{
    let r = wit_run();
    let e = op_ref(wit_op(i));
    lemma_wit_run();
    lemma_op_pos(i);
    lemma_dev_log(x, i2);
    assert(run_part(e, dev) && ref_index(e) == i);
    assert(known_of(i2, x).contains(Know::Done(0, i, e, dev)));
    assert(knew(r, x, i2 as int, Know::Done(r.sid, i, e, dev)));
    reveal(knew_done);
}

/// An event with one part is complete at an entry that knew it.
proof fn lemma_sub_one_complete(
    g1: OperatorGraph,
    p: WeightCuts,
    i: nat,
    dev: DeviceId,
    i2: nat,
    x: DeviceId,
)
    requires
        i < 64,
        knew_done(wit_run(), x, i2 as int, op_ref(wit_op(i)), dev),
        forall|y: DeviceId| #[trigger] on_dev(i, y) ==> y == dev,
    ensures
        complete(
            wit_d(g1, p),
            wit_run(),
            wit_run().sid,
            done_at(wit_run(), x, i2 as int),
            op_ref(wit_op(i)),
        ),
{
    let (d, r, e) = (wit_d(g1, p), wit_run(), op_ref(wit_op(i)));
    lemma_sub_event(g1, p, i);
    lemma_witness_has_part(g1, p, i);
    reveal(complete);
    assert forall|y: DeviceId| #[trigger] parts(d, r, e).contains(y) implies done_at(
        r,
        x,
        i2 as int,
    ).contains((r.sid, e, y)) by {
        assert(on_dev(i, y));
    }
}

/// A copy's entry knew the fill of its slot, or a later one, which was complete.
proof fn lemma_sub_fill_known(g1: OperatorGraph, p: WeightCuts, i: nat, i2: nat, dev: DeviceId)
    requires
        i < i2 < 64,
        is_staged(i2),
        on_dev(i2, dev),
        on_dev(i, DeviceId(2)),
    ensures
        knew_or_later(wit_d(g1, p), wit_run(), dev, i2 as int, op_ref(wit_op(i)), DeviceId(2)),
{
    let (r, h, m) = (wit_run(), DeviceId(2), last_fill(i2));
    lemma_host_events(g1, p, i);
    lemma_host_events(g1, p, i2);
    lemma_host_events(g1, p, m);
    assert(dev == DeviceId(dev.0));
    lemma_sub_held(m, h, i2, dev);
    reveal(knew_or_later);
    if m != i {
        lemma_op_tab(g1, p, m);
        lemma_op_pos(m);
        lemma_sub_one_complete(g1, p, m, h, i2, dev);
        lemma_sub_same_log(i, m, h);
    }
}

/// Two events of device `x` are entries of its log, on its one stream.
proof fn lemma_sub_same_log(i: nat, m: nat, x: DeviceId)
    requires
        i < 64,
        m < 64,
        on_dev(i, x),
        on_dev(m, x),
    ensures
        logged(wit_run().logs, x, i as int, op_ref(wit_op(i))),
        logged(wit_run().logs, x, m as int, op_ref(wit_op(m))),
        entry_stream(wit_run().logs[x][i as int]) is Some,
        entry_stream(wit_run().logs[x][m as int]) == entry_stream(wit_run().logs[x][i as int]),
{
    lemma_op_pos(i);
    lemma_op_pos(m);
    lemma_sub_part(op_ref(wit_op(i)), x);
    lemma_sub_part(op_ref(wit_op(m)), x);
    lemma_wit_run();
    lemma_dev_log(x, i);
    lemma_dev_log(x, m);
}

/// Two events with a common host byte, of which `up` is a staged copy: the other is a fill of its
/// slot, 26 events later if it comes after, or a copy from it, 28 events later.
proof fn lemma_sub_slot_pair(g1: OperatorGraph, p: WeightCuts, up: nat, other: nat, a: Addr)
    requires
        up < 64,
        other < 64,
        up != other,
        is_staged(up),
        host_bytes(wit_d(g1, p), wit_run(), op_ref(wit_op(up))).contains(a),
        host_bytes(wit_d(g1, p), wit_run(), op_ref(wit_op(other))).contains(a),
    ensures
        is_fill(other) || is_staged(other),
        up < other ==> 8 <= up < 20 && other == up + if is_fill(other) {
            26nat
        } else {
            28nat
        },
{
    let k = lemma_host_slot(g1, p, up, a);
    let k2 = lemma_host_slot(g1, p, other, a);
    assert(k == k2);
    lemma_one_slot(up, other, k);
}

/// Of the units that bring values in, those that use the slot of copy `a` are the copy and the fill
/// two units before it.
proof fn lemma_lane_pair(a: int, b: int)
    requires
        0 <= a < 12,
        0 <= b < 12,
        !host_place(a),
        lane(a) == lane(b),
    ensures
        host_place(b) ==> b == a - 2,
        !host_place(b) ==> b == a,
{
}

/// A copy and another event that uses its slot `k`: a fill or a copy, and a later one is of
/// record 2.
proof fn lemma_one_slot(up: nat, other: nat, k: nat)
    requires
        up < 64,
        other < 64,
        up != other,
        is_staged(up),
        host_user(up, k),
        host_user(other, k),
    ensures
        is_fill(other) || is_staged(other),
        up < other ==> 8 <= up < 20 && other == up + if is_fill(other) {
            26nat
        } else {
            28nat
        },
{
    lemma_op_pos(up);
    assert(70 <= k < 80);
    if up < 8 {
        lemma_lane_pair(up as int, other as int);
    } else {
        lemma_lane_pair(op_place(up) as int, op_place(other) as int);
    }
}

/// A later event that writes a byte of a copy's slot knew that the copy was done.
proof fn lemma_sub_rewrite_knew(
    g1: OperatorGraph,
    p: WeightCuts,
    i: nat,
    dev: DeviceId,
    i2: nat,
    x: DeviceId,
)
    requires
        i < i2 < 64,
        on_dev(i, dev),
        on_dev(i2, x),
        is_staged(i),
        !event_write_bytes(wit_d(g1, p), wit_run(), op_ref(wit_op(i2))).disjoint(
            host_bytes(wit_d(g1, p), wit_run(), op_ref(wit_op(i))),
        ),
    ensures
        knew_or_later(wit_d(g1, p), wit_run(), x, i2 as int, op_ref(wit_op(i)), dev),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    let (e, e2) = (op_ref(wit_op(i)), op_ref(wit_op(i2)));
    let a = choose|a: Addr|
        event_write_bytes(d, r, e2).contains(a) && host_bytes(d, r, e).contains(a);
    assert(is_host(d.devices, a.device)) by {
        reveal(host_bytes);
    }
    lemma_writes_host(g1, p, i2, a);
    lemma_sub_slot_pair(g1, p, i, i2, a);
    lemma_sub_copy_known(g1, p, i, dev, i2, x);
}

/// A later copy from a copy's slot knew that the copy was done.
proof fn lemma_sub_reread_knew(
    g1: OperatorGraph,
    p: WeightCuts,
    i: nat,
    dev: DeviceId,
    i2: nat,
    x: DeviceId,
)
    requires
        i < i2 < 64,
        on_dev(i, dev),
        on_dev(i2, x),
        is_staged(i),
        is_staged(i2),
        !host_bytes(wit_d(g1, p), wit_run(), op_ref(wit_op(i))).disjoint(
            host_bytes(wit_d(g1, p), wit_run(), op_ref(wit_op(i2))),
        ),
    ensures
        knew_or_later(wit_d(g1, p), wit_run(), x, i2 as int, op_ref(wit_op(i)), dev),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    let (e, e2) = (op_ref(wit_op(i)), op_ref(wit_op(i2)));
    let a = choose|a: Addr| host_bytes(d, r, e).contains(a) && host_bytes(d, r, e2).contains(a);
    lemma_sub_slot_pair(g1, p, i, i2, a);
    lemma_sub_copy_known(g1, p, i, dev, i2, x);
}

/// An earlier event that wrote a byte of a copy's slot is a fill, and the copy knew that it, or a
/// later fill, was done.
proof fn lemma_sub_filled_knew(g1: OperatorGraph, p: WeightCuts, i: nat, i2: nat, dev: DeviceId)
    requires
        i < i2 < 64,
        on_dev(i2, dev),
        is_staged(i2),
        !event_write_bytes(wit_d(g1, p), wit_run(), op_ref(wit_op(i))).disjoint(
            host_bytes(wit_d(g1, p), wit_run(), op_ref(wit_op(i2))),
        ),
    ensures
        event_of(wit_d(g1, p), wit_run(), op_ref(wit_op(i))).launches.len() > 0,
        forall|y: DeviceId| #[trigger]
            parts(wit_d(g1, p), wit_run(), op_ref(wit_op(i))).contains(y) ==> knew_or_later(
                wit_d(g1, p),
                wit_run(),
                dev,
                i2 as int,
                op_ref(wit_op(i)),
                y,
            ),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    let (e, e2) = (op_ref(wit_op(i)), op_ref(wit_op(i2)));
    let a = choose|a: Addr|
        event_write_bytes(d, r, e).contains(a) && host_bytes(d, r, e2).contains(a);
    assert(is_host(d.devices, a.device)) by {
        reveal(host_bytes);
    }
    lemma_writes_host(g1, p, i, a);
    lemma_sub_slot_pair(g1, p, i2, i, a);
    lemma_staged_events(i);
    lemma_sub_event(g1, p, i);
    lemma_witness_has_part(g1, p, i);
    lemma_host_events(g1, p, i);
    lemma_sub_fill_known(g1, p, i, i2, dev);
    assert forall|y: DeviceId| #[trigger] parts(d, r, e).contains(y) implies knew_or_later(
        d,
        r,
        dev,
        i2 as int,
        e,
        y,
    ) by {
        lemma_fill_alone(g1, p, i, y);
        assert(y == DeviceId(2));
    }
}

/// **A staging slot is unchanged while a copy uses it**: a fill's call holds the completion of the
/// last copy from the slot, a copy's too, and a copy's call holds the last fill's.
pub proof fn lemma_sub_slots(g1: OperatorGraph, p: WeightCuts)
    ensures
        slots_kept(wit_d(g1, p), wit_run()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    reveal(slots_kept);
    assert forall|dev: DeviceId, n: int, x: DeviceId, n2: int, e: EventRef, e2: EventRef|
     #[trigger]
        logged(r.logs, dev, n, e) && #[trigger] logged(r.logs, x, n2, e2) && staged_at(r, dev, n)
            && ref_lt(e, e2) && !event_write_bytes(d, r, e2).disjoint(
            host_bytes(d, r, e),
        ) implies knew_or_later(d, r, x, n2, e, dev) by {
        lemma_logged_at(dev, n, e);
        lemma_logged_at(x, n2, e2);
        lemma_sub_ref_order(n as nat, n2 as nat);
        lemma_sub_rewrite_knew(g1, p, n as nat, dev, n2 as nat, x);
    }
    assert forall|dev: DeviceId, n: int, x: DeviceId, n2: int, e: EventRef, e2: EventRef|
     #[trigger]
        logged(r.logs, dev, n, e) && #[trigger] logged(r.logs, x, n2, e2) && is_upload(d, r, e)
            && staged_at(r, x, n2) && ref_lt(e, e2) && !host_bytes(d, r, e).disjoint(
            host_bytes(d, r, e2),
        ) implies knew_or_later(d, r, x, n2, e, dev) by {
        lemma_logged_at(dev, n, e);
        lemma_logged_at(x, n2, e2);
        lemma_sub_ref_order(n as nat, n2 as nat);
        lemma_log_upload_staged(g1, p, n as nat);
        lemma_sub_reread_knew(g1, p, n as nat, dev, n2 as nat, x);
    }
    assert forall|dev: DeviceId, n: int, e: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, dev, n, e) && staged_at(r, dev, n) && is_event(d, r, e2) && ref_lt(e2, e)
            && !(#[trigger] event_write_bytes(d, r, e2)).disjoint(
            host_bytes(d, r, e),
        ) implies event_of(d, r, e2).launches.len() > 0 && forall|y: DeviceId| #[trigger]
        parts(d, r, e2).contains(y) ==> knew_or_later(d, r, dev, n, e2, y) by {
        lemma_logged_at(dev, n, e);
        lemma_sub_is_event(g1, p, e2);
        lemma_sub_ref_order(ref_index(e2), n as nat);
        lemma_sub_filled_knew(g1, p, ref_index(e2), n as nat, dev);
    }
}

/// A later fill of a copy's slot, and a later copy from it, knew that the copy was done.
proof fn lemma_sub_copy_known(
    g1: OperatorGraph,
    p: WeightCuts,
    i: nat,
    dev: DeviceId,
    i2: nat,
    x: DeviceId,
)
    requires
        i < i2 < 64,
        on_dev(i, dev),
        on_dev(i2, x),
        8 <= i < 20,
        is_staged(i),
        i2 == i + 26 || i2 == i + 28,
    ensures
        knew_or_later(wit_d(g1, p), wit_run(), x, i2 as int, op_ref(wit_op(i)), dev),
{
    lemma_staged_events(i);
    lemma_host_events(g1, p, i2);
    lemma_op_tab(g1, p, i2);
    lemma_op_pos(i2);
    assert(x == DeviceId(x.0));
    lemma_sub_held(i, dev, i2, x);
    reveal(knew_or_later);
}

// ---------------------------------------------------------------- Assembly
/// **The run's submissions follow the rules** (`submissions_ok`): the three launch rows from
/// `log_entries` (the calls received what the ops' launches did, uploads are staged as the log
/// says, the ops' launches are their contracts'), every other rule here.
pub proof fn lemma_witness_submissions(g1: OperatorGraph, p: WeightCuts)
    ensures
        submissions_ok(wit_d(g1, p), wit_run()),
{
    lemma_log_submitted(g1, p);
    lemma_log_uploads(g1, p);
    lemma_log_ops_ran(g1, p);
    lemma_sub_once(g1, p);
    lemma_sub_logs_ordered();
    lemma_sub_waits_named(g1, p);
    lemma_sub_replays(g1, p);
    lemma_sub_comm(g1, p);
    lemma_sub_tokens(g1, p);
    lemma_sub_slots(g1, p);
    lemma_sub_kept(g1, p);
    lemma_sub_host_order(g1, p);
    lemma_sub_names();
    lemma_sub_complete(g1, p);
    lemma_wit_run();
    assert(wit_run().invocations.len() - 1 == 2);
    lemma_host_facts_complete(wit_d(g1, p), wit_run());
    lemma_sub_waits_cover(g1, p);
    lemma_sub_waits_known(g1, p);
    lemma_witness_fences_forward();
    lemma_sub_device_rows(g1, p);
    lemma_sub_early(g1, p);
    reveal(submission_prefix_rules);
}

} // verus!
