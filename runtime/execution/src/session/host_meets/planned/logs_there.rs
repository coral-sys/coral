//! **What a GPU's log left before an upload is in the record's memory when the upload starts**
//! (`logs_in_records`).
//!
//! `log_left` has a byte `x` of GPU `g` if some entry of `g`'s log staged it and no entry after
//! that one may have stored to it. The memories of the records follow the plans' order: a record
//! starts from the memory in which the one before it ended, and its units and events follow one
//! another. Take the last entry of the step queue that staged `x`, of occurrence `w`, and the
//! upload `e`. A log lists its occurrences in that same order (`logs_ordered`), so `w` comes before
//! `e`, and its record finished as `e`'s did. Its op left `x` as it was staged (`staged_ops_ok`),
//! and the record's event has the op's stores (`invocations_replay_through`).
//!
//! Suppose that an occurrence between the two stored `x`. It stored inside its write views, from
//! its own record memory, which met its integer facts (`invocation_physical`). So it has a part on
//! `g`, its entry is between the two in the log, and `x` is among the bytes that this entry staged
//! or may store to. The log excludes this for an entry of the step queue, and the session excludes
//! it for a copy on the copy stream (`copies_off_staged`).
//!
//! **The proof assumes no order of the trace**: neither how many streams a GPU has nor which op ran
//! first. A record's memory is built in the plans' order whatever the trace did, so an update that
//! a later record already sent is not in it.
//!
//! **To avoid a circular argument**, nothing that helps to prove `unfinished_physical` may use this
//! file, because this file takes `unfinished_physical` as a premise.
#[cfg(verus_keep_ghost)]
use super::given::logs_in_records;
#[cfg(verus_keep_ghost)]
use crate::session::block_stays::{in_records, lemma_event_op_of};
#[cfg(verus_keep_ghost)]
use crate::session::concurrent_copies::copies_off_staged;
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::log::last_stager::{
    leaves, lemma_last_stager, lemma_part_there, spares, stages,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::two_queues::off_step_stream;
#[cfg(verus_keep_ghost)]
use crate::session::upload_checks::has_bytes;
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::log::{
    entry_stores, lemma_entry_stores, lemma_left_staged, lemma_may_store, log_left,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::{
    invocations_replay_through, invocations_ok_through, unfinished_physical,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::{lemma_finished_invocations, lemma_unfinished};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::copy_peers_host;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

pub mod at_point;

verus! {

/// The event record of occurrence `e`.
spec fn event_rec(r: Run, e: EventRef) -> EventExecution {
    r.invocations[e.step as int].units[e.unit as int].events[e.local as int]
}

/// The records up to `k` have their plans' shape, and each starts from the memory in which the one
/// before it ended.
#[verifier::opaque]
spec fn records_chained(d: Deployment, r: Run, k: nat) -> bool {
    &&& forall|k2: int| 0 <= k2 <= k ==> invocation_shape_ok(d, #[trigger] r.invocations[k2])
    &&& forall|k2: int|
        0 < k2 <= k ==> invocation_exit(r.invocations[k2 - 1]) == invocation_entry(
            #[trigger] r.invocations[k2],
        )
}

proof fn lemma_records_chained(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        invocations_ok_through(d, r, k),
    ensures
        records_chained(d, r, k),
{
    reveal(records_chained);
    reveal(invocations_ok_through);
    assert forall|k2: int| 0 < k2 <= k implies invocation_exit(r.invocations[k2 - 1])
        == invocation_entry(#[trigger] r.invocations[k2]) by {
        let j = k2 - 1;
        assert(invocation_exit(r.invocations[j]) == invocation_entry(r.invocations[j + 1]));
    }
}

/// The facts about the run that the proof over the finished records uses.
#[verifier::opaque]
spec fn records_ctx(d: Deployment, r: Run, k: nat) -> bool {
    &&& k < r.invocations.len()
    &&& seal_physical(d) && copy_peers_host(d) && copies_off_staged(d, r)
    &&& submission_prefix_rules(d, r) && invocations_args_ok(d, r) && contracts_apart(d, r)
    &&& device_ran_logged_calls(d, r) && staged_ops_ok(d, r)
    &&& invocations_complete(d, r, k as int)
    &&& invocations_replay_through(d, r, k)
    &&& forall|k2: int| 0 <= k2 <= k ==> invocation_physical(d, #[trigger] r.invocations[k2])
    &&& records_chained(d, r, k)
}

/// **What an event of a finished record did, at the record's memory**: its op `i` finished, its end
/// is its start with the op's stores, and it stored inside its write views, from a memory that met
/// its integer facts.
proof fn lemma_event_did(d: Deployment, r: Run, k: nat, e: EventRef) -> (i: int)
    requires
        records_ctx(d, r, k),
        e.step <= k,
        in_records(r, e),
    ensures
        0 <= i < r.trace.ops.len(),
        op_ref(r.trace.ops[i]) == e,
        finished(r.trace.ops[i]),
        event_rec(r, e).stores == r.trace.ops[i].event.stores,
        event_rec(r, e).m1 == apply(event_rec(r, e).m0, r.trace.ops[i].event),
        is_event(d, r, e),
        args_ok(d, r.invocations[e.step as int].plan, r.invocations[e.step as int].args),
        ints_hold(event_of(d, r, e).int_pre, event_rec(r, e).m0, r.invocations[e.step as int].args),
        event_rec(r, e).stores.subset_of(
            views_write_bytes(
                event_rec(r, e).m0,
                r.invocations[e.step as int].args,
                event_of(d, r, e).writes,
            ),
        ),
{
    reveal(records_ctx);
    let i = lemma_event_op_of(d, r, k, e);
    assert(r.trace.ops[i].step == e.step && r.trace.ops[i].unit == e.unit && r.trace.ops[i].local
        == e.local);
    reveal(invocations_replay_through);
    let st = r.invocations[e.step as int];
    assert(invocation_physical(d, st));
    reveal(invocation_physical);
    assert(st.units[e.unit as int].events.len() == contract_of(
        d,
        st.plan,
        e.unit as int,
    ).events.len());
    assert(event_ok(
        contract_of(d, st.plan, e.unit as int).events[e.local as int],
        st.args,
        st.units[e.unit as int].events[e.local as int],
    ));
    i
}

/// **An event of a finished record that stored a byte of a GPU is in that GPU's log**, and its
/// entry is one that may have stored the byte.
proof fn lemma_store_logged(d: Deployment, r: Run, k: nat, e: EventRef, x: Addr) -> (t: int)
    requires
        records_ctx(d, r, k),
        e.step <= k,
        in_records(r, e),
        !is_host(d.devices, x.device),
        event_rec(r, e).stores.contains(x),
    ensures
        logged(r.logs, x.device, t, e),
        !spares(d, r, r.logs[x.device][t], x),
{
    let i = lemma_event_did(d, r, k, e);
    let g = x.device;
    let m = event_rec(r, e).m0;
    assert(events_touch_own_devices(d) && copy_peers_host(d) && submission_prefix_rules(d, r)
        && invocations_args_ok(d, r) && seal_physical(d) && contracts_apart(d, r)
        && device_ran_logged_calls(d, r)) by {
        reveal(records_ctx);
    }
    lemma_part_there(d, r, e, m, x);
    let t = choose|t: int| #[trigger]
        logged(r.logs, g, t, op_ref(r.trace.ops[i])) && entry_ran(d, r, g, t, r.trace.ops[i]);
    assert(logged(r.logs, g, t, op_ref(r.trace.ops[i])) && entry_ran(d, r, g, t, r.trace.ops[i]));
    let s = r.logs[g][t];
    if s is Op && s->Op_staged is Some {
        assert(s->Op_at == e) by {
            reveal(entry_has);
        }
        lemma_staged_left(d, r, k, (g, t), i);
    } else {
        lemma_may_store(d, r, e, m, x);
        assert(entry_has(s, e));
        lemma_entry_stores(d, r, s, e, x);
    }
    t
}

/// **A finished op whose entry staged bytes stored those bytes and no other**: the entry is an
/// upload on its GPU.
proof fn lemma_staged_left(d: Deployment, r: Run, k: nat, at: (DeviceId, int), i: int)
    requires
        records_ctx(d, r, k),
        r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len(),
        r.logs[at.0][at.1] is Op,
        r.logs[at.0][at.1]->Op_staged is Some,
        0 <= i < r.trace.ops.len(),
        op_ref(r.trace.ops[i]) == r.logs[at.0][at.1]->Op_at,
        finished(r.trace.ops[i]),
    ensures
        !is_host(d.devices, at.0),
        ({
            let (b, ev) = (r.logs[at.0][at.1]->Op_staged->Some_0, r.trace.ops[i].event);
            &&& ev.stores == b.bytes.dom()
            &&& forall|x: Addr| #[trigger]
                b.bytes.contains_key(x) ==> ev.m1.bytes.contains_key(x) && ev.m1.bytes[x]
                    == b.bytes[x]
        }),
{
    reveal(records_ctx);
    lemma_submission_prefix_rules(d, r);
    lemma_ops_name_events(d, r);
    let (g, n) = at;
    let s = r.logs[g][n];
    let o = r.trace.ops[i];
    let e = op_ref(o);
    assert(is_upload(d, r, e) && parts(d, r, e).contains(g));
    reveal(is_upload);
    let ev = event_of(d, r, e);
    assert(ev.launches[0].device == g);
    assert(parts(d, r, op_ref(r.trace.ops[i])).contains(g));
    let t = choose|t: int| #[trigger]
        logged(r.logs, g, t, op_ref(r.trace.ops[i])) && entry_ran(d, r, g, t, r.trace.ops[i]);
    assert(logged(r.logs, g, t, op_ref(r.trace.ops[i])) && entry_ran(d, r, g, t, r.trace.ops[i]));
    assert(logged(r.logs, g, n, e)) by {
        reveal(entry_has);
    }
    assert(t == n) by {
        reveal(submissions_at_most_once);
    }
    assert(o.staged == s->Op_staged) by {
        reveal(entry_ran);
    }
    assert(contract_of(d, o.plan, o.unit as int).events[o.local as int] == ev);
    assert(!op_on_host(d, r.trace.ops[i])) by {
        reveal(op_on_host);
    }
    reveal(staged_ops_ok);
    reveal(staged_ok);
}

/// The occurrence before `e` in the plans' order.
spec fn before(r: Run, e: EventRef) -> EventRef {
    if e.local > 0 {
        EventRef { step: e.step, unit: e.unit, local: (e.local - 1) as nat }
    } else if e.unit > 0 {
        EventRef {
            step: e.step,
            unit: (e.unit - 1) as nat,
            local: (r.invocations[e.step as int].units[e.unit - 1].events.len() - 1) as nat,
        }
    } else {
        let st = r.invocations[e.step - 1];
        EventRef {
            step: (e.step - 1) as nat,
            unit: (st.units.len() - 1) as nat,
            local: (st.units.last().events.len() - 1) as nat,
        }
    }
}

/// **An event starts from the memory in which the one before it in the plans' order ended**, within
/// a unit, from unit to unit and from record to record.
proof fn lemma_before(d: Deployment, r: Run, k: nat, w: EventRef, e: EventRef)
    requires
        records_ctx(d, r, k),
        e.step <= k,
        in_records(r, w),
        in_records(r, e),
        ref_lt(w, e),
    ensures
        in_records(r, before(r, e)),
        ref_lt(before(r, e), e),
        before(r, e) == w || ref_lt(w, before(r, e)),
        event_rec(r, e).m0 == event_rec(r, before(r, e)).m1,
{
    assert(records_chained(d, r, k)) by {
        reveal(records_ctx);
    }
    let (p, n) = (before(r, e), e.step as int);
    if e.local > 0 {
        lemma_unit_chained(d, r, k, n, e.unit as int);
        assert(r.invocations[n].units[e.unit as int].events[p.local as int].m1
            == r.invocations[n].units[e.unit as int].events[p.local as int + 1].m0);
    } else if e.unit > 0 {
        lemma_unit_chained(d, r, k, n, p.unit as int);
    } else {
        reveal(records_chained);
        assert(invocation_shape_ok(d, r.invocations[n - 1]));
        lemma_unit_chained(d, r, k, n - 1, p.unit as int);
    }
}

/// Unit `u` of record `n`: its events are chained, and the next unit starts from the memory in
/// which it ends.
proof fn lemma_unit_chained(d: Deployment, r: Run, k: nat, n: int, u: int)
    requires
        records_chained(d, r, k),
        0 <= n <= k,
        0 <= u < r.invocations[n].units.len(),
    ensures
        event_chain_ok(r.invocations[n].units[u]),
        u + 1 < r.invocations[n].units.len() ==> exit(r.invocations[n].units[u]) == entry(
            r.invocations[n].units[u + 1],
        ),
{
    reveal(records_chained);
    assert(invocation_shape_ok(d, r.invocations[n]));
}

/// **A byte is unchanged from the end of `w` to the start of `e` if no event between them stored
/// it.**
proof fn lemma_byte_stands(d: Deployment, r: Run, k: nat, w: EventRef, e: EventRef, x: Addr)
    requires
        records_ctx(d, r, k),
        e.step <= k,
        in_records(r, w),
        in_records(r, e),
        ref_lt(w, e),
        event_rec(r, w).m1.bytes.contains_key(x),
        forall|f: EventRef| #[trigger]
            in_records(r, f) && ref_lt(w, f) && ref_lt(f, e) ==> !event_rec(r, f).stores.contains(
                x,
            ),
    ensures
        event_rec(r, e).m0.bytes.contains_key(x),
        event_rec(r, e).m0.bytes[x] == event_rec(r, w).m1.bytes[x],
    decreases e.step, e.unit, e.local,
{
    lemma_before(d, r, k, w, e);
    let p = before(r, e);
    if p != w {
        lemma_byte_stands(d, r, k, w, p, x);
        let i = lemma_event_did(d, r, k, p);
        assert(!event_rec(r, p).stores.contains(x));
    }
}

/// **If an occurrence is between two others in the plans' order, its entry in a log is between
/// theirs.** Each of the outer entries holds only one occurrence.
proof fn lemma_between(r: Run, g: DeviceId, n: (int, int, int), e: (EventRef, EventRef, EventRef))
    requires
        logs_ordered(r),
        logged(r.logs, g, n.0, e.0) && logged(r.logs, g, n.1, e.1) && logged(r.logs, g, n.2, e.2),
        r.logs[g][n.0] is Op && r.logs[g][n.2] is Op,
        ref_lt(e.0, e.1) && ref_lt(e.1, e.2),
    ensures
        n.0 < n.1 < n.2,
{
    if n.1 < n.0 {
        assert(ref_lt(e.1, e.0)) by {
            reveal(logs_ordered);
        }
    }
    if n.2 < n.1 {
        assert(ref_lt(e.2, e.1)) by {
            reveal(logs_ordered);
        }
    }
    assert(n.1 != n.0 && n.1 != n.2) by {
        reveal(entry_has);
    }
}

/// The event of an entry that staged byte `x` ends, in the record, with that byte as it was staged.
/// `at` is the entry.
proof fn lemma_stager_ends(d: Deployment, r: Run, k: nat, at: (DeviceId, int), x: Addr)
    requires
        records_ctx(d, r, k),
        r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len(),
        stages(r.logs[at.0][at.1], x),
        r.logs[at.0][at.1]->Op_at.step <= k,
        in_records(r, r.logs[at.0][at.1]->Op_at),
    ensures
        !is_host(d.devices, at.0),
        event_rec(r, r.logs[at.0][at.1]->Op_at).m1.bytes.contains_key(x),
        event_rec(r, r.logs[at.0][at.1]->Op_at).m1.bytes[x]
            == r.logs[at.0][at.1]->Op_staged->Some_0.bytes[x],
{
    let b = r.logs[at.0][at.1]->Op_staged->Some_0;
    let i = lemma_event_did(d, r, k, r.logs[at.0][at.1]->Op_at);
    lemma_staged_left(d, r, k, at, i);
    assert(b.bytes.contains_key(x) && b.bytes.dom().contains(x));
    assert(r.trace.ops[i].event.stores.contains(x));
}

/// A copy on the copy stream stores to no byte that an entry of the step queue staged. `at` is the
/// GPU, the copy's entry and the other entry.
proof fn lemma_copy_spares(d: Deployment, r: Run, k: nat, at: (DeviceId, int, int), x: Addr)
    requires
        records_ctx(d, r, k),
        r.logs.contains_key(at.0) && !is_host(d.devices, at.0) && 0 <= at.1 < r.logs[at.0].len()
            && 0 <= at.2 < r.logs[at.0].len(),
        off_step_stream(r.logs[at.0][at.1]) && !off_step_stream(r.logs[at.0][at.2]) && stages(
            r.logs[at.0][at.2],
            x,
        ),
    ensures
        spares(d, r, r.logs[at.0][at.1], x),
{
    reveal(records_ctx);
    reveal(copies_off_staged);
    assert(!entry_stores(d, r, r.logs[at.0][at.1]).contains(x));
}

/// **One byte of `log_left` is in the record's memory**, as the last entry that staged it left it.
/// `at` is the upload's entry.
proof fn lemma_byte_in_record(d: Deployment, r: Run, k: nat, at: (DeviceId, int), x: Addr)
    requires
        records_ctx(d, r, k),
        r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len(),
        r.logs[at.0][at.1] is Op,
        r.logs[at.0][at.1]->Op_at.step <= k,
        log_left(d, r, at.0, at.1).bytes.contains_key(x),
    ensures
        event_rec(r, r.logs[at.0][at.1]->Op_at).m0.bytes.contains_key(x),
        event_rec(r, r.logs[at.0][at.1]->Op_at).m0.bytes[x] == log_left(d, r, at.0, at.1).bytes[x],
{
    let (g, n) = at;
    let e = r.logs[g][n]->Op_at;
    let nw = lemma_last_stager(d, r, g, n, x);
    let w = r.logs[g][nw]->Op_at;
    assert(submitted_launches_ok(d, r) && logs_ordered(r)) by {
        reveal(records_ctx);
        lemma_submission_prefix_rules(d, r);
    }
    assert(is_event(d, r, e) && is_event(d, r, w));
    assert(logged(r.logs, g, n, e) && logged(r.logs, g, nw, w)) by {
        reveal(entry_has);
    }
    assert(ref_lt(w, e)) by {
        reveal(logs_ordered);
    }
    lemma_stager_ends(d, r, k, (g, nw), x);
    // No event between the two stored the byte: its entry would be between theirs in the log.
    assert forall|f: EventRef| #[trigger]
        in_records(r, f) && ref_lt(w, f) && ref_lt(f, e) implies !event_rec(r, f).stores.contains(
        x,
    ) by {
        if event_rec(r, f).stores.contains(x) {
            let t = lemma_store_logged(d, r, k, f, x);
            lemma_between(r, g, (nw, t, n), (w, f, e));
            assert(leaves(d, r, r.logs[g][t], x));
            if off_step_stream(r.logs[g][t]) {
                lemma_copy_spares(d, r, k, (g, t, nw), x);
            }
        }
    }
    lemma_byte_stands(d, r, k, w, e, x);
}

/// **What each GPU's log left before an upload is in the record's memory when the upload starts**
/// (`logs_in_records`), for every upload of the records up to `k`. The plan verifier gives
/// `copy_peers_host`, and the session gives `copies_off_staged`.
pub proof fn lemma_logs_in_records(d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
        copy_peers_host(d) && copies_off_staged(d, r),
    ensures
        logs_in_records(d, r, k),
{
    lemma_unfinished(d, r, k);
    lemma_finished_invocations(d, r, k);
    lemma_records_chained(d, r, k);
    assert(records_ctx(d, r, k)) by {
        reveal(records_ctx);
    }
    reveal(logs_in_records);
    assert forall|g: DeviceId, n: int|
        r.logs.contains_key(g) && 0 <= n < r.logs[g].len() && (#[trigger] r.logs[g][n]) is Op
            && r.logs[g][n]->Op_staged is Some && r.logs[g][n]->Op_at.step <= k implies {
        let e = r.logs[g][n]->Op_at;
        has_bytes(
            r.invocations[e.step as int].units[e.unit as int].events[e.local as int].m0,
            log_left(d, r, g, n),
        )
    } by {
        let held = log_left(d, r, g, n);
        let m = event_rec(r, r.logs[g][n]->Op_at).m0;
        reveal(has_bytes);
        assert forall|x: Addr| #[trigger] held.bytes.dom().contains(x) implies (
        held.bytes.contains_key(x) <==> m.bytes.contains_key(x)) && (held.bytes.contains_key(x)
            ==> held.bytes[x] == m.bytes[x]) by {
            lemma_byte_in_record(d, r, k, (g, n), x);
        }
    }
}

// ---------------------------------------------------------------- Control
/// **A record's memory with a word of a later update is refused.** Entry 0 of the GPU's log staged
/// byte `x`, entry 1 is an upload of a record up to `k`, and entry 2 is a later record's update,
/// which staged another word there. A memory at entry 1 with that later word is not what the log
/// left.
proof fn lemma_later_word_refused(d: Deployment, r: Run, k: nat, g: DeviceId, x: Addr)
    requires
        r.logs.contains_key(g) && r.logs[g].len() == 3 && x.device == g,
        r.logs[g][0] is Op && r.logs[g][1] is Op && r.logs[g][2] is Op && !off_step_stream(
            r.logs[g][0],
        ),
        r.logs[g][0]->Op_staged is Some && r.logs[g][0]->Op_staged->Some_0.bytes.contains_key(x),
        r.logs[g][1]->Op_staged is Some && r.logs[g][1]->Op_at.step <= k,
        r.logs[g][2]->Op_staged is Some && r.logs[g][2]->Op_staged->Some_0.bytes.contains_key(x),
        r.logs[g][2]->Op_staged->Some_0.bytes[x] != r.logs[g][0]->Op_staged->Some_0.bytes[x],
        event_rec(r, r.logs[g][1]->Op_at).m0.bytes[x] == r.logs[g][2]->Op_staged->Some_0.bytes[x],
    ensures
        !logs_in_records(d, r, k),
{
    lemma_left_staged(d, r, g, 0, x);
    let held = log_left(d, r, g, 1);
    assert(held.bytes.contains_key(x) && held.bytes[x] == r.logs[g][0]->Op_staged->Some_0.bytes[x]);
    if logs_in_records(d, r, k) {
        reveal(logs_in_records);
        assert(r.logs[g][1] is Op);
        reveal(has_bytes);
        assert(held.bytes.dom().contains(x));
        assert(false);
    }
}

} // verus!
