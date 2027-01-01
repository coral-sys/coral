//! **Every finished upload copied what its fill left** (`uploads_filled` of
//! `lemma_host_work_fits_session`), except for one that copies out of a host cache slot, which no
//! host code of its record filled (`is_restore_upload`).
//!
//! An op with staged bytes ran a call that a GPU's log keeps (`device_ran_logged_calls`), and that
//! entry is a listed record's upload (`upload_item::lemma_upload_item`). Its item names the fill,
//! an earlier host unit of the same record. The entry is one copy of the bytes that the fill left
//! in its slot (`entry_matches_event`), and those are the bytes that the fill's host keeps with its
//! own entry (`given::lemma_unit_left`).
//!
//! The fill finished before the upload started, since the upload's call held the `Done` of the fill
//! or of a later part on the fill's log (`range_knew`, over the slot that both name):
//! `lemma_fill_ran`. That is what the host's own logs say of a held `Done` and of an earlier entry
//! of one host log (`host_order_ok`, `host_waits_ran`), so nothing here reads what a device did
//! with memory.
//!
//! The upload's host bytes are the slot's, both ways: they lie in the slot (`staged_reads`), and
//! the slot lies in them, since the copy's call names it whole (`host_lines::lemma_slot_in_event`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::super::steps::lines::{startup_facts, read_at};
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::host_lines::lemma_slot_in_event;
#[cfg(verus_keep_ghost)]
use super::slots::plan_facts;
#[cfg(verus_keep_ghost)]
use super::slots_order::lemma_touches_known;
#[cfg(verus_keep_ghost)]
use super::upload_item::{filled_by, lemma_device_row, lemma_staged_op, lemma_upload_item};
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::lemma_unit_left;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state, path_holds, path_state};
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::{
    lemma_submission_rules, open_rules, plans_accepted, ran_physical,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::first::host_entries::lemma_host_entries_own;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::slots_kept::staged_reads;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::{lemma_records_are, session_runs};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::slot_order::{fill_of, upload_entry, work_left, work_slot};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::upload_checks::copy_entry;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::upload_fit::{is_restore_upload, upload_copies, uploads_filled};
use coral_runtime_runner::runner::order::buffers::{Touch, Touches};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::buffers::{knew_from, range_knew};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::{lemma_logged_entry, lemma_submission_logged};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::pairs::{item_touch, sent_item, touches_are};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{
    held_listed, held_named, lemma_listed_entries, lemma_listed_logged, lemma_log_of_owners, listed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::owner_order::lemma_owner_log;
use coral_runtime_runner::runner::record::LogOwner;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{entry_matches_event, occurrence, owner_id, owner_in};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::readout_facts;
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{known_of, waits_of};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::host_entries_own;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::host_buffers_have_one_use;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;

verus! {

// ---------------------------------------------------------------- 1. The fill's entry
/// **The fill's entry stands in a host's log, and that host keeps the slot and the bytes that the
/// fill left.**
proof fn lemma_fill_entry<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (DeviceId, int),
    x: (int, int, int),
) -> (k: (DeviceId, int))
    requires
        path_state(p, d),
        p.sides.logs_are(r.logs),
        filled_by(p, r, u, x),
    ensures
        ({
            let y = p.lists.0[x.0];
            &&& is_host(d.devices, k.0) && logged(r.logs, k.0, k.1, occurrence(y.k, y.ws[x.2]))
            &&& p.sides.ran().contains_key(k) && p.sides.ran()[k] is Unit
            &&& work_slot(p.sides.ran()[k]) == y.ws[x.2].work->Host_dst@ && work_left(
                p.sides.ran()[k],
            ) == y.left.get(x.2)
        }),
{
    reveal(filled_by);
    let (s, l, q, f) = (p.sides, p.lists, x.0, x.2);
    let y = l.0[q];
    lemma_state(p, d);
    lemma_listed_logged(p.host, s, l, d);
    lemma_submission_logged(s, l.0, q, f);
    lemma_unit_left(s, l.0, l.1, q, f);
    let owner = y.ws[f].owner;
    let j = owner->Host_0 as int;
    let n = y.placed[f].1 as int;
    lemma_log_of_owners(s);
    lemma_owner_log(s, owner, r.logs);
    assert(owner_in(s, LogOwner::Host(j as usize)));
    s.lemma_owner_ran_len(j);
    s.lemma_ran_at(j, n);
    (s.hosts()[j].host(), n)
}

/// **The upload's call held the `Done` of the fill, or of a later part on the fill's log**: both
/// name one slot, one writes it and the other reads it.
proof fn lemma_fill_known<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (DeviceId, int),
    x: (int, int, int),
    k: (DeviceId, int),
)
    requires
        path_state(p, d) && plan_facts(p, d),
        p.sides.logs_are(r.logs),
        r.logs.contains_key(u.0) && 0 <= u.1 < r.logs[u.0].len() && r.logs[u.0][u.1] is Op,
        filled_by(p, r, u, x),
        logged(r.logs, k.0, k.1, occurrence(p.lists.0[x.0].k, p.lists.0[x.0].ws[x.2])),
    ensures
        ({
            let (y, t) = (p.lists.0[x.0], touch_of(p.lists));
            &&& t(occurrence(y.k, y.ws[x.1])) == Some(
                Touch { range: y.ws[x.2].work->Host_dst.addrs(), writes: false },
            )
            &&& knew_from(r.logs, p.sides.sid(), t, u.0, u.1, occurrence(y.k, y.ws[x.2]), k.0)
        }),
{
    reveal(filled_by);
    let (l, t, q) = (p.lists, touch_of(p.lists), x.0);
    let y = l.0[q];
    let (e, e2) = (occurrence(y.k, y.ws[x.2]), occurrence(y.k, y.ws[x.1]));
    lemma_state(p, d);
    lemma_touches_known(p, d);
    p.sides.lemma_logs_are_logs(r.logs);
    assert(t(e) == item_touch(l.0[q], x.2) && t(e2) == item_touch(l.0[q], x.1)) by {
        reveal(touches_are);
        assert(sent_item(l.0, q, x.2, e) && sent_item(l.0, q, x.1, e2));
    }
    reveal(item_touch);
    assert(logged(r.logs, u.0, u.1, e2)) by {
        reveal(entry_has);
    }
    reveal(range_knew);
}

// ---------------------------------------------------------------- 2. The fill ran before the
// upload
/// What a host logged is an event with that one part.
proof fn lemma_own_part(d: Deployment, r: Run, h: DeviceId, n: int, e: EventRef)
    requires
        host_entries_own(d, r),
        is_host(d.devices, h) && logged(r.logs, h, n, e),
    ensures
        is_event(d, r, e),
        forall|y: DeviceId| #[trigger] parts(d, r, e).contains(y) <==> y == h,
{
    reveal(host_entries_own);
}

/// **A host part whose `Done` an entry held ran before the entry's op, and finished**: `o` is on
/// the log of host `h`.
proof fn lemma_held_ran(
    d: Deployment,
    r: Run,
    i: int,
    u: (DeviceId, int),
    h: DeviceId,
    m: int,
    dn: (nat, EventRef),
) -> (j: int)
    requires
        submission_prefix_rules(d, r) && host_entries_own(d, r),
        0 <= i < r.trace.ops.len(),
        logged(r.logs, u.0, u.1, op_ref(r.trace.ops[i])),
        is_host(d.devices, h) && logged(r.logs, h, m, dn.1),
        entry_known(r.logs[u.0][u.1]).contains(Know::Done(r.sid, dn.0, dn.1, h)),
    ensures
        0 <= j < i,
        op_ref(r.trace.ops[j]) == dn.1,
        !r.trace.ops[j].unfinished.contains(h),
{
    let (num, o) = dn;
    lemma_submission_prefix_rules(d, r);
    lemma_own_part(d, r, h, m, o);
    assert(knew_done(r, u.0, u.1, o, h)) by {
        reveal(knew_done);
        assert(knew(r, u.0, u.1, Know::Done(r.sid, num, o, h)));
    }
    assert(complete(d, r, r.sid, done_at(r, u.0, u.1), o)) by {
        reveal(complete);
        assert(parts(d, r, o).contains(h));
        assert(launched_on(event_of(d, r, o), h));
        assert(done_at(r, u.0, u.1).contains((r.sid, o, h)));
    }
    reveal(host_order_ok);
    choose|j: int|
        0 <= j < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[j]) == o
            && !r.trace.ops[j].unfinished.contains(h)
}

/// **The fill is in the trace before the upload, and it finished.** `k` is its entry in a host's
/// log, `u` the upload's, whose call held the `Done` of the fill or of a later part on `k`'s log
/// (`knew_from`).
proof fn lemma_fill_ran(
    d: Deployment,
    r: Run,
    t: Touches,
    i: int,
    u: (DeviceId, int),
    k: (DeviceId, int),
    e: EventRef,
) -> (f: int)
    requires
        submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
            && device_trace_wf_ok(d, r),
        host_entries_own(d, r),
        0 <= i < r.trace.ops.len(),
        logged(r.logs, u.0, u.1, op_ref(r.trace.ops[i])),
        is_host(d.devices, k.0) && logged(r.logs, k.0, k.1, e),
        knew_from(r.logs, r.sid, t, u.0, u.1, e, k.0),
    ensures
        0 <= f < i,
        op_ref(r.trace.ops[f]) == e,
        finished(r.trace.ops[f]),
{
    let h = k.0;
    reveal(knew_from);
    let (n, m, o, num) = choose|n: int, m: int, o: EventRef, num: nat|
        ((n < m && entry_stream(r.logs[h][n]) == entry_stream(r.logs[h][m])) || o == e)
            && #[trigger] logged(r.logs, h, n, e) && #[trigger] logged(r.logs, h, m, o) && t(
            o,
        ) is Some && #[trigger] entry_known(r.logs[u.0][u.1]).contains(
            Know::Done(r.sid, num, o, h),
        );
    let j = lemma_held_ran(d, r, i, u, h, m, (num, o));
    let f = if o == e {
        j
    } else {
        lemma_submission_prefix_rules(d, r);
        reveal(host_waits_ran);
        assert(logged(r.logs, h, m, op_ref(r.trace.ops[j])));
        choose|f: int|
            0 <= f < j && #[trigger] op_ref(r.trace.ops[f]) == e
                && !r.trace.ops[f].unfinished.contains(h)
    };
    lemma_own_part(d, r, h, k.1, e);
    assert(finished(r.trace.ops[f])) by {
        reveal(unfinished_in_parts);
        let un = r.trace.ops[f].unfinished;
        assert(un.subset_of(parts(d, r, op_ref(r.trace.ops[f]))));
        assert forall|y: DeviceId| !#[trigger] un.contains(y) by {
            assert(un.contains(y) ==> parts(d, r, e).contains(y));
        }
        assert(un =~= ISet::<DeviceId>::empty());
    }
    f
}

// ---------------------------------------------------------------- 3. One upload
/// What the lemmas below read of the session's run: the submission rules, the trust assumptions
/// about the trace, the path, and the uses of the slots.
#[verifier::opaque]
spec fn fill_ctx<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, r: Run) -> bool {
    &&& path_holds(p, d, r) && path_state(p, d) && plan_facts(p, d) && p.sides.logs_are(r.logs)
        && r.sid == p.sides.sid()
    &&& submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
        && host_entries_own(d, r)
    &&& device_ran_logged_calls(d, r) && device_trace_logged(d, r) && device_trace_wf_ok(d, r)
    &&& staged_reads(d, r, touch_of(p.lists))
}

/// The slot that the fill filled is what the upload reads of host memory.
proof fn lemma_slot_bytes<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (DeviceId, int),
    x: (int, int, int),
    k: (DeviceId, int),
)
    requires
        fill_ctx(p, d, r),
        r.logs.contains_key(u.0) && 0 <= u.1 < r.logs[u.0].len() && r.logs[u.0][u.1] is Op
            && r.logs[u.0][u.1]->Op_staged is Some,
        is_upload(d, r, r.logs[u.0][u.1]->Op_at),
        filled_by(p, r, u, x),
        touch_of(p.lists)(r.logs[u.0][u.1]->Op_at) == Some(
            Touch { range: p.lists.0[x.0].ws[x.2].work->Host_dst.addrs(), writes: false },
        ),
    ensures
        p.lists.0[x.0].ws[x.2].work->Host_dst.addrs() == host_bytes(d, r, r.logs[u.0][u.1]->Op_at),
{
    reveal(fill_ctx);
    let y = p.lists.0[x.0];
    let (slot, dst, e2) = (
        y.ws[x.2].work->Host_dst,
        y.ws[x.1].work->Upload_dst,
        r.logs[u.0][u.1]->Op_at,
    );
    assert(host_bytes(d, r, e2).subset_of(slot.addrs())) by {
        reveal(staged_reads);
        assert(logged(r.logs, u.0, u.1, e2)) by {
            reveal(entry_has);
        }
    }
    assert(copy_entry(r.logs[u.0][u.1], B::copy_code(), slot, dst, y.left.get(x.2))) by {
        reveal(filled_by);
    }
    if slot.len() > 0 {
        lemma_touches_known(p, d);
        assert(is_host(d.devices, slot.device())) by {
            reveal(uses_on_host);
            assert(slot.addrs().contains(slot.addr()) && slot.addr().device == slot.device());
            assert(touch_of(p.lists)(e2)->Some_0.range.contains(slot.addr()));
        }
        lemma_slot_in_event(p.opened.1.raw, r, u, (B::copy_code(), slot, dst, y.left.get(x.2)));
    }
    assert(slot.addrs() =~= host_bytes(d, r, e2));
}

/// **A finished upload that does not come out of a host cache slot has its fill, and copied what
/// that left**: one op of `uploads_filled`.
proof fn lemma_one_filled<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    i: int,
)
    requires
        fill_ctx(p, d, r),
        0 <= i < r.trace.ops.len(),
        r.trace.ops[i].staged is Some,
        !unit_host_built(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int),
        !is_restore_upload(d, r, i),
    ensures
        exists|f: int, k: (DeviceId, int), u: (DeviceId, int), c: (Seq<u8>, DevRange, DevRange)|
         #[trigger]
            fill_of(d, r, p.sides.ran(), i, f, k) && upload_entry(r, i, u)
                && #[trigger] upload_copies(r, p.sides.ran(), k, u, c),
{
    let ran = p.sides.ran();
    let u = {
        reveal(fill_ctx);
        lemma_staged_op(d, r, i)
    };
    reveal(fill_ctx);
    let x = lemma_upload_item(p, d, r, u);
    let k = lemma_fill_entry(p, d, r, u, x);
    lemma_fill_known(p, d, r, u, x, k);
    let y = p.lists.0[x.0];
    let (e, e2, slot) = (
        occurrence(y.k, y.ws[x.2]),
        occurrence(y.k, y.ws[x.1]),
        y.ws[x.2].work->Host_dst,
    );
    assert(e2 == op_ref(r.trace.ops[i]) && e.step == e2.step) by {
        reveal(filled_by);
    }
    let f = lemma_fill_ran(d, r, touch_of(p.lists), i, u, k, e);
    lemma_fill_before(p, d, r, (f, i), u, k);
    lemma_slot_bytes(p, d, r, u, x, k);
    let c = (B::copy_code(), slot, y.ws[x.1].work->Upload_dst);
    assert(fill_of(d, r, ran, i, f, k)) by {
        reveal(fill_of);
    }
    assert(upload_copies(r, ran, k, u, c)) by {
        reveal(filled_by);
    }
}

// ---------------------------------------------------------------- 4. The session's run
/// **`uploads_filled`, from the submission rules**: the rest comes from the invariant and from the
/// trust assumptions about what ran. A caller that has the rules uses this one.
pub(in crate::execution_state) proof fn lemma_filled_by_rules<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat)
    requires
        read_at(s, w, k),
        ran_physical(s.session(), w.d, w.r),
        submission_prefix_rules(w.d, w.r),
        invocations_args_ok(w.d, w.r),
    ensures
        uploads_filled(w.d, w.r, s.session().sides.ran()),
{
    let (p, ran, d, r) = (s.path.view(), s.session().sides.ran(), w.d, w.r);
    lemma_ctx(s, w, k);
    reveal(uploads_filled);
    assert forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() && r.trace.ops[i].staged is Some && finished(r.trace.ops[i])
            && !unit_host_built(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int)
            && !is_restore_upload(d, r, i) implies exists|
        f: int,
        k: (DeviceId, int),
        u: (DeviceId, int),
        c: (Seq<u8>, DevRange, DevRange),
    | #[trigger]
        fill_of(d, r, ran, i, f, k) && upload_entry(r, i, u) && #[trigger] upload_copies(
            r,
            ran,
            k,
            u,
            c,
        ) by {
        lemma_one_filled(p, d, r, i);
    }
}

/// `fill_ctx`, from the invariant, the submission rules and the trust assumptions.
proof fn lemma_ctx<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat)
    requires
        read_at(s, w, k),
        ran_physical(s.session(), w.d, w.r),
        submission_prefix_rules(w.d, w.r),
        invocations_args_ok(w.d, w.r),
    ensures
        fill_ctx(s.path.view(), w.d, w.r),
{
    let (p, d, r) = (s.path.view(), w.d, w.r);
    assert(s.state_holds() && s.run_holds(w));
    assert(path_holds(p, d, r) && staged_reads(d, r, touch_of(p.lists))) by {
        reveal(ExecutionState::run_holds);
        reveal(slots_right);
    }
    lemma_path(p, d, r);
    s.path.lemma_view_opened();
    assert(seal_physical(d) && plan_facts(p, d)) by {
        s.lemma_verified();
        s.lemma_readout_facts();
        s.lemma_copies_ok();
        s.lemma_raw_is_deployment();
        reveal(ExecutionState::is_run);
    }
    reveal(ran_physical);
    lemma_submission_prefix_rules(d, r);
    assert(host_buffers_have_one_use(d)) by {
        reveal(readout_facts);
    }
    lemma_host_entries_own(d, r);
    reveal(fill_ctx);
}

/// **`uploads_filled`, of the session's run**: the submission rules come from the lines that are
/// proved before this one.
pub(in crate::execution_state) proof fn lemma_uploads_filled<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>)
    requires
        read_at(s, w, k),
        startup_facts(s, ck),
        session_runs(s.session(), s.path.startup().served().pe(), w.d, w.r),
        open_rules(s.session(), w.d, w.r),
        ran_physical(s.session(), w.d, w.r),
    ensures
        uploads_filled(w.d, w.r, s.session().sides.ran()),
{
    let (p, h, d, r, pe) = (s.path.view(), s.session(), w.d, w.r, s.path.startup().served().pe());
    assert(s.state_holds() && s.run_holds(w));
    assert(path_holds(p, d, r)) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    s.path.lemma_view_opened();
    assert(k < r.invocations.len()) by {
        s.lemma_numbers_right();
        reveal(numbers_right);
    }
    assert(plans_accepted(h.opened.1.raw, pe)) by {
        reveal(startup_facts);
    }
    // The run logged the host's work in its order, which the lemmas below require.
    reveal(ran_physical);
    lemma_submission_rules(h, pe, d, r, k);
    lemma_filled_by_rules(s, w, k);
}

// ---------------------------------------------------------------- 5. The fill happens before the
// copy
/// **A GPU's entry waits on every part whose `Done` its call held.** The call held no ticket
/// (`held_named`), so each token it knew is of such a set.
proof fn lemma_known_waited<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (DeviceId, int),
    dn: (nat, EventRef, DeviceId),
)
    requires
        path_state(p, d),
        p.sides.logs_are(r.logs),
        r.logs.contains_key(u.0) && 0 <= u.1 < r.logs[u.0].len() && r.logs[u.0][u.1] is Op
            && !is_host(d.devices, u.0),
        entry_known(r.logs[u.0][u.1]).contains(Know::Done(p.sides.sid(), dn.0, dn.1, dn.2)),
    ensures
        entry_waits(r.logs[u.0][u.1]).contains(Wait::HostObserved(dn.1, dn.2)),
{
    let (s, l, n, ent) = (p.sides, p.lists, u.1, r.logs[u.0][u.1]);
    lemma_state(p, d);
    lemma_listed_entries(p.host, s, l, d);
    let owner = lemma_device_row(p, d, r, u.0);
    lemma_logged_entry(p.host, s, l.0, l.1, owner, n);
    let (q, i) = choose|q: int, i: int|
        #![trigger l.0[q].placed[i]]
        0 <= q < l.0.len() && 0 <= i < l.0[q].placed.len() && i < l.0[q].held.len() && i
            < l.0[q].ws.len() && l.0[q].placed[i] == (owner, n as nat) && l.0[q].ws[i].owner
            == owner && entry_matches_event(
            p.host,
            (l.0[q].k, l.0[q].frame, l.0[q].ws),
            i,
            (s.sid(), owner_id(s, owner), s.uses_copy_stream()),
            ent,
            l.0[q].held[i],
            l.0[q].left,
        );
    let h = l.0[q].held[i];
    assert(entry_known(ent) == known_of(h.0, h.1) && entry_waits(ent) == waits_of(
        s.sid(),
        h.0,
        h.1,
    )) by {
        reveal(entry_matches_event);
    }
    assert(l.0[q].held[i].0.len() == 0) by {
        reveal(listed);
        reveal(held_named);
        assert(held_listed(s, l.0, l.1, l.0[q]));
        reveal(held_listed);
    }
    lemma_done_waits(s.sid(), h, dn.0, dn.1, dn.2);
}

/// A held `Done` is waited on.
proof fn lemma_done_waits(
    sid: SessionId,
    h: (Seq<ISet<Know>>, Seq<ISet<Know>>),
    num: nat,
    o: EventRef,
    dev: DeviceId,
)
    requires
        h.0.len() == 0,
        known_of(h.0, h.1).contains(Know::Done(sid, num, o, dev)),
    ensures
        waits_of(sid, h.0, h.1).contains(Wait::HostObserved(o, dev)),
{
    let t = {
        reveal(known_of);
        choose|t: int|
            0 <= t < h.1.len() && #[trigger] h.1[t].contains(Know::Done(sid, num, o, dev))
    };
    reveal(waits_of);
    let (w, ts, ds) = (Wait::HostObserved(o, dev), h.0, h.1);
    assert(ds[t].contains(Know::Done(sid, num, o, dev)));
    assert(waits_of(sid, ts, ds).contains(w) <==> match w {
        Wait::Device(e, x) => exists|i: int, n: nat|
            0 <= i < ts.len() && #[trigger] ts[i].contains(Know::Submitted(sid, n, e, x)),
        Wait::HostObserved(e, x) => exists|i: int, n: nat|
            0 <= i < ds.len() && #[trigger] ds[i].contains(Know::Done(sid, n, e, x)),
    });
}

/// **The fill happens before the upload**, by the run's waits: the upload waits on the part whose
/// `Done` its call held, which is the fill or a later part on the fill's log. `f` is the fill's op,
/// `k` its entry, `u` the upload's.
proof fn lemma_fill_before<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    fi: (int, int),
    u: (DeviceId, int),
    k: (DeviceId, int),
)
    requires
        fill_ctx(p, d, r),
        0 <= fi.0 < r.trace.ops.len() && 0 <= fi.1 < r.trace.ops.len(),
        upload_entry(r, fi.1, u) && !is_host(d.devices, u.0),
        is_host(d.devices, k.0) && logged(r.logs, k.0, k.1, op_ref(r.trace.ops[fi.0])),
        knew_from(r.logs, r.sid, touch_of(p.lists), u.0, u.1, op_ref(r.trace.ops[fi.0]), k.0),
    ensures
        hb(d, run_fences(r), r.trace, fi.0, fi.1),
{
    let ((f, i), h) = (fi, k.0);
    let (e, e2) = (op_ref(r.trace.ops[f]), op_ref(r.trace.ops[i]));
    reveal(fill_ctx);
    reveal(knew_from);
    let (n, m, o, num) = choose|n: int, m: int, o: EventRef, num: nat|
        ((n < m && entry_stream(r.logs[h][n]) == entry_stream(r.logs[h][m])) || o == e)
            && #[trigger] logged(r.logs, h, n, e) && #[trigger] logged(r.logs, h, m, o) && touch_of(
            p.lists,
        )(o) is Some && #[trigger] entry_known(r.logs[u.0][u.1]).contains(
            Know::Done(r.sid, num, o, h),
        );
    lemma_known_waited(p, d, r, u, (num, o, h));
    lemma_seen_fence(r, u, (o, h), e2);
    if o == e {
        lemma_fences_happen_before(d, r, f, f, i);
    } else {
        lemma_log_fence(r, h, (n, e), (m, o));
        let j = lemma_held_ran(d, r, i, u, h, m, (num, o));
        lemma_fences_happen_before(d, r, f, j, i);
    }
}

/// An entry that waits until the host has seen a part is fenced by it.
proof fn lemma_seen_fence(r: Run, u: (DeviceId, int), a: Part, e2: EventRef)
    requires
        logged(r.logs, u.0, u.1, e2),
        entry_waits(r.logs[u.0][u.1]).contains(Wait::HostObserved(a.0, a.1)),
    ensures
        run_fences(r).contains((a.0, e2)),
{
    let b = (e2, u.0);
    assert(host_seen_wait(r.logs, a, b)) by {
        reveal(host_seen_wait);
        assert(logged(r.logs, b.1, u.1, b.0));
    }
    lemma_wait_fence(r, a, b);
}

/// Of two entries of one queue, the later is fenced by the earlier.
proof fn lemma_log_fence(r: Run, h: DeviceId, a: (int, EventRef), b: (int, EventRef))
    requires
        a.0 < b.0 && logged(r.logs, h, a.0, a.1) && logged(r.logs, h, b.0, b.1),
        entry_stream(r.logs[h][a.0]) == entry_stream(r.logs[h][b.0]),
    ensures
        run_fences(r).contains((a.1, b.1)),
{
    let (x, y) = ((a.1, h), (b.1, h));
    assert(stream_wait(r.logs, x, y)) by {
        reveal(stream_wait);
        assert(logged(r.logs, x.1, a.0, x.0) && logged(r.logs, y.1, b.0, y.0));
    }
    lemma_wait_fence(r, x, y);
}

/// A fence between two trace ops is an edge of happens-before.
proof fn lemma_fence_edge(d: Deployment, r: Run, i: int, i2: int)
    requires
        run_fences(r).contains((op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]))),
    ensures
        hb_edge(d, run_fences(r), r.trace.ops[i], r.trace.ops[i2]),
{
}

/// One fence is a path of happens-before, and so are two.
proof fn lemma_fences_happen_before(d: Deployment, r: Run, f: int, j: int, i: int)
    requires
        0 <= f < r.trace.ops.len() && 0 <= j < r.trace.ops.len() && 0 <= i < r.trace.ops.len(),
        f == j || run_fences(r).contains((op_ref(r.trace.ops[f]), op_ref(r.trace.ops[j]))),
        run_fences(r).contains((op_ref(r.trace.ops[j]), op_ref(r.trace.ops[i]))),
    ensures
        hb(d, run_fences(r), r.trace, f, i),
{
    hide(hb_edge);
    let fs = run_fences(r);
    lemma_fence_edge(d, r, j, i);
    let path = if f == j {
        seq![j, i]
    } else {
        lemma_fence_edge(d, r, f, j);
        seq![f, j, i]
    };
    assert(path.len() >= 2 && path[0] == f && path.last() == i);
    assert forall|k: int| 0 <= k < path.len() implies 0 <= #[trigger] path[k]
        < r.trace.ops.len() by {}
    assert forall|k: int| #![trigger path[k]] 0 <= k < path.len() - 1 implies hb_edge(
        d,
        fs,
        r.trace.ops[path[k]],
        r.trace.ops[path[k + 1]],
    ) by {}
}

/// One wait is a fence of the run.
proof fn lemma_wait_fence(r: Run, a: Part, b: Part)
    requires
        stream_wait(r.logs, a, b) || host_seen_wait(r.logs, a, b),
    ensures
        run_fences(r).contains((a.0, b.0)),
{
    reveal(wait_kind);
    reveal(waits_for);
    reveal(run_fences);
    reveal(submitted_waits);
    let q = (a.0, b.0);
    assert(waits_for(r.logs, (q.0, a.1), (q.1, b.1)));
}

} // verus!
