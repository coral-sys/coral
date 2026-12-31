//! **What a staged entry of a GPU's log is, off the session's list**, for `host_filled` and
//! `host_serving`: an op with staged bytes ran an upload's entry (`lemma_staged_op`), and that
//! entry is a listed upload's, one copy of what an earlier host unit of the record left in its slot
//! (`lemma_upload_item`), unless it copies out of a host cache slot: then the list has a
//! `RestoreCopy`, no host code of the record filled the slot, and the plan says no fact about a
//! word (`lemma_restore_upload_states_no_fact`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::launches::from_host;
#[cfg(verus_keep_ghost)]
use super::slots::{lemma_event_item, lemma_item_event, plan_facts};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::built::built_item;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::{
    lemma_planned_alone, lemma_planned_copies, runs_subs,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::{opened_ok, plan_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::says_no_word;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::lemma_unit_left;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state, path_holds, path_state};
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::uploads_staged::{
    copies_match_events, copy_matches_event, no_kept_source,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::slot_order::upload_entry;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::upload_checks::copy_entry;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::lemma_logged_entry;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{
    lemma_listed_entries, lemma_listed_item, lemma_log_of_owners,
};
use coral_runtime_runner::runner::record::{Doing, LogOwner};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    entry_matches_event, lemma_item_parts, occurrence, owner_id, owner_in,
};
use coral_runtime_runner::runner::sides::Sides;
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::staged_mem;
use coral_runtime_plugin::plugin::backend::{Backend, DevRange, HostKernel};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::memory::{Addr, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::plans_run;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::plan_edges::lemma_logged_part;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

/// **A trace op with staged bytes, of a unit that the host did not build, ran an upload's entry of
/// a GPU's log**, and staged what that entry staged.
pub(super) proof fn lemma_staged_op(d: Deployment, r: Run, i: int) -> (u: (DeviceId, int))
    requires
        submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d),
        device_ran_logged_calls(d, r) && device_trace_logged(d, r),
        0 <= i < r.trace.ops.len(),
        r.trace.ops[i].staged is Some,
        !unit_host_built(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int),
    ensures
        upload_entry(r, i, u) && !is_host(d.devices, u.0),
        r.logs[u.0][u.1] is Op && r.logs[u.0][u.1]->Op_at == op_ref(r.trace.ops[i])
            && r.logs[u.0][u.1]->Op_staged is Some,
        is_upload(d, r, op_ref(r.trace.ops[i])),
{
    let o = r.trace.ops[i];
    let e = op_ref(o);
    lemma_submission_prefix_rules(d, r);
    reveal(device_trace_logged);
    assert(op_logged(r, i));
    reveal(op_logged);
    let (x, n0) = choose|x: DeviceId, n: int| #[trigger]
        logged(r.logs, x, n, op_ref(r.trace.ops[i]));
    lemma_logged_part(d, r, x, n0, e);
    lemma_logged_event(d, r, x, n0, e);
    assert(o.plan == r.invocations[o.step as int].plan);
    let ev = event_of(d, r, e);
    assert(launched_on(ev, x));
    assert(!is_host(d.devices, x)) by {
        let l = choose|l: int|
            0 <= l < ev.launches.len() && (#[trigger] ev.launches[l]).device == x;
        let c = contract_of(d, o.plan, o.unit as int);
        assert(c.events[o.local as int].launches[l].device == x);
    }
    let n = choose|n: int| #[trigger]
        logged(r.logs, x, n, op_ref(r.trace.ops[i])) && entry_ran(d, r, x, n, r.trace.ops[i]);
    reveal(entry_ran);
    assert(r.logs[x][n] is Op && r.logs[x][n]->Op_staged == o.staged);
    (x, n)
}

/// Item `x.1` of the listed record `x.0` is an upload that was placed, the call of entry `u`, and
/// item `x.2`, an earlier host unit of the record, is its fill: the entry is one copy, from the
/// fill's slot, of the bytes that the record has the fill leave there.
#[verifier::opaque]
pub(super) open spec fn filled_by<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    r: Run,
    u: (DeviceId, int),
    x: (int, int, int),
) -> bool {
    let y = p.lists.0[x.0];
    let (e, e2) = (occurrence(y.k, y.ws[x.2]), occurrence(y.k, y.ws[x.1]));
    &&& 0 <= x.0 < p.lists.0.len() && 0 <= x.2 < x.1 < y.placed.len() && x.1 < y.ws.len()
    &&& y.ws[x.2].work is Host && y.ws[x.1].work is Upload && y.ws[x.1].work->Upload_fill == x.2
    &&& r.logs[u.0][u.1]->Op_at == e2 && e.step == e2.step && ref_lt(e, e2)
    &&& copy_entry(
        r.logs[u.0][u.1],
        B::copy_code(),
        y.ws[x.2].work->Host_dst,
        y.ws[x.1].work->Upload_dst,
        y.left.get(x.2),
    )
}

/// What the plan says of item `u` as a copy (`copy_matches_event`), by the record's place in the
/// list and in the run.
pub(super) proof fn lemma_item_matches_event<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
)
    requires
        path_holds(p, d, r),
        0 <= u.0 < p.lists.0.len() && 0 <= u.1 < p.lists.0[u.0].ws.len(),
    ensures
        copy_matches_event(d, r, p.lists.0[u.0].k, p.lists.0[u.0].ws[u.1]),
        p.lists.0[u.0].k == u.0 && u.0 < r.invocations.len() && u.0 < p.lists.2.len()
            && r.invocations[u.0].plan == p.lists.2[u.0].plan,
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    assert(runs_subs(r, p.lists.2)) by {
        reveal(runs_subs);
    }
    lemma_planned_copies(d, r, p.sides, p.host, p.opened.0, p.lists);
    reveal(copies_match_events);
    assert(p.lists.2[u.0].plan == r.invocations[u.0].plan);
}

/// **The plan of a copy out of a host cache slot states no fact about a word**: only the record of
/// a copy has such an item, and its plan was opened as one that states none. `u`: a copy from the
/// host whose event touches a kept source.
pub(super) proof fn lemma_restore_upload_states_no_fact<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
)
    requires
        path_holds(p, d, r),
        0 <= u.0 < p.lists.0.len() && 0 <= u.1 < p.lists.0[u.0].ws.len(),
        from_host(p.lists.0[u.0].ws[u.1].work),
        ({
            let w = p.lists.0[u.0].ws[u.1];
            !no_kept_source(d, r.invocations[u.0].plan, w.unit as int, w.local as int)
        }),
    ensures
        p.lists.0[u.0].ws[u.1].work is RestoreCopy,
        says_no_word(p.opened.1.raw, r.invocations[u.0].plan as int),
{
    let w = p.lists.0[u.0].ws[u.1];
    let q = r.invocations[u.0].plan as int;
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_item_matches_event(p, d, r, u);
    lemma_item_parts(p.sides, p.lists.0[u.0].k, w);
    reveal(copy_matches_event);
    lemma_planned_alone(d, p.sides, p.host, p.opened.0, (p.lists.0, p.lists.2), u.0, u.1);
    assert(q < p.opened.0.spec_plans().len()) by {
        reveal(plans_run);
        reveal(opened_ok);
        reveal(DeploymentData::den);
    }
    reveal(opened_ok);
    assert(plan_ok::<B, K>(
        p.opened.0.spec_plans()[q],
        p.opened.1,
        p.host.0,
        p.opened.0.spec_hosts(),
        q,
    ));
    reveal(plan_ok);
}

/// **A plan with an upload out of a host cache slot states no fact about a word**, for every upload
/// of the run. `uploads_filled` leaves these copies out, and a reader that counts on a word that an
/// upload brought has a plan that states a fact about one.
#[verifier::opaque]
pub(super) open spec fn restore_plans_state_no_word_fact(raw: DeploymentData, r: Run) -> bool {
    forall|e: EventRef| #[trigger]
        is_upload(raw.den(), r, e) && is_event(raw.den(), r, e) && !no_kept_source(
            raw.den(),
            r.invocations[e.step as int].plan,
            e.unit as int,
            e.local as int,
        ) ==> says_no_word(raw, r.invocations[e.step as int].plan as int)
}

/// The path gives `restore_plans_state_no_word_fact`: each upload has its item.
pub(super) proof fn lemma_restore_plans_state_no_word_fact<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
)
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
    ensures
        restore_plans_state_no_word_fact(p.opened.1.raw, r),
{
    reveal(restore_plans_state_no_word_fact);
    assert forall|e: EventRef| #[trigger]
        is_upload(d, r, e) && is_event(d, r, e) && !no_kept_source(
            d,
            r.invocations[e.step as int].plan,
            e.unit as int,
            e.local as int,
        ) implies says_no_word(p.opened.1.raw, r.invocations[e.step as int].plan as int) by {
        assert(event_of(d, r, e).writes.len() > 0) by {
            reveal(is_upload);
        }
        let (i, x) = lemma_event_item(p, d, r, e);
        let u = (e.step as int, i);
        lemma_item_event(p, d, r, u, x, e);
        lemma_item_parts(p.sides, p.lists.0[u.0].k, p.lists.0[u.0].ws[i]);
        assert(from_host(p.lists.0[u.0].ws[i].work)) by {
            reveal(built_item);
        }
        lemma_restore_upload_states_no_fact(p, d, r, u);
    }
}

/// **A GPU's entry with staged bytes is of a listed copy from the host that was placed**, and says
/// what that item's call held.
pub(super) proof fn lemma_staged_at<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (DeviceId, int),
) -> (o: (int, int))
    requires
        path_state(p, d),
        p.sides.logs_are(r.logs),
        r.logs.contains_key(u.0) && 0 <= u.1 < r.logs[u.0].len(),
        r.logs[u.0][u.1] is Op && r.logs[u.0][u.1]->Op_staged is Some,
        !is_host(d.devices, u.0),
    ensures
        ({
            let (y, ent) = (p.lists.0[o.0], r.logs[u.0][u.1]);
            &&& 0 <= o.0 < p.lists.0.len() && 0 <= o.1 < y.placed.len() && o.1 < y.held.len() && o.1
                < y.ws.len()
            &&& from_host(y.ws[o.1].work) && ent->Op_at == occurrence(y.k, y.ws[o.1])
            &&& entry_matches_event(
                p.host,
                (y.k, y.frame, y.ws),
                o.1,
                (p.sides.sid(), u.0, p.sides.uses_copy_stream()),
                ent,
                y.held[o.1],
                y.left,
            )
        }),
{
    let (s, l, n, ent) = (p.sides, p.lists, u.1, r.logs[u.0][u.1]);
    lemma_state(p, d);
    lemma_listed_entries(p.host, s, l, d);
    lemma_log_of_owners(s);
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
    lemma_listed_item(p.host, s, l, d, q, i);
    reveal(entry_matches_event);
    reveal(entry_has);
    (q, i)
}

/// **Every entry with staged bytes is one copy of as many bytes as its slot has**, whoever filled
/// the slot.
pub(super) proof fn lemma_staged_copy<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (DeviceId, int),
) -> (c: (DevRange, DevRange, Seq<u8>))
    requires
        path_holds(p, d, r),
        r.logs.contains_key(u.0) && 0 <= u.1 < r.logs[u.0].len(),
        r.logs[u.0][u.1] is Op && r.logs[u.0][u.1]->Op_staged is Some,
        !is_host(d.devices, u.0),
    ensures
        copy_entry(r.logs[u.0][u.1], B::copy_code(), c.0, c.1, c.2),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    let (q, i) = lemma_staged_at(p, d, r, u);
    let y = p.lists.0[q];
    lemma_listed_item(p.host, p.sides, p.lists, d, q, i);
    lemma_item_matches_event(p, d, r, (q, i));
    reveal(entry_matches_event);
    reveal(copy_matches_event);
    match y.ws[i].work {
        Doing::RestoreCopy { src, dst } => {
            // The bytes on record, cut to the slot's length: a byte's place is all that the entry
            // reads.
            let (all, bytes) = (
                y.left.get(i),
                Seq::new(dst.len() as nat, |x: int| y.left.get(i)[x]),
            );
            assert(staged_mem(dst, all).bytes =~= staged_mem(dst, bytes).bytes) by {
                assert forall|x: Addr| #[trigger] dst.addrs().contains(x) implies all[x.offset
                    - dst.base()] == bytes[x.offset - dst.base()] by {}
            }
            (src, dst, bytes)
        },
        _ => {
            let fill = y.ws[i].work->Upload_fill as int;
            lemma_unit_left(p.sides, p.lists.0, p.lists.1, q, fill);
            (y.ws[fill].work->Host_dst, y.ws[i].work->Upload_dst, y.left.get(fill))
        },
    }
}

/// **A GPU's entry with staged bytes, out of no host cache slot, is a listed upload's**, and its
/// fill was placed before it.
pub(super) proof fn lemma_upload_item<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (DeviceId, int),
) -> (x: (int, int, int))
    requires
        path_holds(p, d, r),
        r.logs.contains_key(u.0) && 0 <= u.1 < r.logs[u.0].len(),
        r.logs[u.0][u.1] is Op && r.logs[u.0][u.1]->Op_staged is Some,
        !is_host(d.devices, u.0),
        ({
            let e = r.logs[u.0][u.1]->Op_at;
            no_kept_source(d, r.invocations[e.step as int].plan, e.unit as int, e.local as int)
        }),
    ensures
        filled_by(p, r, u, x),
{
    let (s, l) = (p.sides, p.lists);
    lemma_path(p, d, r);
    lemma_state(p, d);
    let (q, i) = lemma_staged_at(p, d, r, u);
    let y = l.0[q];
    lemma_listed_item(p.host, s, l, d, q, i);
    lemma_item_matches_event(p, d, r, (q, i));
    lemma_item_parts(s, y.k, y.ws[i]);
    assert(y.ws[i].work is Upload) by {
        reveal(copy_matches_event);
    }
    let fill = y.ws[i].work->Upload_fill as int;
    reveal(entry_matches_event);
    lemma_unit_left(s, l.0, l.1, q, fill);
    lemma_item_parts(s, y.k, y.ws[fill]);
    assert(filled_by(p, r, u, (q, i, fill))) by {
        reveal(filled_by);
    }
    (q, i, fill)
}

/// A log of the run that is not a host's is a GPU's.
pub(super) proof fn lemma_device_row<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    x: DeviceId,
) -> (owner: LogOwner)
    requires
        path_state(p, d),
        p.sides.logs_are(r.logs),
        r.logs.contains_key(x) && !is_host(d.devices, x),
    ensures
        owner is Device && owner_in(p.sides, owner) && owner_id(p.sides, owner) == x,
        coral_runtime_runner::runner::record::log_of(p.sides, owner) == r.logs[x],
{
    let s = p.sides;
    lemma_state(p, d);
    reveal(Sides::logs_are);
    lemma_log_of_owners(s);
    s.lemma_owners_fit();
    let i = choose|i: int|
        0 <= i < s.devices().len() && #[trigger] s.devices()[i].view().device == x;
    assert(owner_in(s, LogOwner::Device(i as usize)));
    LogOwner::Device(i as usize)
}

} // verus!
