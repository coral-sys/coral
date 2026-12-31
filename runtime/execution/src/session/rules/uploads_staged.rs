//! **Every upload's entry holds exactly the bytes that its event writes** (`uploads_staged`), from
//! the session's list of what it submitted. **An upload out of a kept source sends what an earlier
//! copy to the host left there** (`kept_uploads_ok`). The slot of every other upload is filled by
//! host code of its own record.
//!
//! Each log entry is of one of three kinds (`entries_placed`). An entry that a record placed says
//! what its item did (`entry_matches_event`): an upload staged its destination's bytes, and no
//! other item staged any. The entry of a host read is on a host, where no upload is. A `Saw` names
//! no occurrence. What the plan says about an item is `copies_match_events`: only an `Upload` and a
//! `RestoreCopy` are uploads in the core's sense, and each writes exactly its destination. A replay
//! lists only launches, so it holds no upload.
//!
//! `uploads_staged` compares addresses, not contents: which bytes the slot held is not proved here.
//! A record that failed halfway is no special case, since the list has the entries that it placed,
//! including the one in flight.
//!
//! These premises are proved elsewhere:
//!
//! - `submitted_launches_ok`: an entry's event has a part on the log's device, and only an upload
//!   staged anything.
//!
//! - `listed`: the session's list of its records and host reads agrees with its logs.
//!
//! - `copies_match_events`: from two facts about every record of the list, even one that failed.
//!   `built` says what each item is, at every memory. `steps_written` of the session's own list
//!   says that the step's plan and arguments are the record's. It reads only the plans and
//!   arguments of the steps, so if it holds for a run without the units and the trace, it holds
//!   with them.
//!
//! This file proves a premise of the submission rules, so it uses none of the facts that rest on
//! those rules.
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{lemma_listed_entries, lemma_log_of_owners, listed};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::replayed::{lemma_replay_lists, lemma_replay_lists_on};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::{
    fills_seen::lemma_owner_of_is, kept_last::lemma_work_of_is, lemma_item_uses, lemma_use_item,
    log_owner_of, slot_uses_knew_earlier, uses, listed_action,
};
#[cfg(verus_keep_ghost)]
use super::kept_waits::{
    entry_at, event_at, restored_slot_users_write, restored_slots_whole, last_fill,
    lemma_back_untouched, lemma_back_waited, users_write,
};
#[cfg(verus_keep_ghost)]
use super::uploads_kept::{copies_up, lemma_filled_by, lemma_sends_the_slot};
#[cfg(verus_keep_ghost)]
use crate::session::producer::{holds_run, lemma_holds_run};
#[cfg(verus_keep_ghost)]
use crate::session::upload_checks::copy_entry;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{staged_mem, Backend, DevRange, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, event_touches, is_host, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{driver_copy, kept_source};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::views_write_bytes;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, BufferId, DeviceId, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::SubmittedInvocation;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Event `e` of the run writes exactly the bytes of `dst`, with its record's arguments and at every
/// memory.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier; the giver shows it from built, one lemma reveals it
#[verifier::opaque]
pub open spec fn writes_range(d: Deployment, r: Run, e: EventRef, dst: DevRange) -> bool {
    let ok = forall|m: Mem| #[trigger]
        views_write_bytes(m, r.invocations[e.step as int].args, event_of(d, r, e).writes)
            == dst.addrs();
    ok
}

/// Event `j` of unit `u` of plan `q` touches no kept source.
#[verifier::opaque]
pub open spec fn no_kept_source(d: Deployment, q: nat, u: int, j: int) -> bool {
    forall|b: BufferId| #[trigger]
        kept_source(d, q, b) ==> !event_touches(contract_of(d, q, u).events[j], b)
}

/// What the plan says about item `w` of record `k` as a copy. Only an `Upload` and a `RestoreCopy`
/// are uploads from the host. Each writes exactly its destination, and an `Upload` touches no kept
/// source. A `Keep` is one copy by the driver from a GPU to a host, and writes exactly its
/// destination. A `RestoreCopy` touches a kept source, and moves at least one byte, as many as it
/// reads. That it reads the whole slot is not in a plan's list (`restored_slots_whole`).
// verus-lint: allow(no-new-open-spec): opaque: copies_match_events for one item; the giver shows it from built
#[verifier::opaque]
pub open spec fn copy_matches_event(d: Deployment, r: Run, k: nat, w: EventWork) -> bool {
    let e = occurrence(k, w);
    &&& is_upload(d, r, e) ==> w.work is Upload || w.work is RestoreCopy
    &&& w.work matches Doing::RestoreCopy { src, dst } ==> writes_range(d, r, e, dst) && src.len()
        == dst.len() && src.len() > 0
    &&& w.work is RestoreCopy ==> !no_kept_source(
        d,
        r.invocations[e.step as int].plan,
        e.unit as int,
        e.local as int,
    )
    &&& w.work matches Doing::Keep { dst, .. } ==> writes_range(d, r, e, dst) && driver_copy(
        d,
        event_of(d, r, e),
    )
    &&& w.work matches Doing::Upload { dst, .. } ==> writes_range(d, r, e, dst) && no_kept_source(
        d,
        r.invocations[e.step as int].plan,
        e.unit as int,
        e.local as int,
    )
}

/// `copy_matches_event` for every item of every record of the session's list, including a record
/// that failed halfway.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier; the one fact of the plan that row 4 takes
#[verifier::opaque]
pub open spec fn copies_match_events<'a>(
    d: Deployment,
    r: Run,
    recs: Seq<InvocationSubmission<'a>>,
) -> bool {
    forall|q: int, i: int|
        0 <= q < recs.len() && 0 <= i < recs[q].ws.len() ==> copy_matches_event(
            d,
            r,
            recs[q].k,
            #[trigger] recs[q].ws[i],
        )
}

/// What `uploads_staged` requires of one entry.
spec fn entry_staged(d: Deployment, r: Run, s: Submission) -> bool {
    match s {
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
    }
}

/// The run's log of a device is the log of one of the session's sides.
pub(crate) proof fn lemma_log_row<B: Backend>(s: Sides<B>, r: Run, x: DeviceId) -> (owner: LogOwner)
    requires
        s.inv(),
        s.logs_are(r.logs),
        r.logs.contains_key(x),
    ensures
        owner_in(s, owner),
        owner_id(s, owner) == x,
        log_of(s, owner) == r.logs[x],
        owner matches LogOwner::Host(j) ==> j < s.hosts().len() && s.hosts()[j as int].host() == x,
{
    reveal(Sides::logs_are);
    lemma_log_of_owners(s);
    s.lemma_owners_fit();
    let (ds, hs) = (s.devices(), s.hosts());
    if exists|i: int| 0 <= i < ds.len() && #[trigger] ds[i].view().device == x {
        let i = choose|i: int| 0 <= i < ds.len() && #[trigger] ds[i].view().device == x;
        assert(owner_in(s, LogOwner::Device(i as usize)));
        LogOwner::Device(i as usize)
    } else {
        let j = choose|j: int| 0 <= j < hs.len() && #[trigger] hs[j].host() == x;
        assert(owner_in(s, LogOwner::Host(j as usize)));
        LogOwner::Host(j as usize)
    }
}

/// No event with a part on a host is an upload, since an upload's one launch is on a GPU.
proof fn lemma_host_part_no_upload(d: Deployment, r: Run, h: DeviceId, e: EventRef)
    requires
        is_host(d.devices, h),
        parts(d, r, e).contains(h),
    ensures
        !is_upload(d, r, e),
{
    reveal(is_upload);
}

/// The bytes that the event writes in the run are exactly the range `dst`.
pub(super) proof fn lemma_writes_range(d: Deployment, r: Run, e: EventRef, dst: DevRange)
    requires
        writes_range(d, r, e, dst),
    ensures
        event_write_bytes(d, r, e) == dst.addrs(),
{
    reveal(event_write_bytes);
    let m = r.invocations[e.step as int].units[e.unit as int].events[e.local as int].m0;
    let all = views_write_bytes(m, r.invocations[e.step as int].args, event_of(d, r, e).writes);
    assert(all == dst.addrs()) by {
        reveal(writes_range);
    }
    assert(event_write_bytes(d, r, e) =~= all);
}

/// The bytes staged for an upload to `dst` are at the addresses that its event writes, whatever the
/// slot held.
proof fn lemma_placed_upload(
    d: Deployment,
    r: Run,
    k: nat,
    w: EventWork,
    dst: DevRange,
    bytes: Seq<u8>,
)
    requires
        copy_matches_event(d, r, k, w),
        (w.work matches Doing::Upload { dst: to, .. } && to == dst) || (
        w.work matches Doing::RestoreCopy { dst: to, .. } && to == dst),
    ensures
        staged_mem(dst, bytes).bytes.dom() == event_write_bytes(d, r, occurrence(k, w)),
{
    reveal(copy_matches_event);
    lemma_writes_range(d, r, occurrence(k, w), dst);
    assert(staged_mem(dst, bytes).bytes.dom() =~= dst.addrs());
}

/// The entry of an item that a record placed: an upload staged the bytes that its event writes, and
/// no other item is an upload.
proof fn lemma_placed_entry<'a, B: Backend, K: HostKernel<B>>(
    host: (K, Seq<K::Unit>),
    d: Deployment,
    r: Run,
    x: InvocationSubmission<'a>,
    i: int,
    who: (SessionId, DeviceId, bool),
    s: Submission,
)
    requires
        s is Op,
        0 <= i < x.held.len() && i < x.ws.len(),
        copy_matches_event(d, r, x.k, x.ws[i]),
        entry_matches_event::<B, K>(host, (x.k, x.frame, x.ws), i, who, s, x.held[i], x.left),
        s->Op_staged is Some ==> is_upload(d, r, s->Op_at),
    ensures
        entry_staged(d, r, s),
{
    let w = x.ws[i];
    reveal(entry_matches_event);
    assert(s->Op_at == occurrence(x.k, w)) by {
        reveal(entry_has);
    }
    if let Doing::Upload { dst, fill } = w.work {
        lemma_placed_upload(d, r, x.k, w, dst, x.left.get(fill as int));
        reveal(copy_matches_event);
    } else if let Doing::RestoreCopy { dst, .. } = w.work {
        lemma_placed_upload(d, r, x.k, w, dst, x.left.get(i));
        reveal(copy_matches_event);
    } else {
        reveal(copy_matches_event);
    }
}

/// A replay holds no upload: each launch that it lists belongs to a `Launch` item of its record.
proof fn lemma_replay_entry<'a, B: Backend, K: HostKernel<B>>(
    host: (K, Seq<K::Unit>),
    sides: Sides<B>,
    d: Deployment,
    r: Run,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    owner: LogOwner,
    n: int,
)
    requires
        entries_placed(host, sides, l.0, l.1),
        forall|q: int| 0 <= q < l.0.len() ==> events_in_order((#[trigger] l.0[q]).k, l.0[q].ws),
        copies_match_events(d, r, l.0),
        owner_in(sides, owner),
        0 <= n < log_of(sides, owner).len(),
        log_of(sides, owner)[n] is Replay,
    ensures
        entry_staged(d, r, log_of(sides, owner)[n]),
{
    let s = log_of(sides, owner)[n];
    let dev = owner_id(sides, owner);
    let (q, i) = lemma_logged_replay(host, sides, l.0, l.1, owner, n);
    let x = l.0[q];
    let rec = (x.k, x.frame, x.ws);
    let (first, run) = lemma_replay_lists(rec, i, dev, s, captures_of(sides, owner), x.held);
    let at = s->Replay_launches;
    assert forall|j: int| 0 <= j < at.len() implies !is_upload(d, r, (#[trigger] at[j]).0) by {
        let e = lemma_replay_lists_on(rec, first, run, dev, s, j);
        assert(0 <= e < x.ws.len() && x.ws[e].work is Launch) by {
            reveal(run_of_record);
            assert(run[e - first].ix == run[e - first].ix);
        }
        assert(copy_matches_event(d, r, x.k, l.0[q].ws[e])) by {
            reveal(copies_match_events);
        }
        reveal(copy_matches_event);
    }
}

/// **An upload out of a kept source copies the whole slot. The copy `from` had filled the slot, the
/// upload's call had seen the end of that copy, and nothing has written the slot since.** This is
/// all that the logs say about it. The item is a `RestoreCopy`, since the slot of an `Upload` is
/// filled by host code of its own record.
proof fn lemma_kept_upload_from<'a, B: Backend, K: HostKernel<B>>(
    sides: Sides<B>,
    d: Deployment,
    r: Run,
    host: (K, Seq<K::Unit>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    at: (DeviceId, int, EventRef),
) -> (from: (int, EventRef))
    requires
        sides.inv() && sides.logs_are(r.logs) && submitted_launches_ok(d, r),
        forall|j: int|
            0 <= j < sides.hosts().len() ==> is_host(
                d.devices,
                (#[trigger] sides.hosts()[j]).host(),
            ),
        listed(host, sides, l, d) && copies_match_events(d, r, l.0) && sides.sid() == r.sid,
        slot_uses_knew_earlier(sides, (l.0, l.1)) && restored_slot_users_write(d, r, sides, l.0)
            && restored_slots_whole(d, r, l.0),
        kept_upload(d, r, at.0, at.1, at.2),
    ensures
        kept_from(d, r, at.0, (at.1, at.2), from),
{
    let (dev, n, e) = at;
    let u = lemma_kept_item(sides, d, r, host, l, at);
    let x = l.0[u.0];
    let (src, dst) = (x.ws[u.1].work->RestoreCopy_src, x.ws[u.1].work->RestoreCopy_dst);
    let slot = src.addrs();
    let v = lemma_back_waited(sides, d, r, host, l, slot, u);
    assert(last_fill(l.0, slot, u, v));
    assert(writes_range(d, r, e, dst) && src.len() == dst.len()) by {
        reveal(copies_match_events);
        assert(copy_matches_event(d, r, x.k, x.ws[u.1]));
        reveal(copy_matches_event);
    }
    assert(host_bytes(d, r, e) == slot && slot != ISet::<Addr>::empty()) by {
        reveal(restored_slots_whole);
    }
    assert(users_write(d, r, sides, l.0, slot)) by {
        reveal(restored_slot_users_write);
    }
    lemma_back_untouched(sides, d, r, host, l, slot, (u, v));
    let from = (entry_at(l.0, v), event_at(l.0, v));
    assert(filled_by(d, r, dev, (n, e), from)) by {
        reveal(last_fill);
        lemma_use_item(l.0, slot, v);
        lemma_work_of_is(l.0, v);
        reveal(copies_match_events);
        let (y, w) = (l.0[v.0], l.0[v.0].ws[v.1]);
        assert(copy_matches_event(d, r, y.k, w));
        reveal(copy_matches_event);
        assert(r.logs[dev][from.0]->Op_at == from.1) by {
            reveal(entry_has);
        }
        lemma_filled_by(d, r, dev, (n, e), from, w.work->Keep_dst);
    }
    assert(sends_the_slot(d, r, r.logs[dev][n], e)) by {
        assert(copies_up(r.logs[dev][n], B::copy_code(), (src, dst), x.left.get(u.1))) by {
            reveal(entry_matches_event);
            reveal(copies_up);
        }
        lemma_sends_the_slot(d, r, r.logs[dev][n], e, B::copy_code(), (src, dst), x.left.get(u.1));
    }
    reveal(kept_from);
    from
}

/// Each upload out of a kept source is one copy call, whose source is its whole slot.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier; `sources_unread` reads it at one upload
#[verifier::opaque]
pub open spec fn restore_upload_entries(d: Deployment, r: Run) -> bool {
    forall|dev: DeviceId, n: int, e: EventRef| #[trigger]
        kept_upload(d, r, dev, n, e) ==> exists|
            code: Seq<u8>,
            slot: DevRange,
            dst: DevRange,
            bytes: Seq<u8>,
        | #[trigger]
            copy_entry(r.logs[dev][n], code, slot, dst, bytes) && slot.addrs() == host_bytes(
                d,
                r,
                e,
            )
}

/// `restore_upload_entries` for the session's run: each such upload is a `RestoreCopy` of its list,
/// whose entry says what its call was.
pub proof fn lemma_session_restore_upload_entries<'a, B: Backend, K: HostKernel<B>>(
    sides: &Sides<B>,
    steps: &Lineage,
    d: Deployment,
    r: Run,
    host: (K, Seq<K::Unit>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
)
    requires
        holds_run(sides, steps, d, r),
        submitted_launches_ok(d, r),
        listed(host, *sides, l, d),
        copies_match_events(d, r, l.0),
        restored_slots_whole(d, r, l.0),
    ensures
        restore_upload_entries(d, r),
{
    lemma_holds_run(sides, steps, d, r);
    reveal(restore_upload_entries);
    assert forall|dev: DeviceId, n: int, e: EventRef| #[trigger]
        kept_upload(d, r, dev, n, e) implies exists|
        code: Seq<u8>,
        slot: DevRange,
        dst: DevRange,
        bytes: Seq<u8>,
    | #[trigger]
        copy_entry(r.logs[dev][n], code, slot, dst, bytes) && slot.addrs() == host_bytes(
            d,
            r,
            e,
        ) by {
        let u = lemma_kept_item(*sides, d, r, host, l, (dev, n, e));
        let x = l.0[u.0];
        let (src, dst) = (x.ws[u.1].work->RestoreCopy_src, x.ws[u.1].work->RestoreCopy_dst);
        assert(src.len() == dst.len()) by {
            reveal(copies_match_events);
            assert(copy_matches_event(d, r, x.k, x.ws[u.1]));
            reveal(copy_matches_event);
        }
        assert(host_bytes(d, r, e) == src.addrs()) by {
            reveal(restored_slots_whole);
        }
        // The staged bytes, as many as the destination has.
        let left = x.left.get(u.1);
        let bytes = Seq::new(dst.len() as nat, |i: int| left[i]);
        reveal(entry_matches_event);
        assert(staged_mem(dst, bytes) == staged_mem(dst, left)) by {
            assert forall|a: Addr| #[trigger] dst.addrs().contains(a) implies bytes[a.offset
                - dst.base()] == left[a.offset - dst.base()] by {}
            assert(staged_mem(dst, bytes).bytes =~= staged_mem(dst, left).bytes);
        }
        assert(copy_entry(r.logs[dev][n], B::copy_code(), src, dst, bytes));
    }
}

/// The item of an upload out of a kept source: a `RestoreCopy` at that entry, which says what its
/// call was.
pub(crate) proof fn lemma_kept_item<'a, B: Backend, K: HostKernel<B>>(
    sides: Sides<B>,
    d: Deployment,
    r: Run,
    host: (K, Seq<K::Unit>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    at: (DeviceId, int, EventRef),
) -> (u: (int, int))
    requires
        sides.inv() && sides.logs_are(r.logs) && submitted_launches_ok(d, r),
        forall|j: int|
            0 <= j < sides.hosts().len() ==> is_host(
                d.devices,
                (#[trigger] sides.hosts()[j]).host(),
            ),
        listed(host, sides, l, d) && copies_match_events(d, r, l.0),
        kept_upload(d, r, at.0, at.1, at.2),
    ensures
        ({
            let x = l.0[u.0];
            &&& 0 <= u.0 < l.0.len() && 0 <= u.1 < x.placed.len() && u.1 < x.ws.len() && u.1
                < x.held.len()
            &&& x.ws[u.1].work matches Doing::RestoreCopy { src, .. } && uses(l.0, src.addrs(), u)
            &&& listed_action(l.0, u) is RestoreCopy && owner_id(sides, log_owner_of(l.0, u))
                == at.0 && entry_at(l.0, u) == at.1 && event_at(l.0, u) == at.2
            &&& r.logs[at.0][at.1] is Op
            &&& entry_matches_event(
                host,
                (x.k, x.frame, x.ws),
                u.1,
                (sides.sid(), at.0, sides.uses_copy_stream()),
                r.logs[at.0][at.1],
                x.held[u.1],
                x.left,
            )
        }),
{
    let (dev, n, e) = at;
    reveal(kept_upload);
    let s = r.logs[dev][n];
    assert(s->Op_at == e) by {
        reveal(entry_has);
    }
    let owner = lemma_log_row(sides, r, dev);
    if owner is Host {
        lemma_host_part_no_upload(d, r, dev, e);
    }
    lemma_listed_entries(host, sides, l, d);
    lemma_logged_entry(host, sides, l.0, l.1, owner, n);
    let (q, i) = choose|q: int, i: int|
        #![trigger l.0[q].placed[i]]
        0 <= q < l.0.len() && 0 <= i < l.0[q].placed.len() && i < l.0[q].held.len() && i
            < l.0[q].ws.len() && l.0[q].placed[i] == (owner, n as nat) && l.0[q].ws[i].owner
            == owner && entry_matches_event(
            host,
            (l.0[q].k, l.0[q].frame, l.0[q].ws),
            i,
            (sides.sid(), owner_id(sides, owner), sides.uses_copy_stream()),
            s,
            l.0[q].held[i],
            l.0[q].left,
        );
    let (x, u) = (l.0[q], (q, i));
    assert(occurrence(x.k, x.ws[i]) == e) by {
        reveal(entry_matches_event);
        reveal(entry_has);
    }
    assert(copy_matches_event(d, r, x.k, x.ws[i])) by {
        reveal(copies_match_events);
    }
    reveal(copy_matches_event);
    if x.ws[i].work is Upload {
        reveal(no_kept_source);
    }
    lemma_item_uses(l.0, u);
    lemma_work_of_is(l.0, u);
    lemma_owner_of_is(l.0, u);
    u
}

/// **Every upload of the session's run is staged with exactly the bytes that its event writes**
/// (`uploads_staged`), and each upload out of a kept source sends what an earlier copy left there
/// (`kept_uploads_ok`). No replay holds an upload. `host`: the host kernel with the session's
/// units. `l`: the session's records, its host reads, and the records from which its steps are
/// written.
pub proof fn lemma_session_uploads_staged<'a, B: Backend, K: HostKernel<B>>(
    sides: &Sides<B>,
    steps: &Lineage,
    d: Deployment,
    r: Run,
    host: (K, Seq<K::Unit>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
)
    requires
        holds_run(sides, steps, d, r),
        submitted_launches_ok(d, r),
        listed(host, *sides, l, d),
        copies_match_events(d, r, l.0),
        slot_uses_knew_earlier(*sides, (l.0, l.1)) && restored_slot_users_write(d, r, *sides, l.0)
            && restored_slots_whole(d, r, l.0),
    ensures
        uploads_staged(d, r) && kept_uploads_ok(d, r),
{
    lemma_holds_run(sides, steps, d, r);
    lemma_listed_entries(host, *sides, l, d);
    assert forall|dev: DeviceId, n: int|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() implies entry_staged(
        d,
        r,
        #[trigger] r.logs[dev][n],
    ) by {
        let s = r.logs[dev][n];
        let owner = lemma_log_row(*sides, r, dev);
        if s is Replay {
            lemma_replay_entry(host, *sides, d, r, (l.0, l.1), owner, n);
        } else if s is Op {
            if owner is Host {
                assert(is_host(d.devices, dev));
                lemma_host_part_no_upload(d, r, dev, s->Op_at);
            } else {
                lemma_logged_entry(host, *sides, l.0, l.1, owner, n);
                let (q, i) = choose|q: int, i: int|
                    #![trigger l.0[q].placed[i]]
                    0 <= q < l.0.len() && 0 <= i < l.0[q].placed.len() && i < l.0[q].held.len() && i
                        < l.0[q].ws.len() && l.0[q].placed[i] == (owner, n as nat)
                        && l.0[q].ws[i].owner == owner && entry_matches_event(
                        host,
                        (l.0[q].k, l.0[q].frame, l.0[q].ws),
                        i,
                        (sides.sid(), owner_id(*sides, owner), sides.uses_copy_stream()),
                        s,
                        l.0[q].held[i],
                        l.0[q].left,
                    );
                let x = l.0[q];
                reveal(copies_match_events);
                assert(copy_matches_event(d, r, x.k, x.ws[i]));
                lemma_placed_entry(
                    host,
                    d,
                    r,
                    x,
                    i,
                    (sides.sid(), owner_id(*sides, owner), sides.uses_copy_stream()),
                    s,
                );
            }
        }
    }
    reveal(kept_uploads_ok);
    assert forall|dev: DeviceId, n: int, e: EventRef| #[trigger]
        kept_upload(d, r, dev, n, e) implies exists|from: (int, EventRef)| #[trigger]
        kept_from(d, r, dev, (n, e), from) by {
        let from = lemma_kept_upload_from(*sides, d, r, host, l, (dev, n, e));
        assert(kept_from(d, r, dev, (n, e), from));
    }
    reveal(uploads_staged);
    assert forall|dev: DeviceId, n: int|
        #![trigger r.logs[dev][n]]
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() implies match r.logs[dev][n] {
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
        assert(entry_staged(d, r, r.logs[dev][n]));
    }
}

} // verus!
