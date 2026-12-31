//! **What comes after the end that a record was given** (`lemma_record_waits_for_end`): a chain of
//! waits leads from the ended entry to every entry that the record put on a device. Up to and with
//! the record's first host unit each call held the given end (`lemma_held_given`), so the chain is
//! one wait. After it a call held the `Done` of the latest host unit before it, or of a later entry
//! of that host (`host_done_held`). That entry is one of the record's own, on the host of the first
//! unit, which held the given end. So the chain is a wait, the host's queue, and a wait.
//!
//! It also says **which ticket the last event of a device has** (`lemma_last_ticket`): the one
//! whose end the session keeps when it takes the record in, and what that end is
//! (`lemma_ticket_end`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports))]
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::last_use::steps::{lemma_placed_after, lemma_replayed_launch};
#[cfg(verus_keep_ghost)]
use super::super::owner_order::lemma_owner_log;
#[cfg(verus_keep_ghost)]
use super::super::kept::lemma_new_entry_placed;
#[cfg(verus_keep_ghost)]
use super::finished::{lemma_last_on_owner, lemma_places_in_order};
#[cfg(verus_keep_ghost)]
use crate::runner::order::logs::{lemma_entry_wait_path, lemma_part_path_join, lemma_queue_path};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_num, entry_stream, logged, part_path, Part};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::HoldsDone;

verus! {

// ---------------------------------------------------------------- After the given end
/// The first host unit at or before unit `j`.
proof fn lemma_first_host(ws: Seq<EventWork>, j: int) -> (i: int)
    requires
        0 <= j < ws.len(),
        ws[j].work is Host,
    ensures
        0 <= i <= j && ws[i].work is Host,
        forall|i2: int| 0 <= i2 < i ==> !((#[trigger] ws[i2]).work is Host),
    decreases j,
{
    if exists|j2: int| 0 <= j2 < j && (#[trigger] ws[j2]).work is Host {
        let j2 = choose|j2: int| 0 <= j2 < j && (#[trigger] ws[j2]).work is Host;
        lemma_first_host(ws, j2)
    } else {
        j
    }
}

/// The last host unit before event `m`, at or after unit `j`.
proof fn lemma_latest_host(ws: Seq<EventWork>, j: int, m: int) -> (i: int)
    requires
        0 <= j < m <= ws.len(),
        ws[j].work is Host,
    ensures
        j <= i < m && ws[i].work is Host,
        forall|i2: int| i < i2 < m ==> !((#[trigger] ws[i2]).work is Host),
    decreases m,
{
    if ws[m - 1].work is Host {
        m - 1
    } else {
        lemma_latest_host(ws, j, m - 1)
    }
}

/// Event `i` of record `rec` stands after part `a` when its call held a set that says `a` done.
proof fn lemma_call_waits_for<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    x: InvocationSubmission<'a>,
    n: int,
    a: Part,
    it: (int, int, nat),
)
    requires
        s.1.inv(),
        placed_ok(s, x.k, x.ws, x.placed, n),
        entries_match_events(k, (x.k, x.frame, x.ws), s.1, x.placed, (x.held, x.left)),
        0 <= it.0 < n,
        0 <= it.1 < x.held[it.0].1.len(),
        x.held[it.0].1[it.1].contains(Know::Done(s.1.sid(), it.2, a.0, a.1)),
    ensures
        part_path(s.1.logs(), a, (occurrence(x.k, x.ws[it.0]), owner_id(s.1, x.ws[it.0].owner))),
{
    let (i, t, num) = it;
    let logs = s.1.logs();
    let (owner, ds) = (x.ws[i].owner, x.held[i].1);
    s.1.lemma_logs_are_logs(logs);
    assert(x.placed[i].0 == owner && owner_in(s.1, owner));
    lemma_owner_log(s.1, owner, logs);
    assert(logged(logs, owner_id(s.1, owner), x.placed[i].1 as int, occurrence(x.k, x.ws[i])));
    let ent = log_of(s.1, x.placed[i].0)[x.placed[i].1 as int];
    let w = Wait::HostObserved(a.0, a.1);
    assert(entry_waits(ent) == waits_of(s.1.sid(), x.held[i].0, ds)) by {
        reveal(entry_matches_event);
    }
    assert(entry_waits(ent).contains(w)) by {
        reveal(waits_of);
        assert(ds[t].contains(Know::Done(s.1.sid(), num, a.0, a.1)));
        assert(exists|t2: int, m: nat|
            0 <= t2 < ds.len() && #[trigger] ds[t2].contains(Know::Done(s.1.sid(), m, a.0, a.1)));
        let (sid, ts) = (s.1.sid(), x.held[i].0);
        assert(waits_of(sid, ts, ds).contains(w) <==> match w {
            Wait::Device(e, dev) => exists|i: int, n: nat|
                0 <= i < ts.len() && #[trigger] ts[i].contains(Know::Submitted(sid, n, e, dev)),
            Wait::HostObserved(e, dev) => exists|i: int, n: nat|
                0 <= i < ds.len() && #[trigger] ds[i].contains(Know::Done(sid, n, e, dev)),
        });
    }
    lemma_entry_wait_path(
        logs,
        owner_id(s.1, owner),
        x.placed[i].1 as int,
        a,
        occurrence(x.k, x.ws[i]),
    );
}

/// A host unit's entry is one call, of the unit alone, on the host's queue.
proof fn lemma_unit_entry<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    x: InvocationSubmission<'a>,
    n: int,
    i: int,
)
    requires
        placed_ok(s, x.k, x.ws, x.placed, n),
        entries_match_events(k, (x.k, x.frame, x.ws), s.1, x.placed, (x.held, x.left)),
        0 <= i < n,
        x.ws[i].work is Host,
    ensures
        ({
            let ent = log_of(s.1, x.ws[i].owner)[x.placed[i].1 as int];
            &&& ent is Op && ent->Op_at == occurrence(x.k, x.ws[i])
            &&& entry_stream(ent) == Some(queue_of(s.1.uses_copy_stream(), x.ws[i].work))
        }),
{
    let rec = (x.k, x.frame, x.ws);
    let owner = x.ws[i].owner;
    assert(x.placed[i].0 == owner);
    let ent = log_of(s.1, x.placed[i].0)[x.placed[i].1 as int];
    reveal(entry_matches_event);
    reveal(coral_spec::execution::run::entry_has);
    if ent is Replay {
        lemma_replayed_launch(
            rec,
            i,
            owner_id(s.1, owner),
            ent,
            captures_of(s.1, x.placed[i].0),
            x.held,
        );
    }
}

/// **The unit whose end event `i` held**: with `j` the latest host unit before it, event `i` held,
/// in set `r.1`, the end of a unit `r.0` of the record that is on the same host and was placed no
/// earlier than `j`. It is a unit of the record because the host's log grew by the record's own
/// entries alone.
proof fn lemma_held_unit<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    x: InvocationSubmission<'a>,
    n: int,
    i: int,
    j: int,
) -> (r: (int, int, nat))
    requires
        placed_ok(s, x.k, x.ws, x.placed, n) && n == x.placed.len() && x.held.len() == n,
        entries_match_events(k, (x.k, x.frame, x.ws), s.1, x.placed, (x.held, x.left)),
        host_done_held(s.1, x.ws, x.placed, x.held),
        works_fit(x.ws, k.1.len(), s.0),
        0 <= j < i < n && x.ws[i].owner is Device && x.ws[j].work is Host,
        forall|j2: int| j < j2 < i ==> !((#[trigger] x.ws[j2]).work is Host),
    ensures
        0 <= r.0 < n && x.ws[r.0].work is Host && x.ws[r.0].owner == x.ws[j].owner,
        x.placed[j].1 <= x.placed[r.0].1,
        0 <= r.1 < x.held[i].1.len(),
        x.held[i].1[r.1].contains(
            Know::Done(s.1.sid(), r.2, occurrence(x.k, x.ws[r.0]), owner_id(s.1, x.ws[j].owner)),
        ),
{
    let (ws, placed, held) = (x.ws, x.placed, x.held);
    let owner = ws[j].owner;
    assert(held[i].1.len() >= 0 && ws[j].work is Host);
    let (t, m) = choose|t: int, m: int|
        #![trigger held[i].1[t], log_of(s.1, ws[j].owner)[m]]
        0 <= t < held[i].1.len() && placed[j].1 <= m < log_of(s.1, ws[j].owner).len()
            && held[i].1[t] == entry_dones(
            s.1.sid(),
            owner_id(s.1, ws[j].owner),
            log_of(s.1, ws[j].owner)[m],
        );
    lemma_placed_after(s, x, j);
    assert(placed[j].0 == owner && owner_in(s.0, owner));
    lemma_new_entry_placed(s, x.k, ws, placed, owner, m as nat, n);
    let i3 = choose|i3: int| 0 <= i3 < n && #[trigger] placed[i3] == (owner, m as nat);
    assert(ws[i3].owner == owner && ws[i3].work is Host);
    lemma_unit_entry(k, s, x, n, i3);
    let ent = log_of(s.1, owner)[m];
    assert(held[i].1[t].contains(
        Know::Done(s.1.sid(), entry_num(ent), occurrence(x.k, ws[i3]), owner_id(s.1, owner)),
    )) by {
        reveal(entry_dones);
        reveal(coral_spec::execution::run::entry_has);
    }
    (i3, t, entry_num(ent))
}

/// **What comes before a host unit's call comes before a later one's** of the record, along the
/// host's queue: unit `j.1` was placed no earlier than unit `j.0`.
proof fn lemma_later_unit_waits_for<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    x: InvocationSubmission<'a>,
    n: int,
    a: Part,
    j: (int, int),
)
    requires
        s.1.inv(),
        placed_ok(s, x.k, x.ws, x.placed, n),
        entries_match_events(k, (x.k, x.frame, x.ws), s.1, x.placed, (x.held, x.left)),
        0 <= j.0 < n && 0 <= j.1 < n,
        x.ws[j.0].work is Host && x.ws[j.1].work is Host && x.ws[j.1].owner == x.ws[j.0].owner,
        x.placed[j.0].1 <= x.placed[j.1].1,
        part_path(s.1.logs(), a, (occurrence(x.k, x.ws[j.0]), owner_id(s.1, x.ws[j.0].owner))),
    ensures
        part_path(s.1.logs(), a, (occurrence(x.k, x.ws[j.1]), owner_id(s.1, x.ws[j.1].owner))),
{
    let logs = s.1.logs();
    let owner = x.ws[j.0].owner;
    let (e0, e1, h) = (
        occurrence(x.k, x.ws[j.0]),
        occurrence(x.k, x.ws[j.1]),
        owner_id(s.1, owner),
    );
    let m = (x.placed[j.0].1 as int, x.placed[j.1].1 as int);
    lemma_unit_entry(k, s, x, n, j.0);
    lemma_unit_entry(k, s, x, n, j.1);
    if m.0 < m.1 {
        s.1.lemma_logs_are_logs(logs);
        assert(x.placed[j.0].0 == owner && x.placed[j.1].0 == owner && owner_in(s.1, owner));
        lemma_owner_log(s.1, owner, logs);
        assert(logged(logs, h, m.0, e0) && logged(logs, h, m.1, e1));
        lemma_queue_path(logs, h, m, e0, e1);
        lemma_part_path_join(logs, a, (e0, h), (e1, h));
    }
}

/// Of two events of a record on one device or host, the earlier one was placed no later: the log
/// there is in order.
proof fn lemma_units_in_order<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    x: InvocationSubmission<'a>,
    n: int,
    j: (int, int),
)
    requires
        s.1.inv(),
        placed_ok(s, x.k, x.ws, x.placed, n),
        events_in_order(x.k, x.ws),
        0 <= j.0 <= j.1 < n && x.ws[j.0].owner == x.ws[j.1].owner,
    ensures
        x.placed[j.0].1 <= x.placed[j.1].1,
{
    if j.0 < j.1 {
        let owner = x.ws[j.0].owner;
        let (e0, e1) = (occurrence(x.k, x.ws[j.0]), occurrence(x.k, x.ws[j.1]));
        assert(x.placed[j.0].0 == owner && x.placed[j.1].0 == owner && owner_in(s.1, owner));
        assert(ref_lt(e0, e1));
        lemma_places_in_order(
            s.1,
            owner,
            (x.placed[j.0].1 as int, x.placed[j.1].1 as int),
            (e0, e1),
        );
    }
}

/// **What comes before a host unit's call comes before each later entry of the record on a
/// device**: event `i` held the end of the latest unit before it, or of a later one.
proof fn lemma_event_waits_for_unit<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    x: InvocationSubmission<'a>,
    n: int,
    a: Part,
    ji: (int, int),
)
    requires
        s.1.inv(),
        placed_ok(s, x.k, x.ws, x.placed, n) && n == x.placed.len() && x.held.len() == n,
        entries_match_events(k, (x.k, x.frame, x.ws), s.1, x.placed, (x.held, x.left)),
        host_done_held(s.1, x.ws, x.placed, x.held),
        works_fit(x.ws, k.1.len(), s.0),
        events_in_order(x.k, x.ws),
        0 <= ji.0 < ji.1 < n && x.ws[ji.0].work is Host && x.ws[ji.1].owner is Device,
        part_path(s.1.logs(), a, (occurrence(x.k, x.ws[ji.0]), owner_id(s.1, x.ws[ji.0].owner))),
    ensures
        part_path(s.1.logs(), a, (occurrence(x.k, x.ws[ji.1]), owner_id(s.1, x.ws[ji.1].owner))),
{
    let (j0, i) = ji;
    let j1 = lemma_latest_host(x.ws, j0, i);
    assert(x.ws[j1].owner == x.ws[j0].owner);
    let (i3, t, num) = lemma_held_unit(k, s, x, n, i, j1);
    lemma_units_in_order(s, x, n, (j0, j1));
    lemma_later_unit_waits_for(k, s, x, n, a, (j0, i3));
    let b = (occurrence(x.k, x.ws[i3]), owner_id(s.1, x.ws[i3].owner));
    lemma_call_waits_for(k, s, x, n, b, (i, t, num));
    lemma_part_path_join(
        s.1.logs(),
        a,
        b,
        (occurrence(x.k, x.ws[i]), owner_id(s.1, x.ws[i].owner)),
    );
}

/// **Each entry that a record put on a device stands after the end that the record was given**: `a`
/// is a part that the end says done. The given slots and end are `given`, the sides before and
/// after the record `s`.
pub proof fn lemma_record_waits_for_end<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    x: InvocationSubmission<'a>,
    n: int,
    given: (Seq<TransferSlots<B>>, Option<SeenEnd>),
    a: Part,
    i: int,
)
    requires
        s.1.inv(),
        given.1 is Some,
        placed_ok(s, x.k, x.ws, x.placed, n),
        entries_match_events(k, (x.k, x.frame, x.ws), s.1, x.placed, (x.held, x.left)),
        held_tokens_have_origin(given.0, given.1, x.ws, x.placed, x.held, s.1),
        host_done_held(s.1, x.ws, x.placed, x.held),
        works_fit(x.ws, k.1.len(), s.0),
        events_in_order(x.k, x.ws),
        0 <= i < x.placed.len(),
        x.ws[i].owner is Device,
        exists|num: nat| given.1->0.tokens().contains(Know::Done(s.1.sid(), num, a.0, a.1)),
    ensures
        part_path(s.1.logs(), a, (occurrence(x.k, x.ws[i]), owner_id(s.1, x.ws[i].owner))),
{
    let num = choose|num: nat| given.1->0.tokens().contains(Know::Done(s.1.sid(), num, a.0, a.1));
    let (ws, placed, held) = (x.ws, x.placed, x.held);
    lemma_placed_len(s, x.k, ws, placed, n);
    lemma_held_len(k, (x.k, x.frame, ws), s.1, placed, (held, x.left));
    if exists|j: int| 0 <= j < i && (#[trigger] ws[j]).work is Host {
        let j = choose|j: int| 0 <= j < i && (#[trigger] ws[j]).work is Host;
        let j0 = lemma_first_host(ws, j);
        // The first unit held the given end, and event `i` stands after it.
        lemma_held_given(given, ws, placed, held, s.1, j0);
        lemma_call_waits_for(k, s, x, n, a, (j0, 0, num));
        lemma_event_waits_for_unit(k, s, x, n, a, (j0, i));
    } else {
        lemma_held_given(given, ws, placed, held, s.1, i);
        lemma_call_waits_for(k, s, x, n, a, (i, 0, num));
    }
}

// ---------------------------------------------------------------- What a ticket's end is
/// Where the next record may come with an end, it may also come with none.
pub proof fn lemma_rests_none<B: Backend>(s: Sides<B>, seen: Option<SeenEnd>, k: nat)
    requires
        ready_for_record(s, seen, k),
    ensures
        ready_for_record(s, None, k),
{
    reveal(ready_for_record);
    reveal(sets_ok);
    lemma_known_before_empty(record_start(k));
    assert(seen_sets(None) == Seq::<ISet<Know>>::empty());
}

/// **What a ticket's end is**: that of the entry `n` which holds the ticket's occurrence, and it
/// serves the next record.
pub proof fn lemma_ticket_end<B: Backend>(
    s: Sides<B>,
    k: nat,
    t: (usize, B::Ticket),
    at: EventRef,
    c: B::Completed,
    e: SeenEnd,
) -> (n: int)
    requires
        ready_for_record(s, None, k) && ticket_in(s, t, at, false),
        dones_of(tokens(&t.1), dones(&c)) && e.done() == c.done(),
    ensures
        ready_for_record(s, Some(e), k),
        t.0 < s.devices().len() && 0 <= n < log_of(s, LogOwner::Device(t.0)).len() && entry_has(
            log_of(s, LogOwner::Device(t.0))[n],
            at,
        ),
        e.tokens() == entry_dones(
            s.sid(),
            owner_id(s, LogOwner::Device(t.0)),
            log_of(s, LogOwner::Device(t.0))[n],
        ),
{
    lemma_ticket_done(s, None, k, t, at, false, c);
    reveal(ready_for_record);
    reveal(ticket_in);
    let n = choose|n: int| #[trigger] is_entry(s, t, at, false, n);
    let v = s.devices()[t.0 as int].view();
    lemma_dones_of_entry(s.sid(), v.device, run_log(v)[n], dones(&c));
    assert(e.tokens() == c.done().tokens() && e.sid() == c.done().sid());
    assert(seen_sets(Some(e)) == last_sets::<B>(Some(c)));
    n
}

// ---------------------------------------------------------------- The last ticket of a device
/// `at` names a ticket of a record: place `at.1` of list `at.0`, where 0 is its uploads', 1 its
/// last launches', 2 its readbacks' and 3 its copies'.
// verus-lint: allow(no-new-open-spec): one case for each list; the path reads it as is
pub open spec fn is_ticket_index<B: Backend>(f: DeviceTickets<B>, at: (int, int)) -> bool {
    0 <= at.0 < 4 && 0 <= at.1 < if at.0 == 0 {
        f.uploads@.len()
    } else if at.0 == 1 {
        f.lasts@.len()
    } else if at.0 == 2 {
        f.reads@.len()
    } else {
        f.kept@.len()
    }
}

/// The ticket at that place, with its device.
// verus-lint: allow(no-new-open-spec): one case for each list; the path reads it as is
pub open spec fn ticket_of<B: Backend>(f: DeviceTickets<B>, at: (int, int)) -> (usize, B::Ticket) {
    if at.0 == 0 {
        f.uploads@[at.1]
    } else if at.0 == 1 {
        f.lasts@[at.1]
    } else if at.0 == 2 {
        f.reads@[at.1]
    } else {
        f.kept@[at.1]
    }
}

/// **The last event on event `i`'s device has a ticket**, at place `(w.1, w.2)`; the event is
/// `w.0`.
pub proof fn lemma_last_ticket<B: Backend>(
    s: Sides<B>,
    q: nat,
    ws: Seq<EventWork>,
    f: DeviceTickets<B>,
    i: int,
) -> (w: (int, int, int))
    requires
        flying_ok(s, q, ws, f),
        0 <= i < ws.len(),
        ws[i].owner is Device,
    ensures
        i <= w.0 < ws.len() && ws[w.0].owner == ws[i].owner,
        forall|j: int| w.0 < j < ws.len() ==> (#[trigger] ws[j]).owner != ws[i].owner,
        is_ticket_index(f, (w.1, w.2)),
        ticket_of(f, (w.1, w.2)).0 == ws[i].owner->Device_0,
        ticket_in(s, ticket_of(f, (w.1, w.2)), occurrence(q, ws[w.0]), false),
{
    let m = lemma_last_on_owner(ws, i, ws.len() as int);
    let (d, at) = (ws[i].owner->Device_0, occurrence(q, ws[m]));
    assert(has_ticket(s, f, d, at)) by {
        reveal(flying_ok);
        reveal(last_events_have_tickets);
        assert(ws[m].owner is Device);
    }
    if exists|j: int|
        0 <= j < f.lasts@.len() && f.lasts@[j].0 == d && #[trigger] ticket_in(
            s,
            f.lasts@[j],
            at,
            false,
        ) {
        let j = choose|j: int|
            0 <= j < f.lasts@.len() && f.lasts@[j].0 == d && #[trigger] ticket_in(
                s,
                f.lasts@[j],
                at,
                false,
            );
        (m, 1, j)
    } else if exists|j: int|
        0 <= j < f.uploads@.len() && f.uploads@[j].0 == d && #[trigger] ticket_in(
            s,
            f.uploads@[j],
            at,
            false,
        ) {
        let j = choose|j: int|
            0 <= j < f.uploads@.len() && f.uploads@[j].0 == d && #[trigger] ticket_in(
                s,
                f.uploads@[j],
                at,
                false,
            );
        (m, 0, j)
    } else if exists|j: int|
        0 <= j < f.kept@.len() && f.kept@[j].0 == d && #[trigger] ticket_in(
            s,
            f.kept@[j],
            at,
            false,
        ) {
        let j = choose|j: int|
            0 <= j < f.kept@.len() && f.kept@[j].0 == d && #[trigger] ticket_in(
                s,
                f.kept@[j],
                at,
                false,
            );
        (m, 3, j)
    } else {
        let j = choose|j: int|
            0 <= j < f.reads@.len() && f.reads@[j].0 == d && #[trigger] ticket_in(
                s,
                f.reads@[j],
                at,
                false,
            );
        (m, 2, j)
    }
}

} // verus!
