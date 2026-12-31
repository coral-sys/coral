//! What the evidence of a record says after each event of the loop: its operations, its tickets,
//! and each host's and device's work.
#[cfg(verus_keep_ghost)]
use super::{
    last_launches, lemma_named_step, next_kept, ops_at, staging_slots_preserved, tickets_so_far,
};
#[cfg(verus_keep_ghost)]
use super::super::*;
use vstd::prelude::*;

verus! {

/// `ops_at` over one more event, whose own entry is an `Op` of its occurrence.
pub(in crate::runner::record) proof fn lemma_ops_at_step<B: Backend>(
    s: (Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
)
    requires
        placed.len() < ws.len(),
        ops_at(s.0, k, ws, placed, placed.len() as int),
        same_owners(s.0, s.1),
        stepped(s.0, s.1, occurrence(k, ws[placed.len() as int]), ws[placed.len() as int].owner),
        forall|j: int|
            0 <= j < placed.len() ==> owner_in(s.0, (#[trigger] placed[j]).0) && placed[j].0
                == ws[j].owner && placed[j].1 < log_of(s.0, placed[j].0).len(),
    ensures
        ops_at(
            s.1,
            k,
            ws,
            placed.push(
                (ws[placed.len() as int].owner, log_of(s.0, ws[placed.len() as int].owner).len()),
            ),
            placed.len() as int + 1,
        ),
{
    let n = placed.len() as int;
    let owner = ws[n].owner;
    let x = (owner, log_of(s.0, owner).len());
    let p2 = placed.push(x);
    assert forall|i: int| 0 <= i < n + 1 && !(ws[i].work is Launch) implies log_of(
        s.1,
        (#[trigger] p2[i]).0,
    )[p2[i].1 as int] is Op && log_of(s.1, p2[i].0)[p2[i].1 as int]->Op_at == occurrence(
        k,
        ws[i],
    ) by {
        if i < n {
            assert(p2[i] == placed[i]);
            let r = placed[i].0;
            if r != owner {
                lemma_stepped_other(s.0, s.1, occurrence(k, ws[n]), owner, r);
            } else {
                assert(log_of(s.1, r)[placed[i].1 as int] == log_of(s.0, r)[placed[i].1 as int]);
            }
        } else {
            assert(p2[i] == x);
            assert(log_of(s.1, owner)[x.1 as int] == log_of(s.1, owner).last());
        }
    }
}

/// `next_kept` before any event.
pub(in crate::runner::record) proof fn lemma_next_kept_start<B: Backend>(s: Sides<B>, k: nat)
    ensures
        next_kept(s, s, k),
{
    reveal(next_kept);
}

/// What `next_kept` says.
pub(in crate::runner::record) proof fn lemma_next_kept_end<B: Backend>(
    s0: Sides<B>,
    s: Sides<B>,
    k: nat,
)
    requires
        next_kept(s0, s, k),
    ensures
        all_before(s0, record_start(k + 1)) ==> all_before(s, record_start(k + 1)),
{
    reveal(next_kept);
}

/// `next_kept` over a refused event that moved no log.
pub(in crate::runner::record) proof fn lemma_next_kept_logs<B: Backend>(
    s0: Sides<B>,
    s: (Sides<B>, Sides<B>),
    k: nat,
)
    requires
        next_kept(s0, s.0, k),
        logs_kept(s.0, s.1),
    ensures
        next_kept(s0, s.1, k),
{
    reveal(next_kept);
    if all_before(s0, record_start(k + 1)) {
        assert forall|d: int|
            #![trigger s.1.devices()[d]]
            0 <= d < s.1.devices().len() implies s.1.next_on_device(d, record_start(k + 1)) by {
            assert(s.0.next_on_device(d, record_start(k + 1)));
            assert(run_log(s.1.devices()[d].view()) == run_log(s.0.devices()[d].view()));
        }
        assert forall|j: int|
            #![trigger s.1.hosts()[j]]
            0 <= j < s.1.hosts().len() implies s.1.next_on_host(j, record_start(k + 1)) by {
            assert(s.0.next_on_host(j, record_start(k + 1)));
            assert(s.1.hosts()[j].log() == s.0.hosts()[j].log());
        }
    }
}

/// `next_kept` over one more event of record `k`.
pub(in crate::runner::record) proof fn lemma_next_kept_step<B: Backend>(
    s0: Sides<B>,
    s: (Sides<B>, Sides<B>),
    k: nat,
    w: EventWork,
)
    requires
        next_kept(s0, s.0, k),
        stepped(s.0, s.1, occurrence(k, w), w.owner),
    ensures
        next_kept(s0, s.1, k),
{
    reveal(next_kept);
    if all_before(s0, record_start(k + 1)) {
        lemma_all_before_step(s, occurrence(k, w), w.owner, record_start(k + 1));
    }
}

/// If every log holds only occurrences before `e`, an event whose occurrence is before `e` keeps
/// that.
pub(in crate::runner::record) proof fn lemma_all_before_step<B: Backend>(
    s: (Sides<B>, Sides<B>),
    at: EventRef,
    owner: LogOwner,
    e: EventRef,
)
    requires
        all_before(s.0, e),
        stepped(s.0, s.1, at, owner),
        ref_lt(at, e),
    ensures
        all_before(s.1, e),
{
    let l1 = log_of(s.1, owner);
    lemma_op_before(l1.last(), e);
    s.0.lemma_counts();
    s.1.lemma_counts();
    assert forall|d: int| 0 <= d < s.1.devices().len() implies s.1.next_on_device(d, e) by {
        assert(s.0.next_on_device(d, e));
        let du = d as usize;
        assert(du as int == d);
        if owner == LogOwner::Device(du) {
            assert(log_of(s.0, owner) == run_log(s.0.devices()[d].view()) && log_of(s.1, owner)
                == run_log(s.1.devices()[d].view()));
            lemma_before_push(run_log(s.0.devices()[d].view()), l1.last(), e);
        } else {
            assert(run_log(s.1.devices()[d].view()) == run_log(s.0.devices()[d].view()));
        }
    }
    assert forall|j: int| 0 <= j < s.1.hosts().len() implies s.1.next_on_host(j, e) by {
        assert(s.0.next_on_host(j, e));
        let ju = j as usize;
        assert(ju as int == j);
        if owner == LogOwner::Host(ju) {
            assert(log_of(s.0, owner) == s.0.hosts()[j].log() && log_of(s.1, owner)
                == s.1.hosts()[j].log());
            lemma_before_push(s.0.hosts()[j].log(), l1.last(), e);
        } else {
            assert(s.1.hosts()[j].log() == s.0.hosts()[j].log());
        }
    }
}

/// The evidence of the slots left is the given slots' (same evidence at each index, fewer slots),
/// so it is before `e`.
pub(in crate::runner::record) proof fn lemma_lasts_kept<B: Backend>(
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    e: EventRef,
)
    requires
        lasts_before::<B>(sl.0, e),
        sl.1.len() == sl.0.len(),
        forall|d: int|
            0 <= d < sl.0.len() ==> staging_slots_preserved::<B>(sl.0[d], #[trigger] sl.1[d])
                && sl.1[d].reads@.is_prefix_of(sl.0[d].reads@),
    ensures
        lasts_before::<B>(sl.1, e),
{
    reveal(lasts_before);
    assert forall|d: int, j: int|
        0 <= d < sl.1.len() && 0 <= j < sl.1[d].stage@.len() implies tokens_before_event(
        last_sets::<B>((#[trigger] sl.1[d].stage@[j]).last@),
        e,
    ) by {
        assert(staging_slots_preserved::<B>(sl.0[d], sl.1[d]));
        assert(sl.0[d].stage@[j] == sl.0[d].stage@[j]);
    }
    assert forall|d: int, j: int|
        0 <= d < sl.1.len() && 0 <= j < sl.1[d].reads@.len() implies tokens_before_event(
        box_sets((#[trigger] sl.1[d].reads@[j]).last@),
        e,
    ) by {
        assert(sl.1[d].reads@.is_prefix_of(sl.0[d].reads@));
        assert(sl.1[d].reads@[j] == sl.0[d].reads@[j]);
    }
}

/// **The tickets after one event**: a device event pushes what `device_tickets` says (the last
/// launch of its device on `lasts`, an upload on `uploads`, a readback on `reads`); a host event
/// changes no ticket list.
pub(in crate::runner::record) proof fn lemma_tickets_so_far_step<B: Backend>(
    s: (Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    sl0: Seq<TransferSlots<B>>,
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    r: Result<(), InvocationRefused>,
)
    requires
        r is Ok,
        step_frame(s, ws, placed),
        tickets_so_far(s.0, ws, placed, c.0.out, placed.len() as int),
        ws[placed.len() as int].work is Host ==> c.1.out.lasts@ == c.0.out.lasts@
            && c.1.out.uploads@ == c.0.out.uploads@ && c.1.out.ticket_events@
            == c.0.out.ticket_events@ && c.1.out.reads@ == c.0.out.reads@,
        !(ws[placed.len() as int].work is Host) ==> ws[placed.len() as int].owner is Device
            && device_tickets::<B>(
            s,
            (k, ws),
            (
                placed.len() as int,
                ws[placed.len() as int].owner->Device_0,
                last_on_owner(ws, placed.len() as int),
            ),
            sl0,
            c,
            r,
        ),
    ensures
        tickets_so_far(
            s.1,
            ws,
            placed.push(
                (ws[placed.len() as int].owner, log_of(s.0, ws[placed.len() as int].owner).len()),
            ),
            c.1.out,
            placed.len() as int + 1,
        ),
{
    reveal(tickets_so_far);
    let n = placed.len() as int;
    let w = ws[n];
    let (o0, o1) = (c.0.out, c.1.out);
    let f = |p: (usize, B::Ticket)| p.1;
    let (lt0, lt1) = (o0.lasts@.map_values(f), o1.lasts@.map_values(f));
    let (a0, a1) = (o0.ticket_events@, o1.ticket_events@);
    if w.work is Host {
        assert(last_launches(ws, n + 1) == last_launches(ws, n));
        assert(upload_events(ws, n + 1) == upload_events(ws, n));
        assert(read_events(ws, n + 1) == read_events(ws, n));
        lemma_named_step(s, ws, placed, (lt0, lt1), (a0.0, a1.0), false);
        lemma_named_step(s, ws, placed, (o0.uploads@, o1.uploads@), (a0.1, a1.1), false);
        lemma_named_step(s, ws, placed, (o0.reads@, o1.reads@), (a0.2, a1.2), false);
    } else {
        reveal(device_tickets);
        let d = w.owner->Device_0;
        let lastp = w.work is Launch && last_on_owner(ws, n);
        if lastp {
            assert(o1.lasts@ == o0.lasts@.push(o1.lasts@.last()));
            assert(lt1 =~= lt0.push(o1.lasts@.last().1));
            assert(lt1.last() == o1.lasts@.last().1);
            assert forall|j: int| 0 <= j < o1.lasts@.len() implies ws[a1.0[j] as int].owner
                == LogOwner::Device(#[trigger] o1.lasts@[j].0) by {
                if j < o0.lasts@.len() {
                    assert(o1.lasts@[j] == o0.lasts@[j] && a1.0[j] == a0.0[j]);
                }
            }
        } else {
            assert(lt1 == lt0);
        }
        lemma_named_step(s, ws, placed, (lt0, lt1), (a0.0, a1.0), lastp);
        lemma_named_step(s, ws, placed, (o0.uploads@, o1.uploads@), (a0.1, a1.1), w.work is Upload);
        lemma_named_step(s, ws, placed, (o0.reads@, o1.reads@), (a0.2, a1.2), w.work is Read);
    }
}

/// `lemma_said_push`'s host-unit case.
pub(in crate::runner::record) proof fn lemma_said_host<B: Backend, K: HostKernel<B>>(
    s: (Sides<B>, Sides<B>),
    k: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    i: int,
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
) -> (hb: ((Seq<ISet<Know>>, Seq<ISet<Know>>), Seq<u8>))
    requires
        0 <= i < rec.2.len(),
        same_owners(s.0, s.1),
        owner_in(s.0, rec.2[i].owner),
        rec.2[i].work is Host && rec.2[i].owner is Host && host_event_carried(
            s,
            k,
            rec,
            (i, rec.2[i].owner->Host_0),
            sl,
            c,
        ),
    ensures
        c.1.out.held@ == c.0.out.held@.push(hb.0),
        c.1.out.left@ == c.0.out.left@.push(hb.1),
        hb.0.0.len() == 0,
        entry_matches_event(
            k,
            rec,
            i,
            (s.1.sid(), owner_id(s.1, rec.2[i].owner), s.1.uses_copy_stream()),
            log_of(s.1, rec.2[i].owner).last(),
            hb.0,
            c.1.out.left@,
        ),
        c.1.out.seen@ matches Some(dn) && dn.tokens() == entry_dones(
            s.1.sid(),
            owner_id(s.1, rec.2[i].owner),
            log_of(s.1, rec.2[i].owner).last(),
        ),
        ({
            let dev = rec.2[i].work->Host_dev as int;
            let top = sl.1[dev].stage@.last();
            &&& dev < sl.1.len() && sl.1[dev].stage@.len() > 0
            &&& B::slot(&top.slot).range == rec.2[i].work->Host_dst && hb.1 == B::slot(
                &top.slot,
            ).bytes
            &&& hb.0.1 == fill_sets::<B>(c.0.out.seen@, top.last@) && holds_last::<B>(
                hb.0.1,
                top.last@,
            )
            &&& c.1.out.lasts == c.0.out.lasts && c.1.out.uploads == c.0.out.uploads
                && c.1.out.ticket_events == c.0.out.ticket_events
        }),
{
    let owner = rec.2[i].owner;
    lemma_owner_id_same(s.0, s.1, owner);
    reveal(host_event_carried);
    let j = owner->Host_0;
    let dev = rec.2[i].work->Host_dev as int;
    let top0 = sl.0[dev].stage@.last();
    let top1 = sl.1[dev].stage@.last();
    let h = (Seq::<ISet<Know>>::empty(), fill_sets::<B>(c.0.out.seen@, top0.last@));
    assert(s.1.hosts()[j as int].log() == log_of(s.1, owner));
    (h, B::slot(&top1.slot).bytes)
}

/// `lemma_said_push`'s device case.
pub(in crate::runner::record) proof fn lemma_said_dev<B: Backend, K: HostKernel<B>>(
    s: (Sides<B>, Sides<B>),
    k: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    i: int,
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
) -> (hb: ((Seq<ISet<Know>>, Seq<ISet<Know>>), Seq<u8>))
    requires
        0 <= i < rec.2.len(),
        same_owners(s.0, s.1),
        owner_in(s.0, rec.2[i].owner),
        stepped(s.0, s.1, occurrence(rec.0, rec.2[i]), rec.2[i].owner),
        !(rec.2[i].work is Host) && rec.2[i].owner is Device && device_event_carried::<B, K>(
            s,
            rec,
            (i, rec.2[i].owner->Device_0),
            sl.0,
            c,
        ),
    ensures
        c.1.out.held@ == c.0.out.held@.push(hb.0),
        c.1.out.left@ == c.0.out.left@.push(hb.1),
        hb.0.0.len() == 0,
        entry_matches_event(
            k,
            rec,
            i,
            (s.1.sid(), owner_id(s.1, rec.2[i].owner), s.1.uses_copy_stream()),
            log_of(s.1, rec.2[i].owner).last(),
            hb.0,
            c.1.out.left@,
        ),
        c.0.out.seen@ matches Some(dn) ==> exists|t: int|
            0 <= t < hb.0.1.len() && hb.0.1[t] == dn.tokens(),
        hb.0.1 == entry_sets::<B>(
            c.0.out.seen@,
            rec.2[i].work,
            sl.0[rec.2[i].owner->Device_0 as int],
        ),
        hb.1 == entry_left::<B>(rec.2[i].work, sl.0[rec.2[i].owner->Device_0 as int]),
{
    let owner = rec.2[i].owner;
    lemma_owner_id_same(s.0, s.1, owner);
    reveal(same_handle);
    reveal(device_event_carried);
    let d = owner->Device_0 as int;
    let h = (Seq::<ISet<Know>>::empty(), entry_sets::<B>(c.0.out.seen@, rec.2[i].work, sl.0[d]));
    assert(run_log(s.1.devices()[d].view()) == log_of(s.1, owner));
    assert(log_of(s.1, owner) == log_of(s.0, owner).push(log_of(s.1, owner).last()));
    assert(run_log(s.1.devices()[d].view()) != run_log(s.0.devices()[d].view()));
    assert(entry_matches_event(
        k,
        rec,
        i,
        (s.0.sid(), s.0.devices()[d].view().device, s.0.uses_copy_stream()),
        run_log(s.1.devices()[d].view()).last(),
        h,
        c.1.out.left@,
    ));
    if let Some(dn) = c.0.out.seen@ {
        assert(seen_sets(c.0.out.seen@) == seq![dn.tokens()]);
        assert(h.1[0] == dn.tokens());
    }
    (h, entry_left::<B>(rec.2[i].work, sl.0[d]))
}

/// **An event's own share, in the push form**: from what `submit_event` promises of a host event
/// (`host_event_carried`) or a device event (`device_event_carried`), the held and left entries
/// that it added, and its entry's `entry_matches_event` at the last entry of its log, under the
/// later state's ids.
pub(in crate::runner::record) proof fn lemma_said_push<B: Backend, K: HostKernel<B>>(
    s: (Sides<B>, Sides<B>),
    k: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    i: int,
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
) -> (hb: ((Seq<ISet<Know>>, Seq<ISet<Know>>), Seq<u8>))
    requires
        0 <= i < rec.2.len(),
        same_owners(s.0, s.1),
        owner_in(s.0, rec.2[i].owner),
        stepped(s.0, s.1, occurrence(rec.0, rec.2[i]), rec.2[i].owner),
        rec.2[i].work is Host ==> rec.2[i].owner is Host && host_event_carried(
            s,
            k,
            rec,
            (i, rec.2[i].owner->Host_0),
            sl,
            c,
        ),
        !(rec.2[i].work is Host) ==> rec.2[i].owner is Device && device_event_carried::<B, K>(
            s,
            rec,
            (i, rec.2[i].owner->Device_0),
            sl.0,
            c,
        ),
    ensures
        c.1.out.held@ == c.0.out.held@.push(hb.0),
        c.1.out.left@ == c.0.out.left@.push(hb.1),
        hb.0.0.len() == 0,
        entry_matches_event(
            k,
            rec,
            i,
            (s.1.sid(), owner_id(s.1, rec.2[i].owner), s.1.uses_copy_stream()),
            log_of(s.1, rec.2[i].owner).last(),
            hb.0,
            c.1.out.left@,
        ),
        rec.2[i].work is Host ==> (c.1.out.seen@ matches Some(dn) && dn.tokens() == entry_dones(
            s.1.sid(),
            owner_id(s.1, rec.2[i].owner),
            log_of(s.1, rec.2[i].owner).last(),
        )),
        !(rec.2[i].work is Host) ==> (c.0.out.seen@ matches Some(dn) ==> exists|t: int|
            0 <= t < hb.0.1.len() && hb.0.1[t] == dn.tokens()),
        rec.2[i].work is Host ==> ({
            let dev = rec.2[i].work->Host_dev as int;
            let top = sl.1[dev].stage@.last();
            &&& dev < sl.1.len() && sl.1[dev].stage@.len() > 0
            &&& B::slot(&top.slot).range == rec.2[i].work->Host_dst && hb.1 == B::slot(
                &top.slot,
            ).bytes
            &&& hb.0.1 == fill_sets::<B>(c.0.out.seen@, top.last@) && holds_last::<B>(
                hb.0.1,
                top.last@,
            )
            &&& c.1.out.lasts == c.0.out.lasts && c.1.out.uploads == c.0.out.uploads
                && c.1.out.ticket_events == c.0.out.ticket_events
        }),
        !(rec.2[i].work is Host) ==> hb.0.1 == entry_sets::<B>(
            c.0.out.seen@,
            rec.2[i].work,
            sl.0[rec.2[i].owner->Device_0 as int],
        ) && hb.1 == entry_left::<B>(rec.2[i].work, sl.0[rec.2[i].owner->Device_0 as int]),
{
    if rec.2[i].work is Host {
        lemma_said_host(s, k, rec, i, sl, c)
    } else {
        lemma_said_dev(s, k, rec, i, sl, c)
    }
}

} // verus!
