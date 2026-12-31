//! **The loop's tickets, uploads, readbacks and slots after a replayed slice**
//! (`lemma_slice_tickets`): what `loop_facts` says of them for the first `lo` events, it says for
//! the first `hi` once events `lo..hi` went as one `Sides::replay`.
//!
//! A slice is launches of one owner, so the call gives at most one ticket: it goes into `lasts`
//! exactly when the slice's last event is the last of its owner (`lemma_slice_lasts`). A launch
//! takes no staging slot and no outbox, so the slots and the two other ticket lists stay. The
//! entries of the events that are no launch stand too (`lemma_slice_ops`), and the slots still fit
//! their devices (`lemma_slice_slots_fit`). A record whose last event is in a slice needs no fact
//! of its own at the end: `lasts_cover` follows from `tickets_so_far` at the last event
//! (`lemma_end_tickets`), however the events went.
use super::*;
#[cfg(verus_keep_ghost)]
use crate::runner::record::replay_slice::with_slice;

verus! {

/// Events `lo..hi` of `ws` are launches of one owner.
pub closed spec fn one_owner_launches(ws: Seq<EventWork>, lo: int, hi: int) -> bool {
    &&& 0 <= lo < hi <= ws.len()
    &&& forall|e: int|
        lo <= e < hi ==> (#[trigger] ws[e]).work is Launch && ws[e].owner == ws[lo].owner
}

/// The events of a run a graph replays are launches of one owner.
pub proof fn lemma_run_one_owner(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    lo: int,
    run: Seq<RunEvent>,
    dev: DeviceId,
)
    requires
        run_of_record(rec, lo, run, dev),
        run.len() > 0,
    ensures
        one_owner_launches(rec.2, lo, lo + run.len()),
{
    reveal(run_of_record);
    assert forall|e: int| lo <= e < lo + run.len() implies (#[trigger] rec.2[e]).work is Launch
        && rec.2[e].owner == rec.2[lo].owner by {
        assert(run[e - lo].ix == run[e - lo].ix);
    }
}

/// **The logs after a slice's call are those after one more entry**, from what `Sides::replay`
/// ensures of device `d`: its run log is one entry longer, and every other device and every host is
/// as it was.
pub proof fn lemma_slice_frame<B: Backend>(
    s: (Sides<B>, Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    d: usize,
)
    requires
        placed_ok((s.0, s.1), k, ws, placed, placed.len() as int),
        placed.len() < ws.len() && ws[placed.len() as int].owner == LogOwner::Device(d),
        d < s.1.devices().len(),
        same_owners(s.1, s.2),
        s.2.hosts() == s.1.hosts(),
        forall|d2: int|
            0 <= d2 < s.1.devices().len() && d2 != d ==> #[trigger] s.2.devices()[d2]
                == s.1.devices()[d2],
        run_log(s.2.devices()[d as int].view()) == run_log(s.1.devices()[d as int].view()).push(
            run_log(s.2.devices()[d as int].view()).last(),
        ),
    ensures
        step_frame((s.1, s.2), ws, placed),
{
    lemma_placed_facts((s.0, s.1), k, ws, placed, placed.len() as int);
}

/// What `one_owner_launches` says of the events themselves, for a reader outside this module.
pub proof fn lemma_owner_launches_are(ws: Seq<EventWork>, lo: int, hi: int)
    requires
        one_owner_launches(ws, lo, hi),
    ensures
        0 <= lo < hi <= ws.len(),
        forall|e: int| lo <= e < hi ==> (#[trigger] ws[e]).work is Launch,
{
}

/// The first `n` events, up to and with some of a slice, have the uploads and the readbacks of
/// those before the slice: the two ticket lists, the outboxes named and each device's counts.
proof fn lemma_slice_no_slot(ws: Seq<EventWork>, lo: int, hi: int, n: int)
    requires
        one_owner_launches(ws, lo, hi),
        lo <= n <= hi,
    ensures
        upload_events(ws, n) == upload_events(ws, lo),
        read_events(ws, n) == read_events(ws, lo),
        outboxes(ws, n) == outboxes(ws, lo),
        forall|d: usize, upload: bool| #[trigger]
            transfers_on_device_before(ws, d, n, upload) == transfers_on_device_before(
                ws,
                d,
                lo,
                upload,
            ),
    decreases n - lo,
{
    if n > lo {
        lemma_slice_no_slot(ws, lo, hi, n - 1);
        assert(ws[n - 1].work is Launch);
        assert forall|d: usize, upload: bool| #[trigger]
            transfers_on_device_before(ws, d, n, upload) == transfers_on_device_before(
                ws,
                d,
                lo,
                upload,
            ) by {
            assert(transfers_on_device_before(ws, d, n - 1, upload) == transfers_on_device_before(
                ws,
                d,
                lo,
                upload,
            ));
        }
    }
}

/// The part of a slice before its last event is last on no owner.
proof fn lemma_slice_no_last(ws: Seq<EventWork>, lo: int, hi: int, n: int)
    requires
        one_owner_launches(ws, lo, hi),
        lo <= n < hi,
    ensures
        last_launches(ws, n) == last_launches(ws, lo),
    decreases n - lo,
{
    if n > lo {
        lemma_slice_no_last(ws, lo, hi, n - 1);
        assert(ws[n].owner == ws[n - 1].owner);
        assert(!last_on_owner(ws, n - 1));
    }
}

/// **The ticket rule**: over a whole slice the list of last launches gains the slice's last event
/// exactly when that event is the last of its owner; the upload and readback lists gain nothing.
pub proof fn lemma_slice_lasts(ws: Seq<EventWork>, lo: int, hi: int)
    requires
        one_owner_launches(ws, lo, hi),
    ensures
        last_launches(ws, hi) == if last_on_owner(ws, hi - 1) {
            last_launches(ws, lo).push((hi - 1) as nat)
        } else {
            last_launches(ws, lo)
        },
        upload_events(ws, hi) == upload_events(ws, lo),
        read_events(ws, hi) == read_events(ws, lo),
{
    lemma_slice_no_last(ws, lo, hi, hi - 1);
    lemma_slice_no_slot(ws, lo, hi, hi);
    assert(ws[hi - 1].work is Launch);
}

/// Tickets named at some places stay named when more events are placed after them.
proof fn lemma_named_longer<B: Backend>(
    s: Sides<B>,
    ws: Seq<EventWork>,
    placed: (Seq<(LogOwner, nat)>, Seq<(LogOwner, nat)>),
    ts: Seq<B::Ticket>,
    ats: Seq<nat>,
)
    requires
        tickets_named(s, ws, placed.0, ts, ats),
        placed.0.is_prefix_of(placed.1),
    ensures
        tickets_named(s, ws, placed.1, ts, ats),
{
    assert forall|j: int| #![trigger ts[j]] #![trigger ats[j]] 0 <= j < ts.len() implies ats[j]
        < placed.0.len() && placed.1[ats[j] as int] == placed.0[ats[j] as int] by {
        lemma_ticket_at(s, ws, placed.0, ts, ats, j);
    }
}

/// An earlier ticket still names its entry after a slice's call: the logs only grew, and its place
/// stands.
proof fn lemma_named_over_slice<B: Backend>(
    s: (Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    m: nat,
    ts: Seq<B::Ticket>,
    ats: Seq<nat>,
)
    requires
        step_frame(s, ws, placed),
        m > 0,
        tickets_named(s.0, ws, placed, ts, ats),
    ensures
        ({
            let owner = ws[placed.len() as int].owner;
            tickets_named(s.1, ws, with_slice(placed, owner, log_of(s.0, owner).len(), m), ts, ats)
        }),
{
    let owner = ws[placed.len() as int].owner;
    let at = log_of(s.0, owner).len();
    let one = placed.push((owner, at));
    let all = with_slice(placed, owner, at, m);
    lemma_tickets_frame(s, ws, placed, ts, ats);
    assert(one =~= all.subrange(0, one.len() as int));
    lemma_named_longer(s.1, ws, (one, all), ts, ats);
}

/// `tickets_so_far` after a slice's call that gave ticket `x.2` on device `x.0`: some exactly when
/// event `x.1 - 1`, the slice's last, is the last of its owner.
proof fn lemma_slice_so_far<B: Backend>(
    s: (Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    x: (usize, int, Option<B::Ticket>),
    o: (InvocationTickets<B>, InvocationTickets<B>),
)
    requires
        step_frame(s, ws, placed),
        one_owner_launches(ws, placed.len() as int, x.1),
        ws[placed.len() as int].owner == LogOwner::Device(x.0),
        tickets_so_far(s.0, ws, placed, o.0, placed.len() as int),
        x.2 is Some <==> last_on_owner(ws, x.1 - 1),
        x.2 matches Some(t) ==> tokens(&t) == entry_tokens(
            s.0.sid(),
            s.0.devices()[x.0 as int].view().device,
            log_of(s.1, LogOwner::Device(x.0)).last(),
        ) && B::ticket_on(&t) == (
            s.0.sid(),
            s.0.devices()[x.0 as int].view().device,
            s.0.devices()[x.0 as int].view().number,
        ),
        o.1.lasts@ == match x.2 {
            Some(t) => o.0.lasts@.push((x.0, t)),
            None => o.0.lasts@,
        },
        o.1.uploads@ == o.0.uploads@ && o.1.reads@ == o.0.reads@,
        o.1.ticket_events@ == (
            if x.2 is Some {
                o.0.ticket_events@.0.push((x.1 - 1) as nat)
            } else {
                o.0.ticket_events@.0
            },
            o.0.ticket_events@.1,
            o.0.ticket_events@.2,
        ),
    ensures
        ({
            let owner = LogOwner::Device(x.0);
            tickets_so_far(
                s.1,
                ws,
                with_slice(placed, owner, log_of(s.0, owner).len(), (x.1 - placed.len()) as nat),
                o.1,
                x.1,
            )
        }),
{
    reveal(tickets_so_far);
    let (d, hi, t) = x;
    let lo = placed.len() as int;
    let owner = LogOwner::Device(d);
    let at = log_of(s.0, owner).len();
    let m = (hi - lo) as nat;
    let p2 = with_slice(placed, owner, at, m);
    let f = |p: (usize, B::Ticket)| p.1;
    let (l0, l1) = (o.0.lasts@, o.1.lasts@);
    let (a0, a1) = (o.0.ticket_events@, o.1.ticket_events@);
    lemma_slice_lasts(ws, lo, hi);
    lemma_named_over_slice(s, ws, placed, m, l0.map_values(f), a0.0);
    lemma_named_over_slice(s, ws, placed, m, o.0.uploads@, a0.1);
    lemma_named_over_slice(s, ws, placed, m, o.0.reads@, a0.2);
    if let Some(t) = t {
        reveal(same_handle);
        assert(same_handle(s.0.devices()[d as int].view(), s.1.devices()[d as int].view()));
        assert(ws[hi - 1].owner == owner && p2[hi - 1] == (owner, at));
        assert(l1.map_values(f) =~= l0.map_values(f).push(t));
        lemma_tickets_one(s.1, ws, p2, l0.map_values(f), a0.0, t, (hi - 1) as nat);
        assert forall|j: int| 0 <= j < l1.len() implies ws[a1.0[j] as int].owner
            == LogOwner::Device(#[trigger] l1[j].0) by {
            if j < l0.len() {
                assert(l1[j] == l0[j] && a1.0[j] == a0.0[j]);
            }
        }
    }
}

/// `tickets_slots` reads the handles, the uploads and the readbacks: with the same owners and lists
/// it stands.
proof fn lemma_tickets_slots_kept<B: Backend>(
    s: (Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    o: (InvocationTickets<B>, InvocationTickets<B>),
)
    requires
        same_owners(s.0, s.1),
        tickets_slots::<B>(s.0, k, ws, o.0.uploads@, o.0.reads@, o.0.ticket_events@),
        o.1.uploads@ == o.0.uploads@ && o.1.reads@ == o.0.reads@,
        o.1.ticket_events@.1 == o.0.ticket_events@.1 && o.1.ticket_events@.2
            == o.0.ticket_events@.2,
    ensures
        tickets_slots::<B>(s.1, k, ws, o.1.uploads@, o.1.reads@, o.1.ticket_events@),
{
    reveal(tickets_slots);
    reveal(same_handle);
    assert forall|d: int| 0 <= d < s.0.devices().len() implies same_handle(
        #[trigger] s.0.devices()[d].view(),
        s.1.devices()[d].view(),
    ) by {}
}

/// `slots_so_far` after a slice, which left every slot where it was.
proof fn lemma_slice_slots<B: Backend>(
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    ws: Seq<EventWork>,
    lo: int,
    hi: int,
)
    requires
        one_owner_launches(ws, lo, hi),
        slots_so_far(sl.0, sl.1, ws, lo),
    ensures
        slots_so_far(sl.0, sl.1, ws, hi),
{
    reveal(slots_so_far);
    reveal(slot_so_far);
    lemma_slice_no_slot(ws, lo, hi, hi);
    assert forall|d: usize| d < sl.1.len() implies #[trigger] slot_so_far(
        sl.0[d as int],
        sl.1[d as int],
        ws,
        d,
        hi,
    ) by {
        assert(slot_so_far(sl.0[d as int], sl.1[d as int], ws, d, lo));
    }
}

/// **The tickets and slots after a slice.** Events `placed.len()..x.1` are launches on device `x.0`
/// and went as one entry, from `s.0` to `s.1`. The call gave ticket `x.2`: some exactly when the
/// slice's last event is the last of its owner, and then the new entry's, on the device's handle.
/// The caller put it on `lasts` with that event's index, and changed no other list and no slot
/// (`sl.1`). Then the loop's four facts of tickets and slots hold for the first `x.1` events.
pub proof fn lemma_slice_tickets<B: Backend>(
    s: (Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    x: (usize, int, Option<B::Ticket>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    o: (InvocationTickets<B>, InvocationTickets<B>),
)
    requires
        step_frame(s, ws, placed),
        one_owner_launches(ws, placed.len() as int, x.1),
        ws[placed.len() as int].owner == LogOwner::Device(x.0),
        // The loop's facts before the slice.
        tickets_so_far(s.0, ws, placed, o.0, placed.len() as int),
        tickets_slots::<B>(s.0, k, ws, o.0.uploads@, o.0.reads@, o.0.ticket_events@),
        readback_tickets_at::<B>(o.0.reads@, outboxes(ws, placed.len() as int)),
        slots_so_far(sl.0, sl.1, ws, placed.len() as int),
        // What the call gave.
        x.2 is Some <==> last_on_owner(ws, x.1 - 1),
        x.2 matches Some(t) ==> tokens(&t) == entry_tokens(
            s.0.sid(),
            s.0.devices()[x.0 as int].view().device,
            log_of(s.1, LogOwner::Device(x.0)).last(),
        ) && B::ticket_on(&t) == (
            s.0.sid(),
            s.0.devices()[x.0 as int].view().device,
            s.0.devices()[x.0 as int].view().number,
        ),
        // What the caller did with it.
        o.1.lasts@ == match x.2 {
            Some(t) => o.0.lasts@.push((x.0, t)),
            None => o.0.lasts@,
        },
        o.1.uploads@ == o.0.uploads@ && o.1.reads@ == o.0.reads@,
        o.1.ticket_events@ == (
            if x.2 is Some {
                o.0.ticket_events@.0.push((x.1 - 1) as nat)
            } else {
                o.0.ticket_events@.0
            },
            o.0.ticket_events@.1,
            o.0.ticket_events@.2,
        ),
    ensures
        ({
            let owner = LogOwner::Device(x.0);
            tickets_so_far(
                s.1,
                ws,
                with_slice(placed, owner, log_of(s.0, owner).len(), (x.1 - placed.len()) as nat),
                o.1,
                x.1,
            )
        }),
        tickets_slots::<B>(s.1, k, ws, o.1.uploads@, o.1.reads@, o.1.ticket_events@),
        readback_tickets_at::<B>(o.1.reads@, outboxes(ws, x.1)),
        slots_so_far(sl.0, sl.1, ws, x.1),
{
    lemma_slice_so_far(s, ws, placed, x, o);
    lemma_tickets_slots_kept(s, k, ws, o);
    lemma_slice_no_slot(ws, placed.len() as int, x.1, x.1);
    lemma_slice_slots(sl, ws, placed.len() as int, x.1);
}

/// `ops_at` still holds after a slice. It speaks of the events that are no launch; all of them come
/// before the slice, and their entries stand.
pub proof fn lemma_slice_ops<B: Backend>(
    s: (Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    hi: int,
)
    requires
        step_frame(s, ws, placed),
        one_owner_launches(ws, placed.len() as int, hi),
        ops_at(s.0, k, ws, placed, placed.len() as int),
    ensures
        ({
            let owner = ws[placed.len() as int].owner;
            ops_at(
                s.1,
                k,
                ws,
                with_slice(placed, owner, log_of(s.0, owner).len(), (hi - placed.len()) as nat),
                hi,
            )
        }),
{
    let owner = ws[placed.len() as int].owner;
    let p2 = with_slice(placed, owner, log_of(s.0, owner).len(), (hi - placed.len()) as nat);
    assert forall|i: int| 0 <= i < hi && !(ws[i].work is Launch) implies log_of(
        s.1,
        (#[trigger] p2[i]).0,
    )[p2[i].1 as int] is Op && log_of(s.1, p2[i].0)[p2[i].1 as int]->Op_at == occurrence(
        k,
        ws[i],
    ) by {
        assert(i < placed.len());
        assert(p2[i] == placed[i]);
        lemma_log_grows(s, owner, placed[i].0);
        assert(log_of(s.1, placed[i].0)[placed[i].1 as int] == log_of(
            s.0,
            placed[i].0,
        )[placed[i].1 as int]);
    }
}

/// Slots that fit the devices still fit them after any call that keeps the owners and leaves the
/// slots, as a slice's does (`lasts_before` reads the slots alone, so it needs no lemma).
pub proof fn lemma_slice_slots_fit<B: Backend>(s: (Sides<B>, Sides<B>), sl: Seq<TransferSlots<B>>)
    requires
        same_owners(s.0, s.1),
        slots_fit::<B>(sl, s.0),
    ensures
        slots_fit::<B>(sl, s.1),
{
    reveal(slots_fit);
    reveal(same_handle);
    assert forall|d: int| 0 <= d < sl.len() implies {
        let v = s.1.devices()[d].view();
        &&& staged_for::<B>((#[trigger] sl[d]).stage@, (v.device, v.number), v.host, s.1.sid())
        &&& outboxes_fit_handle::<B>(sl[d].reads@, (v.device, v.number), v.hosts, s.1.sid())
    } by {
        assert(same_handle(s.0.devices()[d].view(), s.1.devices()[d].view()));
    }
}

// Controls: what the clauses refuse after a slice, whatever the logs and the places are.
/// A slice that adds no ticket though its owner ends there: the tickets so far are not right.
pub(in crate::runner::record) proof fn lemma_ticket_missed<B: Backend>(
    s: (Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: (Seq<(LogOwner, nat)>, Seq<(LogOwner, nat)>),
    hi: int,
    o: (InvocationTickets<B>, InvocationTickets<B>),
)
    requires
        one_owner_launches(ws, placed.0.len() as int, hi),
        last_on_owner(ws, hi - 1),
        tickets_so_far(s.0, ws, placed.0, o.0, placed.0.len() as int),
        o.1.lasts@ == o.0.lasts@,
    ensures
        !tickets_so_far(s.1, ws, placed.1, o.1, hi),
{
    reveal(tickets_so_far);
    lemma_slice_lasts(ws, placed.0.len() as int, hi);
}

/// A ticket added though the owner goes on: the tickets so far are not right.
proof fn lemma_ticket_too_early<B: Backend>(
    s: (Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: (Seq<(LogOwner, nat)>, Seq<(LogOwner, nat)>),
    hi: int,
    o: (InvocationTickets<B>, InvocationTickets<B>),
    t: (usize, B::Ticket),
)
    requires
        one_owner_launches(ws, placed.0.len() as int, hi),
        !last_on_owner(ws, hi - 1),
        tickets_so_far(s.0, ws, placed.0, o.0, placed.0.len() as int),
        o.1.lasts@ == o.0.lasts@.push(t),
    ensures
        !tickets_so_far(s.1, ws, placed.1, o.1, hi),
{
    reveal(tickets_so_far);
    lemma_slice_lasts(ws, placed.0.len() as int, hi);
}

/// A slice's ticket put down for another device: the tickets so far are not right.
proof fn lemma_ticket_other_device<B: Backend>(
    s: Sides<B>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    x: (int, int, usize),
    out: InvocationTickets<B>,
)
    requires
        one_owner_launches(ws, x.0, x.1),
        last_on_owner(ws, x.1 - 1),
        ws[x.0].owner != LogOwner::Device(x.2),
        out.lasts@.len() > 0 && out.lasts@.last().0 == x.2,
    ensures
        !tickets_so_far(s, ws, placed, out, x.1),
{
    reveal(tickets_so_far);
    lemma_slice_lasts(ws, x.0, x.1);
    if tickets_so_far(s, ws, placed, out, x.1) {
        let j = out.lasts@.len() - 1;
        assert(out.lasts@[j].0 == x.2);
        assert(ws[x.1 - 1].owner == ws[x.0].owner);
    }
}

/// A slice that ends its owner and is named by no ticket: the record's end is not covered.
proof fn lemma_end_not_covered(
    ws: Seq<EventWork>,
    lo: int,
    hi: int,
    ats: (Seq<nat>, Seq<nat>, Seq<nat>),
    ks: Seq<nat>,
)
    requires
        one_owner_launches(ws, lo, hi),
        ws[lo].owner is Device,
        last_on_owner(ws, hi - 1),
        !ats.0.contains((hi - 1) as nat) && !ats.1.contains((hi - 1) as nat) && !ats.2.contains(
            (hi - 1) as nat,
        ) && !ks.contains((hi - 1) as nat),
    ensures
        !lasts_cover(ws, ats, ks),
{
    assert(ws[hi - 1].owner == ws[lo].owner);
}

/// An event that is no launch, placed in a replay's entry: its entry is no `Op` of its own.
proof fn lemma_no_launch_in_replay<B: Backend>(
    s: Sides<B>,
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    n: int,
    i: int,
)
    requires
        0 <= i < n,
        !(ws[i].work is Launch),
        log_of(s, placed[i].0)[placed[i].1 as int] is Replay,
    ensures
        !ops_at(s, k, ws, placed, n),
{
    assert(placed[i] == placed[i]);
}

/// A slice that takes a staging slot or an outbox of device `d`: the slots so far are not right.
proof fn lemma_slot_taken<B: Backend>(
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    ws: Seq<EventWork>,
    lo: int,
    hi: int,
    d: usize,
)
    requires
        one_owner_launches(ws, lo, hi),
        slots_so_far(sl.0, sl.1, ws, lo),
        d < sl.1.len(),
        sl.2[d as int].stage@.len() != sl.1[d as int].stage@.len() || sl.2[d as int].reads@.len()
            != sl.1[d as int].reads@.len(),
    ensures
        !slots_so_far(sl.0, sl.2, ws, hi),
{
    reveal(slots_so_far);
    reveal(slot_so_far);
    lemma_slice_no_slot(ws, lo, hi, hi);
    assert(slot_so_far(sl.0[d as int], sl.1[d as int], ws, d, lo));
    if slots_so_far(sl.0, sl.2, ws, hi) {
        assert(slot_so_far(sl.0[d as int], sl.2[d as int], ws, d, hi));
    }
}

} // verus!
