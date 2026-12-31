//! The proof of `submit_record`'s loop: what the loop keeps after each event (`loop_facts`:
//! entries, held sets and their sources, the latest `Done`, tickets, slots, pending fills,
//! evidence, `Op`s), one event's step (`lemma_loop_step`), the end on success (`lemma_loop_end` and
//! its parts), the two refusals (`lemma_loop_err_kept`, `lemma_loop_err_step`), and the step of
//! `submit_next` over `loop_at` (`lemma_next_asks`, `lemma_next_ok`, `lemma_next_err`).
use super::*;
mod evidence;
#[cfg(verus_keep_ghost)]
use evidence::*;

mod came_from;
#[cfg(verus_keep_ghost)]
pub use came_from::*;

mod ended;
#[cfg(verus_keep_ghost)]
pub use ended::*;

mod loop_end;
#[cfg(verus_keep_ghost)]
pub(super) use loop_end::*;

mod next_step;
#[cfg(verus_keep_ghost)]
pub(super) use next_step::*;

mod slice_held;
#[cfg(verus_keep_ghost)]
pub use slice_held::*;

mod slice_lasts;
#[cfg(verus_keep_ghost)]
pub use slice_lasts::*;

mod slots;
mod said;
mod slice_quiet;
#[cfg(verus_keep_ghost)]
pub use slice_quiet::*;

#[cfg(verus_keep_ghost)]
pub(super) use slots::{lemma_fill_on_top, lemma_slots_so_far_step, lemma_slots_start};

#[cfg(verus_keep_ghost)]
pub(super) use said::{
    lemma_lasts_kept, lemma_next_kept_end, lemma_next_kept_logs, lemma_next_kept_start,
    lemma_next_kept_step, lemma_ops_at_step, lemma_said_push, lemma_tickets_so_far_step,
};

verus! {

/// What `submit_record` was given for its invocation, fixed over the loop.
pub ghost struct SubmissionInputs<'a, B: Backend, K: HostKernel<B>> {
    /// The host kernel and its units.
    pub k: (K, Seq<K::Unit>),
    /// The record: its number, its frame and its events.
    pub rec: (nat, InvocationFrame, Seq<EventWork<'a>>),
    /// Each device's slots.
    pub sl: Seq<TransferSlots<B>>,
    /// The latest host unit's `Done` the previous record left, if any.
    pub seen: Option<SeenEnd>,
}

/// One event's share of the held sets.
pub ghost struct EventHeld {
    /// The held sets before and after the event.
    pub held: (Seq<HeldSets>, Seq<HeldSets>),
    /// The sets its call held.
    pub h: HeldSets,
    /// The latest host `Done` before and after it.
    pub seen: (Option<SeenEnd>, Option<SeenEnd>),
}

/// One event's step of the logs.
pub ghost struct LogStep<B: Backend> {
    /// The sides before and after the event.
    pub s: (Sides<B>, Sides<B>),
    /// The event's occurrence.
    pub at: EventRef,
    /// The device or host whose log grew.
    pub owner: LogOwner,
}

/// Event `j`'s case of `evidence_held` over `slots`. An upload uses the staging slot `kk` from the
/// top, where `kk` counts its device's uploads before it. That is the slot of its fill, and the
/// upload and its fill both hold the slot's evidence. A host unit fills the slot `kk` from the top,
/// at the range that it names, and holds the slot's evidence. A readback uses the outbox `kk` from
/// the top, at the range that it names, and holds the `Done` of the outbox's last read.
pub closed spec fn event_holds_evidence<B: Backend>(
    slots: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    held: Seq<HeldSets>,
    j: int,
) -> bool {
    match ws[j].work {
        Doing::Upload { fill, .. } => ws[j].owner matches LogOwner::Device(d) && d < slots.len()
            && {
            let st = slots[d as int].stage@;
            let kk = transfers_on_device_before(ws, d, j, true) as int;
            &&& kk < st.len()
            &&& (ws[fill as int].work matches Doing::Host { dst: slot, .. } && B::slot(
                &st[st.len() - 1 - kk].slot,
            ).range == slot)
            &&& st[st.len() - 1 - kk].last@ is Some ==> held[j].1.len() >= 1 && held[j].1.last()
                == last_sets::<B>(st[st.len() - 1 - kk].last@).last() && (0 <= fill < held.len()
                ==> holds_last::<B>(held[fill as int].1, st[st.len() - 1 - kk].last@))
        },
        Doing::Read { dst, .. } => ws[j].owner matches LogOwner::Device(d) && d < slots.len() && {
            let rs = slots[d as int].reads@;
            let kk = transfers_on_device_before(ws, d, j, false) as int;
            &&& kk < rs.len()
            &&& B::slot(&rs[rs.len() - 1 - kk].slot).range == dst
            &&& (rs[rs.len() - 1 - kk].last@ is Some ==> held[j].1.len() >= 1 && held[j].1.last()
                == box_sets(rs[rs.len() - 1 - kk].last@).last())
        },
        Doing::Host { dev, dst, .. } => dev < slots.len() && {
            let st = slots[dev as int].stage@;
            let kk = transfers_on_device_before(ws, dev, j, true) as int;
            &&& kk < st.len() && B::slot(&st[st.len() - 1 - kk].slot).range == dst
            &&& holds_last::<B>(held[j].1, st[st.len() - 1 - kk].last@)
        },
        _ => true,
    }
}

/// The indices of the launches among the first `n` events that are the last event on their device
/// (their `lasts` tickets' events, in order).
pub closed spec fn last_launches(ws: Seq<EventWork>, n: int) -> Seq<nat>
    decreases n,
{
    if n <= 0 || n > ws.len() {
        Seq::empty()
    } else if ws[n - 1].work is Launch && last_on_owner(ws, n - 1) {
        last_launches(ws, n - 1).push((n - 1) as nat)
    } else {
        last_launches(ws, n - 1)
    }
}

/// Each of the three index lists over the first `n` events holds `i` if event `i` is of the list's
/// kind.
pub(super) proof fn lemma_lists_hold(ws: Seq<EventWork>, n: int, i: int)
    requires
        0 <= i < n <= ws.len(),
    ensures
        (ws[i].work is Launch && last_on_owner(ws, i)) ==> exists|j: int|
            0 <= j < last_launches(ws, n).len() && #[trigger] last_launches(ws, n)[j] == i,
        (ws[i].work is Upload) ==> exists|j: int|
            0 <= j < upload_events(ws, n).len() && #[trigger] upload_events(ws, n)[j] == i,
        ws[i].work is Read ==> exists|j: int|
            0 <= j < read_events(ws, n).len() && #[trigger] read_events(ws, n)[j] == i,
    decreases n,
{
    if n - 1 > i {
        lemma_lists_hold(ws, n - 1, i);
        if ws[i].work is Launch && last_on_owner(ws, i) {
            let j = choose|j: int|
                0 <= j < last_launches(ws, n - 1).len() && #[trigger] last_launches(ws, n - 1)[j]
                    == i;
            assert(last_launches(ws, n)[j] == i);
        }
        if ws[i].work is Upload {
            let j = choose|j: int|
                0 <= j < upload_events(ws, n - 1).len() && #[trigger] upload_events(ws, n - 1)[j]
                    == i;
            assert(upload_events(ws, n)[j] == i);
        }
        if ws[i].work is Read {
            let j = choose|j: int|
                0 <= j < read_events(ws, n - 1).len() && #[trigger] read_events(ws, n - 1)[j] == i;
            assert(read_events(ws, n)[j] == i);
        }
    } else {
        assert(n - 1 == i);
        if ws[i].work is Launch && last_on_owner(ws, i) {
            assert(last_launches(ws, n)[last_launches(ws, n).len() - 1] == i);
        }
        if ws[i].work is Upload {
            assert(upload_events(ws, n)[upload_events(ws, n).len() - 1] == i);
        }
        if ws[i].work is Read {
            assert(read_events(ws, n)[read_events(ws, n).len() - 1] == i);
        }
    }
}

/// Every entry of the three index lists is below `n`, and of its kind.
pub(super) proof fn lemma_lists_kinds(ws: Seq<EventWork>, n: int)
    requires
        0 <= n <= ws.len(),
    ensures
        forall|j: int|
            0 <= j < last_launches(ws, n).len() ==> last_launches(ws, n)[j] < n && (
            #[trigger] ws[last_launches(ws, n)[j] as int]).work is Launch && last_on_owner(
                ws,
                last_launches(ws, n)[j] as int,
            ),
        forall|j: int|
            0 <= j < upload_events(ws, n).len() ==> upload_events(ws, n)[j] < n && ((
            #[trigger] ws[upload_events(ws, n)[j] as int]).work is Upload),
        forall|j: int|
            0 <= j < read_events(ws, n).len() ==> read_events(ws, n)[j] < n && (
            #[trigger] ws[read_events(ws, n)[j] as int]).work is Read,
    decreases n,
{
    if n > 0 {
        lemma_lists_kinds(ws, n - 1);
    }
}

/// One more held set keeps what a replay's entry says, which reads the earlier held sets only.
pub(super) proof fn lemma_replay_says_push(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    i: int,
    dev: DeviceId,
    s: Submission,
    caps: IMap<nat, RecordedGraph>,
    held: Seq<HeldSets>,
    h: HeldSets,
)
    requires
        replay_covers_event(rec, i, dev, s, caps, held),
    ensures
        replay_covers_event(rec, i, dev, s, caps, held.push(h)),
{
    let fr = replayed::lemma_replay_run(rec, i, dev, s, caps, held);
    assert(replay_of(rec, fr, s, caps, held.push(h))) by {
        reveal(replay_of);
        assert forall|q: int| fr.0 <= q < fr.0 + fr.1.len() implies #[trigger] held.push(h)[q]
            == held.push(h)[fr.0] by {
            assert(held.push(h)[q] == held[q]);
            assert(held.push(h)[fr.0] == held[fr.0]);
        }
    }
    assert(run_of_record(rec, fr.0, fr.1, dev));
    reveal(replay_covers_event);
}

/// What `placed_ok` gives of every earlier place, in the form that the push lemmas read: it names a
/// device or host of the later state, the event's, and lies below the length of the log there.
pub(super) proof fn lemma_placed_facts<B: Backend>(
    s: (Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    n: int,
)
    requires
        placed_ok(s, k, ws, placed, n),
    ensures
        placed.len() == n,
        forall|j: int|
            0 <= j < placed.len() ==> owner_in(s.1, (#[trigger] placed[j]).0) && placed[j].0
                == ws[j].owner && placed[j].1 < log_of(s.1, placed[j].0).len(),
{
    assert forall|j: int| 0 <= j < placed.len() implies owner_in(s.1, (#[trigger] placed[j]).0)
        && placed[j].0 == ws[j].owner && placed[j].1 < log_of(s.1, placed[j].0).len() by {
        assert(placed[j] == placed[j]);
    }
}

/// `step_frame` for one event of the loop: the places so far are right at `sa` (from `placed_ok`),
/// the event's device or host is one of the state, they all stay the same, and the event stepped
/// its log from `sa` to `sb`.
pub(super) proof fn lemma_step_frame_of<B: Backend>(
    s: (Sides<B>, Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    i: int,
)
    requires
        placed_ok((s.0, s.1), k, ws, placed, i),
        0 <= i < ws.len(),
        owner_in(s.1, ws[i].owner),
        same_owners(s.1, s.2),
        stepped(s.1, s.2, occurrence(k, ws[i]), ws[i].owner),
    ensures
        step_frame((s.1, s.2), ws, placed),
{
    lemma_placed_facts((s.0, s.1), k, ws, placed, i);
    let owner = ws[i].owner;
    assert forall|r: LogOwner| owner_in(s.1, r) && r != owner implies #[trigger] log_of(s.2, r)
        == log_of(s.1, r) by {
        lemma_stepped_other(s.1, s.2, occurrence(k, ws[i]), owner, r);
    }
}

/// The tickets that a record holds after its first `n` events: each list's events are exactly those
/// of its kind (the last launches of a device, the uploads, the readbacks), each ticket names its
/// entry, and each last ticket is of its event's device.
#[verifier::opaque]
pub closed spec fn tickets_so_far<B: Backend>(
    s: Sides<B>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    out: InvocationTickets<B>,
    n: int,
) -> bool {
    let ats = out.ticket_events@;
    &&& ats.0 == last_launches(ws, n) && ats.1 == upload_events(ws, n) && ats.2 == read_events(
        ws,
        n,
    )
    &&& out.lasts@.len() == ats.0.len()
    &&& forall|j: int|
        0 <= j < out.lasts@.len() ==> ws[ats.0[j] as int].owner == LogOwner::Device(
            #[trigger] out.lasts@[j].0,
        )
    &&& tickets_named(s, ws, placed, out.lasts@.map_values(|p: (usize, B::Ticket)| p.1), ats.0)
    &&& tickets_named(s, ws, placed, out.uploads@, ats.1)
    &&& tickets_named(s, ws, placed, out.reads@, ats.2)
}

/// Named tickets stay named over one more event, with that event's ticket added if it has one:
/// first the old tickets, then the new one.
pub(super) proof fn lemma_named_step<B: Backend>(
    s: (Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    t: (Seq<B::Ticket>, Seq<B::Ticket>),
    a: (Seq<nat>, Seq<nat>),
    pushed: bool,
)
    requires
        step_frame(s, ws, placed),
        tickets_named(s.0, ws, placed, t.0, a.0),
        pushed ==> t.1 == t.0.push(t.1.last()) && a.1 == a.0.push(placed.len() as nat)
            && ws[placed.len() as int].owner is Device && tokens(&t.1.last()) == entry_tokens(
            s.0.sid(),
            s.0.devices()[ws[placed.len() as int].owner->Device_0 as int].view().device,
            log_of(s.1, ws[placed.len() as int].owner).last(),
        ) && B::ticket_on(&t.1.last()) == (
            s.0.sid(),
            s.0.devices()[ws[placed.len() as int].owner->Device_0 as int].view().device,
            s.0.devices()[ws[placed.len() as int].owner->Device_0 as int].view().number,
        ),
        !pushed ==> t.1 == t.0 && a.1 == a.0,
    ensures
        tickets_named(
            s.1,
            ws,
            placed.push(
                (ws[placed.len() as int].owner, log_of(s.0, ws[placed.len() as int].owner).len()),
            ),
            t.1,
            a.1,
        ),
{
    let n = placed.len() as int;
    let owner = ws[n].owner;
    let p2 = placed.push((owner, log_of(s.0, owner).len()));
    lemma_tickets_frame(s, ws, placed, t.0, a.0);
    if pushed {
        reveal(same_handle);
        let d = owner->Device_0 as int;
        assert(same_handle(s.0.devices()[d].view(), s.1.devices()[d].view()));
        assert(p2[n].1 == log_of(s.0, owner).len());
        assert(log_of(s.1, owner)[p2[n].1 as int] == log_of(s.1, owner).last());
        lemma_tickets_one(s.1, ws, p2, t.0, a.0, t.1.last(), n as nat);
        assert(t.0.push(t.1.last()) == t.1);
    }
}

/// Device `d`'s slots after the first `i` events, against the ones that the record was given: one
/// staging slot fewer for each upload on `d` and one outbox fewer for each readback on `d`. The
/// outboxes left are as they were, and the staging slots left have their ranges and their evidence
/// (a host unit that refills one changes only the bytes).
#[verifier::opaque]
pub closed spec fn slot_so_far<B: Backend>(
    s0: TransferSlots<B>,
    s: TransferSlots<B>,
    ws: Seq<EventWork>,
    d: usize,
    i: int,
) -> bool {
    let (st0, st) = (s0.stage@, s.stage@);
    &&& st.len() + transfers_on_device_before(ws, d, i, true) == st0.len()
    &&& s.reads@.len() + transfers_on_device_before(ws, d, i, false) == s0.reads@.len()
    &&& s.reads@ == s0.reads@.take(s.reads@.len() as int)
    &&& forall|j: int|
        0 <= j < st.len() ==> (#[trigger] st[j]).last == st0[j].last && B::slot(&st[j].slot).range
            == B::slot(&st0[j].slot).range
}

/// Every device's slots after the first `i` events, against the ones the record was given
/// (`slot_so_far`).
#[verifier::opaque]
pub closed spec fn slots_so_far<B: Backend>(
    sl0: Seq<TransferSlots<B>>,
    sl: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    i: int,
) -> bool {
    &&& sl.len() == sl0.len()
    &&& forall|d: usize|
        d < sl.len() ==> #[trigger] slot_so_far(sl0[d as int], sl[d as int], ws, d, i)
}

/// No host unit for device `d` and no upload on `d` lies strictly between events `f` and `i`.
pub closed spec fn no_fill_since(ws: Seq<EventWork>, f: int, i: int, d: usize) -> bool {
    forall|j: int|
        f < j < i ==> !(#[trigger] ws[j].work matches Doing::Host { dev, .. } && dev == d) && !(
        ws[j].owner == LogOwner::Device(d) && ws[j].work is Upload)
}

/// Host unit `f` left its slot on top of its device's staging slots: at its range, holding the
/// bytes it left, and its call held that slot's evidence.
pub closed spec fn pending_at<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    left: SlotBytesLeft,
    held: Seq<HeldSets>,
    f: int,
) -> bool {
    let d = ws[f].work->Host_dev as int;
    let top = sl[d].stage@.last();
    &&& d < sl.len() && sl[d].stage@.len() > 0
    &&& B::slot(&top.slot).range == ws[f].work->Host_dst && B::slot(&top.slot).bytes == left.get(f)
    &&& holds_last::<B>(held[f].1, top.last@)
}

/// Each host unit among the first `i` events with no later fill or upload of its device is pending
/// (`pending_at`).
#[verifier::opaque]
pub closed spec fn fills_pending<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    left: SlotBytesLeft,
    held: Seq<HeldSets>,
    i: int,
) -> bool {
    forall|f: int|
        0 <= f < i && ws[f].work is Host && no_fill_since(ws, f, i, ws[f].work->Host_dev)
            ==> #[trigger] pending_at(sl, ws, left, held, f)
}

/// The `Done` of host unit `j`'s entry, at its place in the logs of `s`.
pub closed spec fn host_done_of<B: Backend>(
    s: Sides<B>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    j: int,
) -> ISet<Know> {
    entry_dones(s.sid(), owner_id(s, ws[j].owner), log_of(s, ws[j].owner)[placed[j].1 as int])
}

/// Where token set `x` held by event `i` came from: (a) the `Done` the record was given
/// (`seen_in`); (b) the evidence of one of the given staging slots; (c) the evidence of one of the
/// given outboxes; (d) the `Done` of a host unit of this record placed before `i`; (e) for a copy
/// into a kept slot or out of one, the evidence of one of the given kept slots.
pub closed spec fn set_from<B: Backend>(
    sl0: Seq<TransferSlots<B>>,
    seen_in: Option<SeenEnd>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    s: Sides<B>,
    i: int,
    x: ISet<Know>,
) -> bool {
    ||| (seen_in matches Some(dd) && x == dd.tokens())
    ||| exists|d: int, jj: int|
        #![trigger sl0[d].stage@[jj]]
        0 <= d < sl0.len() && 0 <= jj < sl0[d].stage@.len() && (
        sl0[d].stage@[jj].last@ matches Some(c) && x == c.done().tokens())
    ||| exists|d: int, jj: int|
        #![trigger sl0[d].reads@[jj]]
        0 <= d < sl0.len() && 0 <= jj < sl0[d].reads@.len() && (
        sl0[d].reads@[jj].last@ matches Some(dd) && x == dd.tokens())
    ||| exists|j: int|
        #![trigger host_done_of(s, ws, placed, j)]
        0 <= j < i && j < placed.len() && ws[j].work is Host && x == host_done_of(s, ws, placed, j)
    ||| is_host_cache_copy(ws[i].work) && exists|d: int, jj: int|
        #![trigger sl0[d].kept@[jj]]
        0 <= d < sl0.len() && 0 <= jj < sl0[d].kept@.len() && kept_sets(sl0[d].kept@[jj]).contains(
            x,
        )
}

/// **The entry of event `i` stands after the end that the record was given**: up to and with the
/// record's first host unit, each call held that end before anything else. From there on it holds
/// the unit's own (`host_done_held`), and the unit held the given one.
#[verifier::opaque]
pub closed spec fn given_first(
    seen_in: Option<SeenEnd>,
    ws: Seq<EventWork>,
    h: HeldSets,
    i: int,
) -> bool {
    (forall|j: int| 0 <= j < i ==> !((#[trigger] ws[j]).work is Host)) ==> (seen_in matches Some(dd)
        ==> h.1.len() > 0 && h.1[0] == dd.tokens())
}

/// Up to and with the record's first host unit, an event finds the given end where the loop keeps
/// the latest one.
pub(super) proof fn lemma_given_first<B: Backend>(
    seen_in: Option<SeenEnd>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    s: Sides<B>,
    seen: Option<SeenEnd>,
    at: (HeldSets, int),
)
    requires
        latest_end_origin(seen_in, ws, placed, s, placed.len() as int, seen),
        placed.len() <= at.1,
        seen_sets(seen).len() <= at.0.1.len(),
        seen is Some ==> at.0.1[0] == seen_sets(seen)[0],
    ensures
        given_first(seen_in, ws, at.0, at.1),
{
    reveal(given_first);
    if seen != seen_in {
        let j = choose|j: int|
            #![trigger host_done_of(s, ws, placed, j)]
            0 <= j < placed.len() && ws[j].work is Host && seen->0.tokens() == host_done_of(
                s,
                ws,
                placed,
                j,
            );
        assert(ws[j].work is Host);
    }
}

/// Refused by name: a call that held no end at all, in a record that was given one, with no host
/// unit before it.
proof fn control_given_end_not_held(
    seen_in: Option<SeenEnd>,
    ws: Seq<EventWork>,
    h: HeldSets,
    i: int,
)
    requires
        seen_in is Some && h.1.len() == 0,
        forall|j: int| 0 <= j < i ==> !((#[trigger] ws[j]).work is Host),
    ensures
        !given_first(seen_in, ws, h, i),
{
    reveal(given_first);
}

/// Event `i`'s held sets: no ticket's, the given end first where no host unit came before
/// (`given_first`), and each `Done` set from one of `set_from`'s sources.
pub closed spec fn held_from_at<B: Backend>(
    sl0: Seq<TransferSlots<B>>,
    seen_in: Option<SeenEnd>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    held: Seq<HeldSets>,
    s: Sides<B>,
    i: int,
) -> bool {
    &&& held[i].0.len() == 0 && given_first(seen_in, ws, held[i], i)
    &&& forall|t: int|
        0 <= t < held[i].1.len() ==> #[trigger] set_from(
            sl0,
            seen_in,
            ws,
            placed,
            s,
            i,
            held[i].1[t],
        )
}

/// **Where each held set came from**: no event's call held a ticket's token set, and each `Done`
/// set that it held has one of the sources that `set_from` names: the end that the record was
/// given, the evidence of a given staging slot or outbox, the `Done` of a host unit of this record
/// placed before the event, or, for a copy of a kept slot, that slot's evidence.
pub closed spec fn held_tokens_have_origin<B: Backend>(
    sl0: Seq<TransferSlots<B>>,
    seen_in: Option<SeenEnd>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    held: Seq<HeldSets>,
    s: Sides<B>,
) -> bool {
    forall|i: int|
        0 <= i < held.len() ==> #[trigger] held_from_at(sl0, seen_in, ws, placed, held, s, i)
}

/// The latest host `Done` after `n` events is the given one, or the `Done` of a host unit placed
/// among them.
pub closed spec fn latest_end_origin<B: Backend>(
    seen_in: Option<SeenEnd>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    s: Sides<B>,
    n: int,
    seen: Option<SeenEnd>,
) -> bool {
    ||| seen == seen_in
    ||| (seen matches Some(dn) && exists|j: int|
        #![trigger host_done_of(s, ws, placed, j)]
        0 <= j < n && j < placed.len() && ws[j].work is Host && dn.tokens() == host_done_of(
            s,
            ws,
            placed,
            j,
        ))
}

/// An event that grows one log by one entry keeps the `Done` of a host unit at its place.
pub(super) proof fn lemma_host_done_kept<B: Backend>(
    s: (Sides<B>, Sides<B>),
    at: EventRef,
    owner: LogOwner,
    ws: Seq<EventWork>,
    placed: (Seq<(LogOwner, nat)>, Seq<(LogOwner, nat)>),
    j: int,
)
    requires
        same_owners(s.0, s.1),
        stepped(s.0, s.1, at, owner),
        0 <= j < placed.0.len() && placed.0.len() <= placed.1.len() && placed.1[j] == placed.0[j],
        owner_in(s.0, placed.0[j].0) && placed.0[j].0 == ws[j].owner && placed.0[j].1 < log_of(
            s.0,
            placed.0[j].0,
        ).len(),
    ensures
        host_done_of(s.1, ws, placed.1, j) == host_done_of(s.0, ws, placed.0, j),
{
    let r = ws[j].owner;
    lemma_owner_id_same(s.0, s.1, r);
    if r != owner {
        lemma_stepped_other(s.0, s.1, at, owner, r);
    } else {
        assert(log_of(s.1, r)[placed.0[j].1 as int] == log_of(s.0, r)[placed.0[j].1 as int]);
    }
}

/// A source stays a source over one more event: later events and places, the logs grown by one
/// entry.
pub(super) proof fn lemma_set_from_kept<B: Backend>(
    sl0: Seq<TransferSlots<B>>,
    seen_in: Option<SeenEnd>,
    ws: Seq<EventWork>,
    placed: (Seq<(LogOwner, nat)>, Seq<(LogOwner, nat)>),
    st: LogStep<B>,
    i: (int, int),
    x: ISet<Know>,
)
    requires
        set_from(sl0, seen_in, ws, placed.0, st.s.0, i.0, x),
        i.0 <= i.1 && (is_host_cache_copy(ws[i.0].work) ==> is_host_cache_copy(ws[i.1].work)),
        i.0 <= placed.0.len() <= placed.1.len(),
        forall|j: int| 0 <= j < placed.0.len() ==> #[trigger] placed.1[j] == placed.0[j],
        same_owners(st.s.0, st.s.1),
        stepped(st.s.0, st.s.1, st.at, st.owner),
        forall|j: int|
            0 <= j < placed.0.len() ==> owner_in(st.s.0, (#[trigger] placed.0[j]).0)
                && placed.0[j].0 == ws[j].owner && placed.0[j].1 < log_of(
                st.s.0,
                placed.0[j].0,
            ).len(),
    ensures
        set_from(sl0, seen_in, ws, placed.1, st.s.1, i.1, x),
{
    if exists|j: int|
        #![trigger host_done_of(st.s.0, ws, placed.0, j)]
        0 <= j < i.0 && j < placed.0.len() && ws[j].work is Host && x == host_done_of(
            st.s.0,
            ws,
            placed.0,
            j,
        ) {
        let j = choose|j: int|
            #![trigger host_done_of(st.s.0, ws, placed.0, j)]
            0 <= j < i.0 && j < placed.0.len() && ws[j].work is Host && x == host_done_of(
                st.s.0,
                ws,
                placed.0,
                j,
            );
        assert(placed.1[j] == placed.0[j] && owner_in(st.s.0, placed.0[j].0));
        lemma_host_done_kept(st.s, st.at, st.owner, ws, placed, j);
    }
}

/// The `Done` the loop holds is a source of every later event (the given one, or a placed host
/// unit's).
pub(super) proof fn lemma_seen_source<B: Backend>(
    sl0: Seq<TransferSlots<B>>,
    seen_in: Option<SeenEnd>,
    ws: Seq<EventWork>,
    placed: (Seq<(LogOwner, nat)>, Seq<(LogOwner, nat)>),
    st: LogStep<B>,
    i: int,
    dn: SeenEnd,
)
    requires
        latest_end_origin(seen_in, ws, placed.0, st.s.0, i, Some(dn)),
        i == placed.0.len() && placed.0.len() <= placed.1.len(),
        forall|j: int| 0 <= j < placed.0.len() ==> #[trigger] placed.1[j] == placed.0[j],
        same_owners(st.s.0, st.s.1),
        stepped(st.s.0, st.s.1, st.at, st.owner),
        forall|j: int|
            0 <= j < placed.0.len() ==> owner_in(st.s.0, (#[trigger] placed.0[j]).0)
                && placed.0[j].0 == ws[j].owner && placed.0[j].1 < log_of(
                st.s.0,
                placed.0[j].0,
            ).len(),
    ensures
        set_from(sl0, seen_in, ws, placed.1, st.s.1, i, dn.tokens()),
        latest_end_origin(seen_in, ws, placed.1, st.s.1, i, Some(dn)),
{
    if Some(dn) != seen_in {
        let j = choose|j: int|
            #![trigger host_done_of(st.s.0, ws, placed.0, j)]
            0 <= j < i && j < placed.0.len() && ws[j].work is Host && dn.tokens() == host_done_of(
                st.s.0,
                ws,
                placed.0,
                j,
            );
        assert(placed.1[j] == placed.0[j] && owner_in(st.s.0, placed.0[j].0));
        lemma_host_done_kept(st.s, st.at, st.owner, ws, placed, j);
    }
}

/// **Where the held sets came from, after one event**: the old ones keep their sources; the new
/// event's come from the `Done` the loop held and its slot's evidence (a given slot, by
/// `slots_so_far`); a host unit's `Done` is the next one held.
pub(super) proof fn lemma_held_from_step<B: Backend>(
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    seen_in: Option<SeenEnd>,
    ws: Seq<EventWork>,
    k: nat,
    placed: Seq<(LogOwner, nat)>,
    e: EventHeld,
    s: (Sides<B>, Sides<B>),
)
    requires
        placed.len() < ws.len(),
        held_tokens_have_origin(sl.0, seen_in, ws, placed, e.held.0, s.0),
        latest_end_origin(seen_in, ws, placed, s.0, placed.len() as int, e.seen.0),
        e.held.0.len() == placed.len() && e.held.1 == e.held.0.push(e.h) && e.h.0.len() == 0,
        same_owners(s.0, s.1),
        stepped(s.0, s.1, occurrence(k, ws[placed.len() as int]), ws[placed.len() as int].owner),
        forall|j: int|
            0 <= j < placed.len() ==> owner_in(s.0, (#[trigger] placed[j]).0) && placed[j].0
                == ws[j].owner && placed[j].1 < log_of(s.0, placed[j].0).len(),
        slots_so_far(sl.0, sl.1, ws, placed.len() as int),
        ws[placed.len() as int].work is Host ==> slots_so_far(
            sl.0,
            sl.2,
            ws,
            placed.len() as int + 1,
        ),
        ws[placed.len() as int].work is Host ==> ({
            let dev = ws[placed.len() as int].work->Host_dev as int;
            &&& ws[placed.len() as int].owner is Host && dev < sl.2.len() && sl.2[dev].stage@.len()
                > 0
            &&& e.h.1 == fill_sets::<B>(e.seen.0, sl.2[dev].stage@.last().last@)
            &&& e.seen.1 matches Some(dn) && dn.tokens() == entry_dones(
                s.1.sid(),
                owner_id(s.1, ws[placed.len() as int].owner),
                log_of(s.1, ws[placed.len() as int].owner).last(),
            )
        }),
        !(ws[placed.len() as int].work is Host) ==> ({
            let d = ws[placed.len() as int].owner->Device_0 as int;
            &&& ws[placed.len() as int].owner is Device && d < sl.1.len() && e.seen.1 == e.seen.0
            &&& e.h.1 == entry_sets::<B>(e.seen.0, ws[placed.len() as int].work, sl.1[d])
            &&& ws[placed.len() as int].work is Read ==> sl.1[d].reads@.len() > 0
            &&& ws[placed.len() as int].work is Upload ==> sl.1[d].stage@.len() > 0
            &&& is_host_cache_copy(ws[placed.len() as int].work) ==> sl.1[d].kept@.len() > 0
        }),
        kept_slots::kept_below((sl.0, sl.1)),
    ensures
        held_tokens_have_origin(
            sl.0,
            seen_in,
            ws,
            placed.push(
                (ws[placed.len() as int].owner, log_of(s.0, ws[placed.len() as int].owner).len()),
            ),
            e.held.1,
            s.1,
        ),
        latest_end_origin(
            seen_in,
            ws,
            placed.push(
                (ws[placed.len() as int].owner, log_of(s.0, ws[placed.len() as int].owner).len()),
            ),
            s.1,
            placed.len() as int + 1,
            e.seen.1,
        ),
{
    reveal(slots_so_far);
    reveal(slot_so_far);
    let i = placed.len() as int;
    let w = ws[i];
    let st = LogStep { s, at: occurrence(k, w), owner: w.owner };
    let x = (w.owner, log_of(s.0, w.owner).len());
    let p2 = placed.push(x);
    assert forall|j: int| 0 <= j < placed.len() implies #[trigger] p2[j] == placed[j] by {}
    // The old events.
    assert forall|i2: int| 0 <= i2 < e.held.1.len() implies #[trigger] held_from_at(
        sl.0,
        seen_in,
        ws,
        p2,
        e.held.1,
        s.1,
        i2,
    ) by {
        if i2 < i {
            assert(held_from_at(sl.0, seen_in, ws, placed, e.held.0, s.0, i2));
            assert(e.held.1[i2] == e.held.0[i2]);
            assert forall|t: int| 0 <= t < e.held.1[i2].1.len() implies #[trigger] set_from(
                sl.0,
                seen_in,
                ws,
                p2,
                s.1,
                i2,
                e.held.1[i2].1[t],
            ) by {
                assert(set_from(sl.0, seen_in, ws, placed, s.0, i2, e.held.0[i2].1[t]));
                lemma_set_from_kept(
                    sl.0,
                    seen_in,
                    ws,
                    (placed, p2),
                    st,
                    (i2, i2),
                    e.held.0[i2].1[t],
                );
            }
        } else {
            assert(i2 == i && e.held.1[i] == e.h);
            lemma_given_first(seen_in, ws, placed, s.0, e.seen.0, (e.h, i));
            assert forall|t: int| 0 <= t < e.h.1.len() implies #[trigger] set_from(
                sl.0,
                seen_in,
                ws,
                p2,
                s.1,
                i,
                e.h.1[t],
            ) by {
                if w.work is Host {
                    let dev = w.work->Host_dev;
                    let st2 = sl.2[dev as int].stage@;
                    let n2 = st2.len() - 1;
                    let ss = seen_sets(e.seen.0);
                    if t < ss.len() {
                        let dn = e.seen.0->Some_0;
                        assert(e.h.1[t] == dn.tokens());
                        lemma_seen_source(sl.0, seen_in, ws, (placed, p2), st, i, dn);
                    } else {
                        assert(e.h.1[t] == last_sets::<B>(st2.last().last@)[t - ss.len()]);
                    }
                    assert(slot_so_far(sl.0[dev as int], sl.2[dev as int], ws, dev, i + 1));
                    assert(st2[n2] == st2.last());
                    assert(st2[n2].last == sl.0[dev as int].stage@[n2].last);
                    assert(sl.0[dev as int].stage@[n2] == sl.0[dev as int].stage@[n2]);
                } else {
                    let d = w.owner->Device_0;
                    let x1 = sl.1[d as int];
                    let ss = seen_sets(e.seen.0);
                    if t < ss.len() {
                        let dn = e.seen.0->Some_0;
                        assert(e.h.1[t] == dn.tokens());
                        lemma_seen_source(sl.0, seen_in, ws, (placed, p2), st, i, dn);
                    } else if w.work is Upload {
                        let st1 = x1.stage@;
                        let n1 = st1.len() - 1;
                        assert(slot_so_far(sl.0[d as int], x1, ws, d, i));
                        assert(st1[n1] == st1.last());
                        assert(st1[n1].last == sl.0[d as int].stage@[n1].last);
                        assert(e.h.1[t] == last_sets::<B>(st1.last().last@)[t - ss.len()]);
                        assert(sl.0[d as int].stage@[n1] == sl.0[d as int].stage@[n1]);
                    } else if is_host_cache_copy(w.work) {
                        let ks1 = x1.kept@;
                        let n1 = ks1.len() - 1;
                        assert(ks1[n1] == sl.0[d as int].kept@[n1]);
                        assert(e.h.1[t] == kept_sets(ks1.last())[t - ss.len()]);
                        assert(kept_sets(sl.0[d as int].kept@[n1]).contains(e.h.1[t]));
                    } else {
                        let rs1 = x1.reads@;
                        let n1 = rs1.len() - 1;
                        assert(slot_so_far(sl.0[d as int], x1, ws, d, i));
                        assert(rs1[n1] == rs1.last());
                        assert(rs1[n1] == sl.0[d as int].reads@.take(rs1.len() as int)[n1]);
                        assert(e.h.1[t] == box_sets(rs1.last().last@)[t - ss.len()]);
                        assert(sl.0[d as int].reads@[n1] == sl.0[d as int].reads@[n1]);
                    }
                }
            }
        }
    }
    // The latest `Done`.
    if w.work is Host {
        let dn = e.seen.1->Some_0;
        assert(log_of(s.1, w.owner) == log_of(s.0, w.owner).push(log_of(s.1, w.owner).last()));
        assert(p2[i] == x);
        assert(host_done_of(s.1, ws, p2, i) == dn.tokens());
    } else if e.seen.0 != seen_in {
        lemma_seen_source(sl.0, seen_in, ws, (placed, p2), st, i, e.seen.0->Some_0);
    }
}

/// Among the first `n` events, the entry of each that is no launch is an `Op` of its own occurrence
/// (a launch may lie in a replay's entry).
pub closed spec fn ops_at<B: Backend>(
    s: Sides<B>,
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    n: int,
) -> bool {
    forall|i: int|
        0 <= i < n && !(ws[i].work is Launch) ==> log_of(
            s,
            (#[trigger] placed[i]).0,
        )[placed[i].1 as int] is Op && log_of(s, placed[i].0)[placed[i].1 as int]->Op_at
            == occurrence(k, ws[i])
}

/// If every log of `s0` held only occurrences before record `k + 1`'s start, every log of `s` does.
#[verifier::opaque]
pub closed spec fn next_kept<B: Backend>(s0: Sides<B>, s: Sides<B>, k: nat) -> bool {
    all_before(s0, record_start(k + 1)) ==> all_before(s, record_start(k + 1))
}

/// **The tickets' slots after one event**: an old ticket's slot still fits (same handles); a new
/// upload ticket holds the top staging slot, its fill's (`staged_for` gives device, host, length
/// and session); a new readback ticket holds the top outbox at the event's range
/// (`outboxes_fit_handle` gives the reading host).
pub(super) proof fn lemma_tickets_slots_step<B: Backend>(
    s: (Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    i: int,
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    r: Result<(), InvocationRefused>,
)
    requires
        0 <= i < ws.len(),
        r is Ok,
        tickets_slots::<B>(s.0, k, ws, c.0.out.uploads@, c.0.out.reads@, c.0.out.ticket_events@),
        same_owners(s.0, s.1),
        slots_fit::<B>(sl.0, s.0),
        slots_step::<B>(sl.0, sl.1, ws[i]),
        !(ws[i].work is Host) ==> ws[i].owner is Device && ws[i].owner->Device_0 < sl.0.len(),
        ws[i].work is Host ==> c.1.out.uploads@ == c.0.out.uploads@ && c.1.out.reads@
            == c.0.out.reads@ && c.1.out.ticket_events@ == c.0.out.ticket_events@,
        !(ws[i].work is Host) ==> ws[i].owner is Device && device_tickets::<B>(
            s,
            (k, ws),
            (i, ws[i].owner->Device_0, last_on_owner(ws, i)),
            sl.0,
            c,
            r,
        ),
        ws[i].work is Upload ==> ({
            let d = ws[i].owner->Device_0 as int;
            &&& d < sl.0.len() && sl.0[d].stage@.len() > 0
            &&& B::slot(&sl.0[d].stage@.last().slot).range
                == ws[ws[i].work->Upload_fill as int].work->Host_dst
            &&& ws[ws[i].work->Upload_fill as int].work is Host
        }),
    ensures
        tickets_slots::<B>(s.1, k, ws, c.1.out.uploads@, c.1.out.reads@, c.1.out.ticket_events@),
{
    reveal(tickets_slots);
    reveal(device_tickets);
    reveal(slots_fit);
    reveal(same_handle);
    let (u0, u1) = (c.0.out.uploads@, c.1.out.uploads@);
    let (r0, r1) = (c.0.out.reads@, c.1.out.reads@);
    let (a0, a1) = (c.0.out.ticket_events@, c.1.out.ticket_events@);
    let w = ws[i];
    assert forall|d: int|
        0 <= d < s.0.devices().len() implies #[trigger] s.1.devices()[d].view().device
        == s.0.devices()[d].view().device && s.1.devices()[d].view().host
        == s.0.devices()[d].view().host && s.1.devices()[d].view().hosts
        == s.0.devices()[d].view().hosts && s.1.devices()[d].view().number
        == s.0.devices()[d].view().number by {
        assert(same_handle(s.0.devices()[d].view(), s.1.devices()[d].view()));
    }
    assert forall|j: int| #![trigger u1[j]] #![trigger a1.1[j]] 0 <= j < u1.len() implies {
        let e = a1.1[j] as int;
        match ws[e].work {
            Doing::Upload { dst, fill } => ws[e].owner matches LogOwner::Device(d) && d
                < s.1.devices().len() && (B::ticket_slot(&u1[j]) matches Some(v) && v.device
                == s.1.devices()[d as int].view().device && (
            ws[fill as int].work matches Doing::Host { dst: slot, .. } && v.range == slot)
                && v.range.device() == s.1.devices()[d as int].view().host && v.bytes.len()
                == v.range.len() && v.on == (
                s.1.sid(),
                s.1.devices()[d as int].view().device,
                s.1.devices()[d as int].view().number,
            )),
            _ => false,
        }
    } by {
        if j < u0.len() {
            assert(u1[j] == u0[j] && a1.1[j] == a0.1[j]);
            assert(a0.1[j] == a0.1[j]);
        } else {
            assert(!(w.work is Host) && (w.work is Upload));
            assert(a1.1[j] == i && u1[j] == u1.last());
            if w.work is Upload {
                let d = w.owner->Device_0 as int;
                let st = sl.0[d].stage@;
                let v = st.last();
                assert(staged_for::<B>(
                    st,
                    (s.0.devices()[d].view().device, s.0.devices()[d].view().number),
                    s.0.devices()[d].view().host,
                    s.0.sid(),
                ));
                assert(st[st.len() - 1] == v);
                assert(B::slot(&st[st.len() - 1].slot) == B::slot(&st[st.len() - 1].slot));
            }
        }
    }
    assert forall|j: int| #![trigger r1[j]] #![trigger a1.2[j]] 0 <= j < r1.len() implies {
        let e = a1.2[j] as int;
        ws[e].work matches Doing::Read { dst, .. } && ws[e].owner matches LogOwner::Device(d) && d
            < s.1.devices().len() && (B::ticket_slot(&r1[j]) matches Some(v) && v.device
            == s.1.devices()[d as int].view().device && v.range == dst
            && s.1.devices()[d as int].view().hosts.contains(v.range.device()) && v.on == (
            s.1.sid(),
            s.1.devices()[d as int].view().device,
            s.1.devices()[d as int].view().number,
        ) && v.holds == Some(occurrence(k, ws[e])) && !v.one_copy)
    } by {
        if j < r0.len() {
            assert(r1[j] == r0[j] && a1.2[j] == a0.2[j]);
            assert(a0.2[j] == a0.2[j]);
        } else {
            assert(!(w.work is Host) && w.work is Read);
            assert(a1.2[j] == i && r1[j] == r1.last());
            let d = w.owner->Device_0 as int;
            assert(slot_step::<B>(sl.0[d], sl.1[d], w, d));
            let rs = sl.0[d].reads@;
            assert(outboxes_fit_handle::<B>(
                rs,
                (s.0.devices()[d].view().device, s.0.devices()[d].view().number),
                s.0.devices()[d].view().hosts,
                s.0.sid(),
            ));
            assert(rs[rs.len() - 1] == rs.last());
            assert(B::slot(&rs[rs.len() - 1].slot) == B::slot(&rs[rs.len() - 1].slot));
        }
    }
}

/// Device `d`'s slots left: one staging slot fewer per upload of the record on `d`, one outbox
/// fewer per readback.
pub closed spec fn slots_used<B: Backend>(
    s0: TransferSlots<B>,
    s1: TransferSlots<B>,
    ws: Seq<EventWork>,
    d: usize,
) -> bool {
    &&& s1.stage@.len() + transfers_on_device_before(ws, d, ws.len() as int, true)
        == s0.stage@.len()
    &&& s1.reads@.len() + transfers_on_device_before(ws, d, ws.len() as int, false)
        == s0.reads@.len()
}

/// The staging slots left of `s1` against the given `s0`: no more of them, each at the given slot's
/// range with its evidence; the bytes may differ (a host unit whose slot no upload of the record
/// took refilled it).
pub closed spec fn staging_slots_preserved<B: Backend>(
    s0: TransferSlots<B>,
    s1: TransferSlots<B>,
) -> bool {
    &&& s1.stage@.len() <= s0.stage@.len()
    &&& forall|j: int|
        0 <= j < s1.stage@.len() ==> (#[trigger] s1.stage@[j]).last == s0.stage@[j].last && B::slot(
            &s1.stage@[j].slot,
        ).range == B::slot(&s0.stage@[j].slot).range
}

/// `host_units_ran_from` carried by the loop, hidden from `submit_record`'s own check (its body is
/// `host_units_ran_from`).
#[verifier::opaque]
pub closed spec fn opaque_ran_from<B: Backend>(
    s0: Sides<B>,
    s: Sides<B>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    left: SlotBytesLeft,
) -> bool {
    host_units_ran_from::<B>(s0, s, ws, placed, left)
}

/// `opaque_ran_from` before any event.
pub(super) proof fn lemma_ran_kept_start<B: Backend>(
    s: Sides<B>,
    ws: Seq<EventWork>,
    left: SlotBytesLeft,
)
    ensures
        opaque_ran_from(s, s, ws, Seq::<(LogOwner, nat)>::empty(), left),
{
    reveal(opaque_ran_from);
    lemma_ran_from_empty(s, ws, left);
}

/// What `opaque_ran_from` says.
pub(super) proof fn lemma_ran_kept_end<B: Backend>(
    s0: Sides<B>,
    s: Sides<B>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    left: SlotBytesLeft,
)
    requires
        opaque_ran_from(s0, s, ws, placed, left),
    ensures
        host_units_ran_from::<B>(s0, s, ws, placed, left),
{
    reveal(opaque_ran_from);
}

/// `opaque_ran_from` over a step that left every host as it was and placed nothing.
pub(super) proof fn lemma_ran_kept_hosts<B: Backend>(
    s: (Sides<B>, Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    left: SlotBytesLeft,
)
    requires
        opaque_ran_from(s.0, s.1, ws, placed, left),
        s.2.hosts() == s.1.hosts(),
    ensures
        opaque_ran_from(s.0, s.2, ws, placed, left),
{
    reveal(opaque_ran_from);
}

/// **What ran, after one event**: the list of a host unit's host gained the unit with the bytes
/// that it left (`host_event_carried`), and every other host's stayed; a device event left every
/// host as it was. So `opaque_ran_from` holds one place further.
pub(super) proof fn lemma_ran_kept_step<B: Backend, K: HostKernel<B>>(
    s: (Sides<B>, Sides<B>, Sides<B>),
    k: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    placed: Seq<(LogOwner, nat)>,
    b: Seq<u8>,
)
    requires
        placed.len() < rec.2.len(),
        opaque_ran_from(s.0, s.1, rec.2, placed, c.0.out.left@),
        c.0.out.left@.len() == placed.len(),
        s.1.inv(),
        c.1.out.left@ == c.0.out.left@.push(b),
        rec.2[placed.len() as int].work is Host ==> rec.2[placed.len() as int].owner is Host
            && rec.2[placed.len() as int].owner->Host_0 < s.1.hosts().len() && host_event_carried(
            (s.1, s.2),
            k,
            rec,
            (placed.len() as int, rec.2[placed.len() as int].owner->Host_0),
            sl,
            c,
        ) && s.2.hosts().len() == s.1.hosts().len() && forall|j2: int|
            0 <= j2 < s.1.hosts().len() && j2 != rec.2[placed.len() as int].owner->Host_0
                ==> #[trigger] s.2.hosts()[j2] == s.1.hosts()[j2],
        !(rec.2[placed.len() as int].work is Host) ==> s.2.hosts() == s.1.hosts(),
    ensures
        opaque_ran_from(
            s.0,
            s.2,
            rec.2,
            placed.push(
                (
                    rec.2[placed.len() as int].owner,
                    log_of(s.1, rec.2[placed.len() as int].owner).len(),
                ),
            ),
            c.1.out.left@,
        ),
{
    reveal(opaque_ran_from);
    let i = placed.len() as int;
    let ws = rec.2;
    let x = (ws[i].owner, log_of(s.1, ws[i].owner).len());
    let (l0, l1) = (c.0.out.left@, c.1.out.left@);
    if ws[i].work is Host {
        reveal(host_event_carried);
        let owner = ws[i].owner->Host_0;
        let dev = ws[i].work->Host_dev as int;
        let bytes = B::slot(&sl.1[dev].stage@.last().slot).bytes;
        l0.lemma_push(bytes);
        l0.lemma_push(b);
        assert(l0.push(bytes).get(i) == l0.push(b).get(i));
        s.1.lemma_ran_lens();
        assert(log_of(s.1, ws[i].owner) == s.1.hosts()[owner as int].log());
    }
    lemma_ran_from_step(s, ws, i, (placed, x), (l0, b));
}

/// What `submit_record`'s loop keeps after its first `i` events, from the slots that it was given
/// (`g.sl`) to the slots `sl` after them, with places `placed`: each placed event's entry says what
/// it holds, the latest host `Done` and every host unit's `Done` are held as `seen_latest` and
/// `host_done_held` say, and the tickets so far, the slots so far, the pending fills and the slots'
/// held evidence are right.
#[verifier::opaque]
pub closed spec fn loop_facts<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    out: InvocationTickets<B>,
    placed: Seq<(LogOwner, nat)>,
    i: int,
) -> bool {
    &&& entries_match_events(g.k, g.rec, s, placed, (out.held@, out.left@))
    &&& held_tokens_have_origin(g.sl, g.seen, g.rec.2, placed, out.held@, s)
    &&& latest_end_origin(g.seen, g.rec.2, placed, s, i, out.seen@)
    &&& ops_at(s, g.rec.0, g.rec.2, placed, i)
    &&& tickets_slots::<B>(s, g.rec.0, g.rec.2, out.uploads@, out.reads@, out.ticket_events@)
    &&& seen_latest(s, g.rec.2, placed, i, out.seen@)
    &&& host_done_held(s, g.rec.2, placed, out.held@)
    &&& tickets_so_far(s, g.rec.2, placed, out, i)
    &&& slots_so_far(g.sl, sl, g.rec.2, i)
    &&& fills_pending(sl, g.rec.2, out.left@, out.held@, i)
    &&& evidence_held(g.sl, g.rec.2, out.held@)
}

/// Slots that fit two states with the same devices and hosts have the same number of devices.
pub(super) proof fn lemma_slots_len_kept<B: Backend>(
    sl0: Seq<TransferSlots<B>>,
    sl1: Seq<TransferSlots<B>>,
    s0: Sides<B>,
    s1: Sides<B>,
)
    requires
        slots_fit::<B>(sl0, s0),
        slots_fit::<B>(sl1, s1),
        same_owners(s0, s1),
    ensures
        sl1.len() == sl0.len(),
{
    reveal(slots_fit);
}

/// The loop's facts before its first event.
pub(super) proof fn lemma_loop_start<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    out: InvocationTickets<B>,
)
    requires
        out.held@ == Seq::<HeldSets>::empty() && out.placed@ == Seq::<(LogOwner, nat)>::empty()
            && out.left@ == SlotBytesLeft::empty(),
        out.lasts@.len() == 0 && out.uploads@.len() == 0 && out.reads@.len() == 0,
        out.ticket_events@ == (Seq::<nat>::empty(), Seq::<nat>::empty(), Seq::<nat>::empty()),
    ensures
        loop_facts(SubmissionInputs { k, rec, sl, seen: out.seen@ }, s, sl, out, out.placed@, 0),
{
    reveal(loop_facts);
    reveal(tickets_so_far);
    SlotBytesLeft::lemma_empty();
    assert(out.lasts@.map_values(|p: (usize, B::Ticket)| p.1) =~= Seq::empty());
    assert(out.uploads@ =~= Seq::empty());
    assert(out.reads@ =~= Seq::empty());
    lemma_slots_start(sl, rec.2, out.left@, out.held@);
    reveal(tickets_slots);
}

/// The second fact that `submit_event` asks for, from the loop's facts: the top staging slot of an
/// upload is that of its fill.
pub(super) proof fn lemma_loop_upload<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    out: InvocationTickets<B>,
    placed: Seq<(LogOwner, nat)>,
    i: int,
    fit: nat,
)
    requires
        0 <= i < g.rec.2.len(),
        loop_facts(g, s, sl, out, placed, i),
        works_fit(g.rec.2, fit, s),
        out.left@.len() == i,
    ensures
        g.rec.2[i].work matches Doing::Upload { fill, .. }
            ==> g.rec.2[i].owner matches LogOwner::Device(d) && fill < out.left@.len()
            && sl[d as int].stage@.len() > 0 && (g.rec.2[fill as int].work matches Doing::Host {
            dst: slot,
            ..
        } && B::slot(&sl[d as int].stage@.last().slot).range == slot) && B::slot(
            &sl[d as int].stage@.last().slot,
        ).bytes == out.left@.get(fill as int),
{
    reveal(loop_facts);
    let ev = g.rec.2[i];
    if ev.work is Upload {
        assert(ev == g.rec.2[i]);
        assert(fill_ok(g.rec.2, i, ev.owner->Device_0, ev.work->Upload_fill as int));
        lemma_fill_on_top(
            sl,
            g.rec.2,
            i,
            out.left@,
            out.held@,
            ev.owner->Device_0,
            ev.work->Upload_fill as int,
        );
    }
}

/// The loop's facts do not read the places field of the tickets (the places are their own
/// argument).
pub(super) proof fn lemma_loop_facts_placed<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    out: (InvocationTickets<B>, InvocationTickets<B>),
    placed: Seq<(LogOwner, nat)>,
    i: int,
)
    requires
        loop_facts(g, s, sl, out.0, placed, i),
        out.1.held == out.0.held && out.1.left == out.0.left && out.1.seen == out.0.seen
            && out.1.lasts == out.0.lasts,
        out.1.uploads == out.0.uploads && out.1.reads == out.0.reads && out.1.ticket_events
            == out.0.ticket_events,
    ensures
        loop_facts(g, s, sl, out.1, placed, i),
{
    reveal(loop_facts);
    reveal(tickets_so_far);
}

/// `works_fit`, kept closed: it speaks of each upload's fill, so opened it would be asked again of
/// that fill's own entry, and so on.
#[verifier::opaque]
pub(super) closed spec fn fits_shut<B: Backend>(ws: Seq<EventWork>, n: nat, s: Sides<B>) -> bool {
    works_fit(ws, n, s)
}

/// The device of an upload has a staging slot left when the upload comes.
pub(super) proof fn lemma_upload_top<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    i: int,
    left: SlotBytesLeft,
    held: Seq<HeldSets>,
    n: nat,
    s: Sides<B>,
)
    requires
        0 <= i < ws.len() && ws[i].work is Upload && fits_shut(ws, n, s) && fills_pending(
            sl,
            ws,
            left,
            held,
            i,
        ),
    ensures
        ws[i].owner is Device && (ws[i].owner->Device_0 as int) < sl.len()
            && sl[ws[i].owner->Device_0 as int].stage@.len() > 0,
{
    lemma_upload_fill(sl, ws, i, left, held, n, s);
}

/// The top staging slot of an upload's device is the one that the upload's fill names.
proof fn lemma_upload_fill<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    i: int,
    left: SlotBytesLeft,
    held: Seq<HeldSets>,
    n: nat,
    s: Sides<B>,
)
    requires
        0 <= i < ws.len() && ws[i].work is Upload && fits_shut(ws, n, s) && fills_pending(
            sl,
            ws,
            left,
            held,
            i,
        ),
    ensures
        ws[i].owner is Device && (ws[i].owner->Device_0 as int) < sl.len()
            && sl[ws[i].owner->Device_0 as int].stage@.len() > 0,
        ws[ws[i].work->Upload_fill as int].work is Host,
        B::slot(&sl[ws[i].owner->Device_0 as int].stage@.last().slot).range
            == ws[ws[i].work->Upload_fill as int].work->Host_dst,
{
    reveal(fits_shut);
    let d = ws[i].owner->Device_0;
    assert(fill_ok(ws, i, d, ws[i].work->Upload_fill as int));
    lemma_fill_on_top(sl, ws, i, left, held, d, ws[i].work->Upload_fill as int);
}

/// What `submit_event` promised of a successful event, beside the loop's facts before it.
#[verifier::opaque]
spec fn step_given<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    placed: Seq<(LogOwner, nat)>,
    fit: nat,
    r: Result<(), InvocationRefused>,
) -> bool {
    &&& r is Ok
    &&& placed.len() < g.rec.2.len()
    &&& placed_ok((s.0, s.1), g.rec.0, g.rec.2, placed, placed.len() as int)
    &&& c.0.out.held@.len() == placed.len() && c.0.out.left@.len() == placed.len()
    &&& loop_facts(g, s.1, sl.0, c.0.out, placed, placed.len() as int)
    &&& fits_shut(g.rec.2, fit, s.1)
    &&& slots_fit::<B>(sl.0, s.1)
    &&& kept_slots::kept_below((g.sl, sl.0))
    &&& is_host_cache_copy(g.rec.2[placed.len() as int].work)
        ==> sl.0[g.rec.2[placed.len() as int].owner->Device_0 as int].kept@.len() > 0
    &&& owner_in(s.1, g.rec.2[placed.len() as int].owner)
    &&& same_owners(s.1, s.2)
    &&& stepped(
        s.1,
        s.2,
        occurrence(g.rec.0, g.rec.2[placed.len() as int]),
        g.rec.2[placed.len() as int].owner,
    )
    &&& slots_step::<B>(sl.0, sl.1, g.rec.2[placed.len() as int])
    &&& reads_step::<B>(c.0.out.reads@, c.1.out.reads@, g.rec.2[placed.len() as int])
    &&& g.rec.2[placed.len() as int].work is Host ==> g.rec.2[placed.len() as int].owner is Host
        && host_event_carried(
        (s.1, s.2),
        g.k,
        g.rec,
        (placed.len() as int, g.rec.2[placed.len() as int].owner->Host_0),
        (sl.0, sl.1),
        c,
    )
    &&& !(g.rec.2[placed.len() as int].work is Host)
        ==> g.rec.2[placed.len() as int].owner is Device && c.1.out.seen == c.0.out.seen
        && device_event_carried::<B, K>(
        (s.1, s.2),
        g.rec,
        (placed.len() as int, g.rec.2[placed.len() as int].owner->Device_0),
        sl.0,
        c,
    ) && device_tickets::<B>(
        (s.1, s.2),
        (g.rec.0, g.rec.2),
        (
            placed.len() as int,
            g.rec.2[placed.len() as int].owner->Device_0,
            last_on_owner(g.rec.2, placed.len() as int),
        ),
        sl.0,
        c,
        r,
    )
}

/// The slots after one successful event (a part of `lemma_loop_step`).
proof fn lemma_step_slots<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    placed: Seq<(LogOwner, nat)>,
    fit: nat,
    r: Result<(), InvocationRefused>,
)
    requires
        step_given::<B, K>(g, s, sl, c, placed, fit, r),
    ensures
        ({
            let (ws, i) = (g.rec.2, placed.len() as int);
            let more = placed.push((ws[i].owner, log_of(s.1, ws[i].owner).len()));
            &&& slots_so_far(g.sl, sl.1, ws, i + 1)
            &&& fills_pending(sl.1, ws, c.1.out.left@, c.1.out.held@, i + 1)
        }),
{
    reveal(step_given);
    reveal(loop_facts);
    let i = placed.len() as int;
    let ws = g.rec.2;
    let (c0, c1) = c;
    let (h0, l0) = (c0.out.held@, c0.out.left@);
    let hb = lemma_said_push((s.1, s.2), g.k, g.rec, i, (sl.0, sl.1), c);
    if ws[i].work is Upload {
        lemma_upload_top(sl.0, ws, i, l0, h0, fit, s.1);
    }
    lemma_slots_so_far_step(
        (g.sl, sl.0, sl.1),
        ws,
        i,
        (l0, c1.out.left@),
        hb.1,
        (h0, c1.out.held@),
        hb.0,
    );
}

/// The entries after one successful event, and what each call held (a part of `lemma_loop_step`).
proof fn lemma_step_entries<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    placed: Seq<(LogOwner, nat)>,
    fit: nat,
    r: Result<(), InvocationRefused>,
)
    requires
        step_given::<B, K>(g, s, sl, c, placed, fit, r),
    ensures
        ({
            let (ws, i) = (g.rec.2, placed.len() as int);
            let more = placed.push((ws[i].owner, log_of(s.1, ws[i].owner).len()));
            &&& c.1.out.held@.len() == i + 1 && c.1.out.left@.len() == i + 1 && c.1.out.left@
                == c.0.out.left@.push(c.1.out.left@.get(i))
            &&& entries_match_events(g.k, g.rec, s.2, more, (c.1.out.held@, c.1.out.left@))
            &&& host_done_held(s.2, ws, more, c.1.out.held@)
            &&& seen_latest(s.2, ws, more, i + 1, c.1.out.seen@)
        }),
{
    reveal(step_given);
    reveal(loop_facts);
    let i = placed.len() as int;
    let ws = g.rec.2;
    let (c0, c1) = c;
    let (h0, l0) = (c0.out.held@, c0.out.left@);
    let hb = lemma_said_push((s.1, s.2), g.k, g.rec, i, (sl.0, sl.1), c);
    l0.lemma_push(hb.1);
    lemma_placed_facts((s.0, s.1), g.rec.0, ws, placed, i);
    lemma_entries_say_push(g.k, g.rec, (s.1, s.2), placed, (h0, l0), hb);
    lemma_step_frame_of(s, g.rec.0, ws, placed, i);
    lemma_host_done_push((s.1, s.2), ws, placed, h0, (c0.out.seen@, c1.out.seen@), hb.0);
}

/// The evidence that each call held is its slot's (a part of `lemma_loop_step`).
proof fn lemma_step_evidence<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    placed: Seq<(LogOwner, nat)>,
    fit: nat,
    r: Result<(), InvocationRefused>,
)
    requires
        step_given::<B, K>(g, s, sl, c, placed, fit, r),
    ensures
        evidence_held(g.sl, g.rec.2, c.1.out.held@),
{
    reveal(step_given);
    reveal(loop_facts);
    reveal(slots_fit);
    reveal(fits_shut);
    let i = placed.len() as int;
    let ws = g.rec.2;
    let (c0, c1) = c;
    let (h0, l0) = (c0.out.held@, c0.out.left@);
    let hb = lemma_said_push((s.1, s.2), g.k, g.rec, i, (sl.0, sl.1), c);
    if ws[i].work is Read {
        let d = ws[i].owner->Device_0 as int;
        assert(slot_step(sl.0[d], sl.1[d], ws[i], d));
    } else if ws[i].work is Host {
        let dev = ws[i].work->Host_dev as int;
        assert(slot_step(sl.0[dev], sl.1[dev], ws[i], dev));
    }
    lemma_evidence_step(
        (g.sl, sl.0, sl.1),
        ws,
        i,
        l0,
        EventHeld { held: (h0, c1.out.held@), h: hb.0, seen: (c0.out.seen@, c1.out.seen@) },
        (fit, s.1),
    );
}

/// Where the sets that each call held came from (a part of `lemma_loop_step`).
proof fn lemma_step_held<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    placed: Seq<(LogOwner, nat)>,
    fit: nat,
    r: Result<(), InvocationRefused>,
)
    requires
        step_given::<B, K>(g, s, sl, c, placed, fit, r),
    ensures
        ({
            let (ws, i) = (g.rec.2, placed.len() as int);
            let more = placed.push((ws[i].owner, log_of(s.1, ws[i].owner).len()));
            &&& held_tokens_have_origin(g.sl, g.seen, ws, more, c.1.out.held@, s.2)
            &&& latest_end_origin(g.seen, ws, more, s.2, i + 1, c.1.out.seen@)
        }),
{
    reveal(step_given);
    reveal(loop_facts);
    let i = placed.len() as int;
    let ws = g.rec.2;
    let (c0, c1) = c;
    let (h0, l0) = (c0.out.held@, c0.out.left@);
    reveal(slots_fit);
    let hb = lemma_said_push((s.1, s.2), g.k, g.rec, i, (sl.0, sl.1), c);
    lemma_placed_facts((s.0, s.1), g.rec.0, ws, placed, i);
    if ws[i].work is Upload {
        lemma_upload_top(sl.0, ws, i, l0, h0, fit, s.1);
    }
    lemma_step_slots::<B, K>(g, s, sl, c, placed, fit, r);
    if !(ws[i].work is Host) {
        let d = ws[i].owner->Device_0 as int;
        assert(slot_step(sl.0[d], sl.1[d], ws[i], d));
    }
    lemma_held_from_step(
        (g.sl, sl.0, sl.1),
        g.seen,
        ws,
        g.rec.0,
        placed,
        EventHeld { held: (h0, c1.out.held@), h: hb.0, seen: (c0.out.seen@, c1.out.seen@) },
        (s.1, s.2),
    );
}

/// The tickets after one successful event, and the calls that they are of (a part of
/// `lemma_loop_step`).
proof fn lemma_step_tickets<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    placed: Seq<(LogOwner, nat)>,
    fit: nat,
    r: Result<(), InvocationRefused>,
)
    requires
        step_given::<B, K>(g, s, sl, c, placed, fit, r),
    ensures
        ({
            let (ws, i) = (g.rec.2, placed.len() as int);
            let more = placed.push((ws[i].owner, log_of(s.1, ws[i].owner).len()));
            &&& ops_at(s.2, g.rec.0, ws, more, i + 1)
            &&& tickets_so_far(s.2, ws, more, c.1.out, i + 1)
            &&& tickets_slots::<B>(
                s.2,
                g.rec.0,
                ws,
                c.1.out.uploads@,
                c.1.out.reads@,
                c.1.out.ticket_events@,
            )
        }),
{
    reveal(step_given);
    reveal(loop_facts);
    let i = placed.len() as int;
    let ws = g.rec.2;
    let (c0, c1) = c;
    let (h0, l0) = (c0.out.held@, c0.out.left@);
    reveal(slots_fit);
    let hb = lemma_said_push((s.1, s.2), g.k, g.rec, i, (sl.0, sl.1), c);
    lemma_placed_facts((s.0, s.1), g.rec.0, ws, placed, i);
    lemma_step_frame_of(s, g.rec.0, ws, placed, i);
    lemma_tickets_so_far_step((s.1, s.2), g.rec.0, ws, placed, sl.0, c, r);
    if ws[i].work is Upload {
        lemma_upload_fill(sl.0, ws, i, l0, h0, fit, s.1);
    }
    lemma_ops_at_step((s.1, s.2), g.rec.0, ws, placed);
    lemma_tickets_slots_step((s.1, s.2), g.rec.0, ws, i, (sl.0, sl.1), c, r);
}

/// **One successful event of the loop**: from what `submit_event` promised, the loop's facts at
/// `i + 1`, with the new place pushed.
pub(super) proof fn lemma_loop_step<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    placed: Seq<(LogOwner, nat)>,
    fit: nat,
    r: Result<(), InvocationRefused>,
)
    requires
        r is Ok,
        placed.len() < g.rec.2.len(),
        placed_ok((s.0, s.1), g.rec.0, g.rec.2, placed, placed.len() as int),
        c.0.out.held@.len() == placed.len() && c.0.out.left@.len() == placed.len(),
        loop_facts(g, s.1, sl.0, c.0.out, placed, placed.len() as int),
        works_fit(g.rec.2, fit, s.1),
        slots_fit::<B>(sl.0, s.1),
        kept_slots::kept_below((g.sl, sl.0)),
        is_host_cache_copy(g.rec.2[placed.len() as int].work)
            ==> sl.0[g.rec.2[placed.len() as int].owner->Device_0 as int].kept@.len() > 0,
        owner_in(s.1, g.rec.2[placed.len() as int].owner),
        same_owners(s.1, s.2),
        stepped(
            s.1,
            s.2,
            occurrence(g.rec.0, g.rec.2[placed.len() as int]),
            g.rec.2[placed.len() as int].owner,
        ),
        slots_step::<B>(sl.0, sl.1, g.rec.2[placed.len() as int]),
        reads_step::<B>(c.0.out.reads@, c.1.out.reads@, g.rec.2[placed.len() as int]),
        g.rec.2[placed.len() as int].work is Host ==> g.rec.2[placed.len() as int].owner is Host
            && host_event_carried(
            (s.1, s.2),
            g.k,
            g.rec,
            (placed.len() as int, g.rec.2[placed.len() as int].owner->Host_0),
            (sl.0, sl.1),
            c,
        ),
        !(g.rec.2[placed.len() as int].work is Host)
            ==> g.rec.2[placed.len() as int].owner is Device && c.1.out.seen == c.0.out.seen
            && device_event_carried::<B, K>(
            (s.1, s.2),
            g.rec,
            (placed.len() as int, g.rec.2[placed.len() as int].owner->Device_0),
            sl.0,
            c,
        ) && device_tickets::<B>(
            (s.1, s.2),
            (g.rec.0, g.rec.2),
            (
                placed.len() as int,
                g.rec.2[placed.len() as int].owner->Device_0,
                last_on_owner(g.rec.2, placed.len() as int),
            ),
            sl.0,
            c,
            r,
        ),
    ensures
        c.1.out.held@.len() == placed.len() + 1 && c.1.out.left@.len() == placed.len() + 1,
        c.1.out.left@ == c.0.out.left@.push(c.1.out.left@.get(placed.len() as int)),
        loop_facts(
            g,
            s.2,
            sl.1,
            c.1.out,
            placed.push(
                (
                    g.rec.2[placed.len() as int].owner,
                    log_of(s.1, g.rec.2[placed.len() as int].owner).len(),
                ),
            ),
            placed.len() as int + 1,
        ),
{
    assert(step_given::<B, K>(g, s, sl, c, placed, fit, r)) by {
        reveal(step_given);
        reveal(fits_shut);
    }
    lemma_step_slots::<B, K>(g, s, sl, c, placed, fit, r);
    lemma_step_entries::<B, K>(g, s, sl, c, placed, fit, r);
    lemma_step_evidence::<B, K>(g, s, sl, c, placed, fit, r);
    lemma_step_held::<B, K>(g, s, sl, c, placed, fit, r);
    lemma_step_tickets::<B, K>(g, s, sl, c, placed, fit, r);
    reveal(loop_facts);
}

/// What `event_holds_evidence` says of an upload, a readback and a host unit, in open terms for a
/// reader outside this module.
pub(super) proof fn lemma_event_evidence_terms<B: Backend>(
    slots: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    held: Seq<HeldSets>,
    j: int,
)
    requires
        event_holds_evidence(slots, ws, held, j),
    ensures
        ws[j].work matches Doing::Upload { fill, .. } ==> ws[j].owner matches LogOwner::Device(d)
            && d < slots.len() && {
            let st = slots[d as int].stage@;
            let x = st[st.len() - 1 - transfers_on_device_before(ws, d, j, true)];
            &&& transfers_on_device_before(ws, d, j, true) < st.len()
            &&& (ws[fill as int].work matches Doing::Host { dst, .. } && B::slot(&x.slot).range
                == dst)
            &&& x.last@ is Some ==> held[j].1.len() >= 1 && held[j].1.last() == last_sets::<B>(
                x.last@,
            ).last()
        },
        ws[j].work matches Doing::Read { dst, .. } ==> ws[j].owner matches LogOwner::Device(d) && d
            < slots.len() && {
            let rs = slots[d as int].reads@;
            let x = rs[rs.len() - 1 - transfers_on_device_before(ws, d, j, false)];
            &&& transfers_on_device_before(ws, d, j, false) < rs.len() && B::slot(&x.slot).range
                == dst
            &&& x.last@ is Some ==> held[j].1.len() >= 1 && held[j].1.last() == box_sets(
                x.last@,
            ).last()
        },
        ws[j].work matches Doing::Host { dev, dst, .. } ==> dev < slots.len() && {
            let st = slots[dev as int].stage@;
            let x = st[st.len() - 1 - transfers_on_device_before(ws, dev, j, true)];
            &&& transfers_on_device_before(ws, dev, j, true) < st.len() && B::slot(&x.slot).range
                == dst
            &&& x.last@ is Some ==> held[j].1.len() >= 1 && held[j].1.last() == last_sets::<B>(
                x.last@,
            ).last()
        },
{
}

} // verus!
