//! **Between two records**: what a session keeps of its `Sides` and its slots while no call runs,
//! and why each call of the next record may be made.
//!
//! - `ready_for_record`: the logs hold only entries of earlier records, the session is live, and
//!   the end that the next record is given, if any, is good evidence.
//! - `slots_ready_for_record`: every slot fits its device and carries good evidence.
//! - `ticket_in`: a ticket is that of one entry of a device's log, so what its completion proves is
//!   known as long as the session lives.
//!
//! All three survive whatever only makes the logs grow (`grew`), so each call's proof is one step.
use super::*;
use super::runs_at::RunAt;
#[cfg(verus_keep_ghost)]
use super::work_list::{holds_unsliced_events, lemma_rest_entry, lemma_rest_len, lemma_rest_slice};
use super::work_list::WorkList;
#[cfg(verus_keep_ghost)]
use super::kept::{
    lemma_submission_logged, submissions_logged, submissions_numbered, LoggedHostRead,
    InvocationSubmission,
};
#[cfg(verus_keep_ghost)]
use super::listed::{
    done_listed, held_listed, last_record_placed, lemma_done_listed_event,
    lemma_done_listed_record, lemma_done_listed_same, lemma_done_listed_entry,
    lemma_done_listed_read, lemma_done_listed_host_read, lemma_held_listed_intro,
    lemma_listed_empty, lemma_listed_read, lemma_listed_record, lemma_listed_same,
    lemma_log_of_owners, lemma_read_listed_intro, lemma_readback_intro, listed, read_listed,
    readback_of,
};
#[cfg(verus_keep_ghost)]
use super::reads_planned::read_planned;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::SubmittedInvocation;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::frame_args;
#[cfg(verus_keep_ghost)]
use crate::runner::held::{lemma_entry_named, lemma_known_named_grows, logs_extended};
#[cfg(verus_keep_ghost)]
use crate::runner::sides::{
    before_log, dones_back_wait, dones_of_session, lemma_before_empty, lemma_dones_of_entry,
    lemma_held_has, lemma_held_has_wait, lemma_held_of, lemma_known_before_empty,
    lemma_logged_known_before,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::{held_known, held_waits};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::done_sets;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{
    copies_carry_on, is_device, known_of, HandleView, SlotView,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::HostSide;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;

mod waits_for_end;
mod evidence;
pub mod kept_rest;
mod finished;
mod landed;
mod listed_step;
mod opened;
mod path_reads;
mod ran;
mod readers;
mod took;
mod grew;
mod slots;
mod uploads;
#[cfg(verus_keep_ghost)]
pub use waits_for_end::*;
#[cfg(verus_keep_ghost)]
pub use evidence::*;
#[cfg(verus_keep_ghost)]
pub use finished::*;
pub use landed::*;
#[cfg(verus_keep_ghost)]
pub use listed_step::*;
pub use opened::*;
#[cfg(verus_keep_ghost)]
pub use path_reads::*;
#[cfg(verus_keep_ghost)]
pub use ran::*;
#[cfg(verus_keep_ghost)]
pub use readers::*;
#[cfg(verus_keep_ghost)]
pub use took::*;
#[cfg(verus_keep_ghost)]
pub use uploads::*;

#[cfg(verus_keep_ghost)]
use grew::lemma_grew_logs;
#[cfg(verus_keep_ghost)]
pub use grew::{
    lemma_grew_placed, lemma_grew_quiet, lemma_rests_again, lemma_rests_later, lemma_rests_open,
    lemma_rests_quiet, lemma_sets_grew,
};

#[cfg(verus_keep_ghost)]
use slots::lemma_slots_said;
#[cfg(verus_keep_ghost)]
pub use slots::{
    lemma_may_submit, lemma_slot_grew, lemma_slot_new, lemma_slots_grew, lemma_slots_len,
    lemma_slots_none, lemma_slots_one, lemma_slots_set, lemma_stage_own,
};

verus! {

/// An occurrence of record `k` or a later one is not before the start of record `k`, and one of an
/// earlier record is before it.
pub proof fn lemma_start(k: nat, e: EventRef)
    ensures
        e.step >= k ==> record_start(k) == e || ref_lt(record_start(k), e),
        e.step < k ==> ref_lt(e, record_start(k)),
{
}

// ---------------------------------------------------------------- The logs grow
/// `s1` is `s0` with as many entries in each log, or more.
#[verifier::opaque]
pub closed spec fn grew<B: Backend>(s0: Sides<B>, s1: Sides<B>) -> bool {
    &&& s0.inv() && s1.inv() && same_owners(s0, s1)
    &&& forall|d: int|
        0 <= d < s0.devices().len() ==> run_log((#[trigger] s0.devices()[d]).view()).is_prefix_of(
            run_log(s1.devices()[d].view()),
        )
    &&& forall|j: int|
        0 <= j < s0.hosts().len() ==> (#[trigger] s0.hosts()[j]).log().is_prefix_of(
            s1.hosts()[j].log(),
        )
}

/// Growing keeps every handle's device and the graphs it captured.
pub proof fn lemma_grew_captures<B: Backend>(s0: Sides<B>, s1: Sides<B>)
    requires
        grew(s0, s1),
    ensures
        s1.devices().len() == s0.devices().len(),
        forall|d: int|
            0 <= d < s0.devices().len() ==> (#[trigger] s1.devices()[d]).view().device
                == s0.devices()[d].view().device && s1.devices()[d].view().captured
                == s0.devices()[d].view().captured,
{
    reveal(grew);
    reveal(same_handle);
}

/// A state grows into itself (`grew`).
pub proof fn lemma_grew_same<B: Backend>(s: Sides<B>)
    requires
        s.inv(),
    ensures
        grew(s, s),
{
    reveal(grew);
    lemma_same_owners_refl(s);
}

// ---------------------------------------------------------------- Evidence
/// The token sets `ts` are named in the logs, and name only occurrences before record `k`.
#[verifier::opaque]
pub closed spec fn sets_ok<B: Backend>(s: Sides<B>, ts: Seq<ISet<Know>>, k: nat) -> bool {
    sets_named(s, ts) && tokens_before_event(ts, record_start(k))
}

/// Record `k` may come next on `s`: the session is live, every log holds only earlier records'
/// entries, and `seen`, the end that the next record is given, is of this session and good
/// evidence.
#[verifier::opaque]
pub closed spec fn ready_for_record<B: Backend>(
    s: Sides<B>,
    seen: Option<SeenEnd>,
    k: nat,
) -> bool {
    &&& s.inv()
    &&& s.live()
    &&& all_before(s, record_start(k))
    &&& seen matches Some(d) ==> d.sid() == s.sid()
    &&& sets_ok(s, seen_sets(seen), k)
}

// ---------------------------------------------------------------- Slots
/// Slot `v` was made by the handle of device `d` of `s`. A staging slot (`home`) is in the memory
/// of its home host, with as many bytes as its range. Any other is in the memory of one of its
/// hosts and is no slot for one copy, since a readback goes there.
#[verifier::opaque]
pub closed spec fn slot_fits_device<B: Backend>(
    s: Sides<B>,
    d: int,
    v: SlotView,
    home: bool,
) -> bool {
    let h = s.devices()[d].view();
    &&& v.device == h.device && v.on == (s.sid(), h.device, h.number)
    &&& if home {
        v.range.device() == h.host && v.bytes.len() == v.range.len()
    } else {
        h.hosts.contains(v.range.device()) && !v.one_copy
    }
}

/// The staging slot `x` fits device `d` and its evidence is good, for record `k`.
#[verifier::opaque]
pub closed spec fn stage_ok<B: Backend>(s: Sides<B>, d: int, x: StagingSlot<B>, k: nat) -> bool {
    &&& slot_fits_device(s, d, B::slot(&x.slot), true)
    &&& x.last@ matches Some(c) ==> c.done().sid() == s.sid()
    &&& sets_ok(s, last_sets::<B>(x.last@), k)
}

/// The outbox `x` fits device `d` and its evidence is good, for record `k`.
#[verifier::opaque]
pub closed spec fn box_ok<B: Backend>(s: Sides<B>, d: int, x: Outbox<B>, k: nat) -> bool {
    &&& slot_fits_device(s, d, B::slot(&x.slot), false)
    &&& x.last@ matches Some(e) ==> e.sid() == s.sid()
    &&& sets_ok(s, box_sets(x.last@), k)
}

/// Each evidence that kept slot `x` carries is the `Done` of a listed event.
pub closed spec fn one_listed<'a, B: Backend>(
    s: Sides<B>,
    x: TrackedHostCacheSlot<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
) -> bool {
    &&& x.filled@ matches Some(c) ==> done_listed(s, recs, reads, c.done().tokens())
    &&& x.sent@ matches Some(c) ==> done_listed(s, recs, reads, c.done().tokens())
}

/// The evidence of every kept slot is of listed events (`one_listed`).
#[verifier::opaque]
pub closed spec fn all_host_cache_evidence_listed<'a, B: Backend>(
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
) -> bool {
    forall|d: int, j: int|
        0 <= d < sl.len() && 0 <= j < sl[d].kept@.len() ==> one_listed(
            s,
            #[trigger] sl[d].kept@[j],
            recs,
            reads,
        )
}

/// Every slot of `sl`, which has one list for each device, is right for record `k`.
#[verifier::opaque]
pub closed spec fn slots_ready_for_record<B: Backend>(
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    k: nat,
) -> bool {
    &&& sl.len() == s.devices().len()
    &&& forall|d: int, j: int|
        0 <= d < sl.len() && 0 <= j < sl[d].stage@.len() ==> stage_ok(
            s,
            d,
            #[trigger] sl[d].stage@[j],
            k,
        )
    &&& forall|d: int, j: int|
        0 <= d < sl.len() && 0 <= j < sl[d].reads@.len() ==> box_ok(
            s,
            d,
            #[trigger] sl[d].reads@[j],
            k,
        )
}

// ---------------------------------------------------------------- Tickets
/// Ticket `t` is that of an entry of device `t.0`'s log that holds occurrence `at`; with `op`, that
/// entry is an `Op` of it.
#[verifier::opaque]
pub closed spec fn ticket_in<B: Backend>(
    s: Sides<B>,
    t: (usize, B::Ticket),
    at: EventRef,
    op: bool,
) -> bool {
    &&& (t.0 as int) < s.devices().len()
    &&& exists|n: int| #[trigger] is_entry(s, t, at, op, n)
}

spec fn is_entry<B: Backend>(
    s: Sides<B>,
    t: (usize, B::Ticket),
    at: EventRef,
    op: bool,
    n: int,
) -> bool {
    let v = s.devices()[t.0 as int].view();
    let log = run_log(v);
    &&& 0 <= n < log.len() && entry_has(log[n], at) && (op ==> op_at(log[n], at))
    &&& tokens(&t.1) == entry_tokens(s.sid(), v.device, log[n]) && B::ticket_on(&t.1) == (
        s.sid(),
        v.device,
        v.number,
    )
}

/// A ticket's entry stays in its log as the logs grow (`ticket_in`).
pub proof fn lemma_ticket_grew<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    t: (usize, B::Ticket),
    at: EventRef,
    op: bool,
)
    requires
        ticket_in(s0, t, at, op),
        grew(s0, s1),
    ensures
        ticket_in(s1, t, at, op),
{
    reveal(ticket_in);
    reveal(grew);
    reveal(same_handle);
    let d = t.0 as int;
    let n = choose|n: int| #[trigger] is_entry(s0, t, at, op, n);
    assert(same_handle(s0.devices()[d].view(), s1.devices()[d].view()));
    let (l0, l1) = (run_log(s0.devices()[d].view()), run_log(s1.devices()[d].view()));
    assert(l0 == l1.subrange(0, l0.len() as int));
    assert(l1[n] == l0[n]);
    assert(is_entry(s1, t, at, op, n));
}

/// What `Sides::observe` and `Sides::release` ask of a ticket.
pub proof fn lemma_ticket_here<B: Backend>(
    s: Sides<B>,
    t: (usize, B::Ticket),
    at: EventRef,
    op: bool,
)
    requires
        ticket_in(s, t, at, op),
    ensures
        (t.0 as int) < s.devices().len(),
        B::ticket_on(&t.1) == (
            s.sid(),
            s.devices()[t.0 as int].view().device,
            s.devices()[t.0 as int].view().number,
        ),
{
    reveal(ticket_in);
    let n = choose|n: int| #[trigger] is_entry(s, t, at, op, n);
}

/// **What a ticket's completion proves**: evidence of this session, named in the logs, of
/// occurrences before the next record, the ticket's own among them.
pub proof fn lemma_ticket_done<B: Backend>(
    s: Sides<B>,
    seen: Option<SeenEnd>,
    k: nat,
    t: (usize, B::Ticket),
    at: EventRef,
    op: bool,
    c: B::Completed,
)
    requires
        ready_for_record(s, seen, k),
        ticket_in(s, t, at, op),
        dones_of(tokens(&t.1), dones(&c)),
    ensures
        c.done().sid() == s.sid(),
        sets_ok(s, last_sets::<B>(Some(c)), k),
        done_has(s, t.0 as int, c.done(), at),
        op ==> forall|e: EventRef|
            ref_lt(at, e) ==> #[trigger] tokens_before_event(seq![c.done().tokens()], e),
{
    reveal(ready_for_record);
    reveal(ticket_in);
    reveal(done_has);
    let d = t.0 as int;
    let dev = s.devices()[d].view().device;
    let log = run_log(s.devices()[d].view());
    let n = choose|n: int| #[trigger] is_entry(s, t, at, op, n);
    lemma_dones_of_entry(s.sid(), dev, log[n], dones(&c));
    assert(s.next_on_device(d, record_start(k)));
    lemma_entry_done(s, dev, log, n, c.done(), at, k);
    if op {
        assert forall|e: EventRef| ref_lt(at, e) implies #[trigger] tokens_before_event(
            seq![c.done().tokens()],
            e,
        ) by {
            crate::runner::sides::lemma_entry_known_before(s.sid(), dev, log[n], e);
        }
    }
}

/// Evidence `x` holds the `Done` of occurrence `at` on device `d`.
#[verifier::opaque]
pub closed spec fn done_has<B: Backend>(s: Sides<B>, d: int, x: Done, at: EventRef) -> bool {
    exists|num: nat| #[trigger]
        x.tokens().contains(Know::Done(s.sid(), num, at, s.devices()[d].view().device))
}

/// The `Done` of entry `n` of one of the logs, which is device `dev`'s.
proof fn lemma_entry_done<B: Backend>(
    s: Sides<B>,
    dev: DeviceId,
    log: SubmitLog,
    n: int,
    x: Done,
    at: EventRef,
    k: nat,
)
    requires
        s.inv(),
        s.logs().contains_key(dev) && s.logs()[dev] == log || exists|d: int|
            0 <= d < s.devices().len() && (#[trigger] s.devices()[d]).view().device == dev
                && run_log(s.devices()[d].view()) == log,
        0 <= n < log.len() && entry_has(log[n], at),
        before_log(log, record_start(k)),
        x.tokens() == entry_dones(s.sid(), dev, log[n]),
    ensures
        x.sid() == s.sid(),
        sets_ok(s, seq![x.tokens()], k),
        x.tokens().contains(
            Know::Done(s.sid(), coral_spec::execution::run::entry_num(log[n]), at, dev),
        ),
{
    reveal(sets_ok);
    let sid = s.sid();
    let num = coral_spec::execution::run::entry_num(log[n]);
    s.lemma_logs_are_logs(s.logs());
    assert(s.logs().contains_key(dev) && s.logs()[dev] == log) by {
        reveal(Sides::logs_are);
    }
    lemma_entry_named(s.logs(), sid, dev, n);
    reveal(entry_dones);
    assert(x.tokens().contains(Know::Done(sid, num, at, dev)));
    assert(x.sid() == sid) by {
        reveal(Done::tokens);
    }
    lemma_logged_known_before(sid, dev, log, n, record_start(k));
    let ts = seq![x.tokens()];
    assert forall|i: int| 0 <= i < ts.len() implies known_named(
        s.logs(),
        sid,
        #[trigger] ts[i],
    ) by {}
}

/// A staging slot that came back with the ticket of its last upload fits its device again.
pub proof fn lemma_stage_back<B: Backend>(s: Sides<B>, d: int, x: StagingSlot<B>, k: nat)
    requires
        slot_fits_device(s, d, B::slot(&x.slot), true),
        x.last@ matches Some(c) && c.done().sid() == s.sid() && sets_ok(
            s,
            last_sets::<B>(Some(c)),
            k,
        ),
    ensures
        stage_ok(s, d, x, k),
{
    reveal(stage_ok);
}

// ---------------------------------------------------------------- What a submission leaves
/// The events of `ws` before `n` that a list of tickets covers: the readbacks (`reads`), or the
/// uploads.
pub closed spec fn listed_events(ws: Seq<EventWork>, reads: bool, n: int) -> Seq<nat> {
    if reads {
        read_events(ws, n)
    } else {
        upload_events(ws, n)
    }
}

/// The ticket `t` of event `i` holds the event's slot, which is of its device.
pub closed spec fn holds_right<B: Backend>(
    s: Sides<B>,
    k: nat,
    ws: Seq<EventWork>,
    i: int,
    t: B::Ticket,
) -> bool {
    match (ws[i].work, ws[i].owner) {
        (Doing::Upload { .. }, LogOwner::Device(d)) => B::ticket_slot(&t) matches Some(v)
            && slot_fits_device(s, d as int, v, true),
        (Doing::Read { dst, .. }, LogOwner::Device(d)) => B::ticket_slot(&t) matches Some(v)
            && slot_fits_device(s, d as int, v, false) && v.range == dst && v.holds == Some(
            occurrence(k, ws[i]),
        ),
        _ => true,
    }
}

/// The entry `x` is one call, of occurrence `at`.
// verus-lint: allow(no-new-open-spec): one line, stated as is by the callers of the host read and of the submission
pub open spec fn op_at(x: Submission, at: EventRef) -> bool {
    x is Op && x->Op_at == at
}

/// What a whole record leaves, beside its entries, in the submission's terms: the next record may
/// come, the slots that it did not use are as they were, and each of its tickets is known.
#[verifier::opaque]
spec fn handed<B: Backend>(
    s: (Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    t: InvocationTickets<B>,
) -> bool {
    let (s0, s1) = s;
    let ats = t.ticket_events@;
    &&& s1.live()
    &&& all_before(s0, record_start(k + 1)) ==> all_before(s1, record_start(k + 1))
    &&& tokens_before_event(seen_sets(t.seen@), record_start(k + 1)) && sets_named(
        s1,
        seen_sets(t.seen@),
    )
    &&& slots_fit::<B>(sl.1, s1) && slots_named(s1, sl.1) && lasts_before::<B>(
        sl.1,
        record_start(k),
    )
    &&& ats.1 == upload_events(ws, ws.len() as int) && ats.2 == read_events(ws, ws.len() as int)
    &&& tickets_slots::<B>(s1, k, ws, t.uploads@, t.reads@, ats)
    &&& forall|i: int|
        0 <= i < ws.len() && (#[trigger] ws[i]).work is Read ==> op_at(
            log_of(s1, t.placed@[i].0)[t.placed@[i].1 as int],
            occurrence(k, ws[i]),
        )
    &&& lasts_cover(ws, ats, t.kept_events@)
    &&& uploads_stage(s1, k, ws, t.placed@)
    &&& kept_so_far(s1, sl, (k, ws), t.placed@, t, ws.len() as int)
}

/// The slot of an upload's ticket.
proof fn lemma_upload_slot<B: Backend>(
    x: SubmissionStates<B>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
    j: int,
)
    requires
        handed::<B>(x.s, x.k, ws, x.sl, t),
        0 <= j < t.uploads@.len(),
    ensures
        t.uploads@.len() == t.ticket_events@.1.len(),
        holds_right(x.s.1, x.k, ws, t.ticket_events@.1[j] as int, t.uploads@[j]),
{
    reveal(handed);
    reveal(tickets_slots);
    reveal(slot_fits_device);
    assert(t.uploads@[j] == t.uploads@[j]);
}

/// The slot of a readback's ticket.
proof fn lemma_read_slot<B: Backend>(
    x: SubmissionStates<B>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
    j: int,
)
    requires
        handed::<B>(x.s, x.k, ws, x.sl, t),
        0 <= j < t.reads@.len(),
    ensures
        t.reads@.len() == t.ticket_events@.2.len(),
        holds_right(x.s.1, x.k, ws, t.ticket_events@.2[j] as int, t.reads@[j]),
{
    reveal(handed);
    reveal(tickets_slots);
    reveal(slot_fits_device);
    assert(t.reads@[j] == t.reads@[j]);
}

/// The tickets of a whole record, each with its device.
pub struct DeviceTickets<B: Backend> {
    /// The tickets of its uploads, in the order of the events, each holding its staging slot.
    pub uploads: Vec<(usize, B::Ticket)>,
    /// The tickets of its readbacks, in the order of the events.
    pub reads: Vec<(usize, B::Ticket)>,
    /// The ticket of its last launch on each device that ends with one.
    pub lasts: Vec<(usize, B::Ticket)>,
    /// The tickets of its copies into kept slots and out of them, in the order of the events, each
    /// holding its slot.
    pub kept: Vec<(usize, B::Ticket)>,
    /// What the slot of each ticket in `kept` carried when it was taken.
    pub host_cache_evidence: Vec<HostCacheSlotEvidence<B>>,
}

/// **The tickets are the record's**: each is of one of its events, and holds that event's slot; the
/// readbacks' are those of the events `listed_events` names, in order; and each device's last event
/// has one.
#[verifier::opaque]
pub closed spec fn flying_ok<B: Backend>(
    s: Sides<B>,
    k: nat,
    ws: Seq<EventWork>,
    f: DeviceTickets<B>,
) -> bool {
    let rs = listed_events(ws, true, ws.len() as int);
    &&& forall|j: int| 0 <= j < f.lasts@.len() ==> of_record(s, k, #[trigger] f.lasts@[j])
    &&& forall|j: int|
        0 <= j < f.uploads@.len() ==> is_upload_ticket(s, k, #[trigger] f.uploads@[j])
    &&& f.reads@.len() == rs.len()
    &&& forall|j: int|
        0 <= j < rs.len() ==> is_readback_ticket(
            s,
            #[trigger] f.reads@[j],
            occurrence(k, ws[rs[j] as int]),
            ws[rs[j] as int].work->Read_dst,
        )
    &&& forall|j: int|
        0 <= j < rs.len() ==> ws[rs[j] as int].owner == LogOwner::Device((#[trigger] f.reads@[j]).0)
    &&& last_events_have_tickets(s, k, ws, f)
    &&& forall|j: int| 0 <= j < f.kept@.len() ==> of_record(s, k, #[trigger] f.kept@[j])
}

/// **On each device the record's last event has a ticket**: once the tickets have all finished, so
/// has everything that the record put there.
#[verifier::opaque]
pub closed spec fn last_events_have_tickets<B: Backend>(
    s: Sides<B>,
    k: nat,
    ws: Seq<EventWork>,
    f: DeviceTickets<B>,
) -> bool {
    forall|i: int|
        #![trigger ws[i]]
        0 <= i < ws.len() && ws[i].owner is Device && (forall|i2: int|
            i < i2 < ws.len() ==> (#[trigger] ws[i2]).owner != ws[i].owner) ==> has_ticket(
            s,
            f,
            ws[i].owner->Device_0,
            occurrence(k, ws[i]),
        )
}

/// One of the tickets is occurrence `at`'s, on device `d`.
pub closed spec fn has_ticket<B: Backend>(
    s: Sides<B>,
    f: DeviceTickets<B>,
    d: usize,
    at: EventRef,
) -> bool {
    ||| exists|j: int|
        0 <= j < f.lasts@.len() && f.lasts@[j].0 == d && #[trigger] ticket_in(
            s,
            f.lasts@[j],
            at,
            false,
        )
    ||| exists|j: int|
        0 <= j < f.uploads@.len() && f.uploads@[j].0 == d && #[trigger] ticket_in(
            s,
            f.uploads@[j],
            at,
            false,
        )
    ||| exists|j: int|
        0 <= j < f.reads@.len() && f.reads@[j].0 == d && #[trigger] ticket_in(
            s,
            f.reads@[j],
            at,
            false,
        )
    ||| exists|j: int|
        0 <= j < f.kept@.len() && f.kept@[j].0 == d && #[trigger] ticket_in(
            s,
            f.kept@[j],
            at,
            false,
        )
}

/// What `flying_ok` says of each list of tickets.
pub proof fn lemma_record_tickets<B: Backend>(
    s: Sides<B>,
    k: nat,
    ws: Seq<EventWork>,
    f: DeviceTickets<B>,
)
    requires
        flying_ok(s, k, ws, f),
    ensures
        forall|j: int| 0 <= j < f.lasts@.len() ==> of_record(s, k, #[trigger] f.lasts@[j]),
        forall|j: int|
            0 <= j < f.uploads@.len() ==> is_upload_ticket(s, k, #[trigger] f.uploads@[j]),
        f.reads@.len() == listed_events(ws, true, ws.len() as int).len(),
        forall|j: int|
            0 <= j < f.reads@.len() ==> {
                let i = listed_events(ws, true, ws.len() as int)[j] as int;
                is_readback_ticket(
                    s,
                    #[trigger] f.reads@[j],
                    occurrence(k, ws[i]),
                    ws[i].work->Read_dst,
                ) && ws[i].owner == LogOwner::Device(f.reads@[j].0)
            },
        last_events_have_tickets(s, k, ws, f),
        forall|j: int| 0 <= j < f.kept@.len() ==> of_record(s, k, #[trigger] f.kept@[j]),
{
    reveal(flying_ok);
}

/// `t` is the ticket of an upload of record `k`, and holds a staging slot of its device.
pub closed spec fn is_upload_ticket<B: Backend>(
    s: Sides<B>,
    k: nat,
    t: (usize, B::Ticket),
) -> bool {
    of_record(s, k, t) && of_upload(s, k, t) && (B::ticket_slot(&t.1) matches Some(v)
        && slot_fits_device(s, t.0 as int, v, true))
}

/// What `is_upload_ticket` says of the ticket.
pub proof fn lemma_is_upload_ticket<B: Backend>(s: Sides<B>, k: nat, t: (usize, B::Ticket))
    requires
        is_upload_ticket(s, k, t),
    ensures
        of_record(s, k, t) && of_upload(s, k, t),
        B::ticket_slot(&t.1) matches Some(v) && slot_fits_device(s, t.0 as int, v, true),
{
}

/// The ticket of an upload stays one as the logs grow (`is_upload_ticket`).
pub proof fn lemma_upload_grew<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    k: nat,
    t: (usize, B::Ticket),
)
    requires
        is_upload_ticket(s0, k, t),
        grew(s0, s1),
    ensures
        is_upload_ticket(s1, k, t),
{
    let at = lemma_of_record(s0, k, t);
    lemma_of_record_grew(s0, s1, k, t);
    lemma_of_upload_grew(s0, s1, k, t);
    lemma_slot_grew(s0, s1, t.0 as int, B::ticket_slot(&t.1)->0, true);
}

/// `t` is the ticket of an event of record `k`.
#[verifier::opaque]
pub closed spec fn of_record<B: Backend>(s: Sides<B>, k: nat, t: (usize, B::Ticket)) -> bool {
    exists|at: EventRef| at.step == k && #[trigger] ticket_in(s, t, at, false)
}

/// `t` is the ticket of the readback `at`, whose slot lies at `range`.
#[verifier::opaque]
pub closed spec fn is_readback_ticket<B: Backend>(
    s: Sides<B>,
    t: (usize, B::Ticket),
    at: EventRef,
    range: DevRange,
) -> bool {
    &&& ticket_in(s, t, at, true)
    &&& B::ticket_slot(&t.1) matches Some(v) && slot_fits_device(s, t.0 as int, v, false) && v.range
        == range && v.holds == Some(at)
}

/// Each listed event is an event before `n`, of the kind that is listed.
proof fn lemma_listed(ws: Seq<EventWork>, reads: bool, n: int)
    requires
        0 <= n <= ws.len(),
    ensures
        forall|j: int|
            0 <= j < listed_events(ws, reads, n).len() ==> (#[trigger] listed_events(
                ws,
                reads,
                n,
            )[j]) < n && if reads {
                ws[listed_events(ws, reads, n)[j] as int].work is Read
            } else {
                ws[listed_events(ws, reads, n)[j] as int].work is Upload
            },
    decreases n,
{
    if n > 0 {
        lemma_listed(ws, reads, n - 1);
    }
}

/// Launches are not listed.
proof fn lemma_launches_unlisted(ws: Seq<EventWork>, reads: bool, n: int, m: int)
    requires
        0 <= n <= m <= ws.len(),
        forall|e: int| n <= e < m ==> (#[trigger] ws[e]).work is Launch,
    ensures
        listed_events(ws, reads, m) == listed_events(ws, reads, n),
    decreases m - n,
{
    if n < m {
        lemma_launches_unlisted(ws, reads, n, m - 1);
        assert(ws[m - 1].work is Launch);
    }
}

/// The events from `x.0` up to `x.1` lie between two entries held, the later one entry `j`: they
/// are launches, so none is listed.
proof fn lemma_gap_unlisted(w: WorkList, at: Seq<RunAt>, reads: bool, x: (int, int), j: int)
    requires
        holds_unsliced_events(w, at),
        0 <= x.0 <= x.1 <= w@.len() && 0 <= j <= w.spec_unsliced_entries().len(),
        forall|a: int| 0 <= a < j ==> (#[trigger] w.spec_unsliced_entries()[a]).0 < x.0,
        forall|a: int|
            j <= a < w.spec_unsliced_entries().len() ==> x.1 <= (
            #[trigger] w.spec_unsliced_entries()[a]).0,
    ensures
        listed_events(w@, reads, x.1) == listed_events(w@, reads, x.0),
{
    assert forall|e: int| x.0 <= e < x.1 implies (#[trigger] w@[e]).work is Launch by {
        lemma_rest_slice(w, at, e);
    }
    lemma_launches_unlisted(w@, reads, x.0, x.1);
}

/// A walk over the entries that `w` holds stands at entry `j`, and has looked at the events before
/// `n`: those of the entries before it, and launches.
spec fn walked(w: WorkList, j: int, n: int) -> bool {
    &&& j <= w.spec_unsliced_entries().len() && 0 <= n <= w@.len()
    &&& forall|a: int| 0 <= a < j ==> (#[trigger] w.spec_unsliced_entries()[a]).0 < n
    &&& forall|a: int|
        j <= a < w.spec_unsliced_entries().len() ==> n <= (
        #[trigger] w.spec_unsliced_entries()[a]).0
}

/// The next listed event of the walk `from`: its device, and the walk after it. The events of the
/// slices `at` are launches, which are not listed.
fn next_listed(ws: &WorkList, reads: bool, from: (usize, Ghost<int>), at: Ghost<Seq<RunAt>>) -> (r:
    (usize, usize, Ghost<int>))
    requires
        holds_unsliced_events(*ws, at@),
        forall|i: int|
            0 <= i < ws@.len() && !((#[trigger] ws@[i]).work is Host) ==> ws@[i].owner is Device,
        walked(*ws, from.0 as int, from.1@),
        listed_events(ws@, reads, from.1@).len() < listed_events(
            ws@,
            reads,
            ws@.len() as int,
        ).len(),
    ensures
        walked(*ws, r.1 as int, r.2@) && 0 < r.2@,
        listed_events(ws@, reads, r.2@) == listed_events(ws@, reads, from.1@).push(
            (r.2@ - 1) as nat,
        ),
        ws@[r.2@ - 1].owner == LogOwner::Device(r.0),
        (ws@[r.2@ - 1].work is Upload) == !reads,
{
    let own = ws.own();
    let mut j = from.0;
    let ghost mut n: int = from.1@;
    while j < own.len()
        invariant
            forall|i: int|
                0 <= i < ws@.len() && !((#[trigger] ws@[i]).work is Host)
                    ==> ws@[i].owner is Device,
            holds_unsliced_events(*ws, at@) && own@ == ws.spec_unsliced_entries(),
            walked(*ws, j as int, n),
            listed_events(ws@, reads, n) == listed_events(ws@, reads, from.1@),
        decreases own@.len() - j,
    {
        let ghost i = own@[j as int].0 as int;
        proof {
            lemma_rest_entry(*ws, at@, j as int);
            lemma_gap_unlisted(*ws, at@, reads, (n, i), j as int);
            assert(ws@[i] == own@[j as int].1);
        }
        let ghost before = listed_events(ws@, reads, i);
        let is = match &own[j].1.work {
            Doing::Read { .. } => reads,
            Doing::Upload { .. } => !reads,
            _ => false,
        };
        if is {
            assert(ws@[i].owner is Device);
            assert(listed_events(ws@, reads, i + 1) == before.push(i as nat));
            if let LogOwner::Device(d) = own[j].1.owner {
                return (d, j + 1, Ghost(i + 1));
            }
        } else {
            assert(listed_events(ws@, reads, i + 1) == before);
        }
        proof {
            n = i + 1;
        }
        j += 1;
    }
    proof {
        lemma_rest_len(*ws, at@);
        lemma_gap_unlisted(*ws, at@, reads, (n, ws@.len() as int), j as int);
        assert(false);
    }
    // Not reached: the list has one more event than the walk has met.
    (0, j, Ghost(n))
}

/// The `j`-th listed event is on device `d`.
spec fn is_listed(ws: Seq<EventWork>, reads: bool, n: int, j: int, d: usize) -> bool {
    ws[listed_events(ws, reads, n)[j] as int].owner == LogOwner::Device(d)
}

/// The tickets of the readbacks (`reads`) or of the uploads, each beside its device: one list, made
/// at its full size.
fn tickets_with_devices<T>(ws: &WorkList, ts: Vec<T>, reads: bool, at: Ghost<Seq<RunAt>>) -> (r:
    Vec<(usize, T)>)
    requires
        holds_unsliced_events(*ws, at@),
        forall|i: int|
            0 <= i < ws@.len() && !((#[trigger] ws@[i]).work is Host) ==> ws@[i].owner is Device,
        ts@.len() == listed_events(ws@, reads, ws@.len() as int).len(),
    ensures
        r@.len() == ts@.len(),
        forall|j: int|
            0 <= j < r@.len() ==> (#[trigger] r@[j]).1 == ts@[j] && is_listed(
                ws@,
                reads,
                ws@.len() as int,
                j,
                r@[j].0,
            ),
{
    let mut out: Vec<(usize, T)> = Vec::with_capacity(ts.len());
    let mut from: (usize, Ghost<int>) = (0, Ghost(0));
    for t in it: ts
        invariant
            holds_unsliced_events(*ws, at@),
            forall|i: int|
                0 <= i < ws@.len() && !((#[trigger] ws@[i]).work is Host)
                    ==> ws@[i].owner is Device,
            ts@.len() == listed_events(ws@, reads, ws@.len() as int).len(),
            walked(*ws, from.0 as int, from.1@),
            out@.len() == it.index@ == listed_events(ws@, reads, from.1@).len(),
            forall|j: int|
                0 <= j < out@.len() ==> (#[trigger] out@[j]).1 == ts@[j] && is_listed(
                    ws@,
                    reads,
                    from.1@,
                    j,
                    out@[j].0,
                ),
    {
        let ghost (n0, had) = (from.1@, out@);
        let (d, j, n) = next_listed(ws, reads, from, at);
        out.push((d, t));
        from = (j, n);
        proof {
            lemma_listed_more(ws@, reads, n0, n@);
            assert(forall|a: int| 0 <= a < had.len() ==> out@[a] == #[trigger] had[a]);
        }
    }
    proof {
        lemma_listed_all(*ws, at@, reads, from.0 as int, from.1@);
    }
    out
}

/// What is listed before `n0` stays at its place in the longer list before `n1`.
proof fn lemma_listed_more(ws: Seq<EventWork>, reads: bool, n0: int, n1: int)
    requires
        listed_events(ws, reads, n1) == listed_events(ws, reads, n0).push((n1 - 1) as nat),
    ensures
        forall|j: int|
            0 <= j < listed_events(ws, reads, n0).len() ==> #[trigger] listed_events(
                ws,
                reads,
                n1,
            )[j] == listed_events(ws, reads, n0)[j],
        forall|j: int, x: usize|
            0 <= j < listed_events(ws, reads, n0).len() && is_listed(ws, reads, n0, j, x)
                ==> #[trigger] is_listed(ws, reads, n1, j, x),
{
}

/// A walk that has met as many listed events as there are has met them all.
proof fn lemma_listed_all(w: WorkList, at: Seq<RunAt>, reads: bool, j: int, n: int)
    requires
        holds_unsliced_events(w, at),
        walked(w, j, n),
        listed_events(w@, reads, n).len() == listed_events(w@, reads, w@.len() as int).len(),
    ensures
        listed_events(w@, reads, n) == listed_events(w@, reads, w@.len() as int),
{
    lemma_listed_prefix(w@, reads, n, w@.len() as int);
}

/// The list before `n` begins the list before `m`.
proof fn lemma_listed_prefix(ws: Seq<EventWork>, reads: bool, n: int, m: int)
    requires
        0 <= n <= m <= ws.len(),
    ensures
        listed_events(ws, reads, n).is_prefix_of(listed_events(ws, reads, m)),
    decreases m - n,
{
    if n < m {
        lemma_listed_prefix(ws, reads, n, m - 1);
    }
}

/// A record's submission: the sides before and after, its number, the slots before and after, and
/// the number of host units.
pub ghost struct SubmissionStates<B: Backend> {
    /// The sides.
    pub s: (Sides<B>, Sides<B>),
    /// The record.
    pub k: nat,
    /// The slots.
    pub sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    /// The host units.
    pub n: nat,
}

/// What a submission says of its record `ws` and tickets `t`.
#[verifier::opaque]
pub closed spec fn submission_matches_record<B: Backend>(
    x: SubmissionStates<B>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
) -> bool {
    &&& works_fit(ws, x.n, x.s.0) && same_owners(x.s.0, x.s.1) && x.s.1.inv()
    &&& handed::<B>(x.s, x.k, ws, x.sl, t)
    &&& placed_ok(x.s, x.k, ws, t.placed@, ws.len() as int)
    &&& tickets_kinds::<B>(ws, t.lasts@, t.ticket_events@)
    &&& tickets_named::<B>(
        x.s.1,
        ws,
        t.placed@,
        t.lasts@.map_values(|p: (usize, B::Ticket)| p.1),
        t.ticket_events@.0,
    )
    &&& tickets_named::<B>(x.s.1, ws, t.placed@, t.uploads@, t.ticket_events@.1)
    &&& tickets_named::<B>(x.s.1, ws, t.placed@, t.reads@, t.ticket_events@.2)
}

/// A submission gives one ticket for each upload and each readback.
proof fn lemma_listed_sent<B: Backend>(
    x: SubmissionStates<B>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
)
    requires
        submission_matches_record(x, ws, t),
    ensures
        forall|i: int|
            0 <= i < ws.len() && !((#[trigger] ws[i]).work is Host) ==> ws[i].owner is Device,
        t.uploads@.len() == listed_events(ws, false, ws.len() as int).len(),
        t.reads@.len() == listed_events(ws, true, ws.len() as int).len(),
{
    reveal(submission_matches_record);
    reveal(handed);
    reveal(tickets_slots);
}

/// The ticket of a last launch is one of the record's.
proof fn lemma_last_right<B: Backend>(
    x: SubmissionStates<B>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
    j: int,
)
    requires
        submission_matches_record(x, ws, t),
        0 <= j < t.lasts@.len(),
    ensures
        of_record(x.s.1, x.k, t.lasts@[j]),
{
    reveal(submission_matches_record);
    let i = t.ticket_events@.0[j] as int;
    let named = t.lasts@.map_values(|p: (usize, B::Ticket)| p.1);
    assert(named[j] == t.lasts@[j].1);
    assert(ws[i].owner == LogOwner::Device(t.lasts@[j].0));
    lemma_ticket_of(x.s.1, x.s.0, x.k, ws, t.placed@, i, t.lasts@[j]);
}

/// The ticket of an upload, with its device.
proof fn lemma_upload_right<B: Backend>(
    x: SubmissionStates<B>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
    j: int,
    d: usize,
)
    requires
        submission_matches_record(x, ws, t),
        0 <= j < t.uploads@.len(),
        is_listed(ws, false, ws.len() as int, j, d),
    ensures
        is_upload_ticket(x.s.1, x.k, (d, t.uploads@[j])),
{
    reveal(submission_matches_record);
    let i = t.ticket_events@.1[j] as int;
    lemma_listed(ws, false, ws.len() as int);
    assert(t.ticket_events@.1 == listed_events(ws, false, ws.len() as int) && holds_right(
        x.s.1,
        x.k,
        ws,
        i,
        t.uploads@[j],
    )) by {
        lemma_upload_slot(x, ws, t, j);
        reveal(handed);
    }
    lemma_ticket_of(x.s.1, x.s.0, x.k, ws, t.placed@, i, (d, t.uploads@[j]));
    lemma_kept_slot::<B>(x.s.1, x.k, ws, i, t.uploads@[j], d);
    assert(uploads_stage(x.s.1, x.k, ws, t.placed@)) by {
        reveal(handed);
    }
    assert(t.placed@[i].0 == ws[i].owner);
    lemma_upload_ticket::<B>(x.s.1, x.k, ws, t.placed@, i, (d, t.uploads@[j]));
}

/// The slot of an upload's ticket is a staging slot of its device.
proof fn lemma_kept_slot<B: Backend>(
    s: Sides<B>,
    k: nat,
    ws: Seq<EventWork>,
    i: int,
    t: B::Ticket,
    d: usize,
)
    requires
        holds_right(s, k, ws, i, t),
        ws[i].owner == LogOwner::Device(d),
        ws[i].work is Upload,
    ensures
        B::ticket_slot(&t) matches Some(v) && slot_fits_device(s, d as int, v, true),
{
}

/// The ticket of a readback, with its device.
proof fn lemma_read_right<B: Backend>(
    x: SubmissionStates<B>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
    j: int,
    d: usize,
)
    requires
        submission_matches_record(x, ws, t),
        0 <= j < t.reads@.len(),
        ws[listed_events(ws, true, ws.len() as int)[j] as int].owner == LogOwner::Device(d),
    ensures
        ({
            let i = listed_events(ws, true, ws.len() as int)[j] as int;
            is_readback_ticket(
                x.s.1,
                (d, t.reads@[j]),
                occurrence(x.k, ws[i]),
                ws[i].work->Read_dst,
            )
        }),
{
    reveal(submission_matches_record);
    reveal(handed);
    let i = t.ticket_events@.2[j] as int;
    lemma_listed(ws, true, ws.len() as int);
    lemma_ticket_of(x.s.1, x.s.0, x.k, ws, t.placed@, i, (d, t.reads@[j]));
    lemma_read_slot(x, ws, t, j);
    assert(ws[i].work is Read);
    reveal(is_readback_ticket);
}

/// **The ticket of a copy into a kept slot or out of one** is its event's, and holds the slot that
/// the event used.
pub proof fn lemma_kept_right<B: Backend>(
    x: SubmissionStates<B>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
    j: int,
)
    requires
        submission_matches_record(x, ws, t),
        0 <= j < t.kept@.len() || 0 <= j < t.kept_events@.len(),
    ensures
        t.kept@.len() == t.kept_events@.len() && t.host_cache_evidence@.len() == t.kept@.len()
            && t.kept_events@ == kept_events(ws, ws.len() as int),
        t.kept_events@[j] < ws.len() && ws[t.kept_events@[j] as int].owner == LogOwner::Device(
            t.kept@[j].0,
        ),
        kept_ticket(
            x.s.1,
            x.k,
            x.sl.0,
            ws,
            t.placed@,
            (t.kept@[j], t.host_cache_evidence@[j]),
            t.kept_events@[j] as int,
        ),
        of_record(x.s.1, x.k, t.kept@[j]),
        ticket_in(x.s.1, t.kept@[j], occurrence(x.k, ws[t.kept_events@[j] as int]), false),
{
    reveal(submission_matches_record);
    reveal(handed);
    reveal(kept_so_far);
    let i = t.kept_events@[j] as int;
    kept_slots::lemma_kept_listed(ws, ws.len() as int, i);
    assert(kept_ticket(
        x.s.1,
        x.k,
        x.sl.0,
        ws,
        t.placed@,
        (t.kept@[j], t.host_cache_evidence@[j]),
        i,
    ));
    lemma_ticket_of(x.s.1, x.s.0, x.k, ws, t.placed@, i, t.kept@[j]);
}

/// The tickets `f` are the submission's `t`, each with its event's device.
#[verifier::opaque]
pub closed spec fn same_tickets<B: Backend>(
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
    f: DeviceTickets<B>,
) -> bool {
    let ats = t.ticket_events@;
    &&& f.lasts@ == t.lasts@ && f.kept@ == t.kept@ && f.host_cache_evidence@
        == t.host_cache_evidence@
    &&& f.uploads@.len() == t.uploads@.len() && forall|j: int|
        0 <= j < t.uploads@.len() ==> (#[trigger] f.uploads@[j]).1 == t.uploads@[j]
            && ws[ats.1[j] as int].owner == LogOwner::Device(f.uploads@[j].0)
    &&& f.reads@.len() == t.reads@.len() && forall|j: int|
        0 <= j < t.reads@.len() ==> (#[trigger] f.reads@[j]).1 == t.reads@[j]
            && ws[ats.2[j] as int].owner == LogOwner::Device(f.reads@[j].0)
}

/// `same_tickets` from its parts, for `sort_tickets`.
proof fn lemma_same_tickets<B: Backend>(
    x: SubmissionStates<B>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
    f: DeviceTickets<B>,
    ups: Seq<usize>,
    backs: Seq<usize>,
)
    requires
        submission_matches_record(x, ws, t),
        f.lasts@ == t.lasts@ && f.kept@ == t.kept@ && f.host_cache_evidence@
            == t.host_cache_evidence@,
        ups.len() == t.uploads@.len() == f.uploads@.len(),
        backs.len() == t.reads@.len() == f.reads@.len(),
        forall|j: int|
            0 <= j < ups.len() ==> is_listed(ws, false, ws.len() as int, j, #[trigger] ups[j]),
        forall|j: int|
            0 <= j < backs.len() ==> is_listed(ws, true, ws.len() as int, j, #[trigger] backs[j]),
        forall|j: int| 0 <= j < ups.len() ==> #[trigger] f.uploads@[j] == (ups[j], t.uploads@[j]),
        forall|j: int| 0 <= j < backs.len() ==> #[trigger] f.reads@[j] == (backs[j], t.reads@[j]),
    ensures
        same_tickets(ws, t, f),
{
    reveal(submission_matches_record);
    reveal(handed);
    reveal(same_tickets);
    assert forall|j: int| 0 <= j < t.uploads@.len() implies (#[trigger] f.uploads@[j]).1
        == t.uploads@[j] && ws[t.ticket_events@.1[j] as int].owner == LogOwner::Device(
        f.uploads@[j].0,
    ) by {
        assert(is_listed(ws, false, ws.len() as int, j, ups[j]));
    }
    assert forall|j: int| 0 <= j < t.reads@.len() implies (#[trigger] f.reads@[j]).1 == t.reads@[j]
        && ws[t.ticket_events@.2[j] as int].owner == LogOwner::Device(f.reads@[j].0) by {
        assert(is_listed(ws, true, ws.len() as int, j, backs[j]));
    }
}

/// The ticket of event `i`, which one of the submission's lists has.
proof fn lemma_event_ticket<B: Backend>(
    x: SubmissionStates<B>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
    f: DeviceTickets<B>,
    i: int,
)
    requires
        submission_matches_record(x, ws, t),
        same_tickets(ws, t, f),
        0 <= i < ws.len() && ws[i].owner is Device,
        (exists|j: int| 0 <= j < t.ticket_events@.0.len() && #[trigger] t.ticket_events@.0[j] == i)
            || (exists|j: int|
            0 <= j < t.ticket_events@.1.len() && #[trigger] t.ticket_events@.1[j] == i) || (exists|
            j: int,
        |
            0 <= j < t.ticket_events@.2.len() && #[trigger] t.ticket_events@.2[j] == i) || (exists|
            j: int,
        |
            0 <= j < t.kept_events@.len() && #[trigger] t.kept_events@[j] == i),
    ensures
        has_ticket(x.s.1, f, ws[i].owner->Device_0, occurrence(x.k, ws[i])),
{
    reveal(submission_matches_record);
    reveal(same_tickets);
    let (s1, ats, at) = (x.s.1, t.ticket_events@, occurrence(x.k, ws[i]));
    if exists|j: int| 0 <= j < ats.0.len() && #[trigger] ats.0[j] == i {
        let j = choose|j: int| 0 <= j < ats.0.len() && #[trigger] ats.0[j] == i;
        let named = t.lasts@.map_values(|p: (usize, B::Ticket)| p.1);
        assert(named[j] == t.lasts@[j].1);
        assert(ws[ats.0[j] as int].owner == LogOwner::Device(t.lasts@[j].0));
        lemma_ticket_of(s1, x.s.0, x.k, ws, t.placed@, i, f.lasts@[j]);
        assert(ticket_in(s1, f.lasts@[j], at, false));
    } else if exists|j: int| 0 <= j < ats.1.len() && #[trigger] ats.1[j] == i {
        let j = choose|j: int| 0 <= j < ats.1.len() && #[trigger] ats.1[j] == i;
        assert(f.uploads@[j].1 == t.uploads@[j]);
        lemma_ticket_of(s1, x.s.0, x.k, ws, t.placed@, i, f.uploads@[j]);
        assert(ticket_in(s1, f.uploads@[j], at, false));
    } else if exists|j: int| 0 <= j < t.kept_events@.len() && #[trigger] t.kept_events@[j] == i {
        let j = choose|j: int| 0 <= j < t.kept_events@.len() && #[trigger] t.kept_events@[j] == i;
        lemma_kept_right(x, ws, t, j);
        assert(ticket_in(s1, f.kept@[j], at, false));
    } else {
        let j = choose|j: int| 0 <= j < ats.2.len() && #[trigger] ats.2[j] == i;
        assert(f.reads@[j].1 == t.reads@[j]);
        lemma_ticket_of(s1, x.s.0, x.k, ws, t.placed@, i, f.reads@[j]);
        assert(ticket_in(s1, f.reads@[j], at, false));
    }
}

/// Each device's last event has a ticket, since the submission's lists have it.
proof fn lemma_last_events_have_tickets<B: Backend>(
    x: SubmissionStates<B>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
    f: DeviceTickets<B>,
)
    requires
        submission_matches_record(x, ws, t),
        same_tickets(ws, t, f),
    ensures
        last_events_have_tickets(x.s.1, x.k, ws, f),
{
    assert(lasts_cover(ws, t.ticket_events@, t.kept_events@)) by {
        reveal(submission_matches_record);
        reveal(handed);
    }
    reveal(last_events_have_tickets);
    assert forall|i: int|
        #![trigger ws[i]]
        0 <= i < ws.len() && ws[i].owner is Device && (forall|i2: int|
            i < i2 < ws.len() ==> (#[trigger] ws[i2]).owner != ws[i].owner) implies has_ticket(
        x.s.1,
        f,
        ws[i].owner->Device_0,
        occurrence(x.k, ws[i]),
    ) by {
        lemma_event_ticket(x, ws, t, f, i);
    }
}

/// **Sorts a whole record's tickets**, each with its device, and hands on the end that the record
/// left.
pub fn sort_tickets<B: Backend>(
    ws: &WorkList,
    t: InvocationTickets<B>,
    Ghost(x): Ghost<SubmissionStates<B>>,
    at: Ghost<Seq<RunAt>>,
) -> (r: (DeviceTickets<B>, Tracked<Option<SeenEnd>>))
    requires
        holds_unsliced_events(*ws, at@),
        submission_matches_record(x, ws@, t),
    ensures
        flying_ok(x.s.1, x.k, ws@, r.0),
        r.1@ == t.seen@,
        same_tickets(ws@, t, r.0),
        r.0.kept@ == t.kept@ && r.0.host_cache_evidence@ == t.host_cache_evidence@,
{
    let ghost (s1, k, w, t0) = (x.s.1, x.k, ws@, t);
    proof {
        lemma_listed_sent(x, w, t);
    }
    let seen = t.seen;
    let f = DeviceTickets {
        uploads: tickets_with_devices(ws, t.uploads, false, at),
        reads: tickets_with_devices(ws, t.reads, true, at),
        lasts: t.lasts,
        kept: t.kept,
        host_cache_evidence: t.host_cache_evidence,
    };
    let ghost ups = f.uploads@.map_values(|x: (usize, B::Ticket)| x.0);
    let ghost backs = f.reads@.map_values(|x: (usize, B::Ticket)| x.0);
    proof {
        reveal(flying_ok);
        assert forall|j: int| 0 <= j < f.lasts@.len() implies of_record(
            s1,
            k,
            #[trigger] f.lasts@[j],
        ) by {
            lemma_last_right(x, w, t0, j);
        }
        assert forall|j: int| 0 <= j < f.uploads@.len() implies is_upload_ticket(
            s1,
            k,
            #[trigger] f.uploads@[j],
        ) by {
            assert(is_listed(w, false, w.len() as int, j, ups[j]));
            lemma_upload_right(x, w, t0, j, ups[j]);
        }
        let rs = listed_events(w, true, w.len() as int);
        assert forall|j: int| 0 <= j < rs.len() implies is_readback_ticket(
            s1,
            #[trigger] f.reads@[j],
            occurrence(k, w[rs[j] as int]),
            w[rs[j] as int].work->Read_dst,
        ) by {
            assert(is_listed(w, true, w.len() as int, j, backs[j]));
            lemma_read_right(x, w, t0, j, backs[j]);
        }
        assert forall|j: int| 0 <= j < rs.len() implies w[rs[j] as int].owner == LogOwner::Device(
            (#[trigger] f.reads@[j]).0,
        ) by {
            assert(is_listed(w, true, w.len() as int, j, backs[j]));
        }
        lemma_same_tickets(x, w, t0, f, ups, backs);
        lemma_last_events_have_tickets(x, w, t0, f);
        assert forall|j: int| 0 <= j < f.kept@.len() implies of_record(
            s1,
            k,
            #[trigger] f.kept@[j],
        ) by {
            lemma_kept_right(x, w, t0, j);
        }
    }
    (f, seen)
}

/// The ticket of event `i`, on device `t.0`.
proof fn lemma_ticket_of<B: Backend>(
    s1: Sides<B>,
    s0: Sides<B>,
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    i: int,
    t: (usize, B::Ticket),
)
    requires
        placed_ok((s0, s1), k, ws, placed, ws.len() as int),
        0 <= i < ws.len(),
        ws[i].owner == LogOwner::Device(t.0) && (t.0 as int) < s1.devices().len(),
        tokens(&t.1) == entry_tokens(
            s1.sid(),
            s1.devices()[t.0 as int].view().device,
            log_of(s1, ws[i].owner)[placed[i].1 as int],
        ) && B::ticket_on(&t.1) == (
            s1.sid(),
            s1.devices()[t.0 as int].view().device,
            s1.devices()[t.0 as int].view().number,
        ),
    ensures
        of_record(s1, k, t),
        ticket_in(s1, t, occurrence(k, ws[i]), false),
        op_at(log_of(s1, ws[i].owner)[placed[i].1 as int], occurrence(k, ws[i])) ==> ticket_in(
            s1,
            t,
            occurrence(k, ws[i]),
            true,
        ),
{
    let at = occurrence(k, ws[i]);
    let n = placed[i].1 as int;
    assert(placed[i].0 == ws[i].owner);
    assert(is_entry(s1, t, at, false, n));
    reveal(ticket_in);
    assert(ticket_in(s1, t, at, false));
    reveal(of_record);
    if op_at(log_of(s1, ws[i].owner)[n], at) {
        assert(is_entry(s1, t, at, true, n));
    }
}

// ---------------------------------------------------------------- What a path needs beside
/// Fresh handles of distinct devices and fresh sides of distinct hosts, none of which is one of the
/// devices, all of one session.
#[verifier::opaque]
pub closed spec fn fresh<B: Backend>(devs: Seq<B>, hosts: Seq<HostSide>) -> bool {
    &&& devs.len() > 0
    &&& forall|d: int|
        0 <= d < devs.len() ==> (#[trigger] devs[d]).wf() && devs[d].view().log.len() == 0
            && devs[d].view().maybe_in_flight.len() == 0 && devs[d].view().sid == devs[0].view().sid
            && devs[d].view().usable
    &&& forall|d1: int, d2: int|
        0 <= d1 < d2 < devs.len() ==> (#[trigger] devs[d1]).view().device != (
        #[trigger] devs[d2]).view().device
    &&& forall|j: int|
        0 <= j < hosts.len() ==> (#[trigger] hosts[j]).wf() && hosts[j].log().len() == 0
            && hosts[j].sid() == devs[0].view().sid
    &&& forall|j: int, d: int|
        0 <= j < hosts.len() && 0 <= d < devs.len() ==> (#[trigger] hosts[j]).host() != (
        #[trigger] devs[d]).view().device
    &&& forall|j1: int, j2: int|
        0 <= j1 < j2 < hosts.len() ==> (#[trigger] hosts[j1]).host() != (
        #[trigger] hosts[j2]).host()
}

/// `host_ids` are the ids of the hosts, whose memory every device may use, and `homes` those of the
/// devices' home hosts.
#[verifier::opaque]
pub closed spec fn host_ids_named<B: Backend>(
    s: Sides<B>,
    host_ids: Seq<u64>,
    homes: Seq<u64>,
) -> bool {
    &&& host_ids.len() == s.hosts().len() && homes.len() == s.devices().len()
    &&& forall|j: int|
        0 <= j < host_ids.len() ==> DeviceId(#[trigger] host_ids[j] as nat) == s.hosts()[j].host()
    &&& forall|d: int|
        0 <= d < homes.len() ==> DeviceId(#[trigger] homes[d] as nat) == s.devices()[d].view().host
    &&& forall|d: int, j: int|
        0 <= d < homes.len() && 0 <= j < host_ids.len() ==> (
        #[trigger] s.devices()[d]).view().hosts.contains((#[trigger] s.hosts()[j]).host())
}

/// The ids of a new path's hosts are right (`host_ids_named`).
pub proof fn lemma_host_ids_new<B: Backend>(s: Sides<B>, host_ids: Seq<u64>, homes: Seq<u64>)
    requires
        host_ids.len() == s.hosts().len() && homes.len() == s.devices().len(),
        forall|j: int|
            0 <= j < host_ids.len() ==> DeviceId(#[trigger] host_ids[j] as nat)
                == s.hosts()[j].host(),
        forall|d: int|
            0 <= d < homes.len() ==> DeviceId(#[trigger] homes[d] as nat)
                == s.devices()[d].view().host,
        forall|d: int, j: int|
            0 <= d < homes.len() && 0 <= j < host_ids.len() ==> (
            #[trigger] s.devices()[d]).view().hosts.contains((#[trigger] s.hosts()[j]).host()),
    ensures
        host_ids_named(s, host_ids, homes),
{
    reveal(host_ids_named);
}

/// The ids of host `j` and of the home host of device `d` name hosts whose memory device `d` may
/// use.
pub proof fn lemma_owner<B: Backend>(
    s: Sides<B>,
    host_ids: Seq<u64>,
    homes: Seq<u64>,
    d: int,
    j: int,
)
    requires
        s.inv() && host_ids_named(s, host_ids, homes),
        0 <= d < s.devices().len(),
    ensures
        host_ids.len() == s.hosts().len() && homes.len() == s.devices().len(),
        DeviceId(homes[d] as nat) == s.devices()[d].view().host
            && s.devices()[d].view().hosts.contains(s.devices()[d].view().host),
        0 <= j < s.hosts().len() ==> DeviceId(host_ids[j] as nat) == s.hosts()[j].host()
            && s.devices()[d].view().hosts.contains(s.hosts()[j].host()),
{
    reveal(host_ids_named);
    s.lemma_home_owner(d);
}

/// There is one id for each host, and one home host's for each device.
pub proof fn lemma_host_ids_count<B: Backend>(s: Sides<B>, host_ids: Seq<u64>, homes: Seq<u64>)
    requires
        host_ids_named(s, host_ids, homes),
    ensures
        host_ids.len() == s.hosts().len() && homes.len() == s.devices().len(),
{
    reveal(host_ids_named);
}

/// The ids stay right as the logs grow.
pub proof fn lemma_host_ids_grew<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    host_ids: Seq<u64>,
    homes: Seq<u64>,
)
    requires
        host_ids_named(s0, host_ids, homes),
        grew(s0, s1),
    ensures
        host_ids_named(s1, host_ids, homes),
{
    reveal(host_ids_named);
    reveal(grew);
    reveal(same_handle);
    assert forall|j: int| 0 <= j < host_ids.len() implies DeviceId(#[trigger] host_ids[j] as nat)
        == s1.hosts()[j].host() by {
        assert(s0.hosts()[j].host() == s1.hosts()[j].host());
    }
    assert forall|d: int| 0 <= d < homes.len() implies DeviceId(#[trigger] homes[d] as nat)
        == s1.devices()[d].view().host by {
        assert(same_handle(s0.devices()[d].view(), s1.devices()[d].view()));
    }
    assert forall|d: int, j: int| 0 <= d < homes.len() && 0 <= j < host_ids.len() implies (
    #[trigger] s1.devices()[d]).view().hosts.contains((#[trigger] s1.hosts()[j]).host()) by {
        assert(same_handle(s0.devices()[d].view(), s1.devices()[d].view()));
        assert(s0.hosts()[j].host() == s1.hosts()[j].host());
        assert(s0.devices()[d].view().hosts.contains(s0.hosts()[j].host()));
    }
}

/// What stays when the logs grow.
pub proof fn lemma_grew_facts<B: Backend>(s0: Sides<B>, s1: Sides<B>)
    requires
        grew(s0, s1),
    ensures
        same_owners(s0, s1),
        s1.arena() == s0.arena(),
        s0.inv() && s1.inv() && s1.sid() == s0.sid(),
        s1.devices().len() == s0.devices().len() && s1.hosts().len() == s0.hosts().len(),
        forall|d: int|
            0 <= d < s0.devices().len() ==> same_handle(
                (#[trigger] s0.devices()[d]).view(),
                s1.devices()[d].view(),
            ),
        forall|j: int|
            0 <= j < s0.hosts().len() ==> (#[trigger] s1.hosts()[j]).host() == s0.hosts()[j].host(),
        logs_extended(s0.logs(), s1.logs()),
{
    reveal(grew);
    lemma_grew_logs(s0, s1);
}

/// `grew` is transitive.
pub proof fn lemma_grew_trans<B: Backend>(s0: Sides<B>, s1: Sides<B>, s2: Sides<B>)
    requires
        grew(s0, s1),
        grew(s1, s2),
    ensures
        grew(s0, s2),
{
    reveal(grew);
    lemma_same_owners_trans(s0, s1, s2);
    assert forall|d: int| 0 <= d < s0.devices().len() implies run_log(
        (#[trigger] s0.devices()[d]).view(),
    ).is_prefix_of(run_log(s2.devices()[d].view())) by {
        let (a, b, c) = (
            run_log(s0.devices()[d].view()),
            run_log(s1.devices()[d].view()),
            run_log(s2.devices()[d].view()),
        );
        assert(a.is_prefix_of(b) && b.is_prefix_of(c));
        assert(c.subrange(0, a.len() as int) =~= b.subrange(0, a.len() as int));
    }
    assert forall|j: int| 0 <= j < s0.hosts().len() implies (
    #[trigger] s0.hosts()[j]).log().is_prefix_of(s2.hosts()[j].log()) by {
        let (a, b, c) = (s0.hosts()[j].log(), s1.hosts()[j].log(), s2.hosts()[j].log());
        assert(a.is_prefix_of(b) && b.is_prefix_of(c));
        assert(c.subrange(0, a.len() as int) =~= b.subrange(0, a.len() as int));
    }
}

/// Every log is as it was, of the devices and of the hosts.
pub closed spec fn same_logs<B: Backend>(s0: Sides<B>, s1: Sides<B>) -> bool {
    logs_kept(s0, s1)
}

/// The session's list stays when no log moved.
pub proof fn lemma_listed_quiet<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s0: Sides<B>,
    s1: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
)
    requires
        listed(k, s0, l, d),
        grew(s0, s1) && same_logs(s0, s1),
    ensures
        listed(k, s1, l, d),
{
    reveal(grew);
    lemma_listed_same(k, (s0, s1), l, d);
}

/// The session's list takes the record that was submitted, of which `n` events were placed.
pub proof fn lemma_list_takes<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    xs: (InvocationSubmission<'a>, SubmittedInvocation),
    n: int,
)
    requires
        listed(k, s.0, l, d) && last_record_placed(l.0),
        xs.1.args == frame_args(xs.0.frame) && xs.1.plan < d.plans.len(),
        placed_ok(s, xs.0.k, xs.0.ws, xs.0.placed, n),
        entries_match_events(
            k,
            (xs.0.k, xs.0.frame, xs.0.ws),
            s.1,
            xs.0.placed,
            (xs.0.held, xs.0.left),
        ),
        host_done_held(s.1, xs.0.ws, xs.0.placed, xs.0.held),
        held_listed(s.1, l.0.push(xs.0), l.1, xs.0),
        same_owners(s.0, s.1),
        xs.0.k == l.0.len(),
        events_in_order(xs.0.k, xs.0.ws),
        works_fit(xs.0.ws, k.1.len() as nat, s.0),
    ensures
        listed(k, s.1, (l.0.push(xs.0), l.1, l.2.push(xs.1)), d),
        n == xs.0.ws.len() ==> last_record_placed(l.0.push(xs.0)),
{
    lemma_listed_record(k, s, l, d, xs, n);
}

/// The session's list takes a host read.
pub proof fn lemma_listed_after_read<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    x: LoggedHostRead,
)
    requires
        listed(k, s.0, l, d),
        grew(s.0, s.1),
        x.j < s.0.hosts().len(),
        x.n == s.0.hosts()[x.j as int].log().len(),
        s.1.devices() == s.0.devices(),
        s.1.hosts()[x.j as int].log() == s.0.hosts()[x.j as int].log().push(
            s.1.hosts()[x.j as int].log().last(),
        ),
        op_at(s.1.hosts()[x.j as int].log().last(), x.at),
        s.1.hosts()[x.j as int].log().last()->Op_sent
            == coral_runtime_plugin::plugin::host::read_sent(x.code),
        forall|j: int|
            0 <= j < s.0.hosts().len() && j != x.j ==> #[trigger] s.1.hosts()[j] == s.0.hosts()[j],
        read_listed(s.1, l.0, x),
        read_planned(d, s.1, l.2, x),
    ensures
        listed(k, s.1, (l.0, l.1.push(x), l.2), d),
{
    reveal(grew);
    lemma_listed_read(k, s, l, d, x);
}

/// **After a whole record**: the next one may come, over the slots that are left.
pub proof fn lemma_handed<B: Backend>(
    x: SubmissionStates<B>,
    seen: Option<SeenEnd>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
)
    requires
        ready_for_record(x.s.0, seen, x.k),
        submission_matches_record(x, ws, t),
        t.seen@ matches Some(d) ==> d.sid() == x.s.0.sid(),
        x.sl.1.len() == x.s.1.devices().len(),
    ensures
        ready_for_record(x.s.1, t.seen@, x.k + 1),
        slots_ready_for_record(x.s.1, x.sl.1, x.k + 1),
        grew(x.s.0, x.s.1),
        kept_so_far(x.s.1, x.sl, (x.k, ws), t.placed@, t, ws.len() as int) && kept_held(
            x.sl.0,
            ws,
            t.held@,
            t.left@,
        ),
{
    reveal(submission_matches_record);
    reveal(handed);
    let (s0, s1) = x.s;
    kept_slots::lemma_kept_held_is(s1, x.sl, (x.k, ws), t.placed@, t, ws.len() as int);
    assert(all_before(s0, record_start(x.k + 1)) && s0.inv()) by {
        reveal(ready_for_record);
        lemma_start(x.k, record_start(x.k + 1));
        assert forall|d: int| 0 <= d < s0.devices().len() implies #[trigger] s0.next_on_device(
            d,
            record_start(x.k + 1),
        ) by {
            assert(s0.next_on_device(d, record_start(x.k)));
            lemma_before_later(
                run_log(s0.devices()[d].view()),
                record_start(x.k),
                record_start(x.k + 1),
            );
        }
        assert forall|j: int| 0 <= j < s0.hosts().len() implies #[trigger] s0.next_on_host(
            j,
            record_start(x.k + 1),
        ) by {
            assert(s0.next_on_host(j, record_start(x.k)));
            lemma_before_later(s0.hosts()[j].log(), record_start(x.k), record_start(x.k + 1));
        }
    }
    assert(s1.live());
    lemma_grew_placed(s0, s1, x.k, ws, t.placed@, ws.len() as int);
    lemma_slots_said(s1, x.sl.1, x.k);
    lemma_grew_same(s1);
    lemma_slots_grew(s1, s1, x.sl.1, x.k, x.k + 1);
    reveal(ready_for_record);
    reveal(sets_ok);
}

/// The sides still run the same deployment after the logs grew.
pub proof fn lemma_dep_grew<B: Backend>(s0: Sides<B>, s1: Sides<B>)
    requires
        grew(s0, s1),
        s0.devices().len() > 0,
    ensures
        s1.devices()[0].view().deployment == s0.devices()[0].view().deployment,
{
    reveal(grew);
    reveal(same_handle);
    assert(same_handle(s0.devices()[0].view(), s1.devices()[0].view()));
}

/// What `Sides::new` asks.
pub proof fn lemma_fresh<B: Backend>(devs: Seq<B>, hosts: Seq<HostSide>)
    requires
        fresh(devs, hosts),
    ensures
        devs.len() > 0,
        forall|d: int|
            0 <= d < devs.len() ==> (#[trigger] devs[d]).wf() && devs[d].view().log.len() == 0
                && devs[d].view().maybe_in_flight.len() == 0 && devs[d].view().sid
                == devs[0].view().sid && devs[d].view().usable,
        forall|d1: int, d2: int|
            0 <= d1 < d2 < devs.len() ==> (#[trigger] devs[d1]).view().device != (
            #[trigger] devs[d2]).view().device,
        forall|j: int|
            0 <= j < hosts.len() ==> (#[trigger] hosts[j]).wf() && hosts[j].log().len() == 0
                && hosts[j].sid() == devs[0].view().sid,
        forall|j: int, d: int|
            0 <= j < hosts.len() && 0 <= d < devs.len() ==> (#[trigger] hosts[j]).host() != (
            #[trigger] devs[d]).view().device,
        forall|j1: int, j2: int|
            0 <= j1 < j2 < hosts.len() ==> (#[trigger] hosts[j1]).host() != (
            #[trigger] hosts[j2]).host(),
{
    reveal(fresh);
}

/// Over logs without an entry the list is empty.
pub proof fn lemma_listed_none<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    d: Deployment,
)
    requires
        forall|d2: int|
            0 <= d2 < s.devices().len() ==> run_log((#[trigger] s.devices()[d2]).view()).len() == 0,
        forall|j: int| 0 <= j < s.hosts().len() ==> (#[trigger] s.hosts()[j]).log().len() == 0,
    ensures
        listed(
            k,
            s,
            (
                Seq::<InvocationSubmission<'a>>::empty(),
                Seq::<LoggedHostRead>::empty(),
                Seq::<SubmittedInvocation>::empty(),
            ),
            d,
        ),
{
    assert forall|owner: LogOwner| owner_in(s, owner) implies #[trigger] log_of(s, owner).len()
        == 0 by {}
    lemma_listed_empty::<B, K>(k, s, d);
}

} // verus!
