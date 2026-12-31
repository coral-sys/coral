//! One event of a record: a host unit on its host, or a device entry on its device. Each holds the
//! `Done` of the latest host unit, or before the first one the end that the record was given, and
//! the evidence of the last use of its slot where it uses one.
use super::*;
#[cfg(verus_keep_ghost)]
use super::event_lemmas::*;
#[cfg(verus_keep_ghost)]
use crate::runner::held::{
    lemma_entry_named, lemma_known_named_grows, lemma_known_of_named, logs_extended, tickets_in,
};
use crate::runner::sides::STEPS;
#[cfg(verus_keep_ghost)]
use crate::runner::sides::{
    dev_call, dones_of_session, lemma_entry_known_before, lemma_held_of, lemma_held_of_elim,
    lemma_known_before_add, lemma_known_before_empty, lemma_known_before_later,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{pack_denotation, same};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::{lemma_held, ticket_sets, waits_in};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Sent;
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::held_known;
use coral_plan_ir::data::LaunchData;
use coral_runtime_plugin::plugin::backend::{DevRange, Waits};
use coral_runtime_plugin::plugin::host_sources::LiveHostSlice;

verus! {

// ---------------------------------------------------------------- Order of the events
/// No event of record `k` comes before the record's first possible occurrence.
pub(super) proof fn lemma_start_le(k: nat, w: EventWork)
    ensures
        record_start(k) == occurrence(k, w) || ref_lt(record_start(k), occurrence(k, w)),
{
}

impl<B: Backend> Sides<B> {
    /// The end that a carry holds and that suits `e1` suits every later `e2`.
    pub(super) proof fn lemma_carry_later(
        &self,
        c: &SubmissionProgress<B>,
        e1: EventRef,
        e2: EventRef,
    )
        requires
            self.carry_ok(c, e1),
            e1 == e2 || ref_lt(e1, e2),
        ensures
            self.carry_ok(c, e2),
    {
        lemma_known_before_later(seen_sets(c.out.seen@), e1, e2);
    }
}

/// The evidence that every entry of a record holds: the `Done` of the latest host unit, or before
/// the first one the end that the record was given, if any.
pub(super) proof fn seen_held<'a>(tracked seen: &'a Option<SeenEnd>, sid: SessionId) -> (tracked h:
    Seq<&'a Done>)
    requires
        seen matches Some(dn) ==> dn.sid() == sid,
    ensures
        done_sets(h) == seen_sets(*seen),
        dones_of_session(h, sid),
{
    let tracked mut h: Seq<&'a Done> = Seq::tracked_empty();
    if seen is Some {
        let tracked e = seen.tracked_borrow();
        h.tracked_push(e.held());
    }
    assert(done_sets(h) =~= seen_sets(*seen));
    assert forall|j: int| 0 <= j < h.len() implies (#[trigger] h[j]).sid() == sid by {}
    lemma_held_of(h, sid);
    h
}

/// Entry `s` is an `Op` of occurrence `at` holding evidence `ds` and no ticket, in session `sid`.
pub(super) open spec fn op_entry(
    s: Submission,
    on: nat,
    at: EventRef,
    sid: SessionId,
    ds: Seq<ISet<Know>>,
) -> bool {
    &&& s is Op && s->Op_at == at && s->Op_stream == on
    &&& s->Op_waits == waits_of(sid, Seq::<ISet<Know>>::empty(), ds)
    &&& s->Op_known == known_of(Seq::<ISet<Know>>::empty(), ds)
}

/// Calls `sent` are what launches `ls` pack to on device `dev` at frame `f`, at every memory.
pub(super) closed spec fn launch_packs(
    ls: &[LaunchData],
    dev: DeviceId,
    f: InvocationFrame,
    sent: Seq<Sent>,
) -> bool {
    let x = pack_denotation(PackIn { launches: ls, frame: &f });
    forall|m: Mem| #[trigger] packs(x.0, dev, x.1, m, sent)
}

/// A device event's entry, an `Op` of its occurrence holding `h.1` and no ticket, with what its
/// kind sends and stages (an upload, from slot `sv`, its fill's slot holding what the fill left),
/// says what its event holds, whatever the host kernel (no device event reads it).
pub(super) proof fn lemma_device_says<B: Backend, K: HostKernel<B>>(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    i: int,
    who: (SessionId, DeviceId, bool),
    s: Submission,
    h: HeldSets,
    left: SlotBytesLeft,
    sv: SlotView,
)
    requires
        0 <= i < rec.2.len(),
        h.0 == Seq::<ISet<Know>>::empty(),
        op_entry(s, queue_of(who.2, rec.2[i].work), occurrence(rec.0, rec.2[i]), who.0, h.1),
        match rec.2[i].work {
            Doing::Launch(ls) => s->Op_staged is None && launch_packs(ls, who.1, rec.1, s->Op_sent),
            Doing::Upload { dst, fill } => fill < rec.2.len() && fill < left.len() && (
            rec.2[fill as int].work matches Doing::Host { dst: slot, .. } && slot == sv.range)
                && s->Op_sent == seq![copy_sent(B::copy_code(), seq![(sv.range, dst)])]
                && s->Op_staged == Some(staged_mem(dst, sv.bytes)) && sv.bytes == left.get(
                fill as int,
            ) && sv.bytes.len() == dst.len(),
            Doing::Read { src, dst } => s->Op_staged is None && s->Op_sent == seq![
                copy_sent(B::copy_code(), seq![(src, dst)]),
            ],
            Doing::Keep { src, dst } => s->Op_staged is None && s->Op_sent == seq![
                copy_sent(B::copy_code(), seq![(src, dst)]),
            ],
            Doing::RestoreCopy { src, dst } => i < left.len() && s->Op_sent == seq![
                copy_sent(B::copy_code(), seq![(src, dst)]),
            ] && s->Op_staged == Some(staged_mem(dst, left.get(i))),
            Doing::Host { .. } => false,
        },
    ensures
        forall|kk: (K, Seq<K::Unit>)| #[trigger] entry_matches_event(kk, rec, i, who, s, h, left),
{
    reveal(coral_spec::execution::run::entry_has);
    assert(entry_has(s, occurrence(rec.0, rec.2[i])));
    if let Doing::Launch(ls) = rec.2[i].work {
        let x = pack_denotation(PackIn { launches: ls, frame: &rec.1 });
        assert(x.0 =~= ls@.map_values(|l: LaunchData| l.den()));
        assert(x.1 == frame_args(rec.1));
    }
    assert forall|kk: (K, Seq<K::Unit>)| #[trigger]
        entry_matches_event(kk, rec, i, who, s, h, left) by {
        reveal(entry_matches_event);
    }
}

/// The entry an upload made, if it made one, says what its event holds: the call copies the top
/// staging slot, whose bytes are those its fill left.
proof fn lemma_upload_says<B: Backend, K: HostKernel<B>>(
    s: (Sides<B>, Sides<B>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    id: (int, usize),
    sl0: Seq<TransferSlots<B>>,
    c0: SubmissionProgress<B>,
    left: SlotBytesLeft,
)
    requires
        device_pre(s.0, (rec.0, rec.2), id.0, id.1, sl0, c0),
        rec.2[id.0].work is Upload,
        left == c0.out.left@.push(Seq::<u8>::empty()),
        ({
            let e = run_log(s.1.devices()[id.1 as int].view()).last();
            let top = B::slot(&sl0[id.1 as int].stage@.last().slot);
            let dst = rec.2[id.0].work->Upload_dst;
            &&& op_entry(
                e,
                STEPS as nat,
                occurrence(rec.0, rec.2[id.0]),
                s.0.sid(),
                entry_sets::<B>(c0.out.seen@, rec.2[id.0].work, sl0[id.1 as int]),
            )
            &&& e->Op_sent == seq![copy_sent(B::copy_code(), seq![(top.range, dst)])]
                && e->Op_staged == Some(staged_mem(dst, top.bytes))
            &&& top.range.len() == dst.len() && top.bytes.len() == top.range.len()
        }),
    ensures
        forall|kk: (K, Seq<K::Unit>)| #[trigger]
            entry_matches_event(
                kk,
                rec,
                id.0,
                (s.0.sid(), s.0.devices()[id.1 as int].view().device, s.0.uses_copy_stream()),
                run_log(s.1.devices()[id.1 as int].view()).last(),
                (
                    Seq::<ISet<Know>>::empty(),
                    entry_sets::<B>(c0.out.seen@, rec.2[id.0].work, sl0[id.1 as int]),
                ),
                left,
            ),
{
    lemma_device_pre(s.0, (rec.0, rec.2), id.0, id.1, sl0, c0);
    c0.out.left@.lemma_push(Seq::<u8>::empty());
    lemma_device_says::<B, K>(
        rec,
        id.0,
        (s.0.sid(), s.0.devices()[id.1 as int].view().device, s.0.uses_copy_stream()),
        run_log(s.1.devices()[id.1 as int].view()).last(),
        (
            Seq::<ISet<Know>>::empty(),
            entry_sets::<B>(c0.out.seen@, rec.2[id.0].work, sl0[id.1 as int]),
        ),
        left,
        B::slot(&sl0[id.1 as int].stage@.last().slot),
    );
}

/// What an upload's arm hands to `upload_event`, read out of `device_pre`: the call's place, the
/// latest host unit's `Done`, the device it writes and the staging slots of its device.
proof fn lemma_upload_asks<B: Backend>(
    s: Sides<B>,
    rec: (nat, Seq<EventWork>),
    id: (int, usize),
    sl0: Seq<TransferSlots<B>>,
    c: SubmissionProgress<B>,
)
    requires
        device_pre(s, rec, id.0, id.1, sl0, c),
        rec.1[id.0].work is Upload,
    ensures
        s.inv() && s.live(),
        (id.1 as int) < s.devices().len() && sl0.len() == s.devices().len(),
        s.next_on_device(id.1 as int, occurrence(rec.0, rec.1[id.0])),
        c.out.seen@ matches Some(dn) ==> dn.sid() == s.sid(),
        tokens_before_event(seen_sets(c.out.seen@), occurrence(rec.0, rec.1[id.0])),
        sets_named(s, seen_sets(c.out.seen@)),
        rec.1[id.0].work->Upload_dst.device() == s.devices()[id.1 as int].view().device,
        sl0[id.1 as int].stage@.len() > 0 ==> tokens_before_event(
            last_sets::<B>(sl0[id.1 as int].stage@.last().last@),
            occurrence(rec.0, rec.1[id.0]),
        ),
        staged_for::<B>(
            sl0[id.1 as int].stage@,
            (s.devices()[id.1 as int].view().device, s.devices()[id.1 as int].view().number),
            s.devices()[id.1 as int].view().host,
            s.sid(),
        ),
        slot_named(s, sl0[id.1 as int]),
{
    let st = sl0[id.1 as int].stage@;
    lemma_device_pre(s, rec, id.0, id.1, sl0, c);
    if st.len() > 0 {
        assert(tokens_before_event(
            last_sets::<B>(st[st.len() - 1].last@),
            occurrence(rec.0, rec.1[id.0]),
        ));
    }
}

/// An upload refused before its call, for its slot's length: nothing moved, and the carry says so.
proof fn lemma_upload_refused<B: Backend, K: HostKernel<B>>(
    s: Sides<B>,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    id: (int, usize),
    sl0: Seq<TransferSlots<B>>,
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    r: Result<(), InvocationRefused>,
)
    requires
        device_pre(s, (rec.0, rec.2), id.0, id.1, sl0, c.0),
        rec.2[id.0].work is Upload,
        r is Err && !(r->Err_0 is NothingQueued),
        c.1.out.seen == c.0.out.seen && c.1.out.placed == c.0.out.placed,
        c.1.out.lasts@ == c.0.out.lasts@ && c.1.out.reads@ == c.0.out.reads@,
        c.1.out.held@ == c.0.out.held@.push(
            (
                Seq::<ISet<Know>>::empty(),
                entry_sets::<B>(c.0.out.seen@, rec.2[id.0].work, sl0[id.1 as int]),
            ),
        ),
        c.1.out.left@ == c.0.out.left@.push(Seq::<u8>::empty()),
        c.1.out.uploads@ == c.0.out.uploads@ && c.1.out.ticket_events@ == c.0.out.ticket_events@,
    ensures
        device_post((s, s), (rec.0, rec.2), id.0, id.1, (sl0, sl0), c, r),
        device_event_carried::<B, K>((s, s), rec, id, sl0, c),
        device_tickets::<B>((s, s), (rec.0, rec.2), (id.0, id.1, false), sl0, c, r),
{
    let d = id.1;
    lemma_device_pre(s, (rec.0, rec.2), id.0, d, sl0, c.0);
    assert(sl0.update(d as int, sl0[d as int]) =~= sl0);
    lemma_device_call_none(s, d, occurrence(rec.0, rec.2[id.0]));
    lemma_upload_tickets::<B>((s, s), (rec.0, rec.2), (id.0, d, false), sl0, c, r);
    lemma_device_post::<B, K>((s, s), rec, id, sl0, sl0[d as int], c, r);
}

/// What `upload_event` answered gives all an upload's arm promises: device `id.1`'s slots are now
/// `sl`, and an entry made copies the top staging slot and holds the latest host unit's `Done` and
/// that slot's evidence.
proof fn lemma_uploaded<B: Backend, K: HostKernel<B>>(
    s: (Sides<B>, Sides<B>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    id: (int, usize),
    sl0: Seq<TransferSlots<B>>,
    sl: TransferSlots<B>,
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    r: Result<(), InvocationRefused>,
)
    requires
        device_pre(s.0, (rec.0, rec.2), id.0, id.1, sl0, c.0),
        rec.2[id.0].work is Upload,
        sl0[id.1 as int].stage@.len() > 0 ==> B::slot(
            &sl0[id.1 as int].stage@.last().slot,
        ).range.len() == rec.2[id.0].work->Upload_dst.len(),
        device_call(s.0, s.1, id.1, occurrence(rec.0, rec.2[id.0]), r is Ok),
        r matches Err(InvocationRefused::NothingQueued(_)) ==> id.0 == 0 && logs_kept(s.0, s.1),
        staged_for::<B>(
            sl.stage@,
            (s.0.devices()[id.1 as int].view().device, s.0.devices()[id.1 as int].view().number),
            s.0.devices()[id.1 as int].view().host,
            s.0.sid(),
        ),
        sl.reads@ == sl0[id.1 as int].reads@,
        sl.stage@.len() <= sl0[id.1 as int].stage@.len(),
        forall|j: int|
            0 <= j < sl.stage@.len() ==> (#[trigger] sl.stage@[j]).last
                == sl0[id.1 as int].stage@[j].last,
        r is Ok ==> sl.stage@ == sl0[id.1 as int].stage@.drop_last(),
        run_log(s.1.devices()[id.1 as int].view()) != run_log(s.0.devices()[id.1 as int].view())
            ==> ({
            let e = run_log(s.1.devices()[id.1 as int].view()).last();
            let top = sl0[id.1 as int].stage@.last();
            let dst = rec.2[id.0].work->Upload_dst;
            &&& op_entry(
                e,
                STEPS as nat,
                occurrence(rec.0, rec.2[id.0]),
                s.0.sid(),
                seen_sets(c.0.out.seen@) + last_sets::<B>(top.last@),
            )
            &&& e->Op_sent == seq![copy_sent(B::copy_code(), seq![(B::slot(&top.slot).range, dst)])]
            &&& e->Op_staged == Some(staged_mem(dst, B::slot(&top.slot).bytes))
        }),
        c.1.out.seen == c.0.out.seen && c.1.out.placed == c.0.out.placed,
        c.1.out.lasts@ == c.0.out.lasts@ && c.1.out.reads@ == c.0.out.reads@,
        c.1.out.held@ == c.0.out.held@.push(
            (
                Seq::<ISet<Know>>::empty(),
                entry_sets::<B>(c.0.out.seen@, rec.2[id.0].work, sl0[id.1 as int]),
            ),
        ),
        c.1.out.left@ == c.0.out.left@.push(Seq::<u8>::empty()),
        r is Ok ==> c.1.out.ticket_events@ == (
            c.0.out.ticket_events@.0,
            c.0.out.ticket_events@.1.push(id.0 as nat),
            c.0.out.ticket_events@.2,
        ),
        r is Ok ==> c.1.out.uploads@ == c.0.out.uploads@.push(c.1.out.uploads@.last()) && tokens(
            &c.1.out.uploads@.last(),
        ) == entry_tokens(
            s.0.sid(),
            s.0.devices()[id.1 as int].view().device,
            s.1.devices()[id.1 as int].view().log.last(),
        ) && B::ticket_on(&c.1.out.uploads@.last()) == (
            s.0.sid(),
            s.0.devices()[id.1 as int].view().device,
            s.0.devices()[id.1 as int].view().number,
        ) && (B::ticket_slot(&c.1.out.uploads@.last()) matches Some(v) && behind_copy(
            B::slot(&sl0[id.1 as int].stage@.last().slot),
            v,
        )),
        r is Err ==> c.1.out.uploads@ == c.0.out.uploads@ && c.1.out.ticket_events@
            == c.0.out.ticket_events@,
    ensures
        device_post(s, (rec.0, rec.2), id.0, id.1, (sl0, sl0.update(id.1 as int, sl)), c, r),
        device_event_carried::<B, K>(s, rec, id, sl0, c),
        device_tickets::<B>(s, (rec.0, rec.2), (id.0, id.1, false), sl0, c, r),
        r is Ok ==> slots_step::<B>(sl0, sl0.update(id.1 as int, sl), rec.2[id.0]),
{
    let d = id.1;
    lemma_device_pre(s.0, (rec.0, rec.2), id.0, d, sl0, c.0);
    if run_log(s.1.devices()[d as int].view()) != run_log(s.0.devices()[d as int].view()) {
        let top = sl0[d as int].stage@[sl0[d as int].stage@.len() - 1];
        assert(B::slot(&top.slot).bytes.len() == B::slot(&top.slot).range.len());
        lemma_upload_says::<B, K>(s, rec, id, sl0, c.0, c.1.out.left@);
    }
    if r is Ok {
        lemma_call_log(s.0, s.1, d, occurrence(rec.0, rec.2[id.0]));
        lemma_slots_step_at::<B>(sl0, d as int, sl, rec.2[id.0]);
    }
    lemma_upload_tickets::<B>(s, (rec.0, rec.2), (id.0, d, false), sl0, c, r);
    lemma_device_post::<B, K>(s, rec, id, sl0, sl, c, r);
}

/// A host unit's entry, an `Op` of its occurrence holding `h`, sending its kernel's call, the unit
/// binding and running into slot `sv` at the event's range, leaving what `left` says it left, says
/// what its event holds under kernel `k`.
proof fn lemma_host_says<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    i: int,
    who: (SessionId, DeviceId, bool),
    s: Submission,
    hl: (HeldSets, SlotBytesLeft),
    sv: SlotView,
)
    requires
        0 <= i < rec.2.len(),
        s is Op && s->Op_at == occurrence(rec.0, rec.2[i]) && s->Op_stream == STEPS,
        s->Op_waits == waits_of(who.0, hl.0.0, hl.0.1) && s->Op_known == known_of(hl.0.0, hl.0.1),
        i < hl.1.len(),
        rec.2[i].work matches Doing::Host { unit, from, dst, .. } && unit < k.1.len() && s->Op_sent
            == k.0.sent(k.1[unit as int], from.range(), dst) && k.0.binds(
            k.1[unit as int],
            frame_args(rec.1),
            from.range(),
            dst,
        ) && sv.range == dst && sv.bytes == hl.1.get(i) && k.0.runs(
            k.1[unit as int],
            from@,
            from.range(),
            sv,
        ),
    ensures
        entry_matches_event(k, rec, i, who, s, hl.0, hl.1),
{
    reveal(entry_matches_event);
    reveal(coral_spec::execution::run::entry_has);
}

/// The work `w` of a device event fits device `d` of `s`: an upload writes the device, a readback
/// reads it into an outbox as long as its source, and a copy into a kept slot or out of one has its
/// other end on the device, both ends of one length.
pub(super) closed spec fn device_work_fits<B: Backend>(
    w: Doing,
    d: usize,
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
) -> bool {
    match w {
        Doing::Upload { dst, .. } => dst.device() == s.devices()[d as int].view().device,
        Doing::Read { src, dst } => src.device() == s.devices()[d as int].view().device && dst.len()
            == src.len(),
        Doing::Keep { src, dst } => src.device() == s.devices()[d as int].view().device && dst.len()
            == src.len(),
        Doing::RestoreCopy { src, dst } => dst.device() == s.devices()[d as int].view().device
            && dst.len() == src.len(),
        _ => true,
    }
}

/// What `device_work_fits` says of a copy into a kept slot or out of one: its other end is on the
/// device, and both ends are of one length.
pub(super) proof fn lemma_kept_work_fits<B: Backend>(
    w: Doing,
    d: usize,
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
)
    requires
        device_work_fits::<B>(w, d, s, sl),
    ensures
        w matches Doing::Keep { src, dst } ==> src.device() == s.devices()[d as int].view().device
            && dst.len() == src.len(),
        w matches Doing::RestoreCopy { src, dst } ==> dst.device()
            == s.devices()[d as int].view().device && dst.len() == src.len(),
{
}

/// Event `i` on device `d` of a record whose works fit `s` fits that device.
pub(super) proof fn lemma_device_work_fits<B: Backend>(
    ws: Seq<EventWork>,
    n: nat,
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    i: int,
    d: usize,
)
    requires
        works_fit(ws, n, s),
        0 <= i < ws.len(),
        ws[i].owner == LogOwner::Device(d),
    ensures
        device_work_fits::<B>(ws[i].work, d, s, sl),
{
    assert(ws[i] == ws[i]);
}

impl<B: Backend> Sides<B> {
    /// Host unit `w.1` of `host` on host `w.0.1`, the home host of device `w.0.0`, at event `i`: it
    /// fills device `w.0.0`'s top staging slot, which must be the range `w.3` the event names, from
    /// `w.2`, and puts it back on top for the upload after it, whose `Done` the upload then holds.
    #[allow(clippy::ptr_arg, reason = "every arm takes the slots as the record's Vec, whose view its ghost frame speaks of")]
    pub(super) fn host_event<K: HostKernel<B>>(
        &mut self,
        rec: &InvocationToSubmit,
        i: usize,
        w: ((usize, usize), usize, LiveHostSlice<'_>, DevRange),
        host: (&K, &[K::Unit]),
        slots: &mut Vec<TransferSlots<B>>,
        c: &mut SubmissionProgress<B>,
    ) -> (r: Result<(), InvocationRefused>)
        requires
            old(self).inv(),
            old(self).live(),
            i < rec.events@.len(),
            record_start(rec.k as nat) == occurrence(rec.k as nat, rec.events@[i as int]) || ref_lt(
                record_start(rec.k as nat),
                occurrence(rec.k as nat, rec.events@[i as int]),
            ),
            rec.events@[i as int].owner == LogOwner::Host(w.0.1),
            rec.events@[i as int].work == (Doing::Host {
                dev: w.0.0,
                unit: w.1,
                from: w.2,
                dst: w.3,
            }),
            old(c).out.held@.len() == i && old(c).out.left@.len() == i,
            old(self).next_on_host(w.0.1 as int, occurrence(rec.k as nat, rec.events@[i as int])),
            w.0.0 < old(self).devices().len() && old(self).hosts()[w.0.1 as int].host() == old(
                self,
            ).devices()[w.0.0 as int].view().host,
            w.1 < host.1@.len() && w.2.sid() == old(self).sid() && w.2.range().device() == old(
                self,
            ).devices()[w.0.0 as int].view().host,
            host.0.binds(host.1@[w.1 as int], frame_args(rec.frame), w.2.range(), w.3),
            slots_fit::<B>(old(slots)@, *old(self)),
            slots_named(*old(self), old(slots)@),
            lasts_before::<B>(old(slots)@, record_start(rec.k as nat)),
            old(self).carry_ok(old(c), occurrence(rec.k as nat, rec.events@[i as int])),
        ensures
            host_post(
                (*old(self), *final(self)),
                (rec.k as nat, rec.events@),
                i as int,
                w.0.1,
                (old(slots)@, final(slots)@),
                (*old(c), *final(c)),
                r,
            ),
            r is Ok ==> host_event_carried(
                (*old(self), *final(self)),
                (*host.0, host.1@),
                (rec.k as nat, rec.frame, rec.events@),
                (i as int, w.0.1),
                (old(slots)@, final(slots)@),
                (*old(c), *final(c)),
            ),
            r is Err ==> *final(c) == *old(c),
            r is Ok ==> slots_step::<B>(old(slots)@, final(slots)@, rec.events@[i as int]),
            r is Ok ==> final(self).hosts().len() == old(self).hosts().len() && forall|j2: int|
                0 <= j2 < old(self).hosts().len() && j2 != w.0.1
                    ==> #[trigger] final(self).hosts()[j2] == old(self).hosts()[j2],
            r is Err ==> final(self).hosts() == old(self).hosts(),
            kept_same((old(slots)@, final(slots)@), (*old(c), *final(c))),
    {
        let ((d, owner), u, from, dst) = w;
        let at: Ghost<EventRef> = Ghost(occurrence(rec.k as nat, rec.events@[i as int]));
        let ghost e0 = record_start(rec.k as nat);
        let ghost s0 = *self;
        let ghost sid = self.sid();
        let ghost sl0 = slots@;
        let ghost c0 = *c;
        let ghost rk = (rec.k as nat, rec.events@);
        let ghost ir = (i as int, owner, d);
        proof {
            lemma_lasts_later::<B>(sl0, e0, at@);
            lemma_slots_at(s0, sl0, d as int, at@);
        }
        // The top slot is looked at before anything moves, so a refusal leaves the slots as they
        // are.
        let ghost before = sl0[d as int].stage@;
        let n = slots[d].stage.len();
        if n == 0 {
            let r = Err(no_slot(i));
            proof {
                assert(slots@ =~= sl0.update(d as int, sl0[d as int]));
                lemma_host_refused(s0, rk, ir, sl0, sl0[d as int], (c0, *c), r);
            }
            return r;
        }
        if !B::slot_range(&slots[d].stage[n - 1].slot).same(&dst) {
            let r = Err(InvocationRefused::WrongSlot(i));
            proof {
                assert(slots@ =~= sl0.update(d as int, sl0[d as int]));
                lemma_host_refused(s0, rk, ir, sl0, sl0[d as int], (c0, *c), r);
            }
            return r;
        }
        let sl = &mut slots[d];
        let st = sl.stage.remove(n - 1);
        proof {
            assert(sl.stage@ =~= before.drop_last());
            assert(st == before.last());
            lemma_staged_drop::<B>(
                before,
                (s0.devices()[d as int].view().device, s0.devices()[d as int].view().number),
                s0.devices()[d as int].view().host,
                sid,
            );
            assert(tokens_before_event(last_sets::<B>(before[before.len() - 1].last@), at@));
            assert(sets_named(s0, last_sets::<B>(before[before.len() - 1].last@)));
        }
        let slot = st.slot;
        let last = st.last;
        // The fill holds the end that stands before it, and the evidence that the last upload from
        // its slot finished; the slot keeps that for its upload.
        let tracked mut held: Seq<&Done> = Seq::tracked_empty();
        proof {
            held = fill_held::<B>(c.out.seen.borrow(), last.borrow(), sid);
            lemma_known_before_add(seen_sets(c0.out.seen@), last_sets::<B>(last@), at@);
            lemma_sets_named_add(s0, seen_sets(c0.out.seen@), last_sets::<B>(last@));
            lemma_waits_ok(s0, Seq::<&B::Ticket>::empty(), held, at@);
        }
        let ghost hd = held;
        let ghost lastv = last@;
        let call = (at, Ghost(frame_args(rec.frame)));
        let (done, filled) = self.host_unit(
            (d, owner),
            (host.0, &host.1[u]),
            call,
            from,
            slot,
            Tracked(held),
        );
        let ghost s1 = *self;
        let ghost fsv = B::slot(&filled);
        let refilled = StagingSlot { slot: filled, last };
        sl.stage.push(refilled);
        let ghost sl1 = slots@[d as int];
        c.out.seen = Tracked(Some(SeenEnd::of(done.get())));
        c.out.held = Ghost(
            c.out.held@.push((Seq::<ISet<Know>>::empty(), fill_sets::<B>(c0.out.seen@, lastv))),
        );
        c.out.left = Ghost(c.out.left@.push(fsv.bytes));
        proof {
            // What the unit's entry says, proved apart: the refill below reads none of the facts
            // that this rests on.
            let hl = (
                (Seq::<ISet<Know>>::empty(), fill_sets::<B>(c0.out.seen@, lastv)),
                c.out.left@,
            );
            let who = (sid, s0.hosts()[owner as int].host(), s0.uses_copy_stream());
            assert(entry_matches_event(
                (*host.0, host.1@),
                (rec.k as nat, rec.frame, rec.events@),
                i as int,
                who,
                s1.hosts()[owner as int].log().last(),
                hl.0,
                hl.1,
            )) by {
                assert forall|j: int| 0 <= j < hd.len() implies (#[trigger] hd[j]).tokens()
                    == done_sets(hd)[j] && hd[j].sid() == sid by {
                    lemma_held_of_elim(hd, sid, j);
                }
                lemma_held(Seq::empty(), hd, sid, Seq::<ISet<Know>>::empty(), done_sets(hd));
                c0.out.left@.lemma_push(fsv.bytes);
                lemma_host_says::<B, K>(
                    (*host.0, host.1@),
                    (rec.k as nat, rec.frame, rec.events@),
                    i as int,
                    who,
                    s1.hosts()[owner as int].log().last(),
                    hl,
                    fsv,
                );
            }
            assert(slots@ =~= sl0.update(d as int, sl1));
            assert(sl1.stage@ =~= before.drop_last().push(refilled));
            lemma_host_refill((s0, *self), rk, ir, sl0, sl1, (c0, *c), refilled);
            assert(host_event_carried(
                (s0, *self),
                (*host.0, host.1@),
                (rec.k as nat, rec.frame, rec.events@),
                (i as int, owner),
                (sl0, slots@),
                (c0, *c),
            )) by {
                reveal(host_event_carried);
            }
        }
        Ok(())
    }

    /// The device entry of event `i.0` on device `i.1`: packed and launched (with a ticket when
    /// `ticket`), uploaded from the device's top staging slot, or read back into its top readback
    /// slot, holding the latest host unit's `Done`.
    #[allow(clippy::extra_unused_type_parameters, reason = "K names the host kernel only in the ghost promise (device_event_carried); the plain build erases it")]
    #[allow(clippy::ptr_arg, reason = "every arm takes the slots as the record's Vec, whose view its ghost frame speaks of")]
    pub(super) fn device_event<K: HostKernel<B>>(
        &mut self,
        rec: &InvocationToSubmit,
        i: (usize, usize),
        ev: &EventWork<'_>,
        ticket: bool,
        slots: &mut Vec<TransferSlots<B>>,
        c: &mut SubmissionProgress<B>,
    ) -> (r: Result<(), InvocationRefused>)
        requires
            device_pre(
                *old(self),
                (rec.k as nat, rec.events@),
                i.0 as int,
                i.1,
                old(slots)@,
                *old(c),
            ),
            kept_good(*old(self), old(slots)@, record_start(rec.k as nat)),
            *ev == rec.events@[i.0 as int],
        ensures
            device_post(
                (*old(self), *final(self)),
                (rec.k as nat, rec.events@),
                i.0 as int,
                i.1,
                (old(slots)@, final(slots)@),
                (*old(c), *final(c)),
                r,
            ),
            device_event_carried::<B, K>(
                (*old(self), *final(self)),
                (rec.k as nat, rec.frame, rec.events@),
                (i.0 as int, i.1),
                old(slots)@,
                (*old(c), *final(c)),
            ),
            device_tickets::<B>(
                (*old(self), *final(self)),
                (rec.k as nat, rec.events@),
                (i.0 as int, i.1, ticket),
                old(slots)@,
                (*old(c), *final(c)),
                r,
            ),
            r is Ok ==> slots_step::<B>(old(slots)@, final(slots)@, rec.events@[i.0 as int]),
            rec.events@[i.0 as int].work is Read && run_log(
                final(self).devices()[i.1 as int].view(),
            ) != run_log(old(self).devices()[i.1 as int].view()) ==> old(
                slots,
            )@[i.1 as int].reads@.len() > 0 && B::slot(
                &old(slots)@[i.1 as int].reads@.last().slot,
            ).range == rec.events@[i.0 as int].work->Read_dst,
            !is_host_cache_copy(rec.events@[i.0 as int].work) ==> kept_same(
                (old(slots)@, final(slots)@),
                (*old(c), *final(c)),
            ),
            is_host_cache_copy(rec.events@[i.0 as int].work) ==> kept_said(
                (*old(self), *final(self)),
                (rec.k as nat, rec.events@),
                i.0 as int,
                (old(slots)@, final(slots)@),
                (*old(c), *final(c)),
                r,
            ),
    {
        proof {
            reveal(device_pre);
        }
        let r = match &ev.work {
            Doing::Launch(launches) => self.launch_arm::<K>(rec, i, launches, ticket, slots, c),
            Doing::Upload { dst, .. } => self.upload_arm::<K>(rec, i, dst, slots, c),
            Doing::Read { src, dst } => self.read_arm::<K>(rec, i, (src, dst), slots, c),
            Doing::Keep { src, dst } => self.kept_arm::<K>(rec, i, (src, dst), false, slots, c),
            Doing::RestoreCopy { src, dst } => self.kept_arm::<K>(
                rec,
                i,
                (dst, src),
                true,
                slots,
                c,
            ),
            Doing::Host { .. } => {
                proof {
                    assert(false);
                }
                Ok(())
            },
        };
        proof {
            reveal(device_tickets);
        }
        r
    }

    /// Device event `i.0` on device `i.1`, a launch of `launches`.
    #[allow(clippy::extra_unused_type_parameters, reason = "K names the host kernel only in the ghost promise (device_event_carried); the plain build erases it")]
    #[allow(clippy::ptr_arg, reason = "every arm takes the slots as the record's Vec, whose view its ghost frame speaks of")]
    fn launch_arm<K: HostKernel<B>>(
        &mut self,
        rec: &InvocationToSubmit,
        i: (usize, usize),
        launches: &[LaunchData],
        ticket: bool,
        slots: &mut Vec<TransferSlots<B>>,
        c: &mut SubmissionProgress<B>,
    ) -> (r: Result<(), InvocationRefused>)
        requires
            device_pre(
                *old(self),
                (rec.k as nat, rec.events@),
                i.0 as int,
                i.1,
                old(slots)@,
                *old(c),
            ),
            rec.events@[i.0 as int].work == Doing::Launch(launches),
        ensures
            device_post(
                (*old(self), *final(self)),
                (rec.k as nat, rec.events@),
                i.0 as int,
                i.1,
                (old(slots)@, final(slots)@),
                (*old(c), *final(c)),
                r,
            ),
            device_event_carried::<B, K>(
                (*old(self), *final(self)),
                (rec.k as nat, rec.frame, rec.events@),
                (i.0 as int, i.1),
                old(slots)@,
                (*old(c), *final(c)),
            ),
            device_tickets::<B>(
                (*old(self), *final(self)),
                (rec.k as nat, rec.events@),
                (i.0 as int, i.1, ticket),
                old(slots)@,
                (*old(c), *final(c)),
                r,
            ),
            r is Ok ==> slots_step::<B>(old(slots)@, final(slots)@, rec.events@[i.0 as int]),
            kept_same((old(slots)@, final(slots)@), (*old(c), *final(c))),
    {
        let (i, d) = i;
        let at: Ghost<EventRef> = Ghost(occurrence(rec.k as nat, rec.events@[i as int]));
        let ghost s0 = *self;
        let ghost sid = self.sid();
        let ghost sl0 = slots@;
        let ghost c0 = *c;
        let ghost rk = (rec.k as nat, rec.events@);
        let ghost rk3 = (rec.k as nat, rec.frame, rec.events@);
        let ghost id = (i as int, d);
        let ghost dev = self.devices()[d as int].view().device;
        let ghost h = (
            Seq::<ISet<Know>>::empty(),
            entry_sets::<B>(c.out.seen@, rec.events@[i as int].work, slots@[d as int]),
        );
        let tracked mut held: Seq<&Done> = Seq::tracked_empty();
        proof {
            lemma_device_pre(s0, rk, i as int, d, sl0, c0);
            held = seen_held(c.out.seen.borrow(), sid);
        }
        let ghost hd = held;
        let x = PackIn { launches, frame: &rec.frame };
        let ghost a0 = c.out.ticket_events@;
        let r = self.launch_event(at, (i, d), &x, ticket, &mut c.out.lasts, Tracked(held));
        c.out.ticket_events = Ghost(
            if r is Ok && ticket {
                (a0.0.push(i as nat), a0.1, a0.2)
            } else {
                a0
            },
        );
        c.out.held = Ghost(c.out.held@.push(h));
        c.out.left = Ghost(c.out.left@.push(Seq::<u8>::empty()));
        proof {
            assert(sl0.update(d as int, sl0[d as int]) =~= sl0);
            assert(entry_sets::<B>(c0.out.seen@, rec.events@[i as int].work, sl0[d as int])
                == seen_sets(c0.out.seen@));
            if run_log(self.devices()[d as int].view()) != run_log(s0.devices()[d as int].view()) {
                lemma_device_says::<B, K>(
                    rk3,
                    i as int,
                    (sid, dev, s0.uses_copy_stream()),
                    run_log(self.devices()[d as int].view()).last(),
                    h,
                    c.out.left@,
                    arbitrary(),
                );
            }
            if r is Ok {
                lemma_call_log(s0, *self, d, at@);
            }
            if r is Ok {
                lemma_slots_step_at::<B>(sl0, d as int, sl0[d as int], rec.events@[i as int]);
            }
            assert(device_tickets::<B>((s0, *self), rk, (i as int, d, ticket), sl0, (c0, *c), r))
                by {
                reveal(device_tickets);
            }
            lemma_device_post::<B, K>((s0, *self), rk3, id, sl0, sl0[d as int], (c0, *c), r);
        }
        r
    }

    /// Device event `i.0` on device `i.1`, an upload into `dst` from the top staging slot.
    #[allow(clippy::extra_unused_type_parameters, reason = "K names the host kernel only in the ghost promise (device_event_carried); the plain build erases it")]
    #[allow(clippy::ptr_arg, reason = "every arm takes the slots as the record's Vec, whose view its ghost frame speaks of")]
    fn upload_arm<K: HostKernel<B>>(
        &mut self,
        rec: &InvocationToSubmit,
        i: (usize, usize),
        dst: &DevRange,
        slots: &mut Vec<TransferSlots<B>>,
        c: &mut SubmissionProgress<B>,
    ) -> (r: Result<(), InvocationRefused>)
        requires
            device_pre(
                *old(self),
                (rec.k as nat, rec.events@),
                i.0 as int,
                i.1,
                old(slots)@,
                *old(c),
            ),
            rec.events@[i.0 as int].work matches Doing::Upload { dst: dd, .. } && dd == *dst,
        ensures
            device_post(
                (*old(self), *final(self)),
                (rec.k as nat, rec.events@),
                i.0 as int,
                i.1,
                (old(slots)@, final(slots)@),
                (*old(c), *final(c)),
                r,
            ),
            device_event_carried::<B, K>(
                (*old(self), *final(self)),
                (rec.k as nat, rec.frame, rec.events@),
                (i.0 as int, i.1),
                old(slots)@,
                (*old(c), *final(c)),
            ),
            device_tickets::<B>(
                (*old(self), *final(self)),
                (rec.k as nat, rec.events@),
                (i.0 as int, i.1, false),
                old(slots)@,
                (*old(c), *final(c)),
                r,
            ),
            r is Ok ==> slots_step::<B>(old(slots)@, final(slots)@, rec.events@[i.0 as int]),
            kept_same((old(slots)@, final(slots)@), (*old(c), *final(c))),
    {
        let (i, d) = i;
        let at: Ghost<EventRef> = Ghost(occurrence(rec.k as nat, rec.events@[i as int]));
        let ghost s0 = *self;
        let ghost sid = self.sid();
        let ghost sl0 = slots@;
        let ghost c0 = *c;
        let ghost rk = (rec.k as nat, rec.events@);
        let ghost rk3 = (rec.k as nat, rec.frame, rec.events@);
        let ghost id = (i as int, d);
        let ghost h = (
            Seq::<ISet<Know>>::empty(),
            entry_sets::<B>(c.out.seen@, rec.events@[i as int].work, slots@[d as int]),
        );
        let tracked mut held: Seq<&Done> = Seq::tracked_empty();
        proof {
            lemma_upload_asks(s0, rk, id, sl0, c0);
            held = seen_held(c.out.seen.borrow(), sid);
        }
        let sl = &mut slots[d];
        if !sl.stage.is_empty() && B::slot_range(&sl.stage[sl.stage.len() - 1].slot).length()
            != dst.length() {
            let r = Err(InvocationRefused::SlotLength(i));
            c.out.held = Ghost(c.out.held@.push(h));
            c.out.left = Ghost(c.out.left@.push(Seq::<u8>::empty()));
            proof {
                assert(slots@ =~= sl0);
                lemma_upload_refused::<B, K>(s0, rk3, id, sl0, (c0, *c), r);
            }
            return r;
        }
        let ghost a0 = c.out.ticket_events@;
        let r = self.upload_event(at, (i, d), dst, sl, &mut c.out.uploads, Tracked(held));
        let ghost sl1 = slots@[d as int];
        c.out.ticket_events = Ghost(
            if r is Ok {
                (a0.0, a0.1.push(i as nat), a0.2)
            } else {
                a0
            },
        );
        c.out.held = Ghost(c.out.held@.push(h));
        c.out.left = Ghost(c.out.left@.push(Seq::<u8>::empty()));
        proof {
            assert(slots@ =~= sl0.update(d as int, sl1));
            lemma_uploaded::<B, K>((s0, *self), rk3, id, sl0, sl1, (c0, *c), r);
        }
        r
    }

    /// Device event `i.0` on device `i.1`, a readback from `w.0` into the outbox `w.1`, the top
    /// readback slot.
    #[allow(clippy::extra_unused_type_parameters, reason = "K names the host kernel only in the ghost promise (device_event_carried); the plain build erases it")]
    #[allow(clippy::ptr_arg, reason = "every arm takes the slots as the record's Vec, whose view its ghost frame speaks of")]
    fn read_arm<K: HostKernel<B>>(
        &mut self,
        rec: &InvocationToSubmit,
        i: (usize, usize),
        w: (&DevRange, &DevRange),
        slots: &mut Vec<TransferSlots<B>>,
        c: &mut SubmissionProgress<B>,
    ) -> (r: Result<(), InvocationRefused>)
        requires
            device_pre(
                *old(self),
                (rec.k as nat, rec.events@),
                i.0 as int,
                i.1,
                old(slots)@,
                *old(c),
            ),
            rec.events@[i.0 as int].work matches Doing::Read { src: ss, dst: dd } && ss == *w.0
                && dd == *w.1,
        ensures
            device_post(
                (*old(self), *final(self)),
                (rec.k as nat, rec.events@),
                i.0 as int,
                i.1,
                (old(slots)@, final(slots)@),
                (*old(c), *final(c)),
                r,
            ),
            device_event_carried::<B, K>(
                (*old(self), *final(self)),
                (rec.k as nat, rec.frame, rec.events@),
                (i.0 as int, i.1),
                old(slots)@,
                (*old(c), *final(c)),
            ),
            device_tickets::<B>(
                (*old(self), *final(self)),
                (rec.k as nat, rec.events@),
                (i.0 as int, i.1, false),
                old(slots)@,
                (*old(c), *final(c)),
                r,
            ),
            r is Ok ==> slots_step::<B>(old(slots)@, final(slots)@, rec.events@[i.0 as int]),
            kept_same((old(slots)@, final(slots)@), (*old(c), *final(c))),
            rec.events@[i.0 as int].work is Read && run_log(
                final(self).devices()[i.1 as int].view(),
            ) != run_log(old(self).devices()[i.1 as int].view()) ==> old(
                slots,
            )@[i.1 as int].reads@.len() > 0 && B::slot(
                &old(slots)@[i.1 as int].reads@.last().slot,
            ).range == rec.events@[i.0 as int].work->Read_dst,
    {
        let (i, d) = i;
        let at: Ghost<EventRef> = Ghost(occurrence(rec.k as nat, rec.events@[i as int]));
        let ghost s0 = *self;
        let ghost sid = self.sid();
        let ghost sl0 = slots@;
        let ghost c0 = *c;
        let ghost rk = (rec.k as nat, rec.events@);
        let ghost rk3 = (rec.k as nat, rec.frame, rec.events@);
        let ghost id = (i as int, d);
        let ghost dev = self.devices()[d as int].view().device;
        let ghost h = (
            Seq::<ISet<Know>>::empty(),
            entry_sets::<B>(c.out.seen@, rec.events@[i as int].work, slots@[d as int]),
        );
        let tracked mut held: Seq<&Done> = Seq::tracked_empty();
        proof {
            lemma_device_pre(s0, rk, i as int, d, sl0, c0);
            held = seen_held(c.out.seen.borrow(), sid);
        }
        let ghost hd = held;
        let sl = &mut slots[d];
        proof {
            assert(sl.reads@.len() > 0 ==> tokens_before_event(
                box_sets(sl.reads@.last().last@),
                at@,
            )) by {
                if sl.reads@.len() > 0 {
                    assert(sl.reads@.last() == sl0[d as int].reads@[sl.reads@.len() - 1]);
                }
            }
        }
        let ghost a0 = c.out.ticket_events@;
        let r = match self.read_event(at, (i, d), w, sl, Tracked(held)) {
            Ok(t) => {
                c.out.reads.push(t);
                Ok(())
            },
            Err(e) => Err(e),
        };
        let ghost sl1 = slots@[d as int];
        c.out.ticket_events = Ghost(
            if r is Ok {
                (a0.0, a0.1, a0.2.push(i as nat))
            } else {
                a0
            },
        );
        c.out.held = Ghost(c.out.held@.push(h));
        c.out.left = Ghost(c.out.left@.push(Seq::<u8>::empty()));
        proof {
            assert(slots@ =~= sl0.update(d as int, sl1));
            if run_log(self.devices()[d as int].view()) != run_log(s0.devices()[d as int].view()) {
                lemma_device_says::<B, K>(
                    rk3,
                    i as int,
                    (sid, dev, s0.uses_copy_stream()),
                    run_log(self.devices()[d as int].view()).last(),
                    h,
                    c.out.left@,
                    arbitrary(),
                );
            }
            if r is Ok {
                lemma_call_log(s0, *self, d, at@);
            }
            if r is Ok {
                lemma_slots_step_at::<B>(sl0, d as int, sl1, rec.events@[i as int]);
            }
            assert(device_tickets::<B>((s0, *self), rk, (i as int, d, false), sl0, (c0, *c), r))
                by {
                reveal(device_tickets);
            }
            lemma_device_post::<B, K>((s0, *self), rk3, id, sl0, sl1, (c0, *c), r);
        }
        r
    }

    /// The launch at occurrence `at` of event `i.0` on device `i.1`, packed from `x`, holding
    /// `held`; its ticket, when `ticket`, goes into `lasts`.
    fn launch_event(
        &mut self,
        at: Ghost<EventRef>,
        i: (usize, usize),
        x: &PackIn,
        ticket: bool,
        lasts: &mut Vec<(usize, B::Ticket)>,
        held: Tracked<Seq<&Done>>,
    ) -> (r: Result<(), InvocationRefused>)
        requires
            old(self).inv(),
            old(self).next_on_device(i.1 as int, at@),
            old(self).live(),
            dones_of_session(held@, old(self).sid()),
            tokens_before_event(done_sets(held@), at@),
            sets_named(*old(self), done_sets(held@)),
        ensures
            device_call(*old(self), *final(self), i.1, at@, r is Ok),
            r matches Err(InvocationRefused::NothingQueued(_)) ==> i.0 == 0 && logs_kept(
                *old(self),
                *final(self),
            ),
            r is Ok && ticket ==> final(lasts)@ == old(lasts)@.push(final(lasts)@.last())
                && final(lasts)@.last().0 == i.1 && tokens(&final(lasts)@.last().1) == entry_tokens(
                old(self).sid(),
                old(self).devices()[i.1 as int].view().device,
                final(self).devices()[i.1 as int].view().log.last(),
            ) && B::ticket_on(&final(lasts)@.last().1) == (
                old(self).sid(),
                old(self).devices()[i.1 as int].view().device,
                old(self).devices()[i.1 as int].view().number,
            ),
            !(r is Ok && ticket) ==> final(lasts)@ == old(lasts)@,
            run_log(final(self).devices()[i.1 as int].view()) != run_log(
                old(self).devices()[i.1 as int].view(),
            ) ==> run_log(final(self).devices()[i.1 as int].view()).last()->Op_waits == waits_of(
                old(self).sid(),
                Seq::<ISet<Know>>::empty(),
                done_sets(held@),
            ),
            run_log(final(self).devices()[i.1 as int].view()) != run_log(
                old(self).devices()[i.1 as int].view(),
            ) ==> op_entry(
                run_log(final(self).devices()[i.1 as int].view()).last(),
                STEPS as nat,
                at@,
                old(self).sid(),
                done_sets(held@),
            ) && run_log(final(self).devices()[i.1 as int].view()).last()->Op_staged is None
                && launch_packs(
                x.launches,
                old(self).devices()[i.1 as int].view().device,
                *x.frame,
                run_log(final(self).devices()[i.1 as int].view()).last()->Op_sent,
            ),
    {
        let (i, d) = i;
        let ghost s0 = *self;
        let none: Vec<&B::Ticket> = Vec::new();
        let w: Waits<B> = Waits { device: none.as_slice(), host: held, sid: Ghost(self.sid()) };
        proof {
            lemma_waits_ok(s0, w.device@, held@, at@);
        }
        let r = match self.launch(d, at, x, ticket, w) {
            Ok(t) => {
                if let Some(t) = t {
                    lasts.push((d, t));
                }
                Ok(())
            },
            Err(f) => Err(record_error(f, d, i)),
        };
        proof {
            lemma_device_call(s0, *self, d, at@, r is Ok);
            if run_log(self.devices()[d as int].view()) != run_log(s0.devices()[d as int].view()) {
                lemma_grew_op(s0, *self, d, at@, r is Ok);
            }
            if r matches Err(InvocationRefused::NothingQueued(_)) {
                assert(logs_kept(s0, *self));
            }
        }
        r
    }

    /// The upload at occurrence `at` of event `i.0` on device `i.1` into device range `dst`, from
    /// the top staging slot of `sl`, holding `held` and the evidence that the last upload from that
    /// slot finished. The slot goes back on top if the upload is refused.
    fn upload_event(
        &mut self,
        at: Ghost<EventRef>,
        i: (usize, usize),
        dst: &DevRange,
        sl: &mut TransferSlots<B>,
        uploads: &mut Vec<B::Ticket>,
        held: Tracked<Seq<&Done>>,
    ) -> (r: Result<(), InvocationRefused>)
        requires
            old(self).inv(),
            old(self).next_on_device(i.1 as int, at@),
            old(self).live(),
            dones_of_session(held@, old(self).sid()),
            tokens_before_event(done_sets(held@), at@),
            sets_named(*old(self), done_sets(held@)),
            dst.device() == old(self).devices()[i.1 as int].view().device,
            old(sl).stage@.len() > 0 ==> B::slot(&old(sl).stage@.last().slot).range.len()
                == dst.len(),
            old(sl).stage@.len() > 0 ==> tokens_before_event(
                last_sets::<B>(old(sl).stage@.last().last@),
                at@,
            ),
            staged_for::<B>(
                old(sl).stage@,
                (
                    old(self).devices()[i.1 as int].view().device,
                    old(self).devices()[i.1 as int].view().number,
                ),
                old(self).devices()[i.1 as int].view().host,
                old(self).sid(),
            ),
            slot_named(*old(self), *old(sl)),
        ensures
            device_call(*old(self), *final(self), i.1, at@, r is Ok),
            r matches Err(InvocationRefused::NothingQueued(_)) ==> i.0 == 0 && logs_kept(
                *old(self),
                *final(self),
            ),
            r is Ok ==> final(uploads)@ == old(uploads)@.push(final(uploads)@.last()) && tokens(
                &final(uploads)@.last(),
            ) == entry_tokens(
                old(self).sid(),
                old(self).devices()[i.1 as int].view().device,
                final(self).devices()[i.1 as int].view().log.last(),
            ) && B::ticket_on(&final(uploads)@.last()) == (
                old(self).sid(),
                old(self).devices()[i.1 as int].view().device,
                old(self).devices()[i.1 as int].view().number,
            ) && (B::ticket_slot(&final(uploads)@.last()) matches Some(v) && behind_copy(
                B::slot(&old(sl).stage@.last().slot),
                v,
            )),
            r is Err ==> final(uploads)@ == old(uploads)@,
            staged_for::<B>(
                final(sl).stage@,
                (
                    old(self).devices()[i.1 as int].view().device,
                    old(self).devices()[i.1 as int].view().number,
                ),
                old(self).devices()[i.1 as int].view().host,
                old(self).sid(),
            ),
            final(sl).reads@ == old(sl).reads@ && final(sl).kept@ == old(sl).kept@,
            final(sl).stage@.len() <= old(sl).stage@.len(),
            forall|j: int|
                0 <= j < final(sl).stage@.len() ==> (#[trigger] final(sl).stage@[j]).last == old(
                    sl,
                ).stage@[j].last,
            r is Ok ==> final(sl).stage@ == old(sl).stage@.drop_last(),
            run_log(final(self).devices()[i.1 as int].view()) != run_log(
                old(self).devices()[i.1 as int].view(),
            ) ==> old(sl).stage@.len() > 0 && run_log(
                final(self).devices()[i.1 as int].view(),
            ).last()->Op_waits == waits_of(
                old(self).sid(),
                Seq::<ISet<Know>>::empty(),
                done_sets(held@) + last_sets::<B>(old(sl).stage@.last().last@),
            ),
            run_log(final(self).devices()[i.1 as int].view()) != run_log(
                old(self).devices()[i.1 as int].view(),
            ) ==> op_entry(
                run_log(final(self).devices()[i.1 as int].view()).last(),
                STEPS as nat,
                at@,
                old(self).sid(),
                done_sets(held@) + last_sets::<B>(old(sl).stage@.last().last@),
            ) && run_log(final(self).devices()[i.1 as int].view()).last()->Op_sent == seq![
                copy_sent(B::copy_code(), seq![(B::slot(&old(sl).stage@.last().slot).range, *dst)]),
            ] && run_log(final(self).devices()[i.1 as int].view()).last()->Op_staged == Some(
                staged_mem(*dst, B::slot(&old(sl).stage@.last().slot).bytes),
            ),
    {
        let (i, d) = i;
        let ghost s0 = *self;
        let ghost sid = self.sid();
        let ghost before = sl.stage@;
        let st = match sl.stage.pop() {
            Some(s) => s,
            None => {
                proof {
                    lemma_device_call_none(s0, d, at@);
                    lemma_logs_kept_refl(s0);
                }
                return Err(no_slot(i));
            },
        };
        proof {
            assert(sl.stage@ =~= before.drop_last());
            assert(st == before.last());
            lemma_staged_drop::<B>(
                before,
                (s0.devices()[d as int].view().device, s0.devices()[d as int].view().number),
                s0.devices()[d as int].view().host,
                sid,
            );
            assert(sets_named(s0, last_sets::<B>(before[before.len() - 1].last@)));
            s0.lemma_home_owner(d as int);
        }
        let slot = st.slot;
        let last = st.last;
        // The upload holds its fill's Done (in `held`) and the evidence that the last upload from
        // its slot finished.
        let ghost hl = held@;
        let tracked mut both: Seq<&Done> = held.get();
        proof {
            if last@ is Some {
                let tracked e = last.borrow().tracked_borrow();
                let tracked hd = e.held_done();
                both.tracked_push(hd);
                lemma_done_sets_push(hl, hd);
                assert(seq![hd.tokens()] == last_sets::<B>(last@));
                assert forall|j: int| 0 <= j < both.len() implies (#[trigger] both[j]).sid()
                    == sid by {
                    if j < hl.len() {
                        assert(both[j] == hl[j]);
                        lemma_held_of_elim(hl, sid, j);
                    } else {
                        assert(both[j] == hd);
                    }
                }
            } else {
                assert(done_sets(hl) + last_sets::<B>(last@) =~= done_sets(hl));
                assert forall|j: int| 0 <= j < both.len() implies (#[trigger] both[j]).sid()
                    == sid by {
                    lemma_held_of_elim(hl, sid, j);
                }
            }
            assert(done_sets(both) == done_sets(hl) + last_sets::<B>(last@));
            lemma_held_of(both, sid);
            lemma_known_before_add(done_sets(hl), last_sets::<B>(last@), at@);
            lemma_sets_named_add(s0, done_sets(hl), last_sets::<B>(last@));
        }
        let none: Vec<&B::Ticket> = Vec::new();
        let w: Waits<B> = Waits {
            device: none.as_slice(),
            host: Tracked(both),
            sid: Ghost(self.sid()),
        };
        proof {
            lemma_waits_ok(s0, w.device@, both, at@);
        }
        let r = match self.upload(STEPS, d, at, slot, dst, w) {
            Ok(t) => {
                uploads.push(t);
                Ok(())
            },
            Err((f, back)) => {
                if let Some(s) = back {
                    proof {
                        lemma_staged_push::<B>(
                            before.drop_last(),
                            StagingSlot { slot: s, last },
                            (
                                s0.devices()[d as int].view().device,
                                s0.devices()[d as int].view().number,
                            ),
                            s0.devices()[d as int].view().host,
                            sid,
                        );
                    }
                    sl.stage.push(StagingSlot { slot: s, last });
                    proof {
                        assert(sl.stage@ =~= before.drop_last().push(
                            StagingSlot { slot: s, last },
                        ));
                        assert(sl.stage@[sl.stage@.len() - 1].last == before[before.len()
                            - 1].last);
                    }
                }
                Err(record_error(f, d, i))
            },
        };
        proof {
            lemma_device_call(s0, *self, d, at@, r is Ok);
            if run_log(self.devices()[d as int].view()) != run_log(s0.devices()[d as int].view()) {
                lemma_grew_op(s0, *self, d, at@, r is Ok);
            }
            assert forall|j: int| 0 <= j < sl.stage@.len() implies (#[trigger] sl.stage@[j]).last
                == before[j].last by {
                if j < before.len() - 1 {
                    assert(sl.stage@[j] == before[j]);
                }
            }
            if r matches Err(InvocationRefused::NothingQueued(_)) {
                assert(logs_kept(s0, *self));
            }
        }
        r
    }

    /// The readback at occurrence `at` of event `i.0` on device `i.1` from device range `w.0` into
    /// the top readback slot of `sl`, which must be the outbox range `w.1` the event names, holding
    /// `held`. Its ticket holds that slot; the slot goes back on top if the readback is refused.
    fn read_event(
        &mut self,
        at: Ghost<EventRef>,
        i: (usize, usize),
        w: (&DevRange, &DevRange),
        sl: &mut TransferSlots<B>,
        held: Tracked<Seq<&Done>>,
    ) -> (r: Result<B::Ticket, InvocationRefused>)
        requires
            old(self).inv(),
            old(self).next_on_device(i.1 as int, at@),
            old(self).live(),
            dones_of_session(held@, old(self).sid()),
            tokens_before_event(done_sets(held@), at@),
            sets_named(*old(self), done_sets(held@)),
            w.0.device() == old(self).devices()[i.1 as int].view().device && w.1.len() == w.0.len(),
            outboxes_fit_handle::<B>(
                old(sl).reads@,
                (
                    old(self).devices()[i.1 as int].view().device,
                    old(self).devices()[i.1 as int].view().number,
                ),
                old(self).devices()[i.1 as int].view().hosts,
                old(self).sid(),
            ),
            old(sl).reads@.len() > 0 ==> tokens_before_event(
                box_sets(old(sl).reads@.last().last@),
                at@,
            ),
            slot_named(*old(self), *old(sl)),
        ensures
            device_call(*old(self), *final(self), i.1, at@, r is Ok),
            r matches Err(InvocationRefused::NothingQueued(_)) ==> i.0 == 0 && logs_kept(
                *old(self),
                *final(self),
            ),
            outboxes_fit_handle::<B>(
                final(sl).reads@,
                (
                    old(self).devices()[i.1 as int].view().device,
                    old(self).devices()[i.1 as int].view().number,
                ),
                old(self).devices()[i.1 as int].view().hosts,
                old(self).sid(),
            ),
            final(sl).stage@ == old(sl).stage@ && final(sl).kept@ == old(sl).kept@,
            final(sl).reads@.len() <= old(sl).reads@.len(),
            forall|j: int|
                0 <= j < final(sl).reads@.len() ==> (#[trigger] final(sl).reads@[j]).last == old(
                    sl,
                ).reads@[j].last,
            r is Ok ==> final(sl).reads@ == old(sl).reads@.drop_last(),
            r is Ok ==> old(sl).reads@.len() > 0 && B::slot(&old(sl).reads@.last().slot).range
                == *w.1,
            run_log(final(self).devices()[i.1 as int].view()) != run_log(
                old(self).devices()[i.1 as int].view(),
            ) ==> old(sl).reads@.len() > 0 && B::slot(&old(sl).reads@.last().slot).range == *w.1,
            r matches Ok(t) ==> (B::ticket_slot(&t) matches Some(v) && v.range == *w.1 && v.device
                == old(self).devices()[i.1 as int].view().device && v.on == (
                old(self).sid(),
                old(self).devices()[i.1 as int].view().device,
                old(self).devices()[i.1 as int].view().number,
            ) && v.holds == Some(at@) && !v.one_copy) && tokens(&t) == entry_tokens(
                old(self).sid(),
                old(self).devices()[i.1 as int].view().device,
                final(self).devices()[i.1 as int].view().log.last(),
            ) && B::ticket_on(&t) == (
                old(self).sid(),
                old(self).devices()[i.1 as int].view().device,
                old(self).devices()[i.1 as int].view().number,
            ),
            run_log(final(self).devices()[i.1 as int].view()) != run_log(
                old(self).devices()[i.1 as int].view(),
            ) ==> old(sl).reads@.len() > 0 && run_log(
                final(self).devices()[i.1 as int].view(),
            ).last()->Op_waits == waits_of(
                old(self).sid(),
                Seq::<ISet<Know>>::empty(),
                done_sets(held@) + box_sets(old(sl).reads@.last().last@),
            ),
            run_log(final(self).devices()[i.1 as int].view()) != run_log(
                old(self).devices()[i.1 as int].view(),
            ) ==> op_entry(
                run_log(final(self).devices()[i.1 as int].view()).last(),
                STEPS as nat,
                at@,
                old(self).sid(),
                done_sets(held@) + box_sets(old(sl).reads@.last().last@),
            ) && run_log(final(self).devices()[i.1 as int].view()).last()->Op_staged is None
                && run_log(final(self).devices()[i.1 as int].view()).last()->Op_sent == seq![
                copy_sent(B::copy_code(), seq![(*w.0, *w.1)]),
            ],
    {
        let (i, d) = i;
        let ghost s0 = *self;
        let ghost sid = self.sid();
        let ghost before = sl.reads@;
        let ob = match sl.reads.pop() {
            Some(s) => s,
            None => {
                proof {
                    lemma_device_call_none(s0, d, at@);
                    lemma_logs_kept_refl(s0);
                }
                return Err(no_slot(i));
            },
        };
        proof {
            assert(sl.reads@ =~= before.drop_last());
            assert(ob == before.last());
            lemma_boxes_drop::<B>(
                before,
                (s0.devices()[d as int].view().device, s0.devices()[d as int].view().number),
                s0.devices()[d as int].view().hosts,
                sid,
            );
            assert(sets_named(s0, box_sets(before[before.len() - 1].last@)));
        }
        if !B::slot_range(&ob.slot).same(w.1) {
            sl.reads.push(ob);
            proof {
                assert(sl.reads@ =~= before);
                lemma_device_call_none(s0, d, at@);
            }
            return Err(InvocationRefused::WrongSlot(i));
        }
        let slot = ob.slot;
        let last = ob.last;
        // The readback holds the evidence that the last host read of its outbox finished.
        let ghost hl = held@;
        let tracked mut both: Seq<&Done> = held.get();
        proof {
            if last@ is Some {
                let tracked e = last.borrow().tracked_borrow();
                both.tracked_push(e);
                lemma_done_sets_push(hl, e);
                assert(seq![e.tokens()] == box_sets(last@));
                assert forall|j: int| 0 <= j < both.len() implies (#[trigger] both[j]).sid()
                    == sid by {
                    if j < hl.len() {
                        assert(both[j] == hl[j]);
                        lemma_held_of_elim(hl, sid, j);
                    } else {
                        assert(both[j] == e);
                    }
                }
            } else {
                assert(done_sets(hl) + box_sets(last@) =~= done_sets(hl));
                assert forall|j: int| 0 <= j < both.len() implies (#[trigger] both[j]).sid()
                    == sid by {
                    lemma_held_of_elim(hl, sid, j);
                }
            }
            assert(done_sets(both) == done_sets(hl) + box_sets(last@));
            lemma_held_of(both, sid);
            lemma_known_before_add(done_sets(hl), box_sets(last@), at@);
            lemma_sets_named_add(s0, done_sets(hl), box_sets(last@));
        }
        let none: Vec<&B::Ticket> = Vec::new();
        let waits: Waits<B> = Waits {
            device: none.as_slice(),
            host: Tracked(both),
            sid: Ghost(self.sid()),
        };
        proof {
            lemma_waits_ok(s0, waits.device@, both, at@);
        }
        let r = match self.submit_readback(STEPS, d, at, w.0, slot, waits) {
            Ok(t) => Ok(t),
            Err((f, back)) => {
                if let Some(s) = back {
                    proof {
                        lemma_boxes_push::<B>(
                            before.drop_last(),
                            Outbox { slot: s, last },
                            (
                                s0.devices()[d as int].view().device,
                                s0.devices()[d as int].view().number,
                            ),
                            s0.devices()[d as int].view().hosts,
                            sid,
                        );
                    }
                    sl.reads.push(Outbox { slot: s, last });
                    proof {
                        assert(sl.reads@ =~= before.drop_last().push(Outbox { slot: s, last }));
                        assert(sl.reads@[sl.reads@.len() - 1].last == before[before.len()
                            - 1].last);
                    }
                }
                Err(record_error(f, d, i))
            },
        };
        proof {
            lemma_device_call(s0, *self, d, at@, r is Ok);
            if run_log(self.devices()[d as int].view()) != run_log(s0.devices()[d as int].view()) {
                lemma_grew_op(s0, *self, d, at@, r is Ok);
            }
            assert forall|j: int| 0 <= j < sl.reads@.len() implies (#[trigger] sl.reads@[j]).last
                == before[j].last by {
                if j < before.len() - 1 {
                    assert(sl.reads@[j] == before[j]);
                }
            }
            if r matches Err(InvocationRefused::NothingQueued(_)) {
                assert(logs_kept(s0, *self));
            }
        }
        r
    }
}

} // verus!
