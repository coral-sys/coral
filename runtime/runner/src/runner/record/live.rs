//! **A session that failed logs nothing more**: the ordinary case, and that each call may be made
//! while the session is live.
//!
//! - `two_records`: two records on any number of handles leave the session live.
//! - For a host unit, a host's read, a device's and a host's `Saw`, and a submission: a lemma that
//!   says the call may be made when `*_asks` (all it asks beside `live`) holds and the session is
//!   live. The same claim of a session that is over is a planted control (`mut-live-*`): Verus must
//!   refuse it, and would accept it only if the call stopped asking for `live`.
#[cfg(verus_keep_ghost)]
use super::between::kept_rest::lemma_kept_left_all;
#[cfg(verus_keep_ghost)]
use super::between::{
    lemma_handed, lemma_may_submit, lemma_sent, ready_for_record, slots_ready_for_record,
    SubmissionStates,
};
use super::*;
#[cfg(verus_keep_ghost)]
use super::work_list::holds_unsliced_events;
#[cfg(verus_keep_ghost)]
use crate::runner::sides::{dones_back_wait, dones_of_session};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::joined::AllAbortsBegun;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host_sources::LiveHostSlice;
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::held_known;

verus! {

/// **The ordinary case**: record `recs.0` and the one after it, `recs.1`, on every handle of a
/// session at rest. The session is live after both exactly when neither was refused.
pub fn two_records<B: Backend, K: HostKernel<B>>(
    s: &mut Sides<B>,
    recs: (&InvocationToSubmit, &InvocationToSubmit),
    host: (&K, &[K::Unit]),
    runs: &ReplaySlices<'_, B>,
    slots: &mut Vec<TransferSlots<B>>,
) -> (ok: bool)
    requires
        ready_for_record(*old(s), None, recs.0.k as nat),
        slots_ready_for_record(*old(s), old(slots)@, recs.0.k as nat),
        recs.1.k == recs.0.k + 1,
        recs.0.events@.len() > 0 && recs.1.events@.len() > 0,
        events_in_order(recs.0.k as nat, recs.0.events@) && events_in_order(
            recs.1.k as nat,
            recs.1.events@,
        ),
        works_fit(recs.0.events@, host.1@.len() as nat, *old(s)) && works_fit(
            recs.1.events@,
            host.1@.len() as nat,
            *old(s),
        ),
        hosts_bind(*host.0, host.1@, recs.0.events@, frame_args(recs.0.frame)),
        hosts_bind(*host.0, host.1@, recs.1.events@, frame_args(recs.1.frame)),
        runs.at@.len() == 0,
        holds_unsliced_events(*recs.0.events, runs.at@) && holds_unsliced_events(
            *recs.1.events,
            runs.at@,
        ),
        // No kept slot: this is the case without them.
        forall|d: int| 0 <= d < old(slots)@.len() ==> (#[trigger] old(slots)@[d]).kept@.len() == 0,
    ensures
        final(s).inv(),
        final(s).live() == ok,
{
    let ghost (s0, sl0) = (*s, slots@);
    let ghost n = host.1@.len() as nat;
    let ghost (k0, ws0) = (recs.0.k as nat, recs.0.events@);
    let ghost (k1, ws1) = (recs.1.k as nat, recs.1.events@);
    proof {
        lemma_may_submit(s0, None, sl0, k0, ws0, n);
        kept_slots::lemma_none_kept(s0, sl0, record_start(k0));
        assert(slots.len() == sl0.len());
        reveal(runs_fit);
    }
    let t = match s.submit_record(recs.0, host, runs, slots, Tracked(None)) {
        Ok(t) => t,
        Err(_) => {
            return false;
        },
    };
    proof {
        let x = SubmissionStates { s: (s0, *s), k: k0, sl: (sl0, slots@), n };
        lemma_sent::<B, K>(x, ws0, t, ((*host.0, host.1@), recs.0.frame));
        lemma_handed(x, None, ws0, t);
        lemma_works_fit_same(ws1, n, s0, *s);
        lemma_may_submit(*s, t.seen@, slots@, k1, ws1, n);
        assert(sl0.len() <= usize::MAX);
        lemma_none_left(*s, (sl0, slots@), (k0, ws0), t.placed@, t, record_start(k1));
    }
    s.submit_record(recs.1, host, runs, slots, t.seen).is_ok()
}

/// A record that was given no kept slot left none, so nothing is asked of kept slots.
proof fn lemma_none_left<B: Backend>(
    s: Sides<B>,
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    rec: (nat, Seq<EventWork>),
    placed: Seq<(LogOwner, nat)>,
    t: InvocationTickets<B>,
    e: EventRef,
)
    requires
        kept_so_far(s, sl, rec, placed, t, rec.1.len() as int),
        sl.0.len() <= usize::MAX,
        forall|d: int| 0 <= d < sl.0.len() ==> (#[trigger] sl.0[d]).kept@.len() == 0,
    ensures
        kept_good(s, sl.1, e),
{
    lemma_kept_left_all(s, sl, rec, placed, t);
    assert forall|d: int| 0 <= d < sl.1.len() implies (#[trigger] sl.1[d]).kept@.len() == 0 by {
        assert(sl.1[(d as usize) as int].kept@.is_prefix_of(sl.0[d].kept@));
        assert(sl.0[d].kept@.len() == 0);
    }
    kept_slots::lemma_none_kept(s, sl.1, e);
}

/// Everything `Sides::host_unit` asks beside `live`.
spec fn unit_asks<B: Backend, K: HostKernel<B>>(
    s: Sides<B>,
    at_owner: (usize, usize),
    unit: (&K, &K::Unit),
    call: (Ghost<EventRef>, Ghost<Args>),
    from: LiveHostSlice<'_>,
    dst: B::Slot,
    held: Tracked<Seq<&Done>>,
) -> bool {
    &&& s.inv()
    &&& at_owner.0 < s.devices().len()
    &&& s.next_on_host(at_owner.1 as int, call.0@)
    &&& s.hosts()[at_owner.1 as int].host() == s.devices()[at_owner.0 as int].view().host
    &&& dones_of_session(held@, s.sid())
    &&& tokens_before_event(done_sets(held@), call.0@)
    &&& known_named(s.logs(), s.sid(), held_known(Seq::empty(), held@))
    &&& from.sid() == s.sid()
    &&& from.range().device() == s.devices()[at_owner.0 as int].view().host
    &&& B::slot(&dst).bytes.len() == B::slot(&dst).range.len()
    &&& B::slot(&dst).range.device() == s.hosts()[at_owner.1 as int].host()
    &&& B::slot(&dst).on == (
        s.sid(),
        s.devices()[at_owner.0 as int].view().device,
        s.devices()[at_owner.0 as int].view().number,
    )
    &&& unit.0.binds(*unit.1, call.1@, from.range(), B::slot(&dst).range)
}

/// While the session is live, a host unit may run.
proof fn lemma_unit_may_run<B: Backend, K: HostKernel<B>>(
    s: &mut Sides<B>,
    at_owner: (usize, usize),
    unit: (&K, &K::Unit),
    call: (Ghost<EventRef>, Ghost<Args>),
    from: LiveHostSlice<'_>,
    dst: B::Slot,
    held: Tracked<Seq<&Done>>,
)
    requires
        unit_asks(*s, at_owner, unit, call, from, dst, held),
        s.live(),
    ensures
        call_requires(Sides::<B>::host_unit::<K>, (s, at_owner, unit, call, from, dst, held)),
{
}

/// Everything `Sides::saw` asks beside `live`: device `d`'s own handle still works.
spec fn saw_asks<B: Backend>(s: Sides<B>, d: usize, done: Tracked<Seq<&B::Completed>>) -> bool {
    &&& s.inv()
    &&& d < s.devices().len() && s.devices()[d as int].view().usable
    &&& forall|i: int|
        0 <= i < done@.len() ==> (#[trigger] done@[i]).done().sid() == s.sid()
            && done@[i].done().dev() == s.devices()[d as int].view().device
    &&& known_named(s.logs(), s.sid(), known_of(Seq::empty(), done_sets(done@)))
}

/// While the session is live, a device may note what it saw.
proof fn lemma_saw_may_run<B: Backend>(
    s: &mut Sides<B>,
    d: usize,
    done: Tracked<Seq<&B::Completed>>,
)
    requires
        saw_asks(*s, d, done),
        s.live(),
    ensures
        call_requires(Sides::<B>::saw, (s, d, done)),
{
}

/// Everything `Sides::host_read` asks beside `live`: device `at_row.0`, whose readback filled the
/// slot, still works.
spec fn read_asks<B: Backend>(
    s: Sides<B>,
    at_owner: (usize, usize),
    at: Ghost<EventRef>,
    view: Ghost<DevRange>,
    src: B::Slot,
    held: Tracked<Seq<&Done>>,
) -> bool {
    let dev = s.devices()[at_owner.0 as int].view();
    &&& s.inv()
    &&& at_owner.0 < s.devices().len() && dev.usable
    &&& s.next_on_host(at_owner.1 as int, at@)
    &&& dones_of_session(held@, s.sid())
    &&& tokens_before_event(done_sets(held@), at@)
    &&& known_named(s.logs(), s.sid(), held_known(Seq::empty(), held@))
    &&& B::slot(&src).range == view@ && B::slot(&src).on == (s.sid(), dev.device, dev.number)
    &&& view@.device() == s.hosts()[at_owner.1 as int].host() && dev.hosts.contains(view@.device())
    &&& B::slot(&src).holds matches Some(rb) && dones_back_wait(held@, s.sid(), dev.device, rb)
}

/// While the session is live, the host may read a slot that a readback filled.
proof fn lemma_read_may_run<B: Backend>(
    s: &mut Sides<B>,
    at_owner: (usize, usize),
    call: (Ghost<EventRef>, Ghost<Seq<u8>>),
    view: Ghost<DevRange>,
    src: B::Slot,
    held: Tracked<Seq<&Done>>,
)
    requires
        read_asks(*s, at_owner, call.0, view, src, held),
        s.live(),
    ensures
        call_requires(Sides::<B>::host_read, (s, at_owner, call, view, src, held)),
{
}

/// Everything that `Sides::host_saw` asks beside `live`.
spec fn host_saw_asks<B: Backend>(s: Sides<B>, owner: usize, dones: Tracked<Seq<&Done>>) -> bool {
    &&& s.inv()
    &&& owner < s.hosts().len()
    &&& dones_of_session(dones@, s.sid())
    &&& forall|i: int|
        0 <= i < dones@.len() ==> (#[trigger] dones@[i]).dev() == s.hosts()[owner as int].host()
    &&& known_named(s.logs(), s.sid(), held_known(Seq::empty(), dones@))
}

/// While the session is live, a host may note what it saw.
proof fn lemma_host_saw_may_run<B: Backend>(
    s: &mut Sides<B>,
    owner: usize,
    dones: Tracked<Seq<&Done>>,
)
    requires
        host_saw_asks(*s, owner, dones),
        s.live(),
    ensures
        call_requires(Sides::<B>::host_saw, (s, owner, dones)),
{
}

/// Everything `Sides::submit_record` asks beside `live`, every handle still working (as after
/// `NothingQueued`).
spec fn submit_asks<B: Backend, K: HostKernel<B>>(
    s: Sides<B>,
    rec: InvocationToSubmit,
    host: (&K, &[K::Unit]),
    runs: ReplaySlices<'_, B>,
    slots: Seq<TransferSlots<B>>,
    seen: Tracked<Option<SeenEnd>>,
) -> bool {
    let (k, ws) = (rec.k as nat, rec.events@);
    &&& s.inv()
    &&& forall|d: int| 0 <= d < s.devices().len() ==> (#[trigger] s.devices()[d]).view().usable
    &&& ws.len() > 0 && events_in_order(k, ws) && ready_from(s, k, ws, 0)
    &&& seen@ matches Some(d) ==> d.sid() == s.sid()
    &&& tokens_before_event(seen_sets(seen@), record_start(k)) && sets_named(s, seen_sets(seen@))
    &&& lasts_before::<B>(slots, record_start(k)) && slots_named(s, slots) && slots_fit::<B>(
        slots,
        s,
    ) && kept_good(s, slots, record_start(k))
    &&& works_fit(ws, host.1@.len() as nat, s) && hosts_bind(
        *host.0,
        host.1@,
        ws,
        frame_args(rec.frame),
    )
    &&& runs_fit(s, (k, rec.frame, ws), runs) && holds_unsliced_events(*rec.events, runs.at@)
}

/// While the session is live, a record may be submitted.
proof fn lemma_submit_may_run<B: Backend, K: HostKernel<B>>(
    s: &mut Sides<B>,
    rec: &InvocationToSubmit,
    host: (&K, &[K::Unit]),
    runs: &ReplaySlices<'_, B>,
    slots: &mut Vec<TransferSlots<B>>,
    seen: Tracked<Option<SeenEnd>>,
)
    requires
        submit_asks(*s, *rec, host, *runs, slots@, seen),
        s.live(),
    ensures
        call_requires(Sides::<B>::submit_record::<K>, (s, rec, host, runs, slots, seen)),
{
}

} // verus!
