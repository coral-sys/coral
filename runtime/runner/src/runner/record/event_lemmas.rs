//! The proof steps of a record's events: the logs only grow, the evidence stays named, the slots
//! stay fitting, and what each event's call gives closes its promise (`device_post`,
//! `device_event_carried`, `host_post`, `host_event_carried`).
use super::*;
#[cfg(verus_keep_ghost)]
use super::events::device_work_fits;
#[cfg(verus_keep_ghost)]
use crate::runner::held::{
    lemma_entry_named, lemma_known_named_grows, lemma_known_of_named, logs_extended, tickets_in,
};
#[cfg(verus_keep_ghost)]
use crate::runner::sides::{
    dev_call, dones_of_session, lemma_entry_known_before, lemma_held_of, lemma_held_of_elim,
    lemma_known_before_add, lemma_known_before_empty, lemma_known_before_later,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::same;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::{ticket_sets, waits_in};
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::held_known;

verus! {

/// Evidence before `e1` is before every later `e2`.
pub(super) proof fn lemma_lasts_later<B: Backend>(
    slots: Seq<TransferSlots<B>>,
    e1: EventRef,
    e2: EventRef,
)
    requires
        lasts_before::<B>(slots, e1),
        e1 == e2 || ref_lt(e1, e2),
    ensures
        lasts_before::<B>(slots, e2),
{
    reveal(lasts_before);
    assert forall|d: int, j: int|
        0 <= d < slots.len() && 0 <= j < slots[d].stage@.len() implies tokens_before_event(
        last_sets::<B>((#[trigger] slots[d].stage@[j]).last@),
        e2,
    ) by {
        lemma_known_before_later(last_sets::<B>(slots[d].stage@[j].last@), e1, e2);
    }
    assert forall|d: int, j: int|
        0 <= d < slots.len() && 0 <= j < slots[d].reads@.len() implies tokens_before_event(
        box_sets((#[trigger] slots[d].reads@[j]).last@),
        e2,
    ) by {
        lemma_known_before_later(box_sets(slots[d].reads@[j].last@), e1, e2);
    }
}

// ---------------------------------------------------------------- The logs
/// The logs of `s`: each device's run log at its id, each host's log at its id, and nothing else.
pub(super) proof fn lemma_logs_at<B: Backend>(s: Sides<B>)
    requires
        s.inv(),
    ensures
        forall|d: int|
            0 <= d < s.devices().len() ==> s.logs().contains_key(
                (#[trigger] s.devices()[d]).view().device,
            ) && s.logs()[s.devices()[d].view().device] == run_log(s.devices()[d].view()),
        forall|j: int|
            0 <= j < s.hosts().len() ==> s.logs().contains_key((#[trigger] s.hosts()[j]).host())
                && s.logs()[s.hosts()[j].host()] == s.hosts()[j].log(),
        forall|x: DeviceId| #[trigger]
            s.logs().contains_key(x) ==> (exists|d: int|
                0 <= d < s.devices().len() && #[trigger] s.devices()[d].view().device == x) || (
            exists|j: int| 0 <= j < s.hosts().len() && #[trigger] s.hosts()[j].host() == x),
{
    s.lemma_logs_are_logs(s.logs());
    reveal(Sides::logs_are);
}

/// A step only grew the logs if it left every log as it was or added one entry to the log of
/// `owner`, and left the handle or side of every other device and host as it was.
pub(super) proof fn lemma_logs_grew<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    at: EventRef,
    owner: LogOwner,
)
    requires
        s0.inv(),
        s1.inv(),
        same_owners(s0, s1),
        logs_kept(s0, s1) || stepped(s0, s1, at, owner),
        match owner {
            LogOwner::Device(d) => s1.hosts() == s0.hosts() && forall|d2: int|
                0 <= d2 < s0.devices().len() && d2 != d ==> #[trigger] s1.devices()[d2]
                    == s0.devices()[d2],
            LogOwner::Host(j) => s1.devices() == s0.devices() && forall|j2: int|
                0 <= j2 < s0.hosts().len() && j2 != j ==> #[trigger] s1.hosts()[j2]
                    == s0.hosts()[j2],
        },
    ensures
        logs_extended(s0.logs(), s1.logs()),
{
    lemma_logs_at(s0);
    lemma_logs_at(s1);
    reveal(same_handle);
    reveal(logs_extended);
    assert forall|x: DeviceId| #[trigger] s0.logs().contains_key(x) implies s1.logs().contains_key(
        x,
    ) && s0.logs()[x].is_prefix_of(s1.logs()[x]) by {
        if exists|d: int|
            0 <= d < s0.devices().len() && #[trigger] s0.devices()[d].view().device == x {
            let d = choose|d: int|
                0 <= d < s0.devices().len() && #[trigger] s0.devices()[d].view().device == x;
            assert(same_handle(s0.devices()[d].view(), s1.devices()[d].view()));
            assert(s1.devices()[d].view().device == x);
            let l0 = run_log(s0.devices()[d].view());
            let l1 = run_log(s1.devices()[d].view());
            assert(s0.logs()[x] == l0);
            assert(s1.logs()[x] == l1);
            if owner matches LogOwner::Device(dd) && dd as int == d {
                if logs_kept(s0, s1) {
                    assert(l1 == l0);
                } else {
                    assert(log_of(s1, owner) == l1);
                    assert(log_of(s0, owner) == l0);
                    assert(l1 == l0.push(l1.last()));
                }
            } else {
                assert(s1.devices()[d] == s0.devices()[d]);
                assert(l1 == l0);
            }
            assert(l1.subrange(0, l0.len() as int) =~= l0);
        } else {
            let j = choose|j: int|
                0 <= j < s0.hosts().len() && #[trigger] s0.hosts()[j].host() == x;
            assert(s1.hosts()[j].host() == x);
            let l0 = s0.hosts()[j].log();
            let l1 = s1.hosts()[j].log();
            assert(s0.logs()[x] == l0);
            assert(s1.logs()[x] == l1);
            if owner matches LogOwner::Host(jj) && jj as int == j {
                if logs_kept(s0, s1) {
                    assert(l1 == l0);
                } else {
                    assert(log_of(s1, owner) == l1);
                    assert(log_of(s0, owner) == l0);
                    assert(l1 == l0.push(l1.last()));
                }
            } else {
                assert(s1.hosts()[j] == s0.hosts()[j]);
                assert(l1 == l0);
            }
            assert(l1.subrange(0, l0.len() as int) =~= l0);
        }
    }
}

/// Nothing moved: every log is as it was.
pub(super) proof fn lemma_logs_kept_refl<B: Backend>(s: Sides<B>)
    ensures
        logs_kept(s, s),
{
}

// ---------------------------------------------------------------- Evidence named in the logs
/// Named evidence stays named while the logs only grow.
pub(super) proof fn lemma_sets_named_grow<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    ss: Seq<ISet<Know>>,
)
    requires
        sets_named(s0, ss),
        logs_extended(s0.logs(), s1.logs()),
        s1.sid() == s0.sid() && s1.uses_copy_stream() == s0.uses_copy_stream(),
    ensures
        sets_named(s1, ss),
{
    assert forall|i: int| 0 <= i < ss.len() implies known_named(
        s1.logs(),
        s1.sid(),
        #[trigger] ss[i],
    ) by {
        lemma_known_named_grows(s0.logs(), s1.logs(), s0.sid(), ss[i]);
    }
}

/// Two named lists of evidence are named together.
pub(super) proof fn lemma_sets_named_add<B: Backend>(
    s: Sides<B>,
    a: Seq<ISet<Know>>,
    b: Seq<ISet<Know>>,
)
    requires
        sets_named(s, a),
        sets_named(s, b),
    ensures
        sets_named(s, a + b),
{
    assert forall|i: int| 0 <= i < (a + b).len() implies known_named(
        s.logs(),
        s.sid(),
        #[trigger] (a + b)[i],
    ) by {
        if i < a.len() {
            assert((a + b)[i] == a[i]);
        } else {
            assert((a + b)[i] == b[i - a.len()]);
        }
    }
}

/// The slots stay named while the logs only grow.
pub(super) proof fn lemma_slots_named_grow<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    slots: Seq<TransferSlots<B>>,
)
    requires
        slots_named(s0, slots),
        logs_extended(s0.logs(), s1.logs()),
        s1.sid() == s0.sid() && s1.uses_copy_stream() == s0.uses_copy_stream(),
    ensures
        slots_named(s1, slots),
{
    reveal(slots_named);
    assert forall|d: int| 0 <= d < slots.len() implies slot_named(s1, #[trigger] slots[d]) by {
        let sl = slots[d];
        assert(slot_named(s0, sl));
        assert forall|j: int| 0 <= j < sl.stage@.len() implies sets_named(
            s1,
            last_sets::<B>((#[trigger] sl.stage@[j]).last@),
        ) by {
            lemma_sets_named_grow(s0, s1, last_sets::<B>(sl.stage@[j].last@));
        }
        assert forall|j: int| 0 <= j < sl.reads@.len() implies sets_named(
            s1,
            box_sets((#[trigger] sl.reads@[j]).last@),
        ) by {
            lemma_sets_named_grow(s0, s1, box_sets(sl.reads@[j].last@));
        }
    }
}

/// Evidence `held` with one more `Done` `e`: its token sets are `held`'s, then `e`'s.
pub(super) proof fn lemma_done_sets_push(held: Seq<&Done>, e: &Done)
    ensures
        done_sets(held.push(e)) == done_sets(held) + seq![e.tokens()],
{
    assert forall|i: int| 0 <= i < held.push(e).len() implies done_sets(held.push(e))[i] == (
    done_sets(held) + seq![e.tokens()])[i] by {
        if i < held.len() {
            assert(held.push(e)[i] == held[i]);
        } else {
            assert(held.push(e)[i] == e);
        }
    }
    assert(done_sets(held.push(e)) =~= done_sets(held) + seq![e.tokens()]);
}

/// What the appending calls of `Sides` ask of the evidence `ds` a call holds with no ticket `ts`.
pub(super) proof fn lemma_waits_ok<B: Backend>(
    s: Sides<B>,
    ts: Seq<&B::Ticket>,
    ds: Seq<&Done>,
    at: EventRef,
)
    requires
        ts.len() == 0,
        dones_of_session(ds, s.sid()),
        tokens_before_event(done_sets(ds), at),
        sets_named(s, done_sets(ds)),
    ensures
        waits_in(ts, ds, s.sid()),
        tokens_before_event(ticket_sets(ts), at),
        ticket_sets(ts) == Seq::<ISet<Know>>::empty(),
        known_named(s.logs(), s.sid(), known_of(ticket_sets(ts), done_sets(ds))),
        tickets_in(known_of(ticket_sets(ts), done_sets(ds)), s.dev_ids()),
        known_named(s.logs(), s.sid(), held_known(Seq::empty(), ds)),
{
    reveal(waits_in);
    assert forall|i: int| 0 <= i < ds.len() implies (#[trigger] ds[i]).done().sid() == s.sid() by {
        lemma_held_of_elim(ds, s.sid(), i);
    }
    assert(ticket_sets(ts) =~= Seq::<ISet<Know>>::empty());
    lemma_known_before_empty(at);
    assert forall|i: int| 0 <= i < done_sets(ds).len() implies known_named(
        s.logs(),
        s.sid(),
        #[trigger] done_sets(ds)[i],
    ) by {}
    lemma_known_of_named(s.logs(), s.sid(), ticket_sets(ts), done_sets(ds));
    let ks = known_of(ticket_sets(ts), done_sets(ds));
    reveal(tickets_in);
    reveal(known_of);
    reveal(held_known);
    assert forall|sid2: SessionId, num: nat, e: EventRef, y: DeviceId| #[trigger]
        ks.contains(Know::Submitted(sid2, num, e, y)) implies s.dev_ids().contains(y) by {
        let i = choose|i: int|
            0 <= i < done_sets(ds).len() && #[trigger] done_sets(ds)[i].contains(
                Know::Submitted(sid2, num, e, y),
            );
        reveal(Done::tokens);
        assert(ds[i].tokens().contains(Know::Submitted(sid2, num, e, y)));
    }
    assert forall|k: Know| held_known(Seq::empty(), ds).contains(k) == ks.contains(k) by {
        if exists|i: int| 0 <= i < ds.len() && #[trigger] ds[i].tokens().contains(k) {
            let i = choose|i: int| 0 <= i < ds.len() && #[trigger] ds[i].tokens().contains(k);
            assert(done_sets(ds)[i].contains(k));
        }
        if exists|i: int| 0 <= i < done_sets(ds).len() && #[trigger] done_sets(ds)[i].contains(k) {
            let i = choose|i: int|
                0 <= i < done_sets(ds).len() && #[trigger] done_sets(ds)[i].contains(k);
            assert(ds[i].tokens().contains(k));
        }
    }
    assert(held_known(Seq::empty(), ds) =~= ks);
}

// ---------------------------------------------------------------- One device call
/// A call on device `d` at occurrence `at`: the devices and hosts stay the same, the other devices
/// and the hosts are as they were, and no log moved or the device's run log gained one `Op` of
/// `at`. On success it gained it, and the session is still live.
pub(super) closed spec fn device_call<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    d: usize,
    at: EventRef,
    ok: bool,
) -> bool {
    &&& s1.inv() && same_owners(s0, s1) && s1.hosts() == s0.hosts()
    &&& forall|d2: int|
        0 <= d2 < s0.devices().len() && d2 != d ==> #[trigger] s1.devices()[d2] == s0.devices()[d2]
    &&& logs_kept(s0, s1) || stepped(s0, s1, at, LogOwner::Device(d))
    &&& ok ==> stepped(s0, s1, at, LogOwner::Device(d)) && s1.live()
}

/// A call that did nothing gives `device_call`.
pub(super) proof fn lemma_device_call_none<B: Backend>(s: Sides<B>, d: usize, at: EventRef)
    requires
        s.inv(),
    ensures
        device_call(s, s, d, at, false),
{
    lemma_same_owners_refl(s);
}

/// What `device_call` says, for an arm proved in a file of its own.
pub(super) proof fn lemma_device_call_says<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    d: usize,
    at: EventRef,
    ok: bool,
)
    requires
        device_call(s0, s1, d, at, ok),
        (d as int) < s0.devices().len(),
    ensures
        s1.inv() && same_owners(s0, s1) && s1.hosts() == s0.hosts(),
        forall|d2: int|
            0 <= d2 < s0.devices().len() && d2 != d ==> #[trigger] s1.devices()[d2]
                == s0.devices()[d2],
        logs_kept(s0, s1) || stepped(s0, s1, at, LogOwner::Device(d)),
        ok ==> run_log(s1.devices()[d as int].view()) != run_log(s0.devices()[d as int].view()),
{
    if ok {
        assert(log_of(s1, LogOwner::Device(d)).len() == log_of(s0, LogOwner::Device(d)).len() + 1);
    }
}

/// What a device call of `Sides` promises gives `device_call`.
pub(super) proof fn lemma_device_call<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    d: usize,
    at: EventRef,
    ok: bool,
)
    requires
        s0.inv(),
        (d as int) < s0.devices().len(),
        s1.inv(),
        s1.sid() == s0.sid() && s1.arena() == s0.arena() && s1.hosts() == s0.hosts(),
        s1.devices().len() == s0.devices().len(),
        forall|d2: int|
            0 <= d2 < s0.devices().len() && d2 != d ==> #[trigger] s1.devices()[d2]
                == s0.devices()[d2],
        same(s0.devices()[d as int].view(), s1.devices()[d as int].view()),
        dev_call(s0.devices()[d as int].view(), s1.devices()[d as int].view(), at, ok),
        ok ==> s1.live(),
    ensures
        device_call(s0, s1, d, at, ok),
{
    reveal(dev_call);
    reveal(same_handle);
    let v0 = s0.devices()[d as int].view();
    let v1 = s1.devices()[d as int].view();
    assert forall|d2: int| 0 <= d2 < s0.devices().len() implies same_handle(
        (#[trigger] s0.devices()[d2]).view(),
        s1.devices()[d2].view(),
    ) by {}
    if ok {
        assert(v1.log.len() == v0.log.len() + 1);
        assert(run_log(v1).len() == run_log(v0).len() + 1);
    }
    if run_log(v1) == run_log(v0) {
        assert(logs_kept(s0, s1));
    } else {
        assert(log_of(s1, LogOwner::Device(d)) == run_log(v1));
        assert(log_of(s0, LogOwner::Device(d)) == run_log(v0));
        assert(stepped(s0, s1, at, LogOwner::Device(d)));
    }
}

/// A device call closed: the logs only grew, and device `d`'s slots, now `x` (a frame of what they
/// were), still fit, stay named and keep their evidence before `e`.
pub(super) proof fn lemma_device_close<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    sl0: Seq<TransferSlots<B>>,
    d: usize,
    x: TransferSlots<B>,
    call: (EventRef, bool),
    e: EventRef,
)
    requires
        s0.inv(),
        device_call(s0, s1, d, call.0, call.1),
        slots_fit::<B>(sl0, s0),
        slots_named(s0, sl0),
        lasts_before::<B>(sl0, e),
        (d as int) < s0.devices().len(),
        staged_for::<B>(
            x.stage@,
            (s0.devices()[d as int].view().device, s0.devices()[d as int].view().number),
            s0.devices()[d as int].view().host,
            s0.sid(),
        ),
        outboxes_fit_handle::<B>(
            x.reads@,
            (s0.devices()[d as int].view().device, s0.devices()[d as int].view().number),
            s0.devices()[d as int].view().hosts,
            s0.sid(),
        ),
        x.stage@.len() <= sl0[d as int].stage@.len(),
        forall|j: int|
            0 <= j < x.stage@.len() ==> (#[trigger] x.stage@[j]).last
                == sl0[d as int].stage@[j].last,
        x.reads@.len() <= sl0[d as int].reads@.len(),
        forall|j: int|
            0 <= j < x.reads@.len() ==> (#[trigger] x.reads@[j]).last
                == sl0[d as int].reads@[j].last,
    ensures
        logs_extended(s0.logs(), s1.logs()),
        slots_fit::<B>(sl0.update(d as int, x), s1),
        slots_named(s1, sl0.update(d as int, x)),
        lasts_before::<B>(sl0.update(d as int, x), e),
        sl0.update(d as int, x).len() == sl0.len(),
{
    reveal(slots_fit);
    lemma_logs_grew(s0, s1, call.0, LogOwner::Device(d));
    lemma_slot_step(s0, s1, sl0, d as int, x, e);
}

/// After an event on device `d` (or a host unit that fills device `d`'s slot) whose call kept the
/// devices and hosts, only grew the logs and left the other devices as they were: device `d`'s
/// slots became `x`, whose staging slots and outboxes are those it had (or fewer, from the top),
/// with the same evidence. The slots still fit, and their evidence is still named and before `e`.
pub(super) proof fn lemma_slot_step<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    sl0: Seq<TransferSlots<B>>,
    d: int,
    x: TransferSlots<B>,
    e: EventRef,
)
    requires
        s0.inv(),
        same_owners(s0, s1),
        logs_extended(s0.logs(), s1.logs()),
        forall|d2: int|
            0 <= d2 < s0.devices().len() && d2 != d ==> #[trigger] s1.devices()[d2]
                == s0.devices()[d2],
        slots_fit::<B>(sl0, s0),
        slots_named(s0, sl0),
        lasts_before::<B>(sl0, e),
        0 <= d < sl0.len(),
        staged_for::<B>(
            x.stage@,
            (s0.devices()[d].view().device, s0.devices()[d].view().number),
            s0.devices()[d].view().host,
            s0.sid(),
        ),
        outboxes_fit_handle::<B>(
            x.reads@,
            (s0.devices()[d].view().device, s0.devices()[d].view().number),
            s0.devices()[d].view().hosts,
            s0.sid(),
        ),
        x.stage@.len() <= sl0[d].stage@.len(),
        forall|j: int|
            0 <= j < x.stage@.len() ==> (#[trigger] x.stage@[j]).last == sl0[d].stage@[j].last,
        x.reads@.len() <= sl0[d].reads@.len(),
        forall|j: int|
            0 <= j < x.reads@.len() ==> (#[trigger] x.reads@[j]).last == sl0[d].reads@[j].last,
    ensures
        slots_fit::<B>(sl0.update(d, x), s1),
        slots_named(s1, sl0.update(d, x)),
        lasts_before::<B>(sl0.update(d, x), e),
        sl0.update(d, x).len() == sl0.len(),
{
    reveal(same_handle);
    reveal(slots_fit);
    reveal(slots_named);
    reveal(lasts_before);
    let sl1 = sl0.update(d, x);
    let old_sl = sl0[d];
    assert(slot_named(s0, old_sl));
    assert forall|j: int| 0 <= j < x.stage@.len() implies sets_named(
        s0,
        last_sets::<B>((#[trigger] x.stage@[j]).last@),
    ) by {
        assert(old_sl.stage@[j].last == x.stage@[j].last);
        assert(sets_named(s0, last_sets::<B>(old_sl.stage@[j].last@)));
    }
    assert forall|j: int| 0 <= j < x.reads@.len() implies sets_named(
        s0,
        box_sets((#[trigger] x.reads@[j]).last@),
    ) by {
        assert(old_sl.reads@[j].last == x.reads@[j].last);
        assert(sets_named(s0, box_sets(old_sl.reads@[j].last@)));
    }
    assert(slot_named(s0, x));
    assert forall|d2: int| 0 <= d2 < sl1.len() implies slot_named(s0, #[trigger] sl1[d2]) by {
        if d2 != d {
            assert(sl1[d2] == sl0[d2]);
        }
    }
    assert(slots_named(s0, sl1));
    lemma_slots_named_grow(s0, s1, sl1);
    assert forall|d2: int| 0 <= d2 < sl1.len() implies {
        let v = s1.devices()[d2].view();
        &&& staged_for::<B>((#[trigger] sl1[d2]).stage@, (v.device, v.number), v.host, s1.sid())
        &&& outboxes_fit_handle::<B>(sl1[d2].reads@, (v.device, v.number), v.hosts, s1.sid())
    } by {
        assert(same_handle(s0.devices()[d2].view(), s1.devices()[d2].view()));
        if d2 != d {
            assert(sl1[d2] == sl0[d2]);
            assert(staged_for::<B>(
                sl0[d2].stage@,
                (s0.devices()[d2].view().device, s0.devices()[d2].view().number),
                s0.devices()[d2].view().host,
                s0.sid(),
            ));
        }
    }
    assert forall|d2: int, j: int|
        0 <= d2 < sl1.len() && 0 <= j < sl1[d2].stage@.len() implies tokens_before_event(
        last_sets::<B>((#[trigger] sl1[d2].stage@[j]).last@),
        e,
    ) by {
        if d2 == d {
            assert(sl1[d2].stage@[j].last == sl0[d2].stage@[j].last);
        }
        assert(tokens_before_event(last_sets::<B>(sl0[d2].stage@[j].last@), e));
    }
    assert forall|d2: int, j: int|
        0 <= d2 < sl1.len() && 0 <= j < sl1[d2].reads@.len() implies tokens_before_event(
        box_sets((#[trigger] sl1[d2].reads@[j]).last@),
        e,
    ) by {
        if d2 == d {
            assert(sl1[d2].reads@[j].last == sl0[d2].reads@[j].last);
        }
        assert(tokens_before_event(box_sets(sl0[d2].reads@[j].last@), e));
    }
}

/// Without the top outbox the rest still fit, and the one taken fits.
pub(super) proof fn lemma_boxes_drop<B: Backend>(
    bs: Seq<Outbox<B>>,
    dev: (DeviceId, nat),
    hosts: ISet<DeviceId>,
    sid: SessionId,
)
    requires
        outboxes_fit_handle::<B>(bs, dev, hosts, sid),
        bs.len() > 0,
    ensures
        outboxes_fit_handle::<B>(bs.drop_last(), dev, hosts, sid),
        B::slot(&bs.last().slot).device == dev.0 && hosts.contains(
            B::slot(&bs.last().slot).range.device(),
        ),
        B::slot(&bs.last().slot).on == (sid, dev.0, dev.1) && !B::slot(&bs.last().slot).one_copy,
        bs.last().last@ matches Some(e) ==> e.sid() == sid,
{
    assert forall|j: int| 0 <= j < bs.drop_last().len() implies (#[trigger] B::slot(
        &bs.drop_last()[j].slot,
    )).device == dev.0 && hosts.contains(B::slot(&bs.drop_last()[j].slot).range.device())
        && B::slot(&bs.drop_last()[j].slot).on == (sid, dev.0, dev.1) && !B::slot(
        &bs.drop_last()[j].slot,
    ).one_copy && (bs.drop_last()[j].last@ matches Some(e) ==> e.sid() == sid) by {
        assert(bs.drop_last()[j] == bs[j]);
        assert(B::slot(&bs[j].slot).device == dev.0);
    }
    assert(B::slot(&bs[bs.len() - 1].slot).device == dev.0);
}

/// With a fitting outbox put back they all fit.
pub(super) proof fn lemma_boxes_push<B: Backend>(
    bs: Seq<Outbox<B>>,
    x: Outbox<B>,
    dev: (DeviceId, nat),
    hosts: ISet<DeviceId>,
    sid: SessionId,
)
    requires
        outboxes_fit_handle::<B>(bs, dev, hosts, sid),
        B::slot(&x.slot).device == dev.0 && hosts.contains(B::slot(&x.slot).range.device()),
        B::slot(&x.slot).on == (sid, dev.0, dev.1) && !B::slot(&x.slot).one_copy,
        x.last@ matches Some(e) ==> e.sid() == sid,
    ensures
        outboxes_fit_handle::<B>(bs.push(x), dev, hosts, sid),
{
    assert forall|j: int| 0 <= j < bs.push(x).len() implies (#[trigger] B::slot(
        &bs.push(x)[j].slot,
    )).device == dev.0 && hosts.contains(B::slot(&bs.push(x)[j].slot).range.device()) && B::slot(
        &bs.push(x)[j].slot,
    ).on == (sid, dev.0, dev.1) && !B::slot(&bs.push(x)[j].slot).one_copy && (bs.push(
        x,
    )[j].last@ matches Some(e) ==> e.sid() == sid) by {
        if j < bs.len() {
            assert(bs.push(x)[j] == bs[j]);
            assert(B::slot(&bs[j].slot).device == dev.0);
        } else {
            assert(bs.push(x)[j] == x);
        }
    }
}

/// A host event was refused before its call: device `d`'s slots are as they were (by view), so they
/// still fit, and their evidence is still named and before `e`.
pub(super) proof fn lemma_host_kept<B: Backend>(
    s0: Sides<B>,
    sl0: Seq<TransferSlots<B>>,
    d: int,
    x: TransferSlots<B>,
    owner: int,
    at: EventRef,
    e: EventRef,
)
    requires
        s0.inv(),
        0 <= owner < s0.hosts().len(),
        slots_fit::<B>(sl0, s0),
        slots_named(s0, sl0),
        lasts_before::<B>(sl0, e),
        0 <= d < sl0.len(),
        x.stage@ == sl0[d].stage@ && x.reads@ == sl0[d].reads@,
    ensures
        slots_fit::<B>(sl0.update(d, x), s0),
        slots_named(s0, sl0.update(d, x)),
        lasts_before::<B>(sl0.update(d, x), e),
        sl0.update(d, x).len() == sl0.len(),
{
    reveal(slots_fit);
    lemma_same_owners_refl(s0);
    lemma_logs_kept_refl(s0);
    lemma_logs_grew(s0, s0, at, LogOwner::Host(owner as usize));
    lemma_slot_step(s0, s0, sl0, d, x, e);
}

/// What a device event's arm established gives `device_post`: its call (`device_call`), device
/// `d`'s slots now `x`, a frame of what they were, the latest host unit's `Done` kept, the readback
/// ticket if any, and the waits of an entry made.
pub(super) proof fn lemma_device_post<B: Backend, K: HostKernel<B>>(
    s: (Sides<B>, Sides<B>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    id: (int, usize),
    sl0: Seq<TransferSlots<B>>,
    x: TransferSlots<B>,
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    r: Result<(), InvocationRefused>,
)
    requires
        0 <= id.0 < rec.2.len(),
        s.0.inv(),
        (id.1 as int) < s.0.devices().len(),
        device_call(s.0, s.1, id.1, occurrence(rec.0, rec.2[id.0]), r is Ok),
        slots_fit::<B>(sl0, s.0),
        slots_named(s.0, sl0),
        lasts_before::<B>(sl0, record_start(rec.0)),
        staged_for::<B>(
            x.stage@,
            (s.0.devices()[id.1 as int].view().device, s.0.devices()[id.1 as int].view().number),
            s.0.devices()[id.1 as int].view().host,
            s.0.sid(),
        ),
        outboxes_fit_handle::<B>(
            x.reads@,
            (s.0.devices()[id.1 as int].view().device, s.0.devices()[id.1 as int].view().number),
            s.0.devices()[id.1 as int].view().hosts,
            s.0.sid(),
        ),
        x.stage@.len() <= sl0[id.1 as int].stage@.len(),
        forall|j: int|
            0 <= j < x.stage@.len() ==> (#[trigger] x.stage@[j]).last
                == sl0[id.1 as int].stage@[j].last,
        x.reads@.len() <= sl0[id.1 as int].reads@.len(),
        forall|j: int|
            0 <= j < x.reads@.len() ==> (#[trigger] x.reads@[j]).last
                == sl0[id.1 as int].reads@[j].last,
        c.1.out.seen == c.0.out.seen && c.1.out.placed == c.0.out.placed,
        r matches Err(InvocationRefused::NothingQueued(_)) ==> id.0 == 0 && logs_kept(s.0, s.1),
        r is Ok ==> reads_step::<B>(c.0.out.reads@, c.1.out.reads@, rec.2[id.0]),
        run_log(s.1.devices()[id.1 as int].view()) != run_log(s.0.devices()[id.1 as int].view())
            ==> run_log(s.1.devices()[id.1 as int].view()).last()->Op_waits == waits_of(
            s.0.sid(),
            Seq::<ISet<Know>>::empty(),
            entry_sets::<B>(c.0.out.seen@, rec.2[id.0].work, sl0[id.1 as int]),
        ),
        c.1.out.held@ == c.0.out.held@.push(
            (
                Seq::<ISet<Know>>::empty(),
                entry_sets::<B>(c.0.out.seen@, rec.2[id.0].work, sl0[id.1 as int]),
            ),
        ),
        c.1.out.left@ == c.0.out.left@.push(entry_left::<B>(rec.2[id.0].work, sl0[id.1 as int])),
        run_log(s.1.devices()[id.1 as int].view()) != run_log(s.0.devices()[id.1 as int].view())
            ==> forall|kk: (K, Seq<K::Unit>)| #[trigger]
            entry_matches_event(
                kk,
                rec,
                id.0,
                (s.0.sid(), s.0.devices()[id.1 as int].view().device, s.0.uses_copy_stream()),
                run_log(s.1.devices()[id.1 as int].view()).last(),
                (
                    Seq::<ISet<Know>>::empty(),
                    entry_sets::<B>(c.0.out.seen@, rec.2[id.0].work, sl0[id.1 as int]),
                ),
                c.1.out.left@,
            ),
    ensures
        device_post(s, (rec.0, rec.2), id.0, id.1, (sl0, sl0.update(id.1 as int, x)), c, r),
        device_event_carried::<B, K>(s, rec, id, sl0, c),
{
    reveal(device_post);
    reveal(device_event_carried);
    let s0 = s.0;
    let s1 = s.1;
    let d = id.1;
    let at = occurrence(rec.0, rec.2[id.0]);
    lemma_device_close(s0, s1, sl0, d, x, (at, r is Ok), record_start(rec.0));
    assert forall|e: EventRef| s0.carry_ok(&c.0, e) implies #[trigger] s1.carry_ok(&c.1, e) by {
        lemma_sets_named_grow(s0, s1, seen_sets(c.1.out.seen@));
    }
}

/// What device event `i` asks (`device_pre`), written out: device `d`'s slots with their evidence
/// before the event's occurrence, and the home host among the hosts that it serves.
pub(super) proof fn lemma_device_pre<B: Backend>(
    s: Sides<B>,
    rec: (nat, Seq<EventWork>),
    i: int,
    d: usize,
    sl: Seq<TransferSlots<B>>,
    c: SubmissionProgress<B>,
)
    requires
        device_pre(s, rec, i, d, sl, c),
    ensures
        s.inv(),
        0 <= i < rec.1.len(),
        rec.1[i].owner == LogOwner::Device(d),
        !(rec.1[i].work is Host),
        device_work_fits::<B>(rec.1[i].work, d, s, sl),
        s.next_on_device(d as int, occurrence(rec.0, rec.1[i])),
        s.live(),
        s.devices()[d as int].view().hosts.contains(s.devices()[d as int].view().host),
        slots_fit::<B>(sl, s),
        slots_named(s, sl),
        lasts_before::<B>(sl, record_start(rec.0)),
        s.carry_ok(&c, occurrence(rec.0, rec.1[i])),
        sl.len() == s.devices().len(),
        staged_for::<B>(
            sl[d as int].stage@,
            (s.devices()[d as int].view().device, s.devices()[d as int].view().number),
            s.devices()[d as int].view().host,
            s.sid(),
        ),
        outboxes_fit_handle::<B>(
            sl[d as int].reads@,
            (s.devices()[d as int].view().device, s.devices()[d as int].view().number),
            s.devices()[d as int].view().hosts,
            s.sid(),
        ),
        slot_named(s, sl[d as int]),
        forall|j: int|
            0 <= j < sl[d as int].stage@.len() ==> tokens_before_event(
                last_sets::<B>((#[trigger] sl[d as int].stage@[j]).last@),
                occurrence(rec.0, rec.1[i]),
            ),
        forall|j: int|
            0 <= j < sl[d as int].reads@.len() ==> tokens_before_event(
                box_sets((#[trigger] sl[d as int].reads@[j]).last@),
                occurrence(rec.0, rec.1[i]),
            ),
        c.out.held@.len() == i && c.out.left@.len() == i,
        rec.1[i].work matches Doing::Upload { fill, .. } ==> fill < c.out.left@.len()
            && sl[d as int].stage@.len() > 0 && (rec.1[fill as int].work matches Doing::Host {
            dst: slot,
            ..
        } && B::slot(&sl[d as int].stage@.last().slot).range == slot) && B::slot(
            &sl[d as int].stage@.last().slot,
        ).bytes == c.out.left@.get(fill as int),
{
    reveal(device_pre);
    lemma_lasts_later::<B>(sl, record_start(rec.0), occurrence(rec.0, rec.1[i]));
    lemma_slots_at(s, sl, d as int, occurrence(rec.0, rec.1[i]));
    s.lemma_home_owner(d as int);
}

/// A host event refused before its call: nothing moved, device `ir.2`'s slots are `x`, as they were
/// by view.
pub(super) proof fn lemma_host_refused<B: Backend>(
    s0: Sides<B>,
    rec: (nat, Seq<EventWork>),
    ir: (int, usize, usize),
    sl0: Seq<TransferSlots<B>>,
    x: TransferSlots<B>,
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    r: Result<(), InvocationRefused>,
)
    requires
        s0.inv(),
        0 <= ir.0 < rec.1.len(),
        (ir.1 as int) < s0.hosts().len(),
        (ir.2 as int) < s0.devices().len(),
        slots_fit::<B>(sl0, s0),
        slots_named(s0, sl0),
        lasts_before::<B>(sl0, record_start(rec.0)),
        x.stage@ == sl0[ir.2 as int].stage@ && x.reads@ == sl0[ir.2 as int].reads@,
        c.1 == c.0,
        r is Err,
        r matches Err(InvocationRefused::NothingQueued(_)) ==> ir.0 == 0,
    ensures
        host_post((s0, s0), rec, ir.0, ir.1, (sl0, sl0.update(ir.2 as int, x)), c, r),
{
    reveal(host_post);
    reveal(slots_fit);
    lemma_same_owners_refl(s0);
    lemma_logs_kept_refl(s0);
    lemma_host_kept(
        s0,
        sl0,
        ir.2 as int,
        x,
        ir.1 as int,
        occurrence(rec.0, rec.1[ir.0]),
        record_start(rec.0),
    );
}

/// A host unit ran: host `ir.1` gained its `Op`, nothing else moved, device `ir.2`'s slots are `x`
/// (the slot it filled back on top with its evidence), and the new latest `Done` is that entry's.
pub(super) proof fn lemma_host_done<B: Backend>(
    s: (Sides<B>, Sides<B>),
    rec: (nat, Seq<EventWork>),
    ir: (int, usize, usize),
    sl0: Seq<TransferSlots<B>>,
    x: TransferSlots<B>,
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
)
    requires
        s.0.inv(),
        s.1.inv() && s.1.live(),
        0 <= ir.0 < rec.1.len(),
        (ir.1 as int) < s.0.hosts().len(),
        (ir.2 as int) < s.0.devices().len(),
        slots_fit::<B>(sl0, s.0),
        slots_named(s.0, sl0),
        lasts_before::<B>(sl0, record_start(rec.0)),
        x.reads@ == sl0[ir.2 as int].reads@,
        staged_for::<B>(
            x.stage@,
            (s.0.devices()[ir.2 as int].view().device, s.0.devices()[ir.2 as int].view().number),
            s.0.devices()[ir.2 as int].view().host,
            s.0.sid(),
        ),
        outboxes_fit_handle::<B>(
            x.reads@,
            (s.0.devices()[ir.2 as int].view().device, s.0.devices()[ir.2 as int].view().number),
            s.0.devices()[ir.2 as int].view().hosts,
            s.0.sid(),
        ),
        x.stage@.len() <= sl0[ir.2 as int].stage@.len(),
        forall|j: int|
            0 <= j < x.stage@.len() ==> (#[trigger] x.stage@[j]).last
                == sl0[ir.2 as int].stage@[j].last,
        s.1.sid() == s.0.sid() && s.1.arena() == s.0.arena(),
        s.1.devices() == s.0.devices(),
        s.1.hosts().len() == s.0.hosts().len(),
        forall|j: int|
            0 <= j < s.0.hosts().len() && j != ir.1 ==> #[trigger] s.1.hosts()[j] == s.0.hosts()[j],
        s.1.hosts()[ir.1 as int].host() == s.0.hosts()[ir.1 as int].host(),
        s.1.hosts()[ir.1 as int].log() == s.0.hosts()[ir.1 as int].log().push(
            s.1.hosts()[ir.1 as int].log().last(),
        ),
        s.1.hosts()[ir.1 as int].log().last() is Op && s.1.hosts()[ir.1 as int].log().last()->Op_at
            == occurrence(rec.0, rec.1[ir.0]),
        c.1.out.reads == c.0.out.reads && c.1.out.placed == c.0.out.placed,
        c.1.out.seen@ matches Some(dn) && dn.sid() == s.0.sid() && dn.tokens() == entry_dones(
            s.0.sid(),
            s.0.hosts()[ir.1 as int].host(),
            s.1.hosts()[ir.1 as int].log().last(),
        ),
    ensures
        host_post(s, rec, ir.0, ir.1, (sl0, sl0.update(ir.2 as int, x)), c, Ok(())),
{
    reveal(host_post);
    reveal(same_handle);
    reveal(slots_fit);
    let s0 = s.0;
    let s1 = s.1;
    let owner = ir.1;
    let at = occurrence(rec.0, rec.1[ir.0]);
    let sid = s0.sid();
    assert(same_owners(s0, s1));
    assert(stepped(s0, s1, at, LogOwner::Host(owner))) by {
        assert(log_of(s1, LogOwner::Host(owner)) == s1.hosts()[owner as int].log());
        assert(log_of(s0, LogOwner::Host(owner)) == s0.hosts()[owner as int].log());
    }
    lemma_logs_grew(s0, s1, at, LogOwner::Host(owner));
    lemma_slot_step(s0, s1, sl0, ir.2 as int, x, record_start(rec.0));
    // The new `Done` names the host's new entry.
    lemma_logs_at(s1);
    let h = s1.hosts()[owner as int].host();
    let m = s1.hosts()[owner as int].log().len() - 1;
    lemma_entry_named(s1.logs(), sid, h, m);
    assert(s1.logs()[h] == s1.hosts()[owner as int].log());
    let dn = c.1.out.seen@->Some_0;
    assert(seen_sets(c.1.out.seen@) == seq![dn.tokens()]);
    assert forall|ii: int| 0 <= ii < seen_sets(c.1.out.seen@).len() implies known_named(
        s1.logs(),
        s1.sid(),
        #[trigger] seen_sets(c.1.out.seen@)[ii],
    ) by {}
    assert(sets_named(s1, seen_sets(c.1.out.seen@)));
    assert forall|e: EventRef| ref_lt(at, e) implies #[trigger] s1.carry_ok(&c.1, e) by {
        lemma_entry_known_before(sid, h, s1.hosts()[owner as int].log().last(), e);
    }
}

/// **A host unit refilled its slot** (`host_event`'s success, the slots' half): the slot taken off
/// device `ir.2`'s staging stack went back on top filled, at its range, with its evidence; with the
/// host unit's step (`lemma_host_done`'s facts) that is `host_post` on success and `slots_step` of
/// the event.
pub(super) proof fn lemma_host_refill<B: Backend>(
    s: (Sides<B>, Sides<B>),
    rec: (nat, Seq<EventWork>),
    ir: (int, usize, usize),
    sl0: Seq<TransferSlots<B>>,
    x: TransferSlots<B>,
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    refilled: StagingSlot<B>,
)
    requires
        s.0.inv(),
        s.1.inv() && s.1.live(),
        0 <= ir.0 < rec.1.len(),
        rec.1[ir.0].work is Host && rec.1[ir.0].work->Host_dev == ir.2 && rec.1[ir.0].owner
            == LogOwner::Host(ir.1),
        (ir.1 as int) < s.0.hosts().len(),
        (ir.2 as int) < s.0.devices().len(),
        slots_fit::<B>(sl0, s.0),
        slots_named(s.0, sl0),
        lasts_before::<B>(sl0, record_start(rec.0)),
        sl0[ir.2 as int].stage@.len() > 0,
        x.reads@ == sl0[ir.2 as int].reads@,
        x.stage@ == sl0[ir.2 as int].stage@.drop_last().push(refilled),
        refilled.last == sl0[ir.2 as int].stage@.last().last,
        B::slot(&refilled.slot).device == B::slot(&sl0[ir.2 as int].stage@.last().slot).device,
        B::slot(&refilled.slot).range == B::slot(&sl0[ir.2 as int].stage@.last().slot).range,
        B::slot(&refilled.slot).bytes.len() == B::slot(
            &sl0[ir.2 as int].stage@.last().slot,
        ).bytes.len(),
        B::slot(&refilled.slot).on == B::slot(&sl0[ir.2 as int].stage@.last().slot).on,
        s.1.sid() == s.0.sid() && s.1.arena() == s.0.arena(),
        s.1.devices() == s.0.devices(),
        s.1.hosts().len() == s.0.hosts().len(),
        forall|j: int|
            0 <= j < s.0.hosts().len() && j != ir.1 ==> #[trigger] s.1.hosts()[j] == s.0.hosts()[j],
        s.1.hosts()[ir.1 as int].host() == s.0.hosts()[ir.1 as int].host(),
        s.1.hosts()[ir.1 as int].log() == s.0.hosts()[ir.1 as int].log().push(
            s.1.hosts()[ir.1 as int].log().last(),
        ),
        s.1.hosts()[ir.1 as int].log().last() is Op && s.1.hosts()[ir.1 as int].log().last()->Op_at
            == occurrence(rec.0, rec.1[ir.0]),
        c.1.out.reads == c.0.out.reads && c.1.out.placed == c.0.out.placed,
        c.1.out.seen@ matches Some(dn) && dn.sid() == s.0.sid() && dn.tokens() == entry_dones(
            s.0.sid(),
            s.0.hosts()[ir.1 as int].host(),
            s.1.hosts()[ir.1 as int].log().last(),
        ),
    ensures
        host_post(s, rec, ir.0, ir.1, (sl0, sl0.update(ir.2 as int, x)), c, Ok(())),
        slots_step::<B>(sl0, sl0.update(ir.2 as int, x), rec.1[ir.0]),
{
    let d = ir.2;
    let s0 = s.0;
    let sid = s0.sid();
    let before = sl0[d as int].stage@;
    let dev = (s0.devices()[d as int].view().device, s0.devices()[d as int].view().number);
    let host = s0.devices()[d as int].view().host;
    lemma_slots_at(s0, sl0, d as int, record_start(rec.0));
    lemma_staged_drop::<B>(before, dev, host, sid);
    assert(before[before.len() - 1] == before.last());
    assert(B::slot(&before[before.len() - 1].slot).device == dev.0);
    lemma_staged_push::<B>(before.drop_last(), refilled, dev, host, sid);
    assert(x.stage@ =~= before.drop_last().push(refilled));
    assert forall|j: int| 0 <= j < x.stage@.len() implies (#[trigger] x.stage@[j]).last
        == sl0[d as int].stage@[j].last by {
        if j < before.len() - 1 {
            assert(x.stage@[j] == before[j]);
        }
    }
    lemma_host_done(s, rec, ir, sl0, x, c);
    assert(x.stage@.take(x.stage@.len() - 1) =~= before.take(before.len() - 1));
    lemma_slots_step_at::<B>(sl0, d as int, x, rec.1[ir.0]);
}

/// A device call's entry that grew the run log is an `Op` of the call's occurrence.
pub(super) proof fn lemma_grew_op<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    d: usize,
    at: EventRef,
    ok: bool,
)
    requires
        (d as int) < s0.devices().len(),
        device_call(s0, s1, d, at, ok),
        run_log(s1.devices()[d as int].view()) != run_log(s0.devices()[d as int].view()),
    ensures
        run_log(s1.devices()[d as int].view()).last() is Op && run_log(
            s1.devices()[d as int].view(),
        ).last()->Op_at == at,
{
    assert(!logs_kept(s0, s1));
    assert(stepped(s0, s1, at, LogOwner::Device(d)));
    assert(log_of(s1, LogOwner::Device(d)) == run_log(s1.devices()[d as int].view()));
}

/// What the slots of device `d` are, read out of the three facts about all slots.
pub(super) proof fn lemma_slots_at<B: Backend>(
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    d: int,
    e: EventRef,
)
    requires
        slots_fit::<B>(sl, s),
        slots_named(s, sl),
        lasts_before::<B>(sl, e),
        0 <= d < s.devices().len(),
    ensures
        sl.len() == s.devices().len(),
        staged_for::<B>(
            sl[d].stage@,
            (s.devices()[d].view().device, s.devices()[d].view().number),
            s.devices()[d].view().host,
            s.sid(),
        ),
        outboxes_fit_handle::<B>(
            sl[d].reads@,
            (s.devices()[d].view().device, s.devices()[d].view().number),
            s.devices()[d].view().hosts,
            s.sid(),
        ),
        slot_named(s, sl[d]),
        forall|j: int|
            0 <= j < sl[d].stage@.len() ==> tokens_before_event(
                last_sets::<B>((#[trigger] sl[d].stage@[j]).last@),
                e,
            ),
        forall|j: int|
            0 <= j < sl[d].reads@.len() ==> tokens_before_event(
                box_sets((#[trigger] sl[d].reads@[j]).last@),
                e,
            ),
{
    reveal(slots_fit);
    reveal(slots_named);
    reveal(lasts_before);
}

/// After a call on device `d` that succeeded, the device's run log is its log (nothing in flight).
pub(super) proof fn lemma_call_log<B: Backend>(s0: Sides<B>, s1: Sides<B>, d: usize, at: EventRef)
    requires
        device_call(s0, s1, d, at, true),
        (d as int) < s0.devices().len(),
    ensures
        run_log(s1.devices()[d as int].view()) == s1.devices()[d as int].view().log,
{
    reveal(same_handle);
    s1.lemma_live_usable();
    s1.lemma_usable_log(d as int);
}

/// An event on device `d` (a device event there, or a host unit filling its slot) that changed only
/// `d`'s slots, to `x` as `slot_step` says, did what `slots_step` says to all of them.
pub(super) proof fn lemma_slots_step_at<B: Backend>(
    sl0: Seq<TransferSlots<B>>,
    d: int,
    x: TransferSlots<B>,
    w: EventWork,
)
    requires
        0 <= d < sl0.len(),
        (w.owner matches LogOwner::Device(dd) && dd as int == d && !(w.work is Host)) || (
        w.work matches Doing::Host { dev, .. } && dev as int == d && w.owner is Host),
        slot_step::<B>(sl0[d], x, w, d),
    ensures
        slots_step::<B>(sl0, sl0.update(d, x), w),
{
    assert forall|d2: int| 0 <= d2 < sl0.len() implies slot_step::<B>(
        #[trigger] sl0[d2],
        sl0.update(d, x)[d2],
        w,
        d2,
    ) by {
        if d2 != d {
            assert(sl0.update(d, x)[d2] == sl0[d2]);
        }
    }
}

/// What an upload's arm did to the record's tickets gives `device_tickets`: on success one upload
/// ticket more, of the event, with its entry's tokens and the top staging slot; nothing else.
pub(super) proof fn lemma_upload_tickets<B: Backend>(
    s: (Sides<B>, Sides<B>),
    rec: (nat, Seq<EventWork>),
    id: (int, usize, bool),
    sl0: Seq<TransferSlots<B>>,
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    r: Result<(), InvocationRefused>,
)
    requires
        rec.1[id.0].work is Upload,
        c.1.out.lasts@ == c.0.out.lasts@ && c.1.out.reads@ == c.0.out.reads@,
        r is Ok ==> c.1.out.ticket_events@ == (
            c.0.out.ticket_events@.0,
            c.0.out.ticket_events@.1.push(id.0 as nat),
            c.0.out.ticket_events@.2,
        ),
        r is Err ==> c.1.out.ticket_events@ == c.0.out.ticket_events@,
        r is Ok ==> c.1.out.uploads@ == c.0.out.uploads@.push(c.1.out.uploads@.last()) && tokens(
            &c.1.out.uploads@.last(),
        ) == entry_tokens(
            s.0.sid(),
            s.0.devices()[id.1 as int].view().device,
            run_log(s.1.devices()[id.1 as int].view()).last(),
        ) && B::ticket_on(&c.1.out.uploads@.last()) == (
            s.0.sid(),
            s.0.devices()[id.1 as int].view().device,
            s.0.devices()[id.1 as int].view().number,
        ) && (B::ticket_slot(&c.1.out.uploads@.last()) matches Some(v) && behind_copy(
            B::slot(&sl0[id.1 as int].stage@.last().slot),
            v,
        )),
        r is Err ==> c.1.out.uploads@ == c.0.out.uploads@,
    ensures
        device_tickets::<B>(s, rec, id, sl0, c, r),
{
    reveal(device_tickets);
}

/// The evidence that a host unit holds: the end of the unit before it, or before the first unit the
/// end that the record was given, if any; then its slot's last-upload evidence.
pub(super) proof fn fill_held<'a, B: Backend>(
    tracked seen: &'a Option<SeenEnd>,
    tracked last: &'a Option<B::Completed>,
    sid: SessionId,
) -> (tracked h: Seq<&'a Done>)
    requires
        seen matches Some(dn) ==> dn.sid() == sid,
        last matches Some(c) ==> c.done().sid() == sid,
    ensures
        done_sets(h) == fill_sets::<B>(*seen, *last),
        dones_of_session(h, sid),
{
    let tracked mut h = events::seen_held(seen, sid);
    let ghost h0 = h;
    assert forall|j: int| 0 <= j < h0.len() implies (#[trigger] h0[j]).sid() == sid by {
        lemma_held_of_elim(h0, sid, j);
    }
    if last is Some {
        let tracked e = last.tracked_borrow().held_done();
        lemma_done_sets_push(h, e);
        h.tracked_push(e);
    }
    assert(done_sets(h) =~= fill_sets::<B>(*seen, *last));
    lemma_held_of(h, sid);
    h
}

} // verus!
