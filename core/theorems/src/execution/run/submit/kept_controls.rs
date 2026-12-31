//! **Wrong uploads out of a slot that a copy from the card filled**, and what refuses each one: our
//! rule about the logs (`kept_uploads_ok`), the trusted assumption about bytes
//! (`kept_slots_truthful`), or what a plan may say (`kept_source`).
//!
//! | Refused by | The control |
//! | --- | --- |
//! | our rule: the call had not seen the end | `control_sent_too_early`, `control_abort_before_the_end` |
//! | our rule: no readback filled just this slot (`filled_by`) | `control_never_filled`, `control_wrong_rank`, `control_filled_by_no_readback` |
//! | our rule: something else writes the slot (`slot_untouched`) | `control_filled_in_between`, `control_written_over_too_soon` |
//! | our rule: the call copies another range (`sends_the_slot`) | `control_other_range_sent` |
//! | the assumption: the slot held other bytes than went up | `control_other_bytes` |
//! | the plan's rule | `control_mixed_use`, `control_read_by_no_upload`, `control_filled_by_a_plan_that_cannot_run`, `control_nobody_fills` |
//!
//! `control_sent_twice` is allowed: a slot may be sent twice. Other bytes that a call sends after a
//! kernel with a false integer fact are refused by none, and should not be: such a kernel may have
//! written the slot, and the driver sent what stood there. That run, and one that the assumption
//! refuses while every duty of ours is kept, are written out in
//! `past_run::kept_slot::assumption_controls`.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    host_entries_own, host_works_in_views, kept_slots_truthful, HostWorkEntry,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::submit::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// A readback that a call sends from is one that filled the slot, by its two parts.
proof fn lemma_none(d: Deployment, r: Run, dev: DeviceId, n: int, e: EventRef)
    ensures
        forall|from: (int, EventRef)| #[trigger]
            kept_from(d, r, dev, (n, e), from) ==> filled_by(d, r, dev, (n, e), (from.0, from.1)),
{
    reveal(kept_from);
}

/// **Too early**: the call held no `Done` of any copy into the slot. A session in which an abort
/// began is here too: from then on nobody gets a `Done`.
proof fn control_sent_too_early(d: Deployment, r: Run, dev: DeviceId, n: int, e: EventRef)
    requires
        kept_upload(d, r, dev, n, e),
        forall|n0: int, e0: EventRef| #[trigger]
            filled_by(d, r, dev, (n, e), (n0, e0)) ==> !knew_or_later(d, r, dev, n, e0, dev),
    ensures
        !kept_uploads_ok(d, r),
{
    reveal(kept_uploads_ok);
    reveal(kept_from);
    lemma_none(d, r, dev, n, e);
}

/// **An abort**: from then on no end is reported, so the call holds no `Done` at all.
proof fn control_abort_before_the_end(d: Deployment, r: Run, dev: DeviceId, n: int, e: EventRef)
    requires
        kept_upload(d, r, dev, n, e),
        forall|e1: EventRef, y: DeviceId| !#[trigger] knew_done(r, dev, n, e1, y),
    ensures
        !kept_uploads_ok(d, r),
{
    reveal(kept_uploads_ok);
    reveal(kept_from);
    reveal(knew_or_later);
}

/// **Never filled**: no event that this card's log holds before the upload may write into the slot.
proof fn control_never_filled(d: Deployment, r: Run, dev: DeviceId, n: int, e: EventRef)
    requires
        kept_upload(d, r, dev, n, e),
        forall|n0: int, e0: EventRef| #[trigger]
            logged(r.logs, dev, n0, e0) && n0 < n ==> event_write_bytes(d, r, e0).disjoint(
                host_bytes(d, r, e),
            ),
    ensures
        !kept_uploads_ok(d, r),
{
    reveal(kept_uploads_ok);
    reveal(kept_from);
    reveal(filled_by);
    assert forall|from: (int, EventRef)| !#[trigger] kept_from(d, r, dev, (n, e), from) by {
        let b = host_bytes(d, r, e);
        if kept_from(d, r, dev, (n, e), from) {
            assert(b.disjoint(b));
            assert(b =~= ISet::<Addr>::empty());
        }
    }
}

/// **Something else was filled in between**: a later event wrote the slot before the upload.
proof fn control_filled_in_between(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    up: (int, EventRef),
    other: (DeviceId, int, EventRef),
)
    requires
        kept_upload(d, r, dev, up.0, up.1),
        logged(r.logs, other.0, other.1, other.2) && is_event(d, r, other.2) && ref_lt(
            other.2,
            up.1,
        ) && !event_write_bytes(d, r, other.2).disjoint(host_bytes(d, r, up.1)),
        forall|n0: int, e0: EventRef| #[trigger]
            filled_by(d, r, dev, (up.0, up.1), (n0, e0)) ==> ref_lt(e0, other.2),
    ensures
        !kept_uploads_ok(d, r),
{
    let ((n, e), (x, n2, e2)) = (up, other);
    reveal(kept_uploads_ok);
    reveal(kept_from);
    reveal(slot_untouched);
    assert forall|from: (int, EventRef)| !#[trigger] kept_from(d, r, dev, (n, e), from) by {
        if kept_from(d, r, dev, (n, e), from) {
            assert(filled_by(d, r, dev, (n, e), (from.0, from.1)));
            assert(ref_lt(e, e2) && ref_lt(e2, e));
        }
    }
}

/// **Other bytes than the readback left**: the trusted assumption refuses the run, not a rule of
/// ours, since no log says what a slot held.
proof fn control_other_bytes(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    dev: DeviceId,
    up: (int, int),
    from: (int, int),
)
    requires
        engine_duties(d, r) && host_buffers_have_one_use(d) && host_entries_own(d, r)
            && host_works_in_views(d, r, ran),
        entry_facts_hold_below(d, past_run(d, r), r.trace.ops.len() as int)
            && unordered_ops_apart_before(d, past_run(d, r), r.trace.ops.len() as int),
        0 <= from.1 < up.1 && part_before(d, r, up.1, dev, r.trace.ops.len() as int),
        kept_upload(d, r, dev, up.0, op_ref(r.trace.ops[up.1])),
        kept_from(
            d,
            r,
            dev,
            (up.0, op_ref(r.trace.ops[up.1])),
            (from.0, op_ref(r.trace.ops[from.1])),
        ),
        !sent_what_was_left(r.logs[dev][up.0], past_run(d, r).trace.ops[from.1].event.m1),
    ensures
        !kept_slots_truthful(d, r, ran),
{
    reveal(kept_slots_truthful);
}

/// **The wrong rank**: no event in this card's log writes just the slot's bytes, as when another
/// card's copy filled it.
proof fn control_wrong_rank(d: Deployment, r: Run, dev: DeviceId, n: int, e: EventRef)
    requires
        kept_upload(d, r, dev, n, e),
        forall|n0: int, e0: EventRef| #[trigger]
            logged(r.logs, dev, n0, e0) ==> event_write_bytes(d, r, e0) != host_bytes(d, r, e),
    ensures
        !kept_uploads_ok(d, r),
{
    reveal(kept_uploads_ok);
    reveal(kept_from);
    reveal(filled_by);
}

/// **Written over too soon**: the slot goes up, for the first time or the last, and before that
/// upload's end was seen something else is handed over that writes there.
proof fn control_written_over_too_soon(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    up: (int, EventRef),
    other: (DeviceId, int, EventRef),
)
    requires
        kept_upload(d, r, dev, up.0, up.1),
        logged(r.logs, other.0, other.1, other.2) && is_event(d, r, other.2) && ref_lt(
            up.1,
            other.2,
        ) && !event_write_bytes(d, r, other.2).disjoint(host_bytes(d, r, up.1)),
        !knew_or_later(d, r, other.0, other.1, up.1, dev),
    ensures
        !kept_uploads_ok(d, r),
{
    let ((n, e), (x, n2, e2)) = (up, other);
    reveal(kept_uploads_ok);
    reveal(kept_from);
    reveal(slot_untouched);
    reveal(filled_by);
    assert forall|from: (int, EventRef)| !#[trigger] kept_from(d, r, dev, (n, e), from) by {
        if kept_from(d, r, dev, (n, e), from) {
            assert(ref_lt(from.1, e2));
        }
    }
}

/// **What filled it is no readback**: no readback of this card writes just the slot's bytes,
/// whatever else does.
proof fn control_filled_by_no_readback(d: Deployment, r: Run, dev: DeviceId, n: int, e: EventRef)
    requires
        kept_upload(d, r, dev, n, e),
        forall|e0: EventRef| #[trigger]
            is_readback(d, r, dev, e0) ==> event_write_bytes(d, r, e0) != host_bytes(d, r, e),
    ensures
        !kept_uploads_ok(d, r),
{
    reveal(kept_uploads_ok);
    reveal(kept_from);
    reveal(filled_by);
}

/// **The call copies other bytes than were chosen**: another range of the slot, or to another
/// place.
proof fn control_other_range_sent(d: Deployment, r: Run, dev: DeviceId, n: int, e: EventRef)
    requires
        kept_upload(d, r, dev, n, e),
        forall|c: (Addr, Addr, nat)| #[trigger]
            one_copy(r.logs[dev][n]->Op_sent[0], c) ==> byte_range(c.0, c.2) != host_bytes(d, r, e)
                || byte_range(c.1, c.2) != event_write_bytes(d, r, e),
    ensures
        !kept_uploads_ok(d, r),
{
    reveal(kept_uploads_ok);
    reveal(kept_from);
    reveal(sends_the_slot);
}

/// **One slot, sent more than once, is right for this rule**, if each upload is: it asks nothing of
/// the first one's end. Another rule does: the call that hands the second one over had seen the
/// first one's end (`slots_kept`). `past_run::kept_slot` has a run of each kind.
proof fn control_sent_twice(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    a: (int, EventRef),
    b: (int, EventRef),
    from: (int, EventRef),
)
    requires
        forall|x: DeviceId, n: int, e: EventRef| #[trigger]
            kept_upload(d, r, x, n, e) ==> x == dev && ((n, e) == a || (n, e) == b),
        kept_from(d, r, dev, a, from) && kept_from(d, r, dev, b, from),
    ensures
        kept_uploads_ok(d, r),
{
    reveal(kept_uploads_ok);
}

// ---------------------------------------------------------------- What a plan may say
/// A buffer that a copy of another card names, or host code, or that is both filled and sent from,
/// is no kept source.
proof fn control_mixed_use(d: Deployment, q: nat, b: BufferId, at: (int, int), to: (int, int))
    requires
        names_host_buffer(d, q, at.0, at.1, b) && names_host_buffer(d, q, to.0, to.1, b),
        ({
            let (e, f) = (
                contract_of(d, q, at.0).events[at.1],
                contract_of(d, q, to.0).events[to.1],
            );
            !driver_copy(d, e) || e.launches[0].device != f.launches[0].device
                || event_writes_buffer(e, b)
        }),
    ensures
        !kept_source(d, q, b),
{
    reveal(kept_source);
    reveal(copies_fit);
    reveal(copies_only);
}

/// A buffer that a driver copy reads which writes no buffer of a card, so is no upload, is no kept
/// source: the rule about uploads would not speak of that copy.
proof fn control_read_by_no_upload(d: Deployment, q: nat, b: BufferId, at: (int, int))
    requires
        names_host_buffer(d, q, at.0, at.1, b),
        forall|x: BufferId| #[trigger]
            event_writes_buffer(contract_of(d, q, at.0).events[at.1], x) ==> is_host(
                d.devices,
                buffer_device(d.plans[q as int].frame, x),
            ),
    ensures
        !kept_source(d, q, b),
{
    reveal(kept_source);
    reveal(copies_fit);
    reveal(copies_only);
    reveal(writes_device_buffer);
}

/// A buffer whose readbacks all stand in plans that no arguments fit is no kept source: such a plan
/// never runs, and of its buffer's size nothing is known.
proof fn control_filled_by_a_plan_that_cannot_run(d: Deployment, q: nat, b: BufferId)
    requires
        forall|s: ReadbackBuffer, a: Args| #[trigger]
            copies_only(d, s.q, s.b, s.dev, true) ==> !#[trigger] args_ok(d, s.q, a),
    ensures
        !kept_source(d, q, b),
{
    reveal(kept_source);
    reveal(copies_fit);
    reveal(can_run);
}

/// A buffer that no plan has a readback for is no kept source: an inbox is one.
proof fn control_nobody_fills(d: Deployment, q: nat, b: BufferId)
    requires
        forall|s: ReadbackBuffer|
            s.q < d.plans.len() ==> !#[trigger] copies_only(d, s.q, s.b, s.dev, true),
    ensures
        !kept_source(d, q, b),
{
    reveal(kept_source);
    reveal(copies_fit);
}

} // verus!
