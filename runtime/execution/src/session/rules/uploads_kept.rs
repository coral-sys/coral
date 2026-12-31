//! **An upload that sends a kept slot back to the GPU unchanged**: two of the four facts that
//! `kept_uploads_ok` requires of an upload out of a kept source.
//!
//! | Lemma | Gives |
//! | --- | --- |
//! | `lemma_sends_the_slot` | its one call copies the whole slot to just what its event writes |
//! | `lemma_filled_by` | a readback of that GPU filled all of the slot and nothing else |
//!
//! They conclude `sends_the_slot` and `filled_by`, for any slot, any upload and any readback, and
//! speak of the logs alone. `kept_waits` shows which readback filled the slot, that its end was
//! seen before the upload was submitted, and that nobody wrote the slot since. That the bytes sent
//! are those that the readback left is a trusted assumption (`kept_slots_truthful`), since no log
//! says it.
#[cfg(verus_keep_ghost)]
use super::uploads_staged::{lemma_writes_range, writes_range};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{copy_sent, staged_mem, DevRange};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{is_host, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{addr_plus, Addr, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::driver_copy;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Entry `s` is one copy of `at.0` onto `at.1` that staged `bytes`: what a session's upload submits
/// (`entry_says`).
// verus-lint: allow(bytes): the code is the core's Launch.digest, the bytes are the slot's (SlotView.bytes)
#[verifier::opaque]
pub open spec fn copies_up(
    s: Submission,
    code: Seq<u8>,
    at: (DevRange, DevRange),
    bytes: Seq<u8>,
) -> bool {
    &&& s matches Submission::Op { sent, staged, .. } && sent == seq![copy_sent(code, seq![at])]
        && staged == Some(staged_mem(at.1, bytes))
    &&& at.0.len() == at.1.len()
}

/// The three words of a copy's call name its two ranges, and nothing else.
proof fn lemma_one_copy(code: Seq<u8>, at: (DevRange, DevRange))
    ensures
        forall|c: (Addr, Addr, nat)| #[trigger]
            one_copy(copy_sent(code, seq![at]), c) <==> c == (at.0.addr(), at.1.addr(), at.0.len()),
{
    reveal(copy_sent);
    let s = copy_sent(code, seq![at]);
    assert(0int / 3 == 0 && 1int / 3 == 0 && 2int / 3 == 0 && 0int % 3 == 0 && 1int % 3 == 1 && 2int
        % 3 == 2);
    let own = seq![
        SlotWord::Ptr(Some(at.0.addr())),
        SlotWord::Ptr(Some(at.1.addr())),
        SlotWord::Scalar(Some(at.0.len() as int), 8),
    ];
    assert(s.words =~= own);
    assert forall|c: (Addr, Addr, nat)| #[trigger] one_copy(s, c) implies c == (
        at.0.addr(),
        at.1.addr(),
        at.0.len(),
    ) by {
        let w = seq![
            SlotWord::Ptr(Some(c.0)),
            SlotWord::Ptr(Some(c.1)),
            SlotWord::Scalar(Some(c.2 as int), 8),
        ];
        assert(w[0] == own[0] && w[1] == own[1] && w[2] == own[2]);
    }
}

/// **A readback of the GPU filled the slot**: entry `from.0`, before the upload's entry `at.0` in
/// the same log, is one copy from the GPU to a host. Its destination is the slot, which is all the
/// host memory that the upload's event names.
pub proof fn lemma_filled_by(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    at: (int, EventRef),
    from: (int, EventRef),
    dst: DevRange,
)
    requires
        submitted_launches_ok(d, r),
        from.0 < at.0 && ref_lt(from.1, at.1),
        logged(r.logs, dev, from.0, from.1) && r.logs[dev][from.0] is Op
            && r.logs[dev][from.0]->Op_at == from.1,
        writes_range(d, r, from.1, dst) && driver_copy(d, event_of(d, r, from.1)) && !is_upload(
            d,
            r,
            from.1,
        ),
        dst.addrs() == host_bytes(d, r, at.1) && dst.addrs() != ISet::<Addr>::empty(),
    ensures
        filled_by(d, r, dev, at, from),
{
    lemma_writes_range(d, r, from.1, dst);
    // The entry's event has a part on the log's GPU, and a driver copy has one launch.
    assert(r.logs[dev][from.0] is Op && is_event(d, r, from.1) && parts(d, r, from.1).contains(
        dev,
    ));
    assert(is_readback(d, r, dev, from.1)) by {
        reveal(is_readback);
        reveal(host_bytes);
    }
    reveal(filled_by);
}

/// The entry of an upload that copies the slot `at.0` onto `at.1` meets `sends_the_slot`.
pub proof fn lemma_sends_the_slot(
    d: Deployment,
    r: Run,
    s: Submission,
    e: EventRef,
    code: Seq<u8>,
    at: (DevRange, DevRange),
    bytes: Seq<u8>,
)
    requires
        copies_up(s, code, at, bytes),
        at.0.addrs() == host_bytes(d, r, e),
        writes_range(d, r, e, at.1),
    ensures
        sends_the_slot(d, r, s, e),
{
    reveal(copies_up);
    lemma_writes_range(d, r, e, at.1);
    lemma_one_copy(code, at);
    assert(one_copy(s->Op_sent[0], (at.0.addr(), at.1.addr(), at.0.len())));
    reveal(sends_the_slot);
}

// ---------------------------------------------------------------- What the two refuse
/// Control of `lemma_sends_the_slot`: a copy of all but the slot's last byte is refused.
proof fn lemma_short_copy_refused(
    d: Deployment,
    r: Run,
    s: Submission,
    e: EventRef,
    code: Seq<u8>,
    to: (DevRange, DevRange),
    slot: DevRange,
)
    requires
        s is Op && s->Op_sent == seq![copy_sent(code, seq![to])],
        to.0.addr() == slot.addr() && to.0.len() + 1 == slot.len(),
        slot.addrs() == host_bytes(d, r, e),
    ensures
        !sends_the_slot(d, r, s, e),
{
    reveal(sends_the_slot);
    lemma_one_copy(code, to);
    let last = addr_plus(slot.addr(), slot.len() - 1);
    assert(slot.addrs().contains(last) && !to.0.addrs().contains(last));
}

/// Control of `lemma_filled_by`: an upload in the place of the readback is refused.
proof fn lemma_upload_as_readback_refused(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    at: (int, EventRef),
    from: (int, EventRef),
)
    requires
        is_upload(d, r, from.1),
    ensures
        !filled_by(d, r, dev, at, from),
{
    reveal(filled_by);
    reveal(is_readback);
}

/// Control of `lemma_filled_by`: a readback into a part of the slot is refused.
proof fn lemma_half_filled_refused(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    at: (int, EventRef),
    from: (int, EventRef),
    part: DevRange,
    slot: DevRange,
)
    requires
        writes_range(d, r, from.1, part),
        part.addr() == slot.addr() && part.len() < slot.len(),
        slot.addrs() == host_bytes(d, r, at.1),
    ensures
        !filled_by(d, r, dev, at, from),
{
    lemma_writes_range(d, r, from.1, part);
    reveal(filled_by);
    let last = addr_plus(slot.addr(), slot.len() - 1);
    assert(slot.addrs().contains(last) && !part.addrs().contains(last));
}

} // verus!
