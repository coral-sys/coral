//! **Transfers on another queue**, as holders of leases: two copies out to the host that end in the
//! other order than they started, with a launch recorded while both are in flight, then a restore
//! of the first copy into another slot. The values move with the leases: what the host place and
//! the restored slot hold is what the copied share held, and nothing says so but the leases.
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::device_state::StepOwnership;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::device_state::CellSteps;
#[cfg(verus_keep_ghost)]
use coral_slot_ownership::{AsyncTransferPin, LeaseKey, SlotRegion, SlotLeases};
use vstd::prelude::*;

verus! {

/// **Copies out end in any order, and a restore gives back the copied value.** `device` holds
/// shares `a` and `b` and the `Free` lease of slot `back`; `host` holds the `Free` leases of host
/// places `ha` and `hb`. Both copies start (each share last written by a launch that completed),
/// a launch is recorded while they run, copy `b` ends before copy `a`, and then host place `ha` is
/// restored into `back`. Share `a` then comes back to the authority.
pub proof fn copies_end_in_any_order(
    tracked owner: &mut StepOwnership,
    tracked device: &mut SlotLeases<CellSteps>,
    tracked host: &mut SlotLeases<CellSteps>,
    a: nat,
    b: nat,
    ha: SlotRegion,
    hb: SlotRegion,
    back: SlotRegion,
)
    requires
        old(owner).inv() && old(device).owner() == old(owner).id() && old(host).owner() == old(
            owner,
        ).id(),
        a != b && ha != hb,
        old(device)@.contains_key(LeaseKey::ReadShare(a)) && old(device)@.contains_key(
            LeaseKey::ReadShare(b),
        ) && old(device)@.contains_key(LeaseKey::Free(back)),
        old(device)@[LeaseKey::ReadShare(a)].written_at() <= old(owner).completed(),
        old(device)@[LeaseKey::ReadShare(b)].written_at() <= old(owner).completed(),
        old(device)@[LeaseKey::Free(back)].since() <= old(owner).completed(),
        old(host)@.contains_key(LeaseKey::Free(ha)) && old(host)@.contains_key(LeaseKey::Free(hb)),
        old(host)@[LeaseKey::Free(ha)].since() <= old(owner).completed(),
        old(host)@[LeaseKey::Free(hb)].since() <= old(owner).completed(),
    ensures
        final(owner).inv() && final(owner).id() == old(owner).id(),
        final(owner).launched() == old(owner).launched() + 1,
        // Each host place holds what its share held, and the restored slot what share `a` held.
        final(host)@[LeaseKey::Writing(hb)].value() == old(device)@[LeaseKey::ReadShare(b)].value(),
        final(host)@[LeaseKey::Writing(ha)].value() == old(device)@[LeaseKey::ReadShare(a)].value(),
        final(device)@[LeaseKey::Writing(back)].value() == final(host)@[LeaseKey::Writing(
            ha,
        )].value(),
{
    let ghost (va, vb) = (
        device@[LeaseKey::ReadShare(a)].value(),
        device@[LeaseKey::ReadShare(b)].value(),
    );
    let tracked copy_a = AsyncTransferPin::begin(owner, device, LeaseKey::ReadShare(a), host, ha);
    let tracked copy_b = AsyncTransferPin::begin(owner, device, LeaseKey::ReadShare(b), host, hb);
    // A launch is recorded while both copies run: they hold no clock of their own.
    let tracked _launch = owner.record_launch((owner.launched() + 1) as nat);
    // After it, the copy queue was seen to finish both copies.
    owner.mark_transfer_complete(copy_b.id(), true);
    owner.mark_transfer_complete(copy_a.id(), true);
    // Copy `b` ends before copy `a`: the other order than they began.
    copy_b.end(owner, device, host);
    copy_a.end(owner, device, host);
    assert(host@[LeaseKey::Writing(ha)].value() == va);
    assert(device@.contains_key(LeaseKey::Free(back)));
    let tracked restore = AsyncTransferPin::begin(owner, host, LeaseKey::Writing(ha), device, back);
    owner.mark_transfer_complete(restore.id(), true);
    restore.end(owner, host, device);
    // The copy is done: share `a` comes back.
    owner.release_share(device, a);
}

/// **A copy that failed gives its host place back**: the edge marks it failed, its end returns the
/// share and the host place's `Free` lease, and no host place holds a value from it.
pub proof fn failed_copy_gives_its_place_back(
    tracked owner: &mut StepOwnership,
    tracked device: &mut SlotLeases<CellSteps>,
    tracked host: &mut SlotLeases<CellSteps>,
    a: nat,
    h: SlotRegion,
)
    requires
        old(owner).inv() && old(device).owner() == old(owner).id() && old(host).owner() == old(
            owner,
        ).id(),
        old(device)@.contains_key(LeaseKey::ReadShare(a)),
        old(device)@[LeaseKey::ReadShare(a)].written_at() <= old(owner).completed(),
        old(host)@.contains_key(LeaseKey::Free(h)),
        old(host)@[LeaseKey::Free(h)].since() <= old(owner).completed(),
    ensures
        final(owner).inv() && final(owner).log() == old(owner).log(),
        final(device)@ == old(device)@,
        final(host)@.contains_key(LeaseKey::Free(h)),
        final(host)@[LeaseKey::Free(h)].since() == old(host)@[LeaseKey::Free(h)].since(),
        final(host)@.remove(LeaseKey::Free(h)) == old(host)@.remove(LeaseKey::Free(h)),
{
    let tracked copy = AsyncTransferPin::begin(owner, device, LeaseKey::ReadShare(a), host, h);
    owner.mark_transfer_complete(copy.id(), false);
    copy.end(owner, device, host);
    assert(device@ =~= old(device)@);
    assert(host@.remove(LeaseKey::Free(h)) =~= old(host)@.remove(LeaseKey::Free(h)));
}

} // verus!
