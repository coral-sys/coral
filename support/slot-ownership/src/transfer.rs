//! **Work on another queue** (a copy out to the host, a restore from it) holds leases, as any
//! holder does, not a clock of its own: the lease it reads (a share, or the host place's `Writing`
//! lease) and the `Free` lease of the region it fills. Transfers end in any order, each once the
//! session saw it end on its queue (`SlotOwnership::mark_transfer_complete`).
//!
//! A copy out holds a share of a device slot and the `Free` lease of a host place; its good end
//! gives the host place's `Writing` lease, with the same value, and the share back. A restore holds
//! the host place's `Writing` lease and the `Free` lease of a device slot; its good end gives the
//! slot's `Writing` lease, with that value. Since the pin holds the lease it reads, no launch
//! writes that region while it lives, and since it holds the only lease of the region it fills,
//! no launch uses that one.
use crate::ownership::{LeaseKey, SlotLease, SlotLeases};
#[cfg(verus_keep_ghost)]
use crate::ownership::{LaunchRecord, SlotOwnership, TransferState};
use crate::value::{SlotRegion, RegionValue};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

verus! {

/// A transfer in flight: its number, the lease it reads and the `Free` lease of the region it
/// fills, which says when the transfer began (`lent_at`) while the pin holds it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
pub tracked struct AsyncTransferPin<V> {
    from: SlotLeases<V>,
    to: SlotLeases<V>,
    ghost id: nat,
    ghost source: LeaseKey,
    ghost target: SlotRegion,
    ghost lease: SlotLease<V>,
}

impl<V: RegionValue> AsyncTransferPin<V> {
    /// The pin holds lease `source()` of authority `owner`, and the `Free` lease of `target()`.
    pub closed spec fn valid(self, owner: Loc) -> bool {
        &&& self.from.owner() == owner && self.to.owner() == owner
        &&& self.from@.dom() == set![self.source] && !(self.source is Free)
        &&& self.to@.dom() == set![LeaseKey::Free(self.target)]
        &&& self.to@[LeaseKey::Free(self.target)] == self.lease.with_lent_at(self.begun())
        &&& self.lease.since() <= self.begun() && self.lease.lent_at() <= self.begun()
    }

    /// The transfer's number: the session marks it complete by it.
    pub closed spec fn id(self) -> nat {
        self.id
    }

    /// The newest launch number when it began: its record stands there in the queue's order.
    pub closed spec fn begun(self) -> nat {
        self.to@[LeaseKey::Free(self.target)].lent_at()
    }

    /// The name of the lease it reads.
    pub closed spec fn source(self) -> LeaseKey {
        self.source
    }

    /// The lease it reads, as it is.
    pub closed spec fn source_lease(self) -> SlotLease<V> {
        self.from@[self.source]
    }

    /// The region it fills.
    pub closed spec fn target(self) -> SlotRegion {
        self.target
    }

    /// The `Free` lease of the region it fills, as it was when the transfer began.
    pub closed spec fn target_lease(self) -> SlotLease<V> {
        self.lease
    }

    /// **A transfer starts only once the last writer of what it reads, and the region it fills, are
    /// free of every launch that may still run.** It takes lease `source` out of `from` and the
    /// `Free` lease of `target` out of `to`, and gets a number of its own.
    pub proof fn begin(
        tracked owner: &mut SlotOwnership<V>,
        tracked from: &mut SlotLeases<V>,
        source: LeaseKey,
        tracked to: &mut SlotLeases<V>,
        target: SlotRegion,
    ) -> (tracked pin: AsyncTransferPin<V>)
        requires
            old(owner).inv(),
            old(from).owner() == old(owner).id() && old(to).owner() == old(owner).id(),
            old(from)@.contains_key(source) && !(source is Free),
            old(from)@[source].written_at() <= old(owner).completed(),
            old(to)@.contains_key(LeaseKey::Free(target)),
            old(to)@[LeaseKey::Free(target)].since() <= old(owner).completed(),
        ensures
            final(owner).inv() && final(owner).id() == old(owner).id(),
            final(owner).evidence() == old(owner).evidence() && final(owner).log() == old(
                owner,
            ).log(),
            forall|h: SlotRegion| #[trigger]
                final(owner).share_count(h) == old(owner).share_count(h),
            final(from).owner() == old(from).owner() && final(to).owner() == old(to).owner(),
            final(from)@ == old(from)@.remove(source),
            final(to)@ == old(to)@.remove(LeaseKey::Free(target)),
            pin.valid(old(owner).id()) && pin.source() == source && pin.target() == target,
            pin.begun() == old(owner).launched(),
            pin.source_lease() == old(from)@[source],
            pin.target_lease() == old(to)@[LeaseKey::Free(target)],
            pin.source_lease().written_at() <= old(owner).completed(),
            pin.target_lease().since() <= old(owner).completed(),
            !old(owner).transfers().contains_key(pin.id()),
            final(owner).transfers() == old(owner).transfers().insert(
                pin.id(),
                TransferState::Open,
            ),
    {
        let ghost k = LeaseKey::Free(target);
        let ghost lease = to@[k];
        let id = owner.begin_transfer();
        let begun = owner.launched();
        let tracked f = from.split(set![source]);
        let tracked mut t = to.split(set![k]);
        assert(final(from)@ =~= old(from)@.remove(source));
        assert(final(to)@ =~= old(to)@.remove(k));
        assert(f@.dom() =~= set![source]);
        owner.stamp_free(&mut t, target, begun);
        assert(t@.dom() =~= set![k]);
        lease.lemma_with_lent_at(begun);
        AsyncTransferPin { from: f, to: t, id, source, target, lease }
    }

    /// **The transfer was seen to end**: the session marked its number `Done`, with whether it
    /// succeeded (`mark_transfer_complete`). If it succeeded, the target holds the source's value
    /// and its `Writing` lease goes to `to`, with one record appended; else its `Free` lease comes
    /// back and nothing is recorded. The lease it read goes back to `from` either way. The caller
    /// does not choose which: the evidence does.
    ///
    /// The record stands where the transfer began (`begun`), which the target's `Free` lease
    /// carried while the pin held it; on a failed end that lease comes back with the `since` it had
    /// and keeps `begun` (its `lent_at`).
    pub proof fn end(
        tracked self,
        tracked owner: &mut SlotOwnership<V>,
        tracked from: &mut SlotLeases<V>,
        tracked to: &mut SlotLeases<V>,
    )
        requires
            old(owner).inv() && self.valid(old(owner).id()),
            old(owner).transfers().contains_key(self.id()),
            old(owner).transfers()[self.id()] is Done,
            self.target_lease().since() <= old(owner).completed(),
            old(from).owner() == old(owner).id() && old(to).owner() == old(owner).id(),
        ensures
            final(owner).inv() && final(owner).id() == old(owner).id(),
            final(owner).evidence() == old(owner).evidence(),
            final(from).owner() == old(from).owner() && final(to).owner() == old(to).owner(),
            final(from)@ == old(from)@.insert(self.source(), self.source_lease()),
            final(owner).transfers() == old(owner).transfers(),
            ({
                let good = old(owner).transfers()[self.id()] == TransferState::Done(true);
                &&& good ==> final(owner).log() == old(owner).log().push(
                    LaunchRecord {
                        launch: 0,
                        transfer: self.id(),
                        begun: self.begun(),
                        lent: map![self.source() => self.source_lease()],
                        written: map![self.target() => self.source_lease().value()],
                    },
                )
                &&& good ==> final(to)@ == old(to)@.insert(
                    LeaseKey::Writing(self.target()),
                    final(to)@[LeaseKey::Writing(self.target())],
                )
                &&& good ==> final(to)@[LeaseKey::Writing(self.target())].region() == self.target()
                    && final(to)@[LeaseKey::Writing(self.target())].value()
                    == self.source_lease().value() && final(to)@[LeaseKey::Writing(
                    self.target(),
                )].written_at() == 0 && final(to)@[LeaseKey::Writing(self.target())].lent_at() == 0
                &&& !good ==> final(owner).log() == old(owner).log() && final(to)@ == old(
                    to,
                )@.insert(LeaseKey::Free(self.target()), final(to)@[LeaseKey::Free(self.target())])
                    && final(to)@[LeaseKey::Free(self.target())].since()
                    == self.target_lease().since()
            }),
            forall|h: SlotRegion| #[trigger]
                final(owner).share_count(h) == old(owner).share_count(h),
    {
        let ghost (sl, tl) = (self.source_lease(), self.target_lease());
        let ghost good = owner.transfers()[self.id()] == TransferState::Done(true);
        let ghost begun = self.begun();
        let tracked AsyncTransferPin { from: f, to: t, id, source, target, lease } = self;
        let tracked mut t = t;
        let ghost k = LeaseKey::Free(target);
        assert(t@.dom().contains(k));
        lease.lemma_with_lent_at(begun);
        if good {
            owner.copy_into(&f, source, &mut t, target, id);
            assert(t@.dom() =~= set![LeaseKey::Writing(target)]);
        } else {
            assert(t@ =~= map![k => lease.with_lent_at(begun)]);
        }
        from.combine(f);
        to.combine(t);
        assert(final(from)@ =~= old(from)@.insert(source, sl));
        if good {
            assert(final(to)@ =~= old(to)@.insert(
                LeaseKey::Writing(target),
                final(to)@[LeaseKey::Writing(target)],
            ));
        } else {
            assert(final(to)@ =~= old(to)@.insert(k, tl.with_lent_at(begun)));
        }
    }
}

} // verus!
