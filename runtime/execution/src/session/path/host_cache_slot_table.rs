//! **Which host cache slot a copy takes** ([`HostCacheSlot`]). The caller names one for each buffer
//! of the plan that lies in the host's memory. The path checks that the slot is free and, for a
//! restore, that the record named by the caller was the last to fill it ([`HostCacheSlotRefusal`]
//! says why not). So the caller is not trusted, and what the path states about a submitted copy
//! (`restored_from_named_slots`) has no premise.
use crate::session::path::take::SlotTake;
use coral_runtime_runner::runner::record::TrackedHostCacheSlot;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::TransferSlots;
use coral_runtime_plugin::plugin::backend::{Backend, DevRange};
#[cfg(verus_keep_ghost)]
use {
    crate::session::path::restored_from_slot::restored_from_slot,
    crate::session::path::view::PathView,
    coral_runtime_table_checks::staged_facts::record_open::const_len,
    coral_runtime_plugin::plugin::backend::HostKernel,
    coral_spec::execution::memory::{BufferId, DeviceId},
};
use vstd::prelude::*;

verus! {

/// **One host cache slot of a copy.** Verified startup numbers the slots of a GPU kind by kind,
/// within a kind place by place, and within a place piece by piece.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HostCacheSlot {
    /// The plan's buffer that lies in it. The list has the buffers in the order of the plan's
    /// copies.
    pub buffer: u64,
    /// The GPU of the copy, as an index in the device table.
    pub gpu: u64,
    /// The slot's number on that GPU.
    pub slot: u32,
    /// For a restore: the record that filled the slot last, and the buffer of that record that lay
    /// there. `None`: the copy fills the slot.
    pub last_fill: Option<(u64, u64)>,
}

/// Why a copy may not have a host cache slot that it names. Each of these ends the path, as any
/// refusal does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HostCacheSlotRefusal {
    /// The list does not have one entry for each host cache buffer of the plan.
    Count,
    /// The plan has another buffer at that index, or its copy is on another GPU.
    Buffer,
    /// The GPU has no slot of that number, or the slot is on another host or has another
    /// length than the buffer.
    Slot,
    /// The plan fills the slot but the list names a record that filled it, or the plan reads the
    /// slot but the list names none.
    DirectionMismatch,
    /// A copy in flight holds the slot, or the list names it twice.
    Busy,
    /// The slot was last filled by another record, or by none.
    From,
    /// The path has no table of its host cache slots. An earlier copy returned a slot that was not
    /// the one that it held, and the path discarded the table (`HostCacheSlotTable::back`).
    TableLost,
}

/// Stands for "no place": the slot is not free, since a copy in flight holds it.
pub(super) const SLOT_NOT_FREE: u32 = u32::MAX;

/// **The host cache slots of one GPU**: where each lies, where it is in the free list, and which
/// record filled it last. Taking and returning one takes the same time however many there are.
pub(super) struct HostCacheSlots {
    /// The range of each slot, by its number. It never changes.
    pub homes: Vec<DevRange>,
    /// The number of each free slot, in the order of the free list.
    pub nums: Vec<u32>,
    /// The index of each slot in the free list, or `SLOT_NOT_FREE`.
    pub free_index: Vec<u32>,
    /// The record that filled each slot last, and the buffer of that record that lay there.
    pub last_fill: Vec<Option<(u64, u64)>>,
}

/// The free slots `kept` are those that `r` lists, each at its index, and every other slot has no
/// index.
#[verifier::opaque]
pub(super) open spec fn row_right<B: Backend>(
    r: HostCacheSlots,
    kept: Seq<TrackedHostCacheSlot<B>>,
) -> bool {
    &&& r.homes@.len() == r.free_index@.len() && r.last_fill@.len() == r.free_index@.len()
        && r.free_index@.len() < SLOT_NOT_FREE && r.nums@.len() == kept.len()
    &&& forall|p: int|
        0 <= p < kept.len() ==> (#[trigger] r.nums@[p]) < r.free_index@.len() && B::slot(
            &kept[p].slot,
        ).range == r.homes@[r.nums@[p] as int] && r.free_index@[r.nums@[p] as int] == p
    &&& forall|n: int|
        0 <= n < r.free_index@.len() && #[trigger] r.free_index@[n] != SLOT_NOT_FREE
            ==> r.free_index@[n] < kept.len() && r.nums@[r.free_index@[n] as int] == n
}

/// `row_right` for every GPU and its free list.
#[verifier::opaque]
pub(super) open spec fn table_right<B: Backend>(
    host_cache_slots: Seq<HostCacheSlots>,
    free: Seq<TransferSlots<B>>,
) -> bool {
    host_cache_slots.len() == free.len() && forall|d: int|
        0 <= d < host_cache_slots.len() ==> row_right::<B>(
            #[trigger] host_cache_slots[d],
            free[d].kept@,
        )
}

/// `a` and `b` say the same about where each slot lies and who filled it.
pub(super) open spec fn homes_and_fills_same(
    a: Seq<HostCacheSlots>,
    b: Seq<HostCacheSlots>,
) -> bool {
    a.len() == b.len() && forall|d: int|
        0 <= d < a.len() ==> (#[trigger] b[d]).homes@ == a[d].homes@ && b[d].last_fill@
            == a[d].last_fill@
}

impl HostCacheSlots {
    /// Whether slot `x.slot` may serve the plan's buffer that `t` describes, and its index in the
    /// free list.
    pub(super) fn find_usable_slot<B: Backend>(
        &self,
        t: &SlotTake,
        x: &HostCacheSlot,
        kept: Ghost<Seq<TrackedHostCacheSlot<B>>>,
    ) -> (r: Result<usize, HostCacheSlotRefusal>)
        requires
            row_right::<B>(*self, kept@),
        ensures
            r matches Ok(p) ==> {
                let n = x.slot as int;
                &&& x.buffer == t.buffer && x.gpu == t.gpu && n < self.homes@.len() && n
                    < self.last_fill@.len() && p < kept@.len() && p == self.free_index@[n]
                    && self.nums@[p as int] == n
                &&& self.homes@[n].device() == DeviceId(t.host as nat) && self.homes@[n].len()
                    == t.len && B::slot(&kept@[p as int].slot).range == self.homes@[n]
                &&& t.is_outbox == (x.last_fill is None) && (x.last_fill is Some
                    ==> self.last_fill@[n] == x.last_fill)
            },
    {
        proof {
            reveal(row_right);
        }
        if x.buffer != t.buffer || x.gpu != t.gpu {
            return Err(HostCacheSlotRefusal::Buffer);
        }
        let n = x.slot as usize;
        if n >= self.homes.len() || self.homes[n].device_id() != t.host || self.homes[n].length()
            != t.len {
            return Err(HostCacheSlotRefusal::Slot);
        }
        if t.is_outbox != x.last_fill.is_none() {
            return Err(HostCacheSlotRefusal::DirectionMismatch);
        }
        let p = self.free_index[n];
        if p == SLOT_NOT_FREE {
            return Err(HostCacheSlotRefusal::Busy);
        }
        if let Some((k, b)) = x.last_fill {
            let same = match self.last_fill[n] {
                Some((k1, b1)) => k1 == k && b1 == b,
                None => false,
            };
            if !same {
                return Err(HostCacheSlotRefusal::From);
            }
        }
        Ok(p as usize)
    }

    /// **Moves the slot at index `p` of the free list** `kept` to the end of `to`. The last slot of
    /// the free list takes its place.
    pub(super) fn lift<B: Backend>(
        &mut self,
        p: usize,
        kept: &mut Vec<TrackedHostCacheSlot<B>>,
        to: &mut Vec<TrackedHostCacheSlot<B>>,
    )
        requires
            row_right::<B>(*old(self), old(kept)@),
            p < old(kept)@.len(),
        ensures
            row_right::<B>(*final(self), final(kept)@),
            final(self).homes@ == old(self).homes@ && final(self).last_fill@ == old(
                self,
            ).last_fill@,
            final(kept)@ == old(kept)@.update(p as int, old(kept)@.last()).drop_last(),
            final(to)@ == old(to)@.push(old(kept)@[p as int]),
    {
        proof {
            reveal(row_right);
        }
        let ghost (r0, k0) = (*self, kept@);
        let n = self.nums.swap_remove(p);
        let x = kept.swap_remove(p);
        to.push(x);
        self.free_index.set(n as usize, SLOT_NOT_FREE);
        if p < self.nums.len() {
            let m = self.nums[p];
            self.free_index.set(m as usize, p as u32);
        }
        proof {
            let last = k0.len() - 1;
            assert(r0.free_index@[n as int] == p && r0.free_index@[r0.nums@[last] as int] == last);
            assert forall|q: int| 0 <= q < kept@.len() implies (#[trigger] self.nums@[q])
                < self.free_index@.len() && B::slot(&kept@[q].slot).range
                == self.homes@[self.nums@[q] as int] && self.free_index@[self.nums@[q] as int]
                == q by {
                let from = if q == p {
                    last
                } else {
                    q
                };
                assert(self.nums@[q] == r0.nums@[from] && kept@[q] == k0[from]);
                assert(r0.free_index@[r0.nums@[from] as int] == from);
            }
            assert forall|m: int|
                0 <= m < self.free_index@.len() && #[trigger] self.free_index@[m]
                    != SLOT_NOT_FREE implies self.free_index@[m] < kept@.len()
                && self.nums@[self.free_index@[m] as int] == m by {
                if p < last && m == r0.nums@[last] {
                    assert(self.nums@[p as int] == m);
                } else {
                    assert(self.free_index@[m] == r0.free_index@[m]);
                    assert(r0.nums@[r0.free_index@[m] as int] == m);
                    assert(r0.free_index@[m] != p && r0.free_index@[m] != last);
                }
            }
        }
    }

    /// **Records that slot `n` is at the end of the free list** `kept`, where it already is.
    /// `false`: the slot there is another one, or slot `n` already has an index.
    pub(super) fn put<B: Backend>(&mut self, n: u32, kept: &[TrackedHostCacheSlot<B>]) -> (ok: bool)
        requires
            old(self).nums@.len() < kept@.len() && row_right::<B>(
                *old(self),
                kept@.take(old(self).nums@.len() as int),
            ),
        ensures
            final(self).homes@ == old(self).homes@ && final(self).last_fill@ == old(
                self,
            ).last_fill@,
            ok ==> final(self).nums@.len() == old(self).nums@.len() + 1 && row_right::<B>(
                *final(self),
                kept@.take(final(self).nums@.len() as int),
            ),
            !ok ==> *final(self) == *old(self),
    {
        proof {
            reveal(row_right);
        }
        let ghost (r0, k0) = (*self, kept@.take(self.nums@.len() as int));
        let p = self.nums.len();
        let i = n as usize;
        if p >= SLOT_NOT_FREE as usize || i >= self.homes.len() || self.free_index[i]
            != SLOT_NOT_FREE || !B::slot_range(&kept[p].slot).same(&self.homes[i]) {
            return false;
        }
        self.nums.push(n);
        self.free_index.set(i, p as u32);
        proof {
            let k1 = kept@.take(self.nums@.len() as int);
            assert(k1 =~= k0.push(kept@[p as int]));
            assert forall|q: int| 0 <= q < k1.len() implies (#[trigger] self.nums@[q])
                < self.free_index@.len() && B::slot(&k1[q].slot).range
                == self.homes@[self.nums@[q] as int] && self.free_index@[self.nums@[q] as int]
                == q by {
                if q < p {
                    assert(self.nums@[q] == r0.nums@[q] && k1[q] == k0[q]);
                    assert(r0.free_index@[r0.nums@[q] as int] == q);
                }
            }
            assert forall|m: int|
                0 <= m < self.free_index@.len() && #[trigger] self.free_index@[m]
                    != SLOT_NOT_FREE implies self.free_index@[m] < k1.len()
                && self.nums@[self.free_index@[m] as int] == m by {
                if m != n {
                    assert(self.free_index@[m] == r0.free_index@[m]);
                    assert(r0.nums@[r0.free_index@[m] as int] == m);
                }
            }
        }
        true
    }
}

/// **What a copy submitted as record `k` establishes about the slots that it restored**: each has
/// what the record named by the caller left there, and no record has filled it since
/// (`restored_from_slot`).
#[verifier::opaque]
pub open spec fn restored_from_named_slots<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    k: int,
    plan: int,
    named_slots: Seq<HostCacheSlot>,
) -> bool {
    forall|i: int, n: int|
        0 <= i < named_slots.len() && (#[trigger] named_slots[i]).last_fill is Some
            && #[trigger] const_len(
            p.opened.1.raw.plans@[plan].frame,
            named_slots[i].buffer as int,
            n,
        ) ==> restored_from_slot(
            p,
            (named_slots[i].last_fill->Some_0.0 as int, k),
            (
                BufferId(named_slots[i].buffer as nat),
                BufferId(named_slots[i].last_fill->Some_0.1 as nat),
            ),
            n as nat,
        )
}

/// What `restored_from_named_slots` says about one slot, for a proof outside the path.
pub proof fn lemma_restored_from_named_slot<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    k: int,
    plan: int,
    named_slots: Seq<HostCacheSlot>,
    i: int,
    n: int,
)
    requires
        restored_from_named_slots(p, k, plan, named_slots),
        0 <= i < named_slots.len() && named_slots[i].last_fill is Some && const_len(
            p.opened.1.raw.plans@[plan].frame,
            named_slots[i].buffer as int,
            n,
        ),
    ensures
        restored_from_slot(
            p,
            (named_slots[i].last_fill->Some_0.0 as int, k),
            (
                BufferId(named_slots[i].buffer as nat),
                BufferId(named_slots[i].last_fill->Some_0.1 as nat),
            ),
            n as nat,
        ),
{
    reveal(restored_from_named_slots);
}

} // verus!
