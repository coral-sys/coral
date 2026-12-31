//! **Allocates the host cache slots from the arena** (`make_host_cache_slots`). They come after the
//! steps' own slots and from the same arena, since a handle gives no memory once it is frozen. They
//! are the third list of each GPU's slots, in the order that [`HostCacheSlotOrder`] gives. Each is
//! new: no copy has filled it and none has read it.
//!
//! What `memory::slots_made` states about the steps' own slots stays true, and its statement about
//! ranges includes the host cache slots: each is apart from every other slot, was given by the
//! arena, and is a home on a host.
#[cfg(verus_keep_ghost)]
use super::ended::{closed_or_fault, lemma_arena_closed};
use super::host_cache_slot_order::HostCacheSlotOrder;
#[cfg(verus_keep_ghost)]
use super::host_cache_slot_order::repeated;
use super::memory::NoMemory;
#[cfg(verus_keep_ghost)]
use super::memory::{
    arena_later, handle_gave_memory, handles_gave_memory, lemma_more_same, lemma_more_trans,
    lemma_new_slot_stays, lemma_one_apart, lemma_one_ranged, slot_is_new, no_host_cache_slot,
    ranged, slot_place, slots_made,
};
use super::refusal::PathRefused;
#[cfg(verus_keep_ghost)]
use super::sizes::needs_count;
use super::sizes::SlotNeed;
use crate::session::homes::{AllocationRangeKind, AllocationRange};
#[cfg(verus_keep_ghost)]
use crate::session::made_homes::{ranges_given_by_handles, lemma_homes_in_kept, lemma_host_home};
use coral_runtime_runner::runner::record::{TrackedHostCacheSlot, TransferSlots};
use coral_plan_ir::data::DeploymentData;
use coral_runtime_plugin::plugin::arena::StartupArena;
use coral_runtime_plugin::plugin::backend::{Backend, DevRange};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`
#[cfg(verus_keep_ghost)]
use {
    crate::session::homes::opened::host_row,
    crate::session::path::groups::{
        free_ranges, free_slot_count, host_entry, is_entry, slot_ranges,
    },
    coral_runtime_plugin::plugin::arena::{all_apart, apart_from, same_devs},
    coral_runtime_plugin::plugin::backend::same_handle,
    coral_spec::execution::memory::DeviceId,
};

verus! {

/// Host cache slot `x` of handle `d` is new. It belongs to that handle, has `len` bytes and lies on
/// the GPU's home host. No copy has filled or read it, it holds nothing, and it is not a
/// slot for one copy only.
#[verifier::opaque]
pub(in crate::session::path) open spec fn host_cache_slot_is_new<B: Backend>(
    devs: Seq<B>,
    d: int,
    x: TrackedHostCacheSlot<B>,
    len: u64,
) -> bool {
    let (v, h) = (B::slot(&x.slot), devs[d].view());
    &&& x.filled@ is None && x.sent@ is None && v.holds is None
    &&& v.on == (h.sid, h.device, h.number) && v.device == h.device && v.range.device() == h.host
        && v.range.len() == len && v.bytes.len() == len && !v.one_copy
}

/// **The host cache slots are made**: the steps' own lists are unchanged, and GPU `d` has the slots
/// `lens[d]`, in that order.
#[verifier::opaque]
pub(super) open spec fn host_cache_slots_made<B: Backend>(
    devs: Seq<B>,
    was: Seq<TransferSlots<B>>,
    free: Seq<TransferSlots<B>>,
    lens: IMap<int, Seq<(usize, u64)>>,
) -> bool {
    &&& free.len() == was.len() && devs.len() == was.len()
    &&& forall|d: int|
        0 <= d < free.len() ==> (#[trigger] free[d]).stage@ == was[d].stage@ && free[d].reads@
            == was[d].reads@ && free[d].kept@.len() == lens[d].len()
    &&& forall|d: int, j: int|
        0 <= d < free.len() && 0 <= j < free[d].kept@.len() ==> host_cache_slot_is_new::<B>(
            devs,
            d,
            #[trigger] free[d].kept@[j],
            lens[d][j].1,
        )
}

/// **Each GPU has the host cache slots that the order gives**, each new and as long as its piece.
#[verifier::opaque]
pub(in crate::session::path) open spec fn kept_right<B: Backend>(
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
    o: HostCacheSlotOrder,
) -> bool {
    &&& free.len() == devs.len() && forall|d: int|
        0 <= d < free.len() ==> (#[trigger] free[d]).kept@.len() == o.pieces_before_kind(
            d,
            o.kinds(),
        ).len()
    &&& forall|d: int, j: int|
        0 <= d < free.len() && 0 <= j < free[d].kept@.len() ==> host_cache_slot_is_new::<B>(
            devs,
            d,
            #[trigger] free[d].kept@[j],
            o.pieces_before_kind(d, o.kinds())[j].1,
        )
}

/// What is known about one host cache slot that the arena has just given.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost, read only by proofs"))]
ghost struct HostCacheSlotAllocation<B: Backend> {
    /// The handles before and after.
    devs: (Seq<B>, Seq<B>),
    /// The slots before and after.
    free: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    /// The ranges that were given before.
    given: Seq<DevRange>,
    /// The homes before, and the index of the first home of each kind of the steps' slots.
    at: (Seq<AllocationRange>, Seq<usize>),
    /// What the steps' slots are needed for.
    needs: Seq<SlotNeed>,
    /// The device, the slot and its home.
    new: (int, TrackedHostCacheSlot<B>, AllocationRange),
}

impl<B: Backend> HostCacheSlotAllocation<B> {
    #[verifier::opaque]
    spec fn right(self, raw: DeploymentData) -> bool {
        let (e, x, h) = self.new;
        let r = B::slot(&x.slot).range;
        &&& handles_gave_memory(self.devs.0, self.devs.1) && self.free.0.len() == self.devs.0.len()
            && 0 <= e < self.devs.0.len()
        &&& self.free.1 == self.free.0.update(e, self.free.1[e]) && self.free.1[e].stage@
            == self.free.0[e].stage@ && self.free.1[e].reads@ == self.free.0[e].reads@
        &&& self.free.1[e].kept@ == self.free.0[e].kept@.push(x)
        &&& r.len() > 0 && apart_from(self.given, r) && host_row(raw, h.device) && h.kind
            == AllocationRangeKind::Slot
        &&& r.device() == DeviceId(h.device as nat) && r.base() == h.first && r.len() == h.size
    }
}

/// Inserting a range into the first of two joined lists, or adding one at the end of the second,
/// inserts it into the joined list.
proof fn lemma_insert_in_sum(a: Seq<DevRange>, b: Seq<DevRange>, k: int, r: DevRange)
    requires
        0 <= k <= a.len(),
    ensures
        a.insert(k, r) + b == (a + b).insert(k, r),
        a + b.push(r) == (a + b).insert((a.len() + b.len()) as int, r),
{
    assert(a.insert(k, r) + b =~= (a + b).insert(k, r));
    assert(a + b.push(r) =~= (a + b).insert((a.len() + b.len()) as int, r));
}

/// The list of the ranges of all slots gets one more range, at some index, when device `e` gets
/// host cache slot `x`.
proof fn lemma_kept_in<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    e: int,
    y: TransferSlots<B>,
    x: TrackedHostCacheSlot<B>,
) -> (k: int)
    requires
        0 <= e < sl.len() && y.stage@ == sl[e].stage@ && y.reads@ == sl[e].reads@ && y.kept@
            == sl[e].kept@.push(x),
    ensures
        0 <= k <= free_ranges(sl).len() && free_ranges(sl.update(e, y)) == free_ranges(sl).insert(
            k,
            B::slot(&x.slot).range,
        ),
    decreases sl.len(),
{
    let (r, less, up) = (B::slot(&x.slot).range, sl.drop_last(), sl.update(e, y));
    let (a, b) = (free_ranges(less), slot_ranges(sl.last()));
    if e == sl.len() - 1 {
        assert(up.drop_last() =~= less && up.last() == y);
        assert(slot_ranges(y) =~= b.push(r));
        lemma_insert_in_sum(a, b, 0, r);
        (a.len() + b.len()) as int
    } else {
        let k = lemma_kept_in(less, e, y, x);
        assert(up.drop_last() =~= less.update(e, y) && up.last() == sl.last());
        lemma_insert_in_sum(a, b, k, r);
        k
    }
}

/// **One more host cache slot leaves `slots_made` true for the steps' slots**, and it is apart from
/// them.
proof fn lemma_host_cache_slot_added<B: Backend>(raw: DeploymentData, x: HostCacheSlotAllocation<B>)
    requires
        x.right(raw) && slots_made(raw, x.devs.0, x.free.0, x.given, x.at, x.needs),
    ensures
        slots_made(
            raw,
            x.devs.1,
            x.free.1,
            x.given.push(B::slot(&x.new.1.slot).range),
            (x.at.0.push(x.new.2), x.at.1),
            x.needs,
        ),
{
    let (e, s, h) = x.new;
    let (needs, r) = (x.needs, B::slot(&s.slot).range);
    let (list, given) = (x.at.0.push(h), x.given.push(r));
    let (sl, now) = x.free;
    reveal(HostCacheSlotAllocation::right);
    lemma_host_cache_slot_added_ranges(raw, x);
    reveal(slots_made);
    assert(x.devs.1.len() == x.devs.0.len()) by {
        reveal(handles_gave_memory);
    }
    assert forall|c: int, m: int|
        0 <= c < needs.len() && 0 <= m < needs[c].count implies #[trigger] slot_place(
        (list, x.at.1),
        needs,
        c,
        m,
    ) by {
        assert(slot_place(x.at, needs, c, m));
    }
    assert forall|d: int, j: int| 0 <= d < now.len() && 0 <= j < now[d].stage@.len() implies (
    #[trigger] now[d].stage@[j]).last@ is None && slot_is_new::<B>(
        x.devs.1,
        d,
        now[d].stage@[j].slot,
        false,
        needs,
    ) by {
        assert(now[d].stage@[j] == sl[d].stage@[j]);
        lemma_new_slot_stays::<B>(x.devs, d, sl[d].stage@[j].slot, false, needs, needs);
    }
    assert forall|d: int, j: int| 0 <= d < now.len() && 0 <= j < now[d].reads@.len() implies (
    #[trigger] now[d].reads@[j]).last@ is None && slot_is_new::<B>(
        x.devs.1,
        d,
        now[d].reads@[j].slot,
        true,
        needs,
    ) by {
        assert(now[d].reads@[j] == sl[d].reads@[j]);
        lemma_new_slot_stays::<B>(x.devs, d, sl[d].reads@[j].slot, true, needs, needs);
    }
    assert forall|k: int| 0 <= k < free_ranges(now).len() implies given.contains(
        #[trigger] free_ranges(now)[k],
    ) && free_ranges(now)[k].len() > 0 && exists|l: int| #[trigger]
        host_entry(raw, list, l) && is_entry(list, free_ranges(now)[k], l) by {
        assert(ranged(raw, list, given, free_ranges(now)[k]));
        reveal(ranged);
    }
    assert forall|d: int, len: int, back: bool|
        0 <= d < x.devs.1.len() implies #[trigger] free_slot_count(now[d], len, back)
        == needs_count(needs, x.devs.1[d].view().device.0 as u64, len, back) by {
        reveal(handles_gave_memory);
        assert(handle_gave_memory(x.devs.0[d].view(), x.devs.1[d].view()));
        assert(free_slot_count(sl[d], len, back) == needs_count(
            needs,
            x.devs.0[d].view().device.0 as u64,
            len,
            back,
        ));
        assert(free_slot_count(now[d], len, back) == free_slot_count(sl[d], len, back));
    }
}

/// The part of `lemma_host_cache_slot_added` about the ranges.
proof fn lemma_host_cache_slot_added_ranges<B: Backend>(
    raw: DeploymentData,
    x: HostCacheSlotAllocation<B>,
)
    requires
        x.right(raw) && slots_made(raw, x.devs.0, x.free.0, x.given, x.at, x.needs),
    ensures
        all_apart(free_ranges(x.free.1)),
        forall|k: int|
            0 <= k < free_ranges(x.free.1).len() ==> ranged(
                raw,
                x.at.0.push(x.new.2),
                x.given.push(B::slot(&x.new.1.slot).range),
                #[trigger] free_ranges(x.free.1)[k],
            ),
{
    let (e, s, h) = x.new;
    let (old, r) = (free_ranges(x.free.0), B::slot(&s.slot).range);
    reveal(HostCacheSlotAllocation::right);
    assert(forall|k: int| 0 <= k < old.len() ==> ranged(raw, x.at.0, x.given, #[trigger] old[k]))
        by {
        reveal(slots_made);
        reveal(ranged);
    }
    assert(all_apart(old)) by {
        reveal(slots_made);
    }
    let k0 = lemma_kept_in::<B>(x.free.0, e, x.free.1[e], s);
    lemma_one_apart(old, k0, r, x.given, (raw, x.at.0));
    assert(seq![h][0] == h);
    lemma_one_ranged(old, k0, r, x.given, (raw, x.at.0), h);
    assert(free_ranges(x.free.1) == old.insert(k0, r));
}

/// `host_cache_slots_made` still holds after device `new.0` got one more new slot, while the
/// handles gave more memory.
proof fn lemma_host_cache_slot_listed<B: Backend>(
    devs: (Seq<B>, Seq<B>),
    was: Seq<TransferSlots<B>>,
    free: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    lens: (IMap<int, Seq<(usize, u64)>>, IMap<int, Seq<(usize, u64)>>),
    new: (int, TrackedHostCacheSlot<B>, (usize, u64)),
)
    requires
        host_cache_slots_made(devs.0, was, free.0, lens.0) && handles_gave_memory(devs.0, devs.1)
            && 0 <= new.0 < was.len(),
        free.1 == free.0.update(new.0, free.1[new.0]) && free.1[new.0].stage@
            == free.0[new.0].stage@ && free.1[new.0].reads@ == free.0[new.0].reads@,
        free.1[new.0].kept@ == free.0[new.0].kept@.push(new.1) && host_cache_slot_is_new::<B>(
            devs.0,
            new.0,
            new.1,
            new.2.1,
        ),
        lens.1 == lens.0.insert(new.0, lens.0[new.0].push(new.2)),
    ensures
        host_cache_slots_made(devs.1, was, free.1, lens.1),
{
    reveal(host_cache_slots_made);
    reveal(handles_gave_memory);
    assert forall|d: int, j: int|
        0 <= d < free.1.len() && 0 <= j < free.1[d].kept@.len() implies host_cache_slot_is_new::<B>(
        devs.1,
        d,
        #[trigger] free.1[d].kept@[j],
        lens.1[d][j].1,
    ) by {
        assert(handle_gave_memory(devs.0[d].view(), devs.1[d].view()));
        reveal(host_cache_slot_is_new);
        if d != new.0 || j < free.0[d].kept@.len() {
            assert(free.1[d].kept@[j] == free.0[d].kept@[j]);
            assert(host_cache_slot_is_new::<B>(devs.0, d, free.0[d].kept@[j], lens.0[d][j].1));
        }
    }
}

/// Each GPU's index in the device table with that of its home host, which is the handle's
/// own and one that the handle may use.
#[verifier::opaque]
pub(super) open spec fn rows_home<B: Backend>(
    raw: DeploymentData,
    devs: Seq<B>,
    gpus_with_hosts: Seq<(u64, u64)>,
) -> bool {
    gpus_with_hosts.len() == devs.len() && forall|e: int|
        0 <= e < gpus_with_hosts.len() ==> {
            let v = (#[trigger] devs[e]).view();
            v.host == DeviceId(gpus_with_hosts[e].1 as nat) && v.hosts.contains(v.host) && host_row(
                raw,
                gpus_with_hosts[e].1,
            )
        }
}

/// `rows_home` still holds after the handles gave more memory.
proof fn lemma_rows_home<B: Backend>(
    raw: DeploymentData,
    a: Seq<B>,
    b: Seq<B>,
    gpus_with_hosts: Seq<(u64, u64)>,
)
    requires
        rows_home(raw, a, gpus_with_hosts) && handles_gave_memory(a, b),
    ensures
        rows_home(raw, b, gpus_with_hosts),
{
    reveal(rows_home);
    reveal(handles_gave_memory);
    assert forall|e: int| 0 <= e < gpus_with_hosts.len() implies {
        let v = (#[trigger] b[e]).view();
        v.host == DeviceId(gpus_with_hosts[e].1 as nat) && v.hosts.contains(v.host) && host_row(
            raw,
            gpus_with_hosts[e].1,
        )
    } by {
        assert(handle_gave_memory(a[e].view(), b[e].view()));
    }
}

/// All memory allocated so far: the arena, the homes, and the slots of each GPU.
pub(super) struct HostCacheMemory<B: Backend> {
    pub(super) arena: StartupArena<B>,
    pub(super) list: Vec<AllocationRange>,
    pub(super) free: Vec<TransferSlots<B>>,
}

/// What there was before the host cache slots: the arena, the steps' slots, the index of the first
/// home of each kind of them, and what they are needed for.
pub(super) type StepsMade<B> = (StartupArena<B>, Seq<TransferSlots<B>>, Seq<usize>, Seq<SlotNeed>);

/// **The memory is right**: what the steps have is unchanged, and the host cache slots made so far
/// are `lens`.
#[verifier::opaque]
pub(super) open spec fn host_cache_memory_right<B: Backend>(
    raw: DeploymentData,
    m: HostCacheMemory<B>,
    was: StepsMade<B>,
    lens: IMap<int, Seq<(usize, u64)>>,
) -> bool {
    let devs = m.arena.devs();
    &&& arena_later(was.0, m.arena) && ranges_given_by_handles(raw, devs, m.list@) && slots_made(
        raw,
        devs,
        m.free@,
        m.arena.given(),
        (m.list@, was.2),
        was.3,
    )
    &&& host_cache_slots_made(devs, was.1, m.free@, lens) && forall|e: int|
        0 <= e < devs.len() ==> (#[trigger] devs[e]).view().sid == m.arena.sid()
}

/// Allocates one host cache slot of `x.1` bytes on GPU `e`.
fn allocate_host_cache_slot<B: Backend>(
    d: &DeploymentData,
    m: HostCacheMemory<B>,
    gpus_with_hosts: &[(u64, u64)],
    e: usize,
    x: (usize, u64),
    Ghost(was): Ghost<StepsMade<B>>,
    Ghost(lens): Ghost<IMap<int, Seq<(usize, u64)>>>,
) -> (r: Result<HostCacheMemory<B>, NoMemory>)
    requires
        host_cache_memory_right(*d, m, was, lens) && rows_home(*d, m.arena.devs(), gpus_with_hosts@)
            && e < gpus_with_hosts@.len(),
    ensures
        r matches Err(x) ==> closed_or_fault(was.0.devs(), x.1),
        r matches Ok(n) ==> host_cache_memory_right(
            *d,
            n,
            was,
            lens.insert(e as int, lens[e as int].push(x)),
        ) && rows_home(*d, n.arena.devs(), gpus_with_hosts@) && m.list@.is_prefix_of(n.list@),
{
    let HostCacheMemory { arena, list, free } = m;
    let (mut list, mut free) = (list, free);
    let ghost (g, homes_was, free_was) = (arena, list@, free@);
    proof {
        reveal(host_cache_memory_right);
        reveal(rows_home);
        reveal(host_cache_slots_made);
    }
    let (next, slot) = match arena.slot(e, gpus_with_hosts[e].1, x.1, false) {
        Ok(y) => y,
        Err(x) => {
            proof {
                lemma_arena_closed(was.0.devs(), g.devs(), x);
            }
            return Err((PathRefused::Memory(x.0), x.1));
        },
    };
    let at = B::slot_range(&slot);
    let h = AllocationRange {
        device: at.device_id(),
        first: at.base_addr(),
        size: at.length(),
        kind: AllocationRangeKind::Slot,
    };
    let kept = TrackedHostCacheSlot { slot, filled: Tracked(None), sent: Tracked(None) };
    let ghost s = kept;
    let mut mine = free.remove(e);
    mine.kept.push(kept);
    free.insert(e, mine);
    list.push(h);
    proof {
        assert(free@ =~= free_was.update(e as int, mine));
        assert(x.1 > 0);
        assert(handles_gave_memory(g.devs(), next.devs())) by {
            reveal(handles_gave_memory);
            reveal(same_devs);
            reveal(same_handle);
        }
        lemma_more_trans(was.0.devs(), g.devs(), next.devs());
        lemma_homes_in_kept(*d, g.devs(), next.devs(), homes_was);
        assert(host_row(*d, h.device));
        lemma_host_home(*d, next.devs(), homes_was, h);
        let one = HostCacheSlotAllocation::<B> {
            devs: (g.devs(), next.devs()),
            free: (free_was, free@),
            given: g.given(),
            at: (homes_was, was.2),
            needs: was.3,
            new: (e as int, s, h),
        };
        assert(one.right(*d)) by {
            reveal(HostCacheSlotAllocation::right);
        }
        lemma_host_cache_slot_added(*d, one);
        assert(host_cache_slot_is_new::<B>(g.devs(), e as int, s, x.1)) by {
            reveal(host_cache_slot_is_new);
        }
        lemma_host_cache_slot_listed(
            (g.devs(), next.devs()),
            was.1,
            (free_was, free@),
            (lens, lens.insert(e as int, lens[e as int].push(x))),
            (e as int, s, x),
        );
        lemma_rows_home(*d, g.devs(), next.devs(), gpus_with_hosts@);
        assert forall|o: int| 0 <= o < next.devs().len() implies (
        #[trigger] next.devs()[o]).view().sid == next.sid() by {
            reveal(handles_gave_memory);
            assert(handle_gave_memory(g.devs()[o].view(), next.devs()[o].view()));
        }
    }
    Ok(HostCacheMemory { arena: next, list, free })
}

/// The slots of the first `k` kinds on GPU `d`, then those of `n` places of kind `k`, then the
/// first `c` pieces of the next place.
spec fn so_many(o: HostCacheSlotOrder, d: int, k: nat, n: nat, c: int) -> Seq<(usize, u64)> {
    o.pieces_before_kind(d, k) + repeated(o.spec_pieces(k as int, d), n) + o.spec_pieces(
        k as int,
        d,
    ).take(c)
}

/// **Allocates all host cache slots of GPU `e`.**
fn make_host_cache_slots_of_gpu<B: Backend>(
    d: &DeploymentData,
    m: HostCacheMemory<B>,
    gpus_with_hosts: &[(u64, u64)],
    o: &HostCacheSlotOrder,
    e: usize,
    Ghost(was): Ghost<StepsMade<B>>,
    Ghost(lens): Ghost<IMap<int, Seq<(usize, u64)>>>,
) -> (r: Result<HostCacheMemory<B>, NoMemory>)
    requires
        host_cache_memory_right(*d, m, was, lens) && rows_home(*d, m.arena.devs(), gpus_with_hosts@)
            && e < gpus_with_hosts@.len() && o.has_gpu(e as int) && lens.dom().contains(e as int)
            && lens[e as int].len() == 0,
    ensures
        r matches Err(x) ==> closed_or_fault(was.0.devs(), x.1),
        r matches Ok(n) ==> host_cache_memory_right(
            *d,
            n,
            was,
            lens.insert(e as int, o.pieces_before_kind(e as int, o.kinds())),
        ) && rows_home(*d, n.arena.devs(), gpus_with_hosts@) && m.list@.is_prefix_of(n.list@),
{
    let ghost first = m.list@;
    let mut m = m;
    let mut k: usize = 0;
    proof {
        assert(lens[e as int] =~= o.pieces_before_kind(e as int, 0));
        assert(lens =~= lens.insert(e as int, o.pieces_before_kind(e as int, 0)));
    }
    let kinds = o.count_kinds();
    while k < kinds
        invariant
            kinds == o.kinds() && k <= kinds && e < gpus_with_hosts@.len() && o.has_gpu(e as int)
                && first.is_prefix_of(m.list@),
            host_cache_memory_right(
                *d,
                m,
                was,
                lens.insert(e as int, o.pieces_before_kind(e as int, k as nat)),
            ) && rows_home(*d, m.arena.devs(), gpus_with_hosts@),
        decreases kinds - k,
    {
        let mine = o.pieces_on_gpu(k, e);
        let places = o.place_count(k);
        let ghost p = mine@;
        let mut n: u32 = 0;
        proof {
            assert(so_many(*o, e as int, k as nat, 0, 0) =~= o.pieces_before_kind(
                e as int,
                k as nat,
            ));
        }
        while n < places
            invariant
                kinds == o.kinds() && k < kinds && places == o.spec_place_count(k as int) && e
                    < gpus_with_hosts@.len() && o.has_gpu(e as int) && first.is_prefix_of(m.list@)
                    && n <= places && mine@ == p && p == o.spec_pieces(k as int, e as int),
                host_cache_memory_right(
                    *d,
                    m,
                    was,
                    lens.insert(e as int, so_many(*o, e as int, k as nat, n as nat, 0)),
                ) && rows_home(*d, m.arena.devs(), gpus_with_hosts@),
            decreases places - n,
        {
            let mut c: usize = 0;
            while c < mine.len()
                invariant
                    kinds == o.kinds() && k < kinds && places == o.spec_place_count(k as int) && e
                        < gpus_with_hosts@.len() && first.is_prefix_of(m.list@) && c <= mine@.len()
                        && mine@ == p && p == o.spec_pieces(k as int, e as int),
                    host_cache_memory_right(
                        *d,
                        m,
                        was,
                        lens.insert(e as int, so_many(*o, e as int, k as nat, n as nat, c as int)),
                    ) && rows_home(*d, m.arena.devs(), gpus_with_hosts@),
                decreases mine@.len() - c,
            {
                let ghost now = lens.insert(
                    e as int,
                    so_many(*o, e as int, k as nat, n as nat, c as int),
                );
                m =
                allocate_host_cache_slot::<B>(
                    d,
                    m,
                    gpus_with_hosts,
                    e,
                    mine[c],
                    Ghost(was),
                    Ghost(now),
                )?;
                proof {
                    assert(p.take(c + 1) =~= p.take(c as int).push(p[c as int]));
                    assert(so_many(*o, e as int, k as nat, n as nat, c + 1) =~= so_many(
                        *o,
                        e as int,
                        k as nat,
                        n as nat,
                        c as int,
                    ).push(p[c as int]));
                    assert(now.insert(e as int, now[e as int].push(p[c as int])) =~= lens.insert(
                        e as int,
                        so_many(*o, e as int, k as nat, n as nat, c + 1),
                    ));
                }
                c += 1;
            }
            proof {
                assert(p.take(c as int) =~= p);
                assert(so_many(*o, e as int, k as nat, n as nat, c as int) =~= so_many(
                    *o,
                    e as int,
                    k as nat,
                    (n + 1) as nat,
                    0,
                ));
            }
            n += 1;
        }
        proof {
            assert(so_many(*o, e as int, k as nat, n as nat, 0) =~= o.pieces_before_kind(
                e as int,
                (k + 1) as nat,
            ));
        }
        k += 1;
    }
    Ok(m)
}

/// **Allocates the host cache slots of every GPU**, after the steps' own
/// (`host_cache_memory_right`), each at the index that `o` gives. `was`: what there was before.
///
/// # Errors
///
/// The arena's own refusal. The devices are closed then.
pub(super) fn make_host_cache_slots<B: Backend>(
    d: &DeploymentData,
    m: HostCacheMemory<B>,
    gpus_with_hosts: &[(u64, u64)],
    o: &HostCacheSlotOrder,
    Ghost(was): Ghost<StepsMade<B>>,
) -> (r: Result<HostCacheMemory<B>, NoMemory>)
    requires
        arena_later(was.0, m.arena) && ranges_given_by_handles(*d, m.arena.devs(), m.list@)
            && slots_made(*d, m.arena.devs(), m.free@, m.arena.given(), (m.list@, was.2), was.3),
        was.1 == m.free@ && rows_home(*d, m.arena.devs(), gpus_with_hosts@) && forall|e: int|
            0 <= e < m.arena.devs().len() ==> (#[trigger] m.arena.devs()[e]).view().sid
                == m.arena.sid(),
        no_host_cache_slot(m.free@),
        forall|e: int| 0 <= e < gpus_with_hosts@.len() ==> #[trigger] o.has_gpu(e),
    ensures
        r matches Err(x) ==> closed_or_fault(was.0.devs(), x.1),
        r matches Ok(n) ==> host_cache_memory_right(
            *d,
            n,
            was,
            IMap::new(
                |e: int| 0 <= e < gpus_with_hosts@.len(),
                |e: int| o.pieces_before_kind(e, o.kinds()),
            ),
        ) && kept_right(n.arena.devs(), n.free@, *o) && m.list@.is_prefix_of(n.list@),
{
    let ghost first = m.list@;
    let ghost lens = |n: int|
        IMap::new(
            |e: int| 0 <= e < gpus_with_hosts@.len(),
            |e: int|
                if e < n {
                    o.pieces_before_kind(e, o.kinds())
                } else {
                    Seq::<(usize, u64)>::empty()
                },
        );
    let mut m = m;
    let mut e: usize = 0;
    proof {
        assert(gpus_with_hosts@.len() == m.free@.len() && m.free@.len() == m.arena.devs().len())
            by {
            reveal(rows_home);
            reveal(slots_made);
        }
        assert(host_cache_slots_made(m.arena.devs(), was.1, m.free@, lens(0))) by {
            reveal(no_host_cache_slot);
            reveal(host_cache_slots_made);
        }
        reveal(host_cache_memory_right);
    }
    while e < gpus_with_hosts.len()
        invariant
            e <= gpus_with_hosts@.len() && first.is_prefix_of(m.list@) && rows_home(
                *d,
                m.arena.devs(),
                gpus_with_hosts@,
            ) && host_cache_memory_right(*d, m, was, lens(e as int)),
            forall|i: int| 0 <= i < gpus_with_hosts@.len() ==> #[trigger] o.has_gpu(i),
            lens == |n: int|
                IMap::new(
                    |e: int| 0 <= e < gpus_with_hosts@.len(),
                    |e: int|
                        if e < n {
                            o.pieces_before_kind(e, o.kinds())
                        } else {
                            Seq::<(usize, u64)>::empty()
                        },
                ),
        decreases gpus_with_hosts@.len() - e,
    {
        assert(o.has_gpu(e as int));
        m =
        make_host_cache_slots_of_gpu::<B>(
            d,
            m,
            gpus_with_hosts,
            o,
            e,
            Ghost(was),
            Ghost(lens(e as int)),
        )?;
        proof {
            assert(lens(e as int).insert(e as int, o.pieces_before_kind(e as int, o.kinds()))
                =~= lens(e + 1));
        }
        e += 1;
    }
    proof {
        assert(m.free@.len() == gpus_with_hosts@.len()) by {
            reveal(host_cache_memory_right);
            reveal(host_cache_slots_made);
            reveal(rows_home);
        }
        assert(lens(e as int) =~= IMap::new(
            |e: int| 0 <= e < gpus_with_hosts@.len(),
            |e: int| o.pieces_before_kind(e, o.kinds()),
        ));
        lemma_kept_right(*d, m, was, *o);
    }
    Ok(m)
}

/// The slots that the loops made are those of the order.
pub(super) proof fn lemma_kept_right<B: Backend>(
    raw: DeploymentData,
    m: HostCacheMemory<B>,
    was: StepsMade<B>,
    o: HostCacheSlotOrder,
)
    requires
        host_cache_memory_right(
            raw,
            m,
            was,
            IMap::new(|e: int| 0 <= e < m.free@.len(), |e: int| o.pieces_before_kind(e, o.kinds())),
        ),
    ensures
        kept_right(m.arena.devs(), m.free@, o),
{
    reveal(host_cache_memory_right);
    reveal(host_cache_slots_made);
    let lens = IMap::new(
        |e: int| 0 <= e < m.free@.len(),
        |e: int| o.pieces_before_kind(e, o.kinds()),
    );
    assert forall|d: int, j: int|
        0 <= d < m.free@.len() && 0 <= j < m.free@[d].kept@.len() implies host_cache_slot_is_new::<
        B,
    >(
        m.arena.devs(),
        d,
        #[trigger] m.free@[d].kept@[j],
        o.pieces_before_kind(d, o.kinds())[j].1,
    ) by {
        assert(host_cache_slot_is_new::<B>(m.arena.devs(), d, m.free@[d].kept@[j], lens[d][j].1));
    }
    reveal(kept_right);
}

} // verus!
