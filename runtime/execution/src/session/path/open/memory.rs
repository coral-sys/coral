//! **All memory of a path, from one arena** ([`allocate_memory`]): first the homes on the GPUs in
//! the order in which they were asked for, then every slot, kind by kind. The arena owns the
//! handles until it freezes, and closes them if it refuses something.
use super::refusal::PathRefused;
#[cfg(verus_keep_ghost)]
use super::ended::{closed_or_fault, lemma_arena_closed};
#[cfg(verus_keep_ghost)]
use super::sizes::{needs_count, one_copy_right};
use super::sizes::SlotNeed;
use crate::session::homes::{AllocationRangeKind, AllocationRange};
use crate::session::made_homes::allocate_device_range;
use crate::session::path::place::{alike, AllocationRangeRequest};
use coral_runtime_runner::runner::record::{Outbox, TransferSlots, StagingSlot};
use coral_plan_ir::data::DeploymentData;
use coral_runtime_plugin::plugin::arena::{ArenaRefused, StartupArena};
use coral_runtime_plugin::plugin::backend::{Backend, DevRange, FaultAt};
use coral_runtime_plugin::plugin::close::Closed;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{same_handle, HandleView};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::SessionId;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    crate::session::homes::opened::host_row,
    crate::session::made_homes::{
        ranges_given_by_handles, lemma_homes_in_kept, lemma_host_home, lemma_no_homes,
    },
    crate::session::path::groups::{
        free_ranges, free_slot_count, host_entry, is_entry, slot_ranges,
    },
    crate::session::path::take::of_kind,
    coral_runtime_plugin::plugin::arena::{all_apart, apart_from, offsets_apart, same_devs},
};

verus! {

// ---------------------------------------------------------------- What the arena gave
/// The handles `b` are the handles `a` after they gave more memory. Nothing else that a session
/// reads of a handle changed.
#[verifier::opaque]
pub(super) open spec fn handles_gave_memory<B: Backend>(a: Seq<B>, b: Seq<B>) -> bool {
    a.len() == b.len() && forall|e: int|
        0 <= e < a.len() ==> handle_gave_memory((#[trigger] a[e]).view(), (#[trigger] b[e]).view())
}

/// `handles_gave_memory` for one handle.
pub(super) open spec fn handle_gave_memory(v: HandleView, w: HandleView) -> bool {
    &&& w.device == v.device && w.host == v.host && w.hosts == v.hosts && w.sid == v.sid
        && w.deployment == v.deployment && w.programs == v.programs && w.number == v.number
    &&& w.joins == v.joins && w.captured == v.captured && w.graph_comms == v.graph_comms
        && w.retired == v.retired
    &&& v.given.is_prefix_of(w.given)
}

/// Slot `n` of kind `i` of `needs` is a home of the right device, length and kind in the list
/// `at.0`, at index `at.1[i] + n`: `at.1` has the index of the first home of each kind.
pub(super) open spec fn slot_place(
    at: (Seq<AllocationRange>, Seq<usize>),
    needs: Seq<SlotNeed>,
    i: int,
    n: int,
) -> bool {
    let (l, t) = (at.1[i] + n, needs[i].slot);
    &&& 0 <= l < at.0.len() && at.0[l].device == t.host && at.0[l].size == t.len
    &&& at.0[l].kind == if t.is_outbox {
        AllocationRangeKind::Outbox
    } else {
        AllocationRangeKind::Slot
    }
}

/// Slot `s` of handle `d` is new. It belongs to that handle, lies on a host that the handle
/// may use, and is one of the slots in `needs`. A slot that the GPU writes to (`read`, an outbox)
/// is not a slot for one copy only.
#[verifier::opaque]
pub(super) open spec fn slot_is_new<B: Backend>(
    devs: Seq<B>,
    d: int,
    s: B::Slot,
    read: bool,
    needs: Seq<SlotNeed>,
) -> bool {
    let (v, h) = (B::slot(&s), devs[d].view());
    &&& v.on == (h.sid, h.device, h.number) && v.device == h.device && v.bytes.len()
        == v.range.len()
    &&& h.hosts.contains(v.range.device()) && (read ==> !v.one_copy)
    &&& exists|i: int|
        0 <= i < needs.len() && {
            let t = (#[trigger] needs[i]).slot;
            DeviceId(t.gpu as nat) == h.device && t.is_outbox == read && t.len == v.range.len()
                && v.range.device() == DeviceId(t.host as nat)
        }
}

/// **The slots are made.** The homes of each kind follow one another in the list. Each slot is on
/// its GPU, unused, apart from every other slot, and one of the ranges that the arena gave. There
/// are as many slots of each length as `needs` asks for.
#[verifier::opaque]
pub(super) open spec fn slots_made<B: Backend>(
    raw: DeploymentData,
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
    given: Seq<DevRange>,
    at: (Seq<AllocationRange>, Seq<usize>),
    needs: Seq<SlotNeed>,
) -> bool {
    &&& free.len() == devs.len() && at.1.len() == needs.len()
    &&& forall|i: int, n: int|
        0 <= i < needs.len() && 0 <= n < needs[i].count ==> #[trigger] slot_place(at, needs, i, n)
    &&& forall|d: int, j: int|
        0 <= d < free.len() && 0 <= j < free[d].stage@.len() ==> (
        #[trigger] free[d].stage@[j]).last@ is None && slot_is_new::<B>(
            devs,
            d,
            free[d].stage@[j].slot,
            false,
            needs,
        )
    &&& forall|d: int, j: int|
        0 <= d < free.len() && 0 <= j < free[d].reads@.len() ==> (
        #[trigger] free[d].reads@[j]).last@ is None && slot_is_new::<B>(
            devs,
            d,
            free[d].reads@[j].slot,
            true,
            needs,
        )
    &&& all_apart(free_ranges(free)) && forall|i: int|
        0 <= i < free_ranges(free).len() ==> given.contains(#[trigger] free_ranges(free)[i])
            && free_ranges(free)[i].len() > 0 && exists|l: int| #[trigger]
            host_entry(raw, at.0, l) && is_entry(at.0, free_ranges(free)[i], l)
    &&& forall|d: int, n: int, back: bool|
        0 <= d < devs.len() ==> #[trigger] free_slot_count(free[d], n, back) == needs_count(
            needs,
            devs[d].view().device.0 as u64,
            n,
            back,
        )
}

/// `slots_made` still holds if the handles stay the same ones. It reads nothing of them that a
/// capture changes.
pub(super) proof fn lemma_slots_kept<B: Backend>(
    raw: DeploymentData,
    devs: (Seq<B>, Seq<B>),
    free: Seq<TransferSlots<B>>,
    given: Seq<DevRange>,
    at: (Seq<AllocationRange>, Seq<usize>),
    needs: Seq<SlotNeed>,
)
    requires
        slots_made(raw, devs.0, free, given, at, needs) && devs.1.len() == devs.0.len(),
        forall|e: int|
            #![trigger devs.1[e]]
            0 <= e < devs.0.len() ==> {
                let (v, w) = (devs.0[e].view(), devs.1[e].view());
                w.device == v.device && w.hosts == v.hosts && w.sid == v.sid && w.number == v.number
            },
    ensures
        slots_made(raw, devs.1, free, given, at, needs),
{
    reveal(slots_made);
    reveal(slot_is_new);
    assert forall|d: int, j: int| 0 <= d < free.len() && 0 <= j < free[d].stage@.len() implies (
    #[trigger] free[d].stage@[j]).last@ is None && slot_is_new::<B>(
        devs.1,
        d,
        free[d].stage@[j].slot,
        false,
        needs,
    ) by {
        assert(slot_is_new::<B>(devs.0, d, free[d].stage@[j].slot, false, needs));
        assert(devs.1[d].view().device == devs.0[d].view().device);
    }
    assert forall|d: int, j: int| 0 <= d < free.len() && 0 <= j < free[d].reads@.len() implies (
    #[trigger] free[d].reads@[j]).last@ is None && slot_is_new::<B>(
        devs.1,
        d,
        free[d].reads@[j].slot,
        true,
        needs,
    ) by {
        assert(slot_is_new::<B>(devs.0, d, free[d].reads@[j].slot, true, needs));
        assert(devs.1[d].view().device == devs.0[d].view().device);
    }
    assert forall|d: int, n: int, back: bool|
        0 <= d < devs.1.len() implies #[trigger] free_slot_count(free[d], n, back) == needs_count(
        needs,
        devs.1[d].view().device.0 as u64,
        n,
        back,
    ) by {
        assert(devs.1[d].view().device == devs.0[d].view().device);
    }
}

/// Every staging slot lies on the home host of its GPU, where the runner fills it.
#[verifier::opaque]
pub(super) open spec fn stages_home<B: Backend>(devs: Seq<B>, free: Seq<TransferSlots<B>>) -> bool {
    forall|d: int, j: int|
        0 <= d < free.len() && 0 <= j < free[d].stage@.len() ==> B::slot(
            &(#[trigger] free[d].stage@[j]).slot,
        ).range.device() == devs[d].view().host
}

/// Checks that every staging slot in `needs` lies on the home host of its GPU. `gpus`: for
/// each handle, the indices of its GPU and of its home host in the device table.
pub(super) fn check_stage_rows(needs: &[SlotNeed], gpus: &[(u64, u64)]) -> (r: Result<
    (),
    PathRefused,
>)
    ensures
        r is Ok ==> forall|i: int, g: int|
            #![trigger needs@[i], gpus@[g]]
            0 <= i < needs@.len() && 0 <= g < gpus@.len() && !needs@[i].slot.is_outbox
                && needs@[i].slot.gpu == gpus@[g].0 ==> needs@[i].slot.host == gpus@[g].1,
{
    let mut i: usize = 0;
    while i < needs.len()
        invariant
            i <= needs@.len(),
            forall|i1: int, g: int|
                #![trigger needs@[i1], gpus@[g]]
                0 <= i1 < i && 0 <= g < gpus@.len() && !needs@[i1].slot.is_outbox
                    && needs@[i1].slot.gpu == gpus@[g].0 ==> needs@[i1].slot.host == gpus@[g].1,
        decreases needs@.len() - i,
    {
        let t = &needs[i].slot;
        let mut g: usize = 0;
        while g < gpus.len()
            invariant
                i < needs@.len() && *t == needs@[i as int].slot && g <= gpus@.len(),
                forall|g1: int|
                    0 <= g1 < g && !t.is_outbox && t.gpu == (#[trigger] gpus@[g1]).0 ==> t.host
                        == gpus@[g1].1,
            decreases gpus@.len() - g,
        {
            let away = !t.is_outbox && t.gpu == gpus[g].0 && t.host != gpus[g].1;
            if away {
                return Err(PathRefused::SlotRow { gpu: t.gpu, host: t.host });
            }
            g += 1;
        }
        i += 1;
    }
    Ok(())
}

// ---------------------------------------------------------------- Asking for it
/// Every home is asked for on a GPU in `gpus`.
#[verifier::opaque]
pub(super) open spec fn homes_listed(gpus: Seq<u64>, homes: Seq<AllocationRangeRequest>) -> bool {
    forall|i: int| 0 <= i < homes.len() ==> gpus.contains((#[trigger] homes[i]).device)
}

/// Every need is for a GPU in `gpus`.
#[verifier::opaque]
pub(super) open spec fn needs_listed(gpus: Seq<u64>, needs: Seq<SlotNeed>) -> bool {
    forall|i: int| 0 <= i < needs.len() ==> gpus.contains((#[trigger] needs[i]).slot.gpu)
}

/// The index in `gpus` of GPU `device` of the device table, which must be in it.
fn gpu_index(gpus: &[u64], device: u64) -> (e: usize)
    requires
        gpus@.contains(device),
    ensures
        e < gpus@.len() && gpus@[e as int] == device,
{
    let mut i: usize = 0;
    while gpus[i] != device
        invariant
            i < gpus@.len() && gpus@.contains(device),
            forall|k: int| 0 <= k < i ==> gpus@[k] != device,
        decreases gpus@.len() - i,
    {
        i += 1;
    }
    i
}

/// Empty lists of slots for `n` devices.
pub(super) fn no_slots<B: Backend>(n: usize) -> (r: Vec<TransferSlots<B>>)
    ensures
        r@.len() == n && forall|d: int|
            0 <= d < n ==> (#[trigger] r@[d]).stage@.len() == 0 && r@[d].reads@.len() == 0
                && r@[d].kept@.len() == 0,
{
    let mut v: Vec<TransferSlots<B>> = Vec::with_capacity(n);
    let mut d: usize = 0;
    while d < n
        invariant
            d <= n,
            v@.len() == d && forall|e: int|
                0 <= e < d ==> (#[trigger] v@[e]).stage@.len() == 0 && v@[e].reads@.len() == 0
                    && v@[e].kept@.len() == 0,
        decreases n - d,
    {
        v.push(TransferSlots { stage: Vec::new(), reads: Vec::new(), kept: Vec::new() });
        d += 1;
    }
    v
}

/// There is no host cache slot yet.
#[verifier::opaque]
pub(super) open spec fn no_host_cache_slot<B: Backend>(free: Seq<TransferSlots<B>>) -> bool {
    forall|d: int| 0 <= d < free.len() ==> (#[trigger] free[d]).kept@.len() == 0
}

/// All memory of a path: the homes on the GPUs in the order in which they were asked for, then
/// every slot, kind by kind.
pub(super) struct Memory<B: Backend> {
    pub(super) arena: StartupArena<B>,
    pub(super) list: Vec<AllocationRange>,
    pub(super) free: Vec<TransferSlots<B>>,
    /// The index of the home of each kind's first slot. The kind's other slots follow it.
    pub(super) first: Vec<usize>,
}

/// `handles_gave_memory` is transitive.
pub(super) proof fn lemma_more_trans<B: Backend>(a: Seq<B>, b: Seq<B>, c: Seq<B>)
    requires
        handles_gave_memory(a, b) && handles_gave_memory(b, c),
    ensures
        handles_gave_memory(a, c),
{
    reveal(handles_gave_memory);
    assert forall|e: int| 0 <= e < a.len() implies handle_gave_memory(
        (#[trigger] a[e]).view(),
        (#[trigger] c[e]).view(),
    ) by {
        assert(handle_gave_memory(a[e].view(), b[e].view()) && handle_gave_memory(
            b[e].view(),
            c[e].view(),
        ));
    }
}

pub(super) proof fn lemma_more_same<B: Backend>(a: Seq<B>)
    ensures
        handles_gave_memory(a, a),
{
    reveal(handles_gave_memory);
}

/// The lengths of all slots that will be pinned, one entry per slot. The slots that `only` marks
/// are for one copy and are not pinned. Nothing is proved about the result: the arena checks again
/// at each slot.
pub(super) fn pinned_lens(slots: &[SlotNeed], only: &[bool]) -> (r: Vec<u64>)
    requires
        slots@.len() == only@.len(),
{
    let mut lens: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < slots.len()
        invariant
            slots@.len() == only@.len(),
        decreases slots@.len() - i,
    {
        let count = if only[i] {
            0
        } else {
            slots[i].count
        };
        let mut n: usize = 0;
        while n < count
            invariant
                i < slots@.len(),
            decreases count - n,
        {
            lens.push(slots[i].slot.len);
            n += 1;
        }
        i += 1;
    }
    lens
}

/// The arena `b` is `a` after it gave more memory: the same session and limit, and handles in which
/// nothing else that a session reads changed.
pub(super) open spec fn arena_later<B: Backend>(a: StartupArena<B>, b: StartupArena<B>) -> bool {
    b.sid() == a.sid() && b.limit() == a.limit() && b.deployment() == a.deployment() && b.hosts()
        == a.hosts() && b.comms() == a.comms() && handles_gave_memory(a.devs(), b.devs())
}

/// Every handle belongs to session `sid`.
#[verifier::opaque]
pub(super) open spec fn one_session<B: Backend>(devs: Seq<B>, sid: SessionId) -> bool {
    forall|e: int| 0 <= e < devs.len() ==> (#[trigger] devs[e]).view().sid == sid
}

proof fn lemma_session_later<B: Backend>(a: Seq<B>, b: Seq<B>, sid: SessionId)
    requires
        one_session(a, sid) && handles_gave_memory(a, b),
    ensures
        one_session(b, sid),
{
    reveal(one_session);
    reveal(handles_gave_memory);
    assert forall|e: int| 0 <= e < b.len() implies (#[trigger] b[e]).view().sid == sid by {
        assert(handle_gave_memory(a[e].view(), b[e].view()));
    }
}

/// The handles' GPUs are `gpus`, each once. Every need names a host that each handle may
/// use, and at least one byte.
#[verifier::opaque]
pub(super) open spec fn gpu_ids_match<B: Backend>(
    devs: Seq<B>,
    gpus: Seq<u64>,
    needs: Seq<SlotNeed>,
    raw: DeploymentData,
) -> bool {
    &&& gpus.len() == devs.len() && forall|e: int|
        0 <= e < gpus.len() ==> (#[trigger] devs[e]).view().device == DeviceId(gpus[e] as nat)
    &&& forall|a: int, b: int| 0 <= a < b < gpus.len() ==> #[trigger] gpus[a] != #[trigger] gpus[b]
    &&& forall|e: int, i: int|
        #![trigger devs[e], needs[i]]
        0 <= e < devs.len() && 0 <= i < needs.len() ==> devs[e].view().hosts.contains(
            DeviceId(needs[i].slot.host as nat),
        )
    &&& forall|i: int|
        0 <= i < needs.len() ==> host_row(raw, (#[trigger] needs[i]).slot.host) && needs[i].slot.len
            > 0
}

proof fn lemma_rows_later<B: Backend>(
    a: Seq<B>,
    b: Seq<B>,
    gpus: Seq<u64>,
    needs: Seq<SlotNeed>,
    raw: DeploymentData,
)
    requires
        gpu_ids_match(a, gpus, needs, raw) && handles_gave_memory(a, b),
    ensures
        gpu_ids_match(b, gpus, needs, raw),
{
    reveal(gpu_ids_match);
    reveal(handles_gave_memory);
    assert forall|e: int| 0 <= e < gpus.len() implies (#[trigger] b[e]).view().device == DeviceId(
        gpus[e] as nat,
    ) by {
        assert(handle_gave_memory(a[e].view(), b[e].view()));
    }
    assert forall|e: int, i: int|
        #![trigger b[e], needs[i]]
        0 <= e < b.len() && 0 <= i < needs.len() implies b[e].view().hosts.contains(
        DeviceId(needs[i].slot.host as nat),
    ) by {
        assert(handle_gave_memory(a[e].view(), b[e].view()));
        assert(a[e].view().hosts.contains(DeviceId(needs[i].slot.host as nat)));
    }
}

/// Why the path has no memory, and the result of closing its handles, which the arena did.
pub(super) type NoMemory = (PathRefused, Result<Closed, FaultAt>);

/// The bytes that the first `n` of `homes` ask for on GPU `gpu`, or the largest number if the sum
/// is larger. It is only for the operator's message, and no proof uses it.
fn bytes_on(homes: &[AllocationRangeRequest], gpu: u64, n: usize) -> (sum: u64)
    requires
        n <= homes@.len(),
{
    let mut sum: u64 = 0;
    let mut i: usize = 0;
    while i < n
        invariant
            n <= homes@.len(),
        decreases n - i,
    {
        if homes[i].device == gpu {
            sum = sum.saturating_add(homes[i].size);
        }
        i += 1;
    }
    sum
}

/// The arena's refusal of home `i`. If the GPU refused, it says how many bytes were asked for on
/// that GPU in all, and how many it had already given.
fn range_refusal(homes: &[AllocationRangeRequest], i: usize, why: ArenaRefused) -> (r: PathRefused)
    requires
        i < homes@.len(),
{
    match why {
        ArenaRefused::Failed { fault } => {
            let gpu = homes[i].device;
            PathRefused::GpuMemory {
                gpu,
                needed: bytes_on(homes, gpu, homes.len()),
                given: bytes_on(homes, gpu, i),
                asked: homes[i].size,
                fault,
            }
        },
        why => PathRefused::Memory(why),
    }
}

/// Allocates the homes on the GPUs, in the order in which they were asked for.
fn gpu_homes<B: Backend>(
    d: &DeploymentData,
    arena: StartupArena<B>,
    gpus: &[u64],
    homes: &[AllocationRangeRequest],
) -> (r: Result<(StartupArena<B>, Vec<AllocationRange>), NoMemory>)
    requires
        gpus@.len() == arena.devs().len() && homes_listed(gpus@, homes@),
    ensures
        r matches Err(x) ==> closed_or_fault(arena.devs(), x.1),
        r matches Ok(x) ==> arena_later(arena, x.0) && x.0.given() == arena.given()
            && ranges_given_by_handles(*d, x.0.devs(), x.1@) && x.1@.len() == homes@.len(),
{
    let ghost a0 = arena;
    let mut held = arena;
    let mut list: Vec<AllocationRange> = Vec::with_capacity(homes.len());
    let mut i: usize = 0;
    proof {
        lemma_more_same(a0.devs());
        lemma_no_homes(*d, a0.devs());
        assert(list@ =~= Seq::<AllocationRange>::empty());
    }
    while i < homes.len()
        invariant
            gpus@.len() == held.devs().len() && homes_listed(gpus@, homes@) && a0 == arena,
            arena_later(a0, held) && held.given() == a0.given() && ranges_given_by_handles(
                *d,
                held.devs(),
                list@,
            ) && i <= homes@.len() && list@.len() == i,
        decreases homes@.len() - i,
    {
        assert(gpus@.contains(homes@[i as int].device)) by {
            reveal(homes_listed);
        }
        let e = gpu_index(gpus, homes[i].device);
        let ghost before = held.devs();
        held =
        match allocate_device_range(
            Ghost(*d),
            held,
            e,
            (homes[i].size, alike(homes, i)),
            &mut list,
        ) {
            Ok(a) => a,
            Err(x) => {
                proof {
                    lemma_arena_closed(a0.devs(), before, x);
                }
                return Err((range_refusal(homes, i, x.0), x.1));
            },
        };
        proof {
            let now = held.devs();
            assert(handles_gave_memory(before, now)) by {
                reveal(handles_gave_memory);
                assert forall|o: int| 0 <= o < before.len() implies handle_gave_memory(
                    (#[trigger] before[o]).view(),
                    (#[trigger] now[o]).view(),
                ) by {
                    if o != e {
                        assert(now[o] == before[o]);
                    }
                }
            }
            lemma_more_trans(a0.devs(), before, now);
        }
        i += 1;
    }
    Ok((held, list))
}

// ---------------------------------------------------------------- One slot more
/// The needs whose slots exist once all kinds before `i` and `n` slots of kind `i` are made.
spec fn so_far(needs: Seq<SlotNeed>, i: int, n: usize) -> Seq<SlotNeed> {
    needs.take(i).push(SlotNeed { slot: needs[i].slot, count: n })
}

/// `y` is device `e`'s lists `x` with the new slot `s` at the end of one of them: the outboxes if
/// `read`, else the staging slots.
spec fn with_slot<B: Backend>(
    x: TransferSlots<B>,
    y: TransferSlots<B>,
    s: B::Slot,
    read: bool,
) -> bool {
    if read {
        y.reads@ == x.reads@.push(Outbox { slot: s, last: Tracked(None) }) && y.stage@ == x.stage@
            && y.kept@ == x.kept@
    } else {
        y.stage@ == x.stage@.push(StagingSlot { slot: s, last: Tracked(None) }) && y.reads@
            == x.reads@ && y.kept@ == x.kept@
    }
}

/// Adds a new slot to device `e`'s list.
fn put_slot<B: Backend>(free: &mut Vec<TransferSlots<B>>, e: usize, slot: B::Slot, read: bool)
    requires
        e < old(free)@.len(),
    ensures
        final(free)@.len() == old(free)@.len() && with_slot(
            old(free)@[e as int],
            final(free)@[e as int],
            slot,
            read,
        ),
        final(free)@ == old(free)@.update(e as int, final(free)@[e as int]),
{
    let ghost all = free@;
    let mut x = free.remove(e);
    if read {
        x.reads.push(Outbox { slot, last: Tracked(None) });
    } else {
        x.stage.push(StagingSlot { slot, last: Tracked(None) });
    }
    free.insert(e, x);
    assert(free@ =~= all.update(e as int, x));
}

/// Inserting an entry into the first or the second of two lists inserts it into the joined list.
proof fn lemma_insert_add<A>(a: Seq<A>, b: Seq<A>, k: int, x: A)
    ensures
        0 <= k <= a.len() ==> a.insert(k, x) + b == (a + b).insert(k, x),
        0 <= k <= b.len() ==> a + b.insert(k, x) == (a + b).insert(a.len() + k, x),
{
    if 0 <= k <= a.len() {
        assert(a.insert(k, x) + b =~= (a + b).insert(k, x));
    }
    if 0 <= k <= b.len() {
        assert(a + b.insert(k, x) =~= (a + b).insert(a.len() + k, x));
    }
}

/// One device's ranges after a new slot at the end of its kind's list: `k` is the index of the new
/// range.
proof fn lemma_ranges_top<B: Backend>(
    x: TransferSlots<B>,
    y: TransferSlots<B>,
    s: B::Slot,
    read: bool,
) -> (k: int)
    requires
        with_slot(x, y, s, read),
    ensures
        0 <= k <= slot_ranges(x).len() && slot_ranges(y) == slot_ranges(x).insert(
            k,
            B::slot(&s).range,
        ),
{
    let r = B::slot(&s).range;
    let k = if read {
        (x.stage@.len() + x.reads@.len()) as int
    } else {
        x.stage@.len() as int
    };
    assert(slot_ranges(y) =~= slot_ranges(x).insert(k, r));
    k
}

/// The list of the ranges of all slots gets one more range, at some index, when device `e` gets
/// slot `s`.
proof fn lemma_ranges_in<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    e: int,
    y: TransferSlots<B>,
    s: B::Slot,
    read: bool,
) -> (k: int)
    requires
        0 <= e < sl.len() && with_slot(sl[e], y, s, read),
    ensures
        0 <= k <= free_ranges(sl).len() && free_ranges(sl.update(e, y)) == free_ranges(sl).insert(
            k,
            B::slot(&s).range,
        ),
    decreases sl.len(),
{
    let (r, less, up) = (B::slot(&s).range, sl.drop_last(), sl.update(e, y));
    let (a, b) = (free_ranges(less), slot_ranges(sl.last()));
    if e == sl.len() - 1 {
        assert(up.drop_last() =~= less);
        let k = lemma_ranges_top(sl[e], y, s, read);
        lemma_insert_add(a, b, k, r);
        a.len() + k
    } else {
        let k = lemma_ranges_in(less, e, y, s, read);
        assert(up.drop_last() =~= less.update(e, y));
        assert(up.last() == sl.last());
        lemma_insert_add(a, b, k, r);
        k
    }
}

/// How many entries a filter keeps when a list gets one more entry.
proof fn lemma_filter_push<A>(s: Seq<A>, x: A, p: spec_fn(A) -> bool)
    ensures
        s.push(x).filter(p).len() == s.filter(p).len() + if p(x) {
            1nat
        } else {
            0
        },
{
    reveal(Seq::filter);
    assert(s.push(x).drop_last() =~= s);
}

/// The number of free slots of each length when a device gets one more.
proof fn lemma_free_push<B: Backend>(
    x: TransferSlots<B>,
    y: TransferSlots<B>,
    s: B::Slot,
    read: bool,
    n: int,
    back: bool,
)
    requires
        with_slot(x, y, s, read),
    ensures
        free_slot_count(y, n, back) == free_slot_count(x, n, back) + if back == read && B::slot(
            &s,
        ).range.len() == n {
            1nat
        } else {
            0
        },
{
    lemma_filter_push(
        x.reads@,
        Outbox { slot: s, last: Tracked(None) },
        |x: Outbox<B>| B::slot(&x.slot).range.len() == n,
    );
    lemma_filter_push(
        x.stage@,
        StagingSlot { slot: s, last: Tracked(None) },
        |x: StagingSlot<B>| B::slot(&x.slot).range.len() == n,
    );
}

/// The number of slots needed so far when one more of the last kind is counted.
proof fn lemma_count_push(needs: Seq<SlotNeed>, i: int, n: usize, x: u64, len: int, back: bool)
    requires
        0 <= i < needs.len() && n < usize::MAX,
    ensures
        needs_count(so_far(needs, i, (n + 1) as usize), x, len, back) == needs_count(
            so_far(needs, i, n),
            x,
            len,
            back,
        ) + if of_kind(needs[i].slot, x, len, back) {
            1nat
        } else {
            0
        },
{
    assert(so_far(needs, i, n).drop_last() =~= needs.take(i));
    assert(so_far(needs, i, (n + 1) as usize).drop_last() =~= needs.take(i));
}

/// A slot that was new for the needs so far is new for a longer list of needs, and for the handles
/// after they gave more memory.
pub(super) proof fn lemma_new_slot_stays<B: Backend>(
    devs: (Seq<B>, Seq<B>),
    d: int,
    s: B::Slot,
    read: bool,
    a: Seq<SlotNeed>,
    b: Seq<SlotNeed>,
)
    requires
        slot_is_new::<B>(devs.0, d, s, read, a),
        handles_gave_memory(devs.0, devs.1) && 0 <= d < devs.0.len(),
        a.len() <= b.len() && forall|i: int|
            0 <= i < a.len() ==> (#[trigger] b[i]).slot == a[i].slot,
    ensures
        slot_is_new::<B>(devs.1, d, s, read, b),
{
    reveal(slot_is_new);
    reveal(handles_gave_memory);
    assert(handle_gave_memory(devs.0[d].view(), devs.1[d].view()));
    let v = B::slot(&s);
    let i = choose|i: int|
        0 <= i < a.len() && {
            let t = (#[trigger] a[i]).slot;
            DeviceId(t.gpu as nat) == devs.0[d].view().device && t.is_outbox == read && t.len
                == v.range.len() && v.range.device() == DeviceId(t.host as nat)
        };
    assert(b[i].slot == a[i].slot);
}

/// What is known about one slot that the arena has just given.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost, read only by proofs"))]
ghost struct SlotAllocation<B: Backend> {
    /// The handles before and after.
    devs: (Seq<B>, Seq<B>),
    /// The slots before and after, one entry per device.
    free: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    /// The ranges that were given before.
    given: Seq<DevRange>,
    /// The homes before, and the index of the first home of each kind.
    at: (Seq<AllocationRange>, Seq<usize>),
    /// All needs, the kind of the slot, and how many of that kind were there before.
    needs: (Seq<SlotNeed>, int, usize),
    /// The device, the slot and its home.
    new: (int, B::Slot, AllocationRange),
}

impl<B: Backend> SlotAllocation<B> {
    #[verifier::opaque]
    spec fn right(self, raw: DeploymentData, gpus: Seq<u64>) -> bool {
        let (e, s, h) = self.new;
        let (t, v, w) = (self.needs.0[self.needs.1].slot, B::slot(&s), self.devs.0[e].view());
        &&& 0 <= self.needs.1 < self.needs.0.len() && self.needs.2
            < self.needs.0[self.needs.1].count
        &&& gpu_ids_match(self.devs.0, gpus, self.needs.0, raw) && handles_gave_memory(
            self.devs.0,
            self.devs.1,
        )
        &&& 0 <= e < gpus.len() && gpus.len() == self.devs.0.len() && gpus[e] == t.gpu
            && self.free.0.len() == self.devs.0.len()
        &&& with_slot(self.free.0[e], self.free.1[e], s, t.is_outbox) && self.free.1
            == self.free.0.update(e, self.free.1[e])
        &&& v.on == (w.sid, w.device, w.number) && v.device == w.device && v.bytes.len()
            == v.range.len()
        &&& v.range.device() == DeviceId(t.host as nat) && v.range.len() == t.len && apart_from(
            self.given,
            v.range,
        ) && (t.is_outbox ==> !v.one_copy)
        &&& h.device == t.host && h.first == v.range.base() && h.size == t.len && h.kind
            == if t.is_outbox {
            AllocationRangeKind::Outbox
        } else {
            AllocationRangeKind::Slot
        }
    }
}

/// **One more slot**: `slots_made` holds for the needs counted so far with this one.
proof fn lemma_slot_made<B: Backend>(raw: DeploymentData, gpus: Seq<u64>, x: SlotAllocation<B>)
    requires
        x.right(raw, gpus),
        slots_made(raw, x.devs.0, x.free.0, x.given, x.at, so_far(x.needs.0, x.needs.1, x.needs.2)),
        x.at.1.len() == x.needs.1 + 1 && x.at.1.last() + x.needs.2 == x.at.0.len(),
    ensures
        slots_made(
            raw,
            x.devs.1,
            x.free.1,
            x.given.push(B::slot(&x.new.1).range),
            (x.at.0.push(x.new.2), x.at.1),
            so_far(x.needs.0, x.needs.1, (x.needs.2 + 1) as usize),
        ),
{
    let (e, s, h) = x.new;
    let (needs, i, n) = x.needs;
    let (a, b) = (so_far(needs, i, n), so_far(needs, i, (n + 1) as usize));
    let (r, t) = (B::slot(&s).range, needs[i].slot);
    let (list, given) = (x.at.0.push(h), x.given.push(r));
    let (sl, now) = x.free;
    reveal(SlotAllocation::right);
    reveal(slots_made);
    assert(x.devs.1.len() == x.devs.0.len()) by {
        reveal(handles_gave_memory);
    }
    assert forall|c: int| 0 <= c < a.len() implies (#[trigger] b[c]).slot == a[c].slot by {}
    assert forall|c: int, m: int|
        0 <= c < b.len() && 0 <= m < b[c].count implies #[trigger] slot_place(
        (list, x.at.1),
        b,
        c,
        m,
    ) by {
        if c < i || m < n {
            assert(slot_place(x.at, a, c, m));
        }
    }
    assert(slot_is_new::<B>(x.devs.1, e, s, t.is_outbox, b)) by {
        reveal(slot_is_new);
        reveal(gpu_ids_match);
        reveal(handles_gave_memory);
        assert(handle_gave_memory(x.devs.0[e].view(), x.devs.1[e].view()));
        assert(x.devs.0[e].view().hosts.contains(DeviceId(needs[i].slot.host as nat)));
        assert(b[i].slot == t);
    }
    assert forall|d: int, j: int| 0 <= d < now.len() && 0 <= j < now[d].stage@.len() implies (
    #[trigger] now[d].stage@[j]).last@ is None && slot_is_new::<B>(
        x.devs.1,
        d,
        now[d].stage@[j].slot,
        false,
        b,
    ) by {
        if j < sl[d].stage@.len() {
            assert(now[d].stage@[j] == sl[d].stage@[j]);
            lemma_new_slot_stays::<B>(x.devs, d, sl[d].stage@[j].slot, false, a, b);
        }
    }
    assert forall|d: int, j: int| 0 <= d < now.len() && 0 <= j < now[d].reads@.len() implies (
    #[trigger] now[d].reads@[j]).last@ is None && slot_is_new::<B>(
        x.devs.1,
        d,
        now[d].reads@[j].slot,
        true,
        b,
    ) by {
        if j < sl[d].reads@.len() {
            assert(now[d].reads@[j] == sl[d].reads@[j]);
            lemma_new_slot_stays::<B>(x.devs, d, sl[d].reads@[j].slot, true, a, b);
        }
    }
    lemma_ranges_made(raw, x);
    assert forall|k: int| 0 <= k < free_ranges(now).len() implies given.contains(
        #[trigger] free_ranges(now)[k],
    ) && free_ranges(now)[k].len() > 0 && exists|l: int| #[trigger]
        host_entry(raw, list, l) && is_entry(list, free_ranges(now)[k], l) by {
        assert(ranged(raw, list, given, free_ranges(now)[k]));
        reveal(ranged);
    }
    assert forall|d: int, len: int, back: bool|
        0 <= d < x.devs.1.len() implies #[trigger] free_slot_count(now[d], len, back)
        == needs_count(b, x.devs.1[d].view().device.0 as u64, len, back) by {
        reveal(gpu_ids_match);
        reveal(handles_gave_memory);
        assert(handle_gave_memory(x.devs.0[d].view(), x.devs.1[d].view()));
        assert(free_slot_count(sl[d], len, back) == needs_count(
            a,
            x.devs.0[d].view().device.0 as u64,
            len,
            back,
        ));
        lemma_count_push(needs, i, n, gpus[d], len, back);
        if d == e {
            lemma_free_push::<B>(sl[e], now[e], s, t.is_outbox, len, back);
        } else {
            assert(gpus[d] != gpus[e]);
        }
    }
}

/// The part of `lemma_slot_made` about the ranges.
proof fn lemma_ranges_made<B: Backend>(raw: DeploymentData, x: SlotAllocation<B>)
    requires
        exists|gpus: Seq<u64>| #[trigger] x.right(raw, gpus),
        slots_made(raw, x.devs.0, x.free.0, x.given, x.at, so_far(x.needs.0, x.needs.1, x.needs.2)),
    ensures
        all_apart(free_ranges(x.free.1)),
        forall|k: int|
            0 <= k < free_ranges(x.free.1).len() ==> ranged(
                raw,
                x.at.0.push(x.new.2),
                x.given.push(B::slot(&x.new.1).range),
                #[trigger] free_ranges(x.free.1)[k],
            ),
{
    let gpus = choose|gpus: Seq<u64>| #[trigger] x.right(raw, gpus);
    let (e, s, h) = x.new;
    let (old, r) = (free_ranges(x.free.0), B::slot(&s).range);
    reveal(SlotAllocation::right);
    assert(forall|k: int| 0 <= k < old.len() ==> ranged(raw, x.at.0, x.given, #[trigger] old[k]))
        by {
        reveal(slots_made);
        reveal(ranged);
    }
    assert(all_apart(old)) by {
        reveal(slots_made);
    }
    let k0 = lemma_ranges_in::<B>(x.free.0, e, x.free.1[e], s, x.needs.0[x.needs.1].slot.is_outbox);
    assert(host_row(raw, h.device)) by {
        reveal(gpu_ids_match);
        assert(host_row(raw, x.needs.0[x.needs.1].slot.host) && x.needs.0[x.needs.1].slot.len > 0);
    }
    assert(r.len() > 0) by {
        reveal(gpu_ids_match);
        assert(x.needs.0[x.needs.1].slot.len > 0);
    }
    lemma_one_apart(old, k0, r, x.given, (raw, x.at.0));
    assert(seq![h][0] == h);
    lemma_one_ranged(old, k0, r, x.given, (raw, x.at.0), h);
    assert(free_ranges(x.free.1) == old.insert(k0, r));
}

/// The arena gave range `r`. It is not empty, and is exactly one home in the list, of a slot or an
/// outbox on a host.
#[verifier::opaque]
pub(super) open spec fn ranged(
    raw: DeploymentData,
    list: Seq<AllocationRange>,
    given: Seq<DevRange>,
    r: DevRange,
) -> bool {
    given.contains(r) && r.len() > 0 && exists|l: int| #[trigger]
        host_entry(raw, list, l) && is_entry(list, r, l)
}

/// Adding a range that is apart from all given ones keeps the ranges apart.
pub(super) proof fn lemma_one_apart(
    old: Seq<DevRange>,
    k0: int,
    r: DevRange,
    given: Seq<DevRange>,
    of: (DeploymentData, Seq<AllocationRange>),
)
    requires
        all_apart(old) && 0 <= k0 <= old.len() && apart_from(given, r),
        forall|k: int| 0 <= k < old.len() ==> ranged(of.0, of.1, given, #[trigger] old[k]),
    ensures
        all_apart(old.insert(k0, r)),
{
    let now = old.insert(k0, r);
    assert forall|k: int| 0 <= k < old.len() implies offsets_apart(#[trigger] old[k], r) by {
        assert(ranged(of.0, of.1, given, old[k]));
        reveal(ranged);
        reveal(apart_from);
        let g = choose|g: int| 0 <= g < given.len() && given[g] == old[k];
        assert(offsets_apart(given[g], r));
    }
    reveal(all_apart);
    assert forall|p: int, q: int| 0 <= p < q < now.len() implies offsets_apart(
        #[trigger] now[p],
        #[trigger] now[q],
    ) by {
        let at = |k: int|
            if k < k0 {
                k
            } else {
                k - 1
            };
        if p == k0 {
            assert(now[q] == old[at(q)]);
        } else if q == k0 {
            assert(now[p] == old[at(p)]);
        } else {
            assert(now[p] == old[at(p)] && now[q] == old[at(q)]);
        }
    }
}

/// Each of these ranges is a home in the longer list.
pub(super) proof fn lemma_one_ranged(
    old: Seq<DevRange>,
    k0: int,
    r: DevRange,
    given: Seq<DevRange>,
    of: (DeploymentData, Seq<AllocationRange>),
    h: AllocationRange,
)
    requires
        0 <= k0 <= old.len() && r.len() > 0,
        forall|k: int| 0 <= k < old.len() ==> ranged(of.0, of.1, given, #[trigger] old[k]),
        host_entry(of.0, seq![h], 0) && is_entry(seq![h], r, 0),
    ensures
        forall|k: int|
            0 <= k < old.len() + 1 ==> ranged(
                of.0,
                of.1.push(h),
                given.push(r),
                #[trigger] old.insert(k0, r)[k],
            ),
{
    let (now, list, more) = (old.insert(k0, r), of.1.push(h), given.push(r));
    reveal(ranged);
    assert forall|k: int| 0 <= k < old.len() + 1 implies ranged(
        of.0,
        list,
        more,
        #[trigger] now[k],
    ) by {
        if k == k0 {
            let l = of.1.len() as int;
            assert(more[given.len() as int] == r && list[l] == h && seq![h][0] == h);
            assert(host_entry(of.0, list, l) && is_entry(list, now[k], l));
        } else {
            let o = if k < k0 {
                k
            } else {
                k - 1
            };
            assert(now[k] == old[o] && ranged(of.0, of.1, given, old[o]));
            let g = choose|g: int| 0 <= g < given.len() && given[g] == old[o];
            assert(more[g] == now[k]);
            let l = choose|l: int| #[trigger]
                host_entry(of.0, of.1, l) && is_entry(of.1, old[o], l);
            assert(list[l] == of.1[l]);
            assert(host_entry(of.0, list, l) && is_entry(list, now[k], l));
        }
    }
}

/// `slots_made` when a new kind begins, of which no slot exists yet.
proof fn lemma_kind_begins<B: Backend>(
    raw: DeploymentData,
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
    given: Seq<DevRange>,
    at: (Seq<AllocationRange>, Seq<usize>),
    kind: (Seq<SlotNeed>, int),
    from: usize,
)
    requires
        0 <= kind.1 < kind.0.len() && at.1.len() == kind.1,
        slots_made(raw, devs, free, given, at, kind.0.take(kind.1)),
    ensures
        slots_made(raw, devs, free, given, (at.0, at.1.push(from)), so_far(kind.0, kind.1, 0)),
{
    let (needs, i) = kind;
    let (a, b) = (needs.take(i), so_far(needs, i, 0));
    reveal(slots_made);
    lemma_more_same(devs);
    assert forall|c: int| 0 <= c < a.len() implies (#[trigger] b[c]).slot == a[c].slot by {}
    assert forall|c: int, m: int|
        0 <= c < b.len() && 0 <= m < b[c].count implies #[trigger] slot_place(
        (at.0, at.1.push(from)),
        b,
        c,
        m,
    ) by {
        assert(slot_place(at, a, c, m));
    }
    assert forall|d: int, j: int| 0 <= d < free.len() && 0 <= j < free[d].stage@.len() implies (
    #[trigger] free[d].stage@[j]).last@ is None && slot_is_new::<B>(
        devs,
        d,
        free[d].stage@[j].slot,
        false,
        b,
    ) by {
        lemma_new_slot_stays::<B>((devs, devs), d, free[d].stage@[j].slot, false, a, b);
    }
    assert forall|d: int, j: int| 0 <= d < free.len() && 0 <= j < free[d].reads@.len() implies (
    #[trigger] free[d].reads@[j]).last@ is None && slot_is_new::<B>(
        devs,
        d,
        free[d].reads@[j].slot,
        true,
        b,
    ) by {
        lemma_new_slot_stays::<B>((devs, devs), d, free[d].reads@[j].slot, true, a, b);
    }
    assert(b.drop_last() =~= a);
}

/// `slots_made` before any slot exists.
proof fn lemma_none_made<B: Backend>(
    raw: DeploymentData,
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
    list: Seq<AllocationRange>,
)
    requires
        free.len() == devs.len() && forall|d: int|
            0 <= d < free.len() ==> (#[trigger] free[d]).stage@.len() == 0 && free[d].reads@.len()
                == 0 && free[d].kept@.len() == 0,
    ensures
        slots_made(raw, devs, free, Seq::empty(), (list, Seq::empty()), Seq::empty()),
{
    lemma_no_ranges(free);
    reveal(slots_made);
    reveal(all_apart);
    assert forall|d: int, n: int, back: bool|
        0 <= d < devs.len() implies #[trigger] free_slot_count(free[d], n, back) == needs_count(
        Seq::empty(),
        devs[d].view().device.0 as u64,
        n,
        back,
    ) by {
        reveal(Seq::filter);
    }
}

proof fn lemma_no_ranges<B: Backend>(free: Seq<TransferSlots<B>>)
    requires
        forall|d: int|
            0 <= d < free.len() ==> (#[trigger] free[d]).stage@.len() == 0 && free[d].reads@.len()
                == 0 && free[d].kept@.len() == 0,
    ensures
        free_ranges(free).len() == 0,
    decreases free.len(),
{
    if free.len() > 0 {
        assert(free.last() == free[free.len() - 1]);
        lemma_no_ranges(free.drop_last());
    }
}

/// **Allocates all memory of a path.** `gpus`: the handles' GPUs, as indices in the device table.
/// `only`: which of the slots are for one copy only. No memory is allocated until everything that
/// will be pinned is known to fit the limit.
pub(super) fn allocate_memory<B: Backend>(
    d: &DeploymentData,
    arena: StartupArena<B>,
    gpus: &[u64],
    homes: &[AllocationRangeRequest],
    slots: &[SlotNeed],
    only: &[bool],
) -> (r: Result<Memory<B>, NoMemory>)
    requires
        arena.given().len() == 0 && gpu_ids_match(arena.devs(), gpus@, slots@, *d) && one_session(
            arena.devs(),
            arena.sid(),
        ),
        homes_listed(gpus@, homes@) && needs_listed(gpus@, slots@) && one_copy_right(slots@, only@),
    ensures
        r matches Err(x) ==> closed_or_fault(arena.devs(), x.1),
        r matches Ok(m) ==> homes@.len() <= m.list@.len() && arena_later(arena, m.arena)
            && ranges_given_by_handles(*d, m.arena.devs(), m.list@) && slots_made(
            *d,
            m.arena.devs(),
            m.free@,
            m.arena.given(),
            (m.list@, m.first@),
            slots@,
        ) && one_session(m.arena.devs(), arena.sid()) && no_host_cache_slot(m.free@),
{
    let ghost a0 = arena;
    assert(slots@.len() == only@.len()) by {
        reveal(one_copy_right);
    }
    let whole = match arena.room_for(pinned_lens(slots, only).as_slice()) {
        Ok(a) => a,
        Err(x) => {
            proof {
                lemma_more_same(a0.devs());
                lemma_arena_closed(a0.devs(), a0.devs(), x);
            }
            return Err((PathRefused::Memory(x.0), x.1));
        },
    };
    assert(gpus@.len() == arena.devs().len()) by {
        reveal(gpu_ids_match);
    }
    let (mut held, mut list) = gpu_homes(d, whole, gpus, homes)?;
    let mut free = no_slots::<B>(gpus.len());
    let mut first: Vec<usize> = Vec::with_capacity(slots.len());
    let mut i: usize = 0;
    proof {
        lemma_rows_later(a0.devs(), held.devs(), gpus@, slots@, *d);
        lemma_session_later(a0.devs(), held.devs(), a0.sid());
        reveal(gpu_ids_match);
        lemma_none_made(*d, held.devs(), free@, list@);
        reveal(no_host_cache_slot);
        assert(held.given() =~= Seq::<DevRange>::empty());
        assert(first@ =~= Seq::<usize>::empty() && slots@.take(0) =~= Seq::<SlotNeed>::empty());
    }
    while i < slots.len()
        invariant
            i <= slots@.len() && first@.len() == i && needs_listed(gpus@, slots@) && one_copy_right(
                slots@,
                only@,
            ) && a0 == arena,
            homes@.len() <= list@.len() && arena_later(a0, held) && ranges_given_by_handles(
                *d,
                held.devs(),
                list@,
            ) && gpu_ids_match(held.devs(), gpus@, slots@, *d) && one_session(
                held.devs(),
                a0.sid(),
            ),
            slots_made(*d, held.devs(), free@, held.given(), (list@, first@), slots@.take(i as int))
                && no_host_cache_slot(free@),
        decreases slots@.len() - i,
    {
        assert(i < only@.len() && (only@[i as int] ==> !slots@[i as int].slot.is_outbox)) by {
            reveal(one_copy_right);
        }
        let (t, one_copy) = (slots[i].slot, only[i]);
        assert(gpus@.contains(slots@[i as int].slot.gpu)) by {
            reveal(needs_listed);
        }
        let e = gpu_index(gpus, t.gpu);
        let ghost before = first@;
        first.push(list.len());
        proof {
            lemma_kind_begins(
                *d,
                held.devs(),
                free@,
                held.given(),
                (list@, before),
                (slots@, i as int),
                first@.last(),
            );
        }
        let mut n: usize = 0;
        while n < slots[i].count
            invariant
                i < slots@.len() && first@.len() == i + 1 && t == slots@[i as int].slot && (one_copy
                    ==> !t.is_outbox) && n <= slots@[i as int].count,
                first@.last() + n == list@.len() && a0 == arena,
                e < gpus@.len() && gpus@[e as int] == t.gpu,
                homes@.len() <= list@.len() && arena_later(a0, held) && ranges_given_by_handles(
                    *d,
                    held.devs(),
                    list@,
                ) && gpu_ids_match(held.devs(), gpus@, slots@, *d) && one_session(
                    held.devs(),
                    a0.sid(),
                ),
                slots_made(
                    *d,
                    held.devs(),
                    free@,
                    held.given(),
                    (list@, first@),
                    so_far(slots@, i as int, n),
                ) && no_host_cache_slot(free@),
            decreases slots@[i as int].count - n,
        {
            let ghost (g, was, homes_was) = (held, free@, list@);
            assert(e < held.devs().len() && held.devs()[e as int].view().hosts.contains(
                DeviceId(t.host as nat),
            ) && held.devs()[e as int].view().sid == held.sid()) by {
                reveal(gpu_ids_match);
                reveal(one_session);
                assert(slots@[i as int].slot == t);
            }
            let (next, slot) = match held.slot(e, t.host, t.len, one_copy) {
                Ok(y) => y,
                Err(x) => {
                    proof {
                        lemma_arena_closed(a0.devs(), g.devs(), x);
                    }
                    return Err((PathRefused::Memory(x.0), x.1));
                },
            };
            held = next;
            let at = B::slot_range(&slot);
            let kind = if t.is_outbox {
                AllocationRangeKind::Outbox
            } else {
                AllocationRangeKind::Slot
            };
            let h = AllocationRange {
                device: at.device_id(),
                first: at.base_addr(),
                size: at.length(),
                kind,
            };
            assert(e < free@.len()) by {
                reveal(slots_made);
            }
            let ghost s = slot;
            put_slot::<B>(&mut free, e, slot, t.is_outbox);
            assert(no_host_cache_slot(free@)) by {
                reveal(no_host_cache_slot);
            }
            list.push(h);
            proof {
                assert(handles_gave_memory(g.devs(), held.devs())) by {
                    reveal(handles_gave_memory);
                    reveal(same_devs);
                    reveal(same_handle);
                }
                lemma_more_trans(a0.devs(), g.devs(), held.devs());
                lemma_homes_in_kept(*d, g.devs(), held.devs(), homes_was);
                assert(host_row(*d, h.device)) by {
                    reveal(gpu_ids_match);
                    assert(slots@[i as int].slot == t);
                }
                lemma_host_home(*d, held.devs(), homes_was, h);
                let x = SlotAllocation::<B> {
                    devs: (g.devs(), held.devs()),
                    free: (was, free@),
                    given: g.given(),
                    at: (homes_was, first@),
                    needs: (slots@, i as int, n),
                    new: (e as int, s, h),
                };
                assert(gpus@.len() == g.devs().len()) by {
                    reveal(gpu_ids_match);
                }
                assert(x.right(*d, gpus@)) by {
                    reveal(SlotAllocation::right);
                    reveal(slots_made);
                }
                lemma_slot_made(*d, gpus@, x);
                lemma_rows_later(g.devs(), held.devs(), gpus@, slots@, *d);
                lemma_session_later(g.devs(), held.devs(), a0.sid());
            }
            n += 1;
        }
        proof {
            assert(so_far(slots@, i as int, n) =~= slots@.take(i + 1));
        }
        i += 1;
    }
    assert(slots@.take(i as int) =~= slots@);
    Ok(Memory { arena: held, list, free, first })
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_runtime_plugin::plugin::backend::{Fault, FaultKind};

    /// The homes of two GPUs, interleaved. Each sum below counts the homes of one GPU, and no other
    /// subset of them gives it.
    fn homes() -> Vec<AllocationRangeRequest> {
        [(1, 100), (2, 7), (1, 20), (2, 3), (1, 500)]
            .map(|(device, size)| AllocationRangeRequest {
                device,
                size,
                copied: false,
            })
            .into()
    }

    fn no_room() -> ArenaRefused {
        ArenaRefused::Failed {
            fault: Fault::driver(FaultKind::NotEnqueued, 2),
        }
    }

    #[test]
    fn a_refused_home_counts_its_own_gpus_bytes_alone() {
        let want = [
            (1, 620, 0, 100),
            (2, 10, 0, 7),
            (1, 620, 100, 20),
            (2, 10, 7, 3),
            (1, 620, 120, 500),
        ];
        for (i, w) in want.into_iter().enumerate() {
            let PathRefused::GpuMemory {
                gpu,
                needed,
                given,
                asked,
                fault,
            } = range_refusal(&homes(), i, no_room())
            else {
                panic!("home {i}: not a GPU's refusal")
            };
            assert_eq!(
                (gpu, needed, given, asked),
                w,
                "home {i}: the GPU, the bytes needed there, given, asked"
            );
            assert_eq!(fault.code(), Some(2), "home {i}: the driver's code");
        }
    }
}
