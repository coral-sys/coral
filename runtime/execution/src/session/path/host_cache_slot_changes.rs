//! **What a record changes in the table of host cache slots** (`HostCacheSlotTable`). A copy that
//! was submitted holds exactly the slots that the caller named (`copies_named`, which compiled code
//! checks item by item before the runner gets them), and a later copy may restore from the slots
//! that it filled (`was_last_fill`). Every other record uses no host cache slot
//! (`no_host_cache_slot`), so the table does not change.
use crate::session::path::host_cache_slot_table::{HostCacheSlotRefusal, HostCacheSlots, HostCacheSlot};
use crate::session::path::take::SlotTake;
use coral_runtime_runner::runner::event_work::SideIndices;
use crate::session::homes::AllocationRange;
use coral_runtime_runner::runner::record::kept::InvocationSubmission;
use coral_runtime_runner::runner::record::runs_at::RunAt;
use coral_runtime_runner::runner::record::work_list::WorkList;
use coral_runtime_runner::runner::record::kept_slots::count_host_cache_copies;
use coral_runtime_runner::runner::record::{
    Doing, EventWork, TrackedHostCacheSlot, LogOwner, TransferSlots,
};
use coral_runtime_plugin::plugin::backend::Backend;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::DevRange;
use coral_spec::execution::memory::Args;
use coral_spec::execution::run::written::SubmittedInvocation;
use std::collections::VecDeque;
#[cfg(verus_keep_ghost)]
use {
    crate::session::homes::slots::args_with_slots,
    crate::session::path::restored_from_slot::{restored_from_slot, fills_slot, sends_slot},
    crate::session::path::host_cache_slot_table::{
        restored_from_named_slots, table_right, homes_and_fills_same,
    },
    crate::session::path::take::host_cache_slots::{dev_of, take_has_named_slot, took_named_slots},
    crate::session::path::groups::{free_ranges, slots_owned, slots_right},
    crate::session::path::slots::in_flight_tickets::path_slots_valid,
    crate::session::path::slots::lists::lemma_joined,
    crate::session::path::slots::ranges::{
        apart_whole, lemma_part_apart, lemma_two_host_cache_slots,
    },
    crate::session::path::released_slots::moves::host_cache_slots_extend,
    coral_runtime_plugin::plugin::arena::all_apart,
    crate::session::path::take::took_listed,
    crate::session::path::view::PathView,
    coral_runtime_table_checks::staged_facts::record_open::const_len,
    coral_runtime_runner::runner::record::work_list::{
        holds_unsliced_events, in_slice, lemma_rest_entry, lemma_rest_slice,
    },
    coral_runtime_runner::runner::record::host_cache_copies_before,
    coral_runtime_plugin::plugin::backend::HostKernel,
    coral_spec::execution::memory::{Addr, BufferId, DeviceId},
};
use vstd::prelude::*;

verus! {

/// **Where every host cache slot of the session is**, and which slots each copy in flight holds.
pub(super) struct HostCacheSlotTable {
    /// The slots, one entry for each GPU.
    pub by_gpu: Vec<HostCacheSlots>,
    /// The copies in flight, oldest first: the number of each one's record, and its slots, by GPU
    /// and slot number.
    pub out: VecDeque<(u64, Vec<(usize, u32)>)>,
}

/// The records and what each was written from.
type Lists = (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>);

/// **Record `by.0` was the last to fill the slot at `r`**, from its buffer `by.1`, which was placed
/// there.
#[verifier::opaque]
pub(super) open spec fn was_last_fill(l: Lists, r: DevRange, by: (u64, u64)) -> bool {
    let (j, b) = (by.0 as int, BufferId(by.1 as nat));
    &&& j < l.0.len() && j < l.1.len() && l.1[j].args.base.contains_key(b) && l.1[j].args.base[b]
        == r.addr()
    &&& exists|i: int| #[trigger] fills_slot(l.0, r.addrs(), (j, i))
    &&& forall|u: (int, int)| #[trigger] fills_slot(l.0, r.addrs(), u) ==> u.0 <= j
}

/// `was_last_fill` holds for each slot that the table says was filled.
#[verifier::opaque]
pub(super) open spec fn table_filled(host_cache_slots: Seq<HostCacheSlots>, l: Lists) -> bool {
    forall|d: int, n: int|
        0 <= d < host_cache_slots.len() && 0 <= n < host_cache_slots[d].last_fill@.len() ==> n
            < host_cache_slots[d].homes@.len() && ((
        #[trigger] host_cache_slots[d].last_fill@[n]) matches Some(by) ==> was_last_fill(
            l,
            host_cache_slots[d].homes@[n],
            by,
        ))
}

/// No two slots have the same addresses.
#[verifier::opaque]
pub(super) open spec fn slot_ranges_distinct(host_cache_slots: Seq<HostCacheSlots>) -> bool {
    forall|d: int, n: int, e: int, m: int|
        0 <= d < host_cache_slots.len() && 0 <= e < host_cache_slots.len() && 0 <= n
            < host_cache_slots[d].homes@.len() && 0 <= m < host_cache_slots[e].homes@.len() && (
        #[trigger] host_cache_slots[d].homes@[n]).addrs() == (
        #[trigger] host_cache_slots[e].homes@[m]).addrs() ==> d == e && n == m
}

/// **The table is right for the path `p`**, while the path is live. A session without a host cache
/// has no entry in the table. A table that has lost track of a slot has none from then on either,
/// and then no copy may name a slot (`make_ready`).
#[verifier::opaque]
pub(super) open spec fn host_cache_table_right<B: Backend, K: HostKernel<B>>(
    host_cache_slots: Seq<HostCacheSlots>,
    p: PathView<B, K>,
) -> bool {
    p.sides.live() && host_cache_slots.len() > 0 ==> table_right::<B>(host_cache_slots, p.free)
        && table_filled(host_cache_slots, (p.lists.0, p.lists.2)) && slot_ranges_distinct(
        host_cache_slots,
    )
}

/// The work list uses no host cache slot.
#[verifier::opaque]
pub(super) open spec fn no_host_cache_slot(ws: Seq<EventWork>) -> bool {
    forall|i: int|
        0 <= i < ws.len() ==> !((#[trigger] ws[i]).work is Keep) && !(ws[i].work is RestoreCopy)
}

/// The address range of the slot for take `m`.
pub(super) open spec fn range_of_take(
    side_indices: SideIndices,
    table: Seq<HostCacheSlots>,
    takes: Seq<SlotTake>,
    named_slots: Seq<HostCacheSlot>,
    m: int,
) -> DevRange {
    table[dev_of(side_indices, takes[m])].homes@[named_slots[m].slot as int]
}

/// The row map of the device table, the host cache slots' table, the plan's takes, and the caller's
/// list.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only the proofs read it"))]
pub(super) type Names = (SideIndices, Seq<HostCacheSlots>, Seq<SlotTake>, Seq<HostCacheSlot>);

/// The item copies into a host cache slot or out of one.
pub(super) open spec fn touches_host_cache_slot(w: EventWork) -> bool {
    w.work is Keep || w.work is RestoreCopy
}

/// The item is the copy that entry `m` asks for: on that entry's GPU, with the slot that it names,
/// in its direction.
#[verifier::opaque]
pub(super) open spec fn is_copy(w: EventWork, t: Names, m: int) -> bool {
    &&& w.owner == LogOwner::Device(dev_of(t.0, t.2[m]) as usize)
    &&& match w.work {
        Doing::Keep { dst, .. } => t.3[m].last_fill is None && dst == range_of_take(
            t.0,
            t.1,
            t.2,
            t.3,
            m,
        ),
        Doing::RestoreCopy { src, .. } => t.3[m].last_fill is Some && src == range_of_take(
            t.0,
            t.1,
            t.2,
            t.3,
            m,
        ),
        _ => false,
    }
}

/// Some item of the list is the copy that entry `m` asks for.
pub(super) open spec fn has_item(ws: Seq<EventWork>, t: Names, m: int) -> bool {
    exists|i: int| 0 <= i < ws.len() && #[trigger] is_copy(ws[i], t, m)
}

/// The item is the copy that one of the first `j` entries asks for.
pub(super) open spec fn has_entry(w: EventWork, t: Names, j: int) -> bool {
    exists|m: int| 0 <= m < j && #[trigger] is_copy(w, t, m)
}

/// **The copies of the work list are those that the caller named**: every entry has its item, and
/// every item that uses a host cache slot is an entry's.
#[verifier::opaque]
pub(super) open spec fn copies_named(t: Names, ws: Seq<EventWork>) -> bool {
    &&& forall|m: int| 0 <= m < t.3.len() ==> #[trigger] has_item(ws, t, m)
    &&& forall|i: int|
        0 <= i < ws.len() && touches_host_cache_slot(#[trigger] ws[i]) ==> has_entry(
            ws[i],
            t,
            t.3.len() as int,
        )
}

/// The index of the item of entry `m`.
pub(super) proof fn lemma_copy_of(t: Names, ws: Seq<EventWork>, m: int) -> (i: int)
    requires
        copies_named(t, ws) && 0 <= m < t.3.len(),
    ensures
        0 <= i < ws.len() && is_copy(ws[i], t, m),
{
    reveal(copies_named);
    assert(has_item(ws, t, m));
    choose|i: int| 0 <= i < ws.len() && #[trigger] is_copy(ws[i], t, m)
}

/// The entry of item `i`.
pub(super) proof fn lemma_entry_of(t: Names, ws: Seq<EventWork>, i: int) -> (m: int)
    requires
        copies_named(t, ws) && 0 <= i < ws.len() && touches_host_cache_slot(ws[i]),
    ensures
        0 <= m < t.3.len() && is_copy(ws[i], t, m),
{
    reveal(copies_named);
    assert(has_entry(ws[i], t, t.3.len() as int));
    choose|m: int| 0 <= m < t.3.len() && #[trigger] is_copy(ws[i], t, m)
}

/// A copy has one direction: it fills all the slots that it names, or restores from all of them.
#[verifier::opaque]
pub(super) open spec fn one_copy_direction(named_slots: Seq<HostCacheSlot>) -> bool {
    (forall|m: int| 0 <= m < named_slots.len() ==> (#[trigger] named_slots[m]).last_fill is None)
        || (forall|m: int|
        0 <= m < named_slots.len() ==> (#[trigger] named_slots[m]).last_fill is Some)
}

/// Each take has a GPU in the table, and the slot that is named for it is one of that GPU's.
#[verifier::opaque]
pub(super) open spec fn required_slots_exist(t: Names) -> bool {
    &&& t.2.len() == t.3.len()
    &&& forall|m: int| 0 <= m < t.2.len() ==> required_slot_exists(t, #[trigger] t.2[m], t.3[m])
}

/// `required_slots_exist` for one take.
pub(super) open spec fn required_slot_exists(t: Names, x: SlotTake, f: HostCacheSlot) -> bool {
    let d = dev_of(t.0, x);
    &&& x.gpu < t.0.devices@.len() && t.0.devices@[x.gpu as int] is Some && 0 <= d < t.1.len()
    &&& f.slot < t.1[d].homes@.len() && f.slot < t.1[d].last_fill@.len()
}

/// One of the first `n` entries that the list holds is the copy that entry `m` asks for.
spec fn has_own(own: Seq<(usize, EventWork)>, t: Names, n: int, m: int) -> bool {
    exists|k: int| 0 <= k < n && is_copy((#[trigger] own[k]).1, t, m)
}

/// The copies among the first `n` entries that the list holds are those of the caller's first `j`
/// entries, and no others.
#[verifier::opaque]
spec fn named_copies_listed_below(t: Names, own: Seq<(usize, EventWork)>, n: int, j: int) -> bool {
    &&& forall|m: int| 0 <= m < j ==> #[trigger] has_own(own, t, n, m)
    &&& forall|k: int|
        0 <= k < n && touches_host_cache_slot((#[trigger] own[k]).1) ==> has_entry(own[k].1, t, j)
}

/// `named_copies_listed_below` after one more entry of the list, which uses no host cache slot.
proof fn lemma_upto_other(t: Names, own: Seq<(usize, EventWork)>, n: int, j: int)
    requires
        named_copies_listed_below(t, own, n, j) && 0 <= n < own.len() && !touches_host_cache_slot(
            own[n].1,
        ),
    ensures
        named_copies_listed_below(t, own, n + 1, j),
{
    reveal(named_copies_listed_below);
    assert forall|m: int| 0 <= m < j implies #[trigger] has_own(own, t, n + 1, m) by {
        assert(has_own(own, t, n, m));
        let k = choose|k: int| 0 <= k < n && is_copy((#[trigger] own[k]).1, t, m);
        assert(0 <= k < n + 1 && is_copy(own[k].1, t, m));
    }
}

/// `named_copies_listed_below` after one more entry of the list, which is the caller's next copy.
proof fn lemma_upto_copy(t: Names, own: Seq<(usize, EventWork)>, n: int, j: int)
    requires
        named_copies_listed_below(t, own, n, j) && 0 <= n < own.len() && 0 <= j < t.3.len()
            && is_copy(own[n].1, t, j),
    ensures
        named_copies_listed_below(t, own, n + 1, j + 1),
{
    reveal(named_copies_listed_below);
    assert forall|m: int| 0 <= m < j + 1 implies #[trigger] has_own(own, t, n + 1, m) by {
        if m < j {
            assert(has_own(own, t, n, m));
            let k = choose|k: int| 0 <= k < n && is_copy((#[trigger] own[k]).1, t, m);
            assert(0 <= k < n + 1 && is_copy(own[k].1, t, m));
        } else {
            assert(is_copy(own[n].1, t, m));
        }
    }
    assert forall|k: int|
        0 <= k < n + 1 && touches_host_cache_slot((#[trigger] own[k]).1) implies has_entry(
        own[k].1,
        t,
        j + 1,
    ) by {
        if k == n {
            assert(is_copy(own[k].1, t, j));
        } else {
            assert(has_entry(own[k].1, t, j));
            let m = choose|m: int| 0 <= m < j && #[trigger] is_copy(own[k].1, t, m);
            assert(0 <= m < j + 1 && is_copy(own[k].1, t, m));
        }
    }
}

/// Once all entries that the list holds were compared, `copies_named` holds: the entries that the
/// list leaves out are launches.
proof fn lemma_all_named(works: WorkList, t: Names, at: Seq<RunAt>)
    requires
        holds_unsliced_events(works, at) && named_copies_listed_below(
            t,
            works.spec_unsliced_entries(),
            works.spec_unsliced_entries().len() as int,
            t.3.len() as int,
        ),
    ensures
        copies_named(t, works@),
{
    let (own, ws) = (works.spec_unsliced_entries(), works@);
    reveal(named_copies_listed_below);
    reveal(copies_named);
    assert forall|m: int| 0 <= m < t.3.len() implies #[trigger] has_item(ws, t, m) by {
        assert(has_own(own, t, own.len() as int, m));
        let k = choose|k: int| 0 <= k < own.len() && is_copy((#[trigger] own[k]).1, t, m);
        lemma_rest_entry(works, at, k);
        assert(is_copy(ws[own[k].0 as int], t, m));
    }
    assert forall|i: int|
        0 <= i < ws.len() && touches_host_cache_slot(#[trigger] ws[i]) implies has_entry(
        ws[i],
        t,
        t.3.len() as int,
    ) by {
        if forall|k: int|
            0 <= k < own.len() ==> (#[trigger] works.spec_unsliced_entries()[k]).0 != i {
            lemma_rest_slice(works, at, i);
        }
        let k = choose|k: int|
            0 <= k < own.len() && (#[trigger] works.spec_unsliced_entries()[k]).0 == i;
        lemma_rest_entry(works, at, k);
        assert(own[k].1 == ws[i]);
    }
}

/// Decides `is_copy` for the item and entry `j`.
fn copy_fits(
    w: &EventWork<'_>,
    from: (&[SlotTake], &SideIndices, &[HostCacheSlot]),
    table: &[HostCacheSlots],
    j: usize,
) -> (ok: bool)
    requires
        j < from.2@.len() && required_slots_exist((*from.1, table@, from.0@, from.2@)),
    ensures
        ok ==> is_copy(*w, (*from.1, table@, from.0@, from.2@), j as int),
{
    let ghost g: Names = (*from.1, table@, from.0@, from.2@);
    proof {
        assert(g.2.len() == g.3.len() && required_slot_exists(g, g.2[j as int], g.3[j as int])) by {
            reveal(required_slots_exist);
        }
        reveal(is_copy);
    }
    let (t, f) = (&from.0[j], &from.2[j]);
    assert(t.gpu < from.1.devices.len() && from.1.devices@[t.gpu as int] is Some);
    let Some(d) = from.1.devices[t.gpu as usize] else { return false };
    let there = match w.owner {
        LogOwner::Device(e) => e == d,
        LogOwner::Host(_) => false,
    };
    let at = &table[d].homes[f.slot as usize];
    there && match &w.work {
        Doing::Keep { dst, .. } => f.last_fill.is_none() && dst.same(at),
        Doing::RestoreCopy { src, .. } => f.last_fill.is_some() && src.same(at),
        _ => false,
    }
}

/// Decides `one_copy_direction` for the caller's list.
fn check_copy_direction(named_slots: &[HostCacheSlot]) -> (ok: bool)
    ensures
        ok ==> one_copy_direction(named_slots@),
{
    proof {
        reveal(one_copy_direction);
    }
    if named_slots.is_empty() {
        return true;
    }
    let out = named_slots[0].last_fill.is_none();
    let mut m: usize = 0;
    while m < named_slots.len()
        invariant
            m <= named_slots@.len(),
            forall|i: int| 0 <= i < m ==> (#[trigger] named_slots@[i]).last_fill is None == out,
        decreases named_slots@.len() - m,
    {
        if named_slots[m].last_fill.is_none() != out {
            return false;
        }
        m += 1;
    }
    true
}

/// **Compares the work list with what the caller named**, copy by copy, in the order of both. It
/// reads the entries that the list holds; those that it leaves out are launches.
pub(super) fn check_items(
    works: &WorkList<'_>,
    from: (&[SlotTake], &SideIndices, &[HostCacheSlot]),
    table: &[HostCacheSlots],
    at: Ghost<Seq<RunAt>>,
) -> (r: Result<(), (usize, HostCacheSlotRefusal)>)
    requires
        holds_unsliced_events(*works, at@) && required_slots_exist(
            (*from.1, table@, from.0@, from.2@),
        ),
    ensures
        r is Ok ==> copies_named((*from.1, table@, from.0@, from.2@), works@) && one_copy_direction(
            from.2@,
        ),
{
    let ghost t: Names = (*from.1, table@, from.0@, from.2@);
    let own = works.own();
    let (mut n, mut j): (usize, usize) = (0, 0);
    if !check_copy_direction(from.2) {
        return Err((0, HostCacheSlotRefusal::DirectionMismatch));
    }
    proof {
        reveal(named_copies_listed_below);
    }
    while n < own.len()
        invariant
            n <= own@.len() && j <= from.2@.len() && own@ == works.spec_unsliced_entries() && t == (
                *from.1,
                table@,
                from.0@,
                from.2@,
            ) && required_slots_exist(t),
            named_copies_listed_below(t, own@, n as int, j as int),
        decreases own@.len() - n,
    {
        let w = &own[n].1;
        if matches!(w.work, Doing::Keep { .. } | Doing::RestoreCopy { .. }) {
            if j >= from.2.len() {
                return Err((j, HostCacheSlotRefusal::Count));
            }
            if !copy_fits(w, from, table, j) {
                return Err((j, HostCacheSlotRefusal::Buffer));
            }
            proof {
                lemma_upto_copy(t, own@, n as int, j as int);
            }
            j += 1;
        } else {
            proof {
                lemma_upto_other(t, own@, n as int, j as int);
            }
        }
        n += 1;
    }
    if j != from.2.len() {
        return Err((j, HostCacheSlotRefusal::Count));
    }
    proof {
        lemma_all_named(*works, t, at@);
    }
    Ok(())
}

/// **The record uses every host cache slot that was taken for it**: on each GPU no more were taken
/// than it has copies.
#[verifier::opaque]
pub(super) open spec fn all_used<B: Backend>(
    took: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
) -> bool {
    forall|d: usize|
        d < took.len() ==> took[d as int].kept@.len() <= #[trigger] host_cache_copies_before(
            ws,
            d,
            ws.len() as int,
        )
}

/// No staging slot and no outbox was taken: a copy takes only host cache slots.
#[verifier::opaque]
pub(super) open spec fn only_host_cache_slots<B: Backend>(took: Seq<TransferSlots<B>>) -> bool {
    forall|d: int|
        0 <= d < took.len() ==> (#[trigger] took[d]).stage@.len() == 0 && took[d].reads@.len() == 0
}

/// Checks that the work list has as many copies on each GPU as slots were taken there.
pub(super) fn check_copy_counts<B: Backend>(
    works: &WorkList<'_>,
    took: &[TransferSlots<B>],
    at: Ghost<Seq<RunAt>>,
) -> (ok: bool)
    requires
        holds_unsliced_events(*works, at@),
    ensures
        ok ==> all_used(took@, works@) && forall|d: usize|
            d < took@.len() ==> #[trigger] host_cache_copies_before(works@, d, works@.len() as int)
                == took@[d as int].kept@.len(),
{
    let mut d: usize = 0;
    while d < took.len()
        invariant
            d <= took@.len() && holds_unsliced_events(*works, at@),
            forall|e: usize|
                e < d ==> #[trigger] host_cache_copies_before(works@, e, works@.len() as int)
                    == took@[e as int].kept@.len(),
        decreases took@.len() - d,
    {
        if count_host_cache_copies(works, d, at) != took[d].kept.len() {
            return false;
        }
        d += 1;
    }
    proof {
        reveal(all_used);
    }
    true
}

/// **What the steps before the runner say about the host cache slots**: a copy took the slots that
/// it names, and its work list copies them (`table.0`: the table before). Any other record left the
/// table unchanged.
#[verifier::opaque]
pub(super) open spec fn host_cache_slots_prepared<B: Backend>(
    copies: bool,
    t: (Seq<SlotTake>, SideIndices, Seq<HostCacheSlot>),
    table: (Seq<HostCacheSlots>, Seq<HostCacheSlots>),
    took: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    at: Seq<(int, AllocationRange)>,
) -> bool {
    if copies {
        table.0.len() > 0 && homes_and_fills_same(table.0, table.1) && took_named_slots::<B>(
            t.1,
            table.0,
            t.0,
            t.2,
            at,
            took,
        ) && copies_named((t.1, table.0, t.0, t.2), ws)
    } else {
        table.1 == table.0 && no_host_cache_slot(ws)
    }
}

/// A call that used no host cache slot and put no record on the list keeps the table right.
pub(super) proof fn lemma_host_cache_table_unchanged<B: Backend, K: HostKernel<B>>(
    host_cache_slots: Seq<HostCacheSlots>,
    p0: PathView<B, K>,
    p1: PathView<B, K>,
)
    requires
        host_cache_table_right(host_cache_slots, p0) && p1.lists.0 == p0.lists.0 && p1.lists.2
            == p0.lists.2 && (p1.sides.live() ==> p0.sides.live()),
        p1.sides.live() ==> p1.free.len() == p0.free.len() && forall|d: int|
            0 <= d < p0.free.len() ==> (#[trigger] p1.free[d]).kept@ == p0.free[d].kept@,
    ensures
        host_cache_table_right(host_cache_slots, p1),
{
    reveal(host_cache_table_right);
    if p1.sides.live() && host_cache_slots.len() > 0 {
        lemma_rows_kept::<B>(host_cache_slots, p0.free, p1.free);
    }
}

/// **The table entry of a GPU whose host cache slots were never used**: slot `n` is the `n`th of
/// its free list.
fn new_row<B: Backend>(kept: &[TrackedHostCacheSlot<B>]) -> (r: HostCacheSlots)
    requires
        kept@.len() < crate::session::path::host_cache_slot_table::SLOT_NOT_FREE,
    ensures
        crate::session::path::host_cache_slot_table::row_right::<B>(r, kept@) && r.homes@.len()
            == kept@.len(),
        forall|n: int|
            0 <= n < kept@.len() ==> #[trigger] r.homes@[n] == B::slot(&kept@[n].slot).range
                && r.last_fill@[n] is None,
{
    let len = kept.len();
    let mut host_cache_slots = HostCacheSlots {
        homes: Vec::with_capacity(len),
        nums: Vec::with_capacity(len),
        free_index: Vec::with_capacity(len),
        last_fill: Vec::with_capacity(len),
    };
    let mut n: usize = 0;
    while n < kept.len()
        invariant
            n <= kept@.len() && kept@.len()
                < crate::session::path::host_cache_slot_table::SLOT_NOT_FREE,
            host_cache_slots.homes@.len() == n && host_cache_slots.nums@.len() == n
                && host_cache_slots.free_index@.len() == n && host_cache_slots.last_fill@.len()
                == n,
            forall|i: int|
                0 <= i < n ==> #[trigger] host_cache_slots.homes@[i] == B::slot(
                    &kept@[i].slot,
                ).range && host_cache_slots.last_fill@[i] is None,
            forall|i: int| 0 <= i < n ==> #[trigger] host_cache_slots.nums@[i] == i,
            forall|i: int| 0 <= i < n ==> #[trigger] host_cache_slots.free_index@[i] == i,
        decreases kept@.len() - n,
    {
        host_cache_slots.homes.push(B::slot_range(&kept[n].slot));
        host_cache_slots.nums.push(n as u32);
        host_cache_slots.free_index.push(n as u32);
        host_cache_slots.last_fill.push(None);
        n += 1;
    }
    proof {
        reveal(crate::session::path::host_cache_slot_table::row_right);
        assert forall|p: int| 0 <= p < kept@.len() implies (#[trigger] host_cache_slots.nums@[p])
            < host_cache_slots.free_index@.len() && B::slot(&kept@[p].slot).range
            == host_cache_slots.homes@[host_cache_slots.nums@[p] as int]
            && host_cache_slots.free_index@[host_cache_slots.nums@[p] as int] == p by {
            let _ = host_cache_slots.homes@[p];
            let _ = host_cache_slots.free_index@[p];
        }
        assert forall|i: int|
            0 <= i < host_cache_slots.free_index@.len()
                && #[trigger] host_cache_slots.free_index@[i]
                != crate::session::path::host_cache_slot_table::SLOT_NOT_FREE implies host_cache_slots.free_index@[i]
            < kept@.len() && host_cache_slots.nums@[host_cache_slots.free_index@[i] as int]
            == i by {
            let _ = host_cache_slots.nums@[i];
        }
    }
    host_cache_slots
}

impl HostCacheSlotTable {
    /// **The table at startup**: slot `n` of each GPU is the `n`th of its free list, and no record
    /// has filled any. Without host cache slots the table has no entry.
    pub(super) fn opened<B: Backend>(free: &[TransferSlots<B>]) -> (r: HostCacheSlotTable)
        ensures
            r.by_gpu@.len() > 0 ==> table_right::<B>(r.by_gpu@, free@) && forall|d: int|
                0 <= d < free@.len() ==> (#[trigger] r.by_gpu@[d]).homes@.len()
                    == free@[d].kept@.len(),
            r.by_gpu@.len() > 0 ==> forall|d: int, n: int|
                0 <= d < free@.len() && 0 <= n < free@[d].kept@.len()
                    ==> #[trigger] r.by_gpu@[d].homes@[n] == B::slot(&free@[d].kept@[n].slot).range
                    && r.by_gpu@[d].last_fill@[n] is None,
    {
        let mut rows: Vec<HostCacheSlots> = Vec::with_capacity(free.len());
        let mut any = false;
        let mut d: usize = 0;
        proof {
            reveal(table_right);
        }
        while d < free.len()
            invariant
                d <= free@.len() && rows@.len() == d,
                forall|e: int|
                    0 <= e < d ==> crate::session::path::host_cache_slot_table::row_right::<B>(
                        #[trigger] rows@[e],
                        free@[e].kept@,
                    ),
                forall|e: int|
                    0 <= e < d ==> (#[trigger] rows@[e]).homes@.len() == free@[e].kept@.len(),
                // Two invariants, since each needs its own trigger.
                forall|e: int, n: int|
                    0 <= e < d && 0 <= n < free@[e].kept@.len() ==> #[trigger] rows@[e].homes@[n]
                        == B::slot(&free@[e].kept@[n].slot).range,
                forall|e: int, n: int|
                    0 <= e < d && 0 <= n < free@[e].kept@.len() ==> (
                    #[trigger] rows@[e].last_fill@[n]) is None,
            decreases free@.len() - d,
        {
            let kept = &free[d].kept;
            if kept.len() >= crate::session::path::host_cache_slot_table::SLOT_NOT_FREE as usize {
                return HostCacheSlotTable { by_gpu: Vec::new(), out: VecDeque::new() };
            }
            any = any || !kept.is_empty();
            let row = new_row::<B>(kept.as_slice());
            let ghost row0 = row;
            let ghost rows0 = rows@;
            rows.push(row);
            proof {
                assert forall|e: int| 0 <= e <= d implies #[trigger] rows@[e] == if e < d {
                    rows0[e]
                } else {
                    row0
                } by {}
                assert forall|e: int, n: int|
                    0 <= e <= d && 0 <= n
                        < free@[e].kept@.len() implies #[trigger] rows@[e].homes@[n] == B::slot(
                    &free@[e].kept@[n].slot,
                ).range by {
                    assert(rows@[e] == if e < d {
                        rows0[e]
                    } else {
                        row0
                    });
                }
                assert forall|e: int, n: int| 0 <= e <= d && 0 <= n < free@[e].kept@.len() implies (
                #[trigger] rows@[e].last_fill@[n]) is None by {
                    assert(rows@[e] == if e < d {
                        rows0[e]
                    } else {
                        row0
                    });
                    assert(e == d ==> row0.homes@[n] == B::slot(&free@[e].kept@[n].slot).range);
                }
            }
            d += 1;
        }
        if !any {
            rows.clear();
        }
        HostCacheSlotTable { by_gpu: rows, out: VecDeque::new() }
    }

    /// Each GPU's entry is right for the head of its free list, as far as the entry has numbers for
    /// it.
    spec fn numbered_slots_match_lists<B: Backend>(
        host_cache_slots: Seq<HostCacheSlots>,
        free: Seq<TransferSlots<B>>,
    ) -> bool {
        host_cache_slots.len() == free.len() && forall|d: int|
            0 <= d < host_cache_slots.len() ==> (#[trigger] host_cache_slots[d]).nums@.len()
                <= free[d].kept@.len() && crate::session::path::host_cache_slot_table::row_right::<
                B,
            >(host_cache_slots[d], free[d].kept@.take(host_cache_slots[d].nums@.len() as int))
    }

    /// **Updates the table after the submission whose last record is `last` has finished.** If it
    /// was a copy, its slots are on the free lists again, behind those that were there (`was`), the
    /// last slot of the copy first, and each gets its place. If one of them is not the slot that
    /// the copy held, the table has no entry from then on, and the next copy is refused with
    /// [`HostCacheSlotRefusal::TableLost`].
    #[allow(clippy::len_zero, reason = "Verus has no specification for VecDeque::is_empty")]
    pub(super) fn back<B: Backend>(
        &mut self,
        last: u64,
        free: &[TransferSlots<B>],
        was: Ghost<Seq<TransferSlots<B>>>,
    )
        requires
            old(self).by_gpu@.len() > 0 ==> table_right::<B>(old(self).by_gpu@, was@),
            host_cache_slots_extend(was@, free@),
        ensures
            final(self).by_gpu@.len() > 0 ==> table_right::<B>(final(self).by_gpu@, free@)
                && homes_and_fills_same(old(self).by_gpu@, final(self).by_gpu@),
    {
        if self.by_gpu.is_empty() {
            return;
        }
        let ghost r0 = self.by_gpu@;
        proof {
            reveal(table_right);
            reveal(host_cache_slots_extend);
            assert forall|d: int| 0 <= d < r0.len() implies (#[trigger] r0[d]).nums@.len()
                <= free@[d].kept@.len() && crate::session::path::host_cache_slot_table::row_right::<
                B,
            >(r0[d], free@[d].kept@.take(r0[d].nums@.len() as int)) by {
                assert(crate::session::path::host_cache_slot_table::row_right::<B>(
                    r0[d],
                    was@[d].kept@,
                ));
                assert(was@[d].kept@.is_prefix_of(free@[d].kept@));
                reveal(crate::session::path::host_cache_slot_table::row_right);
                assert(free@[d].kept@.take(r0[d].nums@.len() as int) =~= was@[d].kept@);
            }
        }
        let mut held: Vec<(usize, u32)> = Vec::new();
        let is_copy = self.out.len() > 0 && self.out[0].0 == last;
        if is_copy {
            if let Some(x) = self.out.pop_front() {
                held = x.1;
            }
        }
        while let Some((d, n)) = held.pop()
            invariant
                Self::numbered_slots_match_lists::<B>(self.by_gpu@, free@) && homes_and_fills_same(
                    r0,
                    self.by_gpu@,
                ) && r0.len() > 0,
            decreases held@.len(),
        {
            let ghost r1 = self.by_gpu@;
            if d >= self.by_gpu.len() || self.by_gpu[d].nums.len() >= free[d].kept.len() {
                self.by_gpu.clear();
                return;
            }
            let mut host_cache_slots = self.by_gpu.remove(d);
            let ok = host_cache_slots.put::<B>(n, free[d].kept.as_slice());
            let ghost row1 = host_cache_slots;
            self.by_gpu.insert(d, host_cache_slots);
            if !ok {
                self.by_gpu.clear();
                return;
            }
            proof {
                assert(self.by_gpu@ =~= r1.update(d as int, row1));
            }
        }
        let mut d: usize = 0;
        while d < self.by_gpu.len()
            invariant
                d <= self.by_gpu@.len() && Self::numbered_slots_match_lists::<B>(
                    self.by_gpu@,
                    free@,
                ) && homes_and_fills_same(r0, self.by_gpu@),
                forall|e: int|
                    0 <= e < d ==> (#[trigger] self.by_gpu@[e]).nums@.len() == free@[e].kept@.len(),
            decreases self.by_gpu@.len() - d,
        {
            if self.by_gpu[d].nums.len() != free[d].kept.len() {
                self.by_gpu.clear();
                return;
            }
            d += 1;
        }
        proof {
            assert forall|e: int|
                0 <= e
                    < self.by_gpu@.len() implies crate::session::path::host_cache_slot_table::row_right::<
                B,
            >(#[trigger] self.by_gpu@[e], free@[e].kept@) by {
                assert(free@[e].kept@.take(self.by_gpu@[e].nums@.len() as int) =~= free@[e].kept@);
            }
        }
    }
}

/// **At startup the table is right**: each slot is one of the arena's, and no two of those share a
/// byte.
pub(super) proof fn lemma_host_cache_table_at_start<B: Backend, K: HostKernel<B>>(
    host_cache_slots: Seq<HostCacheSlots>,
    p: PathView<B, K>,
)
    requires
        path_slots_valid(p),
        host_cache_slots.len() > 0 ==> table_right::<B>(host_cache_slots, p.free) && forall|d: int|
            0 <= d < p.free.len() ==> (#[trigger] host_cache_slots[d]).homes@.len()
                == p.free[d].kept@.len(),
        host_cache_slots.len() > 0 ==> forall|d: int, n: int|
            0 <= d < p.free.len() && 0 <= n < p.free[d].kept@.len()
                ==> #[trigger] host_cache_slots[d].homes@[n] == B::slot(
                &p.free[d].kept@[n].slot,
            ).range && host_cache_slots[d].last_fill@[n] is None,
    ensures
        host_cache_table_right(host_cache_slots, p),
{
    reveal(host_cache_table_right);
    if p.sides.live() && host_cache_slots.len() > 0 {
        assert(all_apart(free_ranges(p.free) + p.busy) && apart_whole(free_ranges(p.free) + p.busy))
            by {
            reveal(slots_right);
            reveal(slots_owned);
        }
        lemma_joined(free_ranges(p.free), p.busy);
        broadcast use vstd::multiset::group_multiset_axioms;

        assert(free_ranges(p.free).to_multiset().subset_of(
            (free_ranges(p.free) + p.busy).to_multiset(),
        ));
        lemma_part_apart(free_ranges(p.free) + p.busy, free_ranges(p.free));
        assert(forall|d: int|
            0 <= d < host_cache_slots.len() ==> (#[trigger] host_cache_slots[d]).homes@.len()
                == p.free[d].kept@.len() && host_cache_slots[d].last_fill@.len()
                == host_cache_slots[d].homes@.len()) by {
            reveal(table_right);
            assert forall|d: int| 0 <= d < host_cache_slots.len() implies (
            #[trigger] host_cache_slots[d]).homes@.len() == p.free[d].kept@.len()
                && host_cache_slots[d].last_fill@.len() == host_cache_slots[d].homes@.len() by {
                assert(crate::session::path::host_cache_slot_table::row_right::<B>(
                    host_cache_slots[d],
                    p.free[d].kept@,
                ));
                reveal(crate::session::path::host_cache_slot_table::row_right);
            }
        }
        assert(p.free.len() == host_cache_slots.len()) by {
            reveal(table_right);
        }
        assert(slot_ranges_distinct(host_cache_slots)) by {
            reveal(slot_ranges_distinct);
            assert forall|d: int, n: int, e: int, m: int|
                0 <= d < host_cache_slots.len() && 0 <= e < host_cache_slots.len() && 0 <= n
                    < host_cache_slots[d].homes@.len() && 0 <= m < host_cache_slots[e].homes@.len()
                    && (#[trigger] host_cache_slots[d].homes@[n]).addrs() == (
                #[trigger] host_cache_slots[e].homes@[m]).addrs() implies d == e && n == m by {
                lemma_two_host_cache_slots(p.free, (d, n), (e, m));
            }
        }
        assert(table_filled(host_cache_slots, (p.lists.0, p.lists.2))) by {
            reveal(table_filled);
            assert forall|d: int, n: int|
                0 <= d < host_cache_slots.len() && 0 <= n
                    < host_cache_slots[d].last_fill@.len() implies n
                < host_cache_slots[d].homes@.len() && ((
            #[trigger] host_cache_slots[d].last_fill@[n]) matches Some(by) ==> was_last_fill(
                (p.lists.0, p.lists.2),
                host_cache_slots[d].homes@[n],
                by,
            )) by {
                let _ = host_cache_slots[d].homes@[n];
            }
        }
    }
}

/// The table stays right for other free lists with the same host cache slots.
pub(super) proof fn lemma_rows_kept<B: Backend>(
    host_cache_slots: Seq<HostCacheSlots>,
    a: Seq<TransferSlots<B>>,
    b: Seq<TransferSlots<B>>,
)
    requires
        table_right::<B>(host_cache_slots, a) && a.len() == b.len() && forall|d: int|
            0 <= d < a.len() ==> (#[trigger] b[d]).kept@ == a[d].kept@,
    ensures
        table_right::<B>(host_cache_slots, b),
{
    reveal(table_right);
    assert forall|d: int|
        0 <= d
            < host_cache_slots.len() implies crate::session::path::host_cache_slot_table::row_right::<
        B,
    >(#[trigger] host_cache_slots[d], b[d].kept@) by {
        assert(b[d].kept@ == a[d].kept@);
    }
}

/// The slots that a copy holds, by GPU and slot number, in the order of its list.
pub(super) fn slots_held(from: (&[SlotTake], &SideIndices, &[HostCacheSlot])) -> (r: Vec<
    (usize, u32),
>)
    requires
        from.0@.len() == from.2@.len(),
{
    let mut r = Vec::with_capacity(from.2.len());
    let mut m: usize = 0;
    while m < from.2.len()
        invariant
            m <= from.2@.len() == from.0@.len(),
        decreases from.2@.len() - m,
    {
        if let Some(Some(d)) = from.1.devices.get(from.0[m].gpu as usize) {
            r.push((*d, from.2[m].slot));
        }
        m += 1;
    }
    r
}

/// Some entry before `m` fills slot `n` of GPU `d` from buffer `b`.
pub(super) open spec fn fills_it(
    side_indices: SideIndices,
    takes: Seq<SlotTake>,
    named_slots: Seq<HostCacheSlot>,
    m: int,
    d: int,
    n: int,
    b: u64,
) -> bool {
    exists|j: int|
        0 <= j < m && (#[trigger] named_slots[j]).last_fill is None && dev_of(
            side_indices,
            takes[j],
        ) == d && named_slots[j].slot == n && named_slots[j].buffer == b
}

/// **`b` is the table `a` after record `k` has filled what the first `m` entries name**: those
/// slots are that record's, and the others are unchanged.
#[verifier::opaque]
pub(super) open spec fn filled_by_now(
    side_indices: SideIndices,
    takes: Seq<SlotTake>,
    named_slots: Seq<HostCacheSlot>,
    k: u64,
    m: int,
    a: Seq<HostCacheSlots>,
    b: Seq<HostCacheSlots>,
) -> bool {
    &&& b.len() == a.len() && forall|d: int|
        0 <= d < a.len() ==> (#[trigger] b[d]).homes@ == a[d].homes@ && b[d].nums@ == a[d].nums@
            && b[d].free_index@ == a[d].free_index@ && b[d].last_fill@.len()
            == a[d].last_fill@.len()
    &&& forall|d: int, n: int|
        0 <= d < a.len() && 0 <= n < a[d].last_fill@.len() ==> {
            ||| (#[trigger] b[d].last_fill@[n]) == a[d].last_fill@[n] && forall|c: u64|
                !#[trigger] fills_it(side_indices, takes, named_slots, m, d, n, c)
            ||| exists|c: u64|
                b[d].last_fill@[n] == Some((k, c)) && #[trigger] fills_it(
                    side_indices,
                    takes,
                    named_slots,
                    m,
                    d,
                    n,
                    c,
                )
        }
}

/// `filled_by_now` keeps the lengths of the table.
proof fn lemma_filled_lens(t: Names, k: u64, m: int, b: Seq<HostCacheSlots>)
    requires
        filled_by_now(t.0, t.2, t.3, k, m, t.1, b),
    ensures
        b.len() == t.1.len() && forall|d: int|
            0 <= d < b.len() ==> (#[trigger] b[d]).last_fill@.len() == t.1[d].last_fill@.len(),
{
    reveal(filled_by_now);
}

/// `filled_by_now` after one entry more, which fills nothing.
proof fn lemma_fill_none(t: Names, k: u64, m: int, b: Seq<HostCacheSlots>)
    requires
        filled_by_now(t.0, t.2, t.3, k, m, t.1, b) && 0 <= m < t.3.len()
            && t.3[m].last_fill is Some,
    ensures
        filled_by_now(t.0, t.2, t.3, k, m + 1, t.1, b),
{
    reveal(filled_by_now);
    assert forall|d: int, n: int, c: u64| #[trigger]
        fills_it(t.0, t.2, t.3, m + 1, d, n, c) == fills_it(t.0, t.2, t.3, m, d, n, c) by {}
    assert forall|d: int, n: int| 0 <= d < t.1.len() && 0 <= n < t.1[d].last_fill@.len() implies {
        ||| (#[trigger] b[d].last_fill@[n]) == t.1[d].last_fill@[n] && forall|c: u64|
            !#[trigger] fills_it(t.0, t.2, t.3, m + 1, d, n, c)
        ||| exists|c: u64|
            b[d].last_fill@[n] == Some((k, c)) && #[trigger] fills_it(t.0, t.2, t.3, m + 1, d, n, c)
    } by {
        if exists|c: u64|
            b[d].last_fill@[n] == Some((k, c)) && #[trigger] fills_it(t.0, t.2, t.3, m, d, n, c) {
            let c = choose|c: u64|
                b[d].last_fill@[n] == Some((k, c)) && #[trigger] fills_it(
                    t.0,
                    t.2,
                    t.3,
                    m,
                    d,
                    n,
                    c,
                );
            assert(fills_it(t.0, t.2, t.3, m + 1, d, n, c));
        }
    }
}

/// `filled_by_now` after one entry more, whose slot record `k` fills. `host_cache_slots` is its
/// GPU's entry afterwards.
proof fn lemma_fill_one(
    t: Names,
    k: u64,
    m: int,
    b: Seq<HostCacheSlots>,
    host_cache_slots: HostCacheSlots,
)
    requires
        filled_by_now(t.0, t.2, t.3, k, m, t.1, b) && 0 <= m < t.3.len() && t.3[m].last_fill is None
            && required_slots_exist(t),
        ({
            let (d, s) = (dev_of(t.0, t.2[m]), t.3[m].slot as int);
            host_cache_slots.homes@ == b[d].homes@ && host_cache_slots.nums@ == b[d].nums@
                && host_cache_slots.free_index@ == b[d].free_index@ && host_cache_slots.last_fill@
                == b[d].last_fill@.update(s, Some((k, t.3[m].buffer)))
        }),
    ensures
        filled_by_now(
            t.0,
            t.2,
            t.3,
            k,
            m + 1,
            t.1,
            b.update(dev_of(t.0, t.2[m]), host_cache_slots),
        ),
{
    let (d0, s0) = (dev_of(t.0, t.2[m]), t.3[m].slot as int);
    let b2 = b.update(d0, host_cache_slots);
    reveal(filled_by_now);
    assert(required_slot_exists(t, t.2[m], t.3[m])) by {
        reveal(required_slots_exist);
    }
    assert forall|d: int, n: int| 0 <= d < t.1.len() && 0 <= n < t.1[d].last_fill@.len() implies {
        ||| (#[trigger] b2[d].last_fill@[n]) == t.1[d].last_fill@[n] && forall|c: u64|
            !#[trigger] fills_it(t.0, t.2, t.3, m + 1, d, n, c)
        ||| exists|c: u64|
            b2[d].last_fill@[n] == Some((k, c)) && #[trigger] fills_it(
                t.0,
                t.2,
                t.3,
                m + 1,
                d,
                n,
                c,
            )
    } by {
        let _ = b[d].last_fill@[n];
        if d == d0 && n == s0 {
            assert(fills_it(t.0, t.2, t.3, m + 1, d, n, t.3[m].buffer));
        } else {
            assert(b2[d].last_fill@[n] == b[d].last_fill@[n]);
            assert forall|c: u64| #[trigger]
                fills_it(t.0, t.2, t.3, m + 1, d, n, c) implies fills_it(
                t.0,
                t.2,
                t.3,
                m,
                d,
                n,
                c,
            ) by {}
            if exists|c: u64|
                b[d].last_fill@[n] == Some((k, c)) && #[trigger] fills_it(
                    t.0,
                    t.2,
                    t.3,
                    m,
                    d,
                    n,
                    c,
                ) {
                let c = choose|c: u64|
                    b[d].last_fill@[n] == Some((k, c)) && #[trigger] fills_it(
                        t.0,
                        t.2,
                        t.3,
                        m,
                        d,
                        n,
                        c,
                    );
                assert(fills_it(t.0, t.2, t.3, m + 1, d, n, c));
            }
        }
    }
}

/// `filled_by_now` before the first entry.
proof fn lemma_fill_start(t: Names, k: u64)
    requires
        required_slots_exist(t),
    ensures
        t.2.len() == t.3.len() && filled_by_now(t.0, t.2, t.3, k, 0, t.1, t.1),
{
    reveal(filled_by_now);
    reveal(required_slots_exist);
    assert forall|d: int, n: int, c: u64| !#[trigger] fills_it(t.0, t.2, t.3, 0, d, n, c) by {}
}

/// Notes which record and buffer filled slot `n` of GPU `d` last.
fn set_filled(table: &mut Vec<HostCacheSlots>, d: usize, n: usize, by: (u64, u64))
    requires
        d < old(table)@.len() && n < old(table)@[d as int].last_fill@.len(),
    ensures
        ({
            let (a, b) = (old(table)@[d as int], final(table)@[d as int]);
            &&& final(table)@ == old(table)@.update(d as int, b)
            &&& b.homes@ == a.homes@ && b.nums@ == a.nums@ && b.free_index@ == a.free_index@
                && b.last_fill@ == a.last_fill@.update(n as int, Some(by))
        }),
{
    let ghost t0 = table@;
    let mut host_cache_slots = table.remove(d);
    host_cache_slots.last_fill.set(n, Some(by));
    let ghost r = host_cache_slots;
    table.insert(d, host_cache_slots);
    assert(table@ =~= t0.update(d as int, r));
}

/// Notes that record `k` filled the slots that the caller named for it to fill.
pub(super) fn note_fills(
    table: &mut Vec<HostCacheSlots>,
    from: (&[SlotTake], &SideIndices, &[HostCacheSlot]),
    k: u64,
)
    requires
        required_slots_exist((*from.1, old(table)@, from.0@, from.2@)),
    ensures
        filled_by_now(
            *from.1,
            from.0@,
            from.2@,
            k,
            from.2@.len() as int,
            old(table)@,
            final(table)@,
        ),
{
    let ghost t: Names = (*from.1, table@, from.0@, from.2@);
    let (takes, side_indices, named_slots) = from;
    let mut m: usize = 0;
    proof {
        lemma_fill_start(t, k);
    }
    while m < named_slots.len()
        invariant
            m <= named_slots@.len() && named_slots@.len() == takes@.len() && t.0 == *side_indices
                && t.2 == takes@ && t.3 == named_slots@ && required_slots_exist(t) && t.1 == old(
                table,
            )@,
            filled_by_now(t.0, t.2, t.3, k, m as int, t.1, table@),
        decreases named_slots@.len() - m,
    {
        let f = &named_slots[m];
        let ghost t1 = table@;
        proof {
            lemma_filled_lens(t, k, m as int, t1);
            assert(required_slot_exists(t, t.2[m as int], t.3[m as int])) by {
                reveal(required_slots_exist);
            }
        }
        if f.last_fill.is_none() {
            assert(takes@[m as int].gpu < side_indices.devices.len() && t.2[m as int]
                == takes@[m as int]);
            if let Some(d) = side_indices.devices[takes[m].gpu as usize] {
                assert(d == dev_of(t.0, t.2[m as int]) && d < table@.len());
                set_filled(table, d, f.slot as usize, (k, f.buffer));
                proof {
                    lemma_fill_one(t, k, m as int, t1, table@[d as int]);
                }
            }
        } else {
            proof {
                lemma_fill_none(t, k, m as int, t1);
            }
        }
        m += 1;
    }
}

// ---------------------------------------------------------------- What the list says of the slots
// with one record more
/// The base of a buffer that was given a slot is the slot's address.
proof fn lemma_base_at(args: Args, at: Seq<(int, AllocationRange)>, j: int)
    requires
        0 <= j < at.len(),
        forall|a: int, b: int|
            0 <= a < b < at.len() ==> (#[trigger] at[a]).0 != (#[trigger] at[b]).0,
        forall|a: int| 0 <= a < at.len() ==> 0 <= (#[trigger] at[a]).0,
    ensures
        ({
            let (x, b) = (args_with_slots(args, at), BufferId(at[j].0 as nat));
            x.base.contains_key(b) && x.base[b] == Addr {
                device: DeviceId(at[j].1.device as nat),
                offset: at[j].1.first as int,
            }
        }),
    decreases at.len(),
{
    let less = at.drop_last();
    if j < less.len() {
        assert forall|a: int, b: int| 0 <= a < b < less.len() implies (#[trigger] less[a]).0 != (
        #[trigger] less[b]).0 by {
            assert(less[a] == at[a] && less[b] == at[b]);
        }
        assert forall|a: int| 0 <= a < less.len() implies 0 <= (#[trigger] less[a]).0 by {
            assert(less[a] == at[a]);
        }
        lemma_base_at(args, less, j);
        assert(at[j].0 != at[at.len() - 1].0);
        assert(BufferId(at[j].0 as nat) != BufferId(at.last().0 as nat));
    }
}

/// A record that does not fill the slot at `r` leaves `was_last_fill` true.
proof fn lemma_filled_quiet(
    l: Lists,
    x: InvocationSubmission<'static>,
    s: SubmittedInvocation,
    r: DevRange,
    by: (u64, u64),
)
    requires
        was_last_fill(l, r, by),
        forall|i: int| !#[trigger] fills_slot(l.0.push(x), r.addrs(), (l.0.len() as int, i)),
    ensures
        was_last_fill((l.0.push(x), l.1.push(s)), r, by),
{
    reveal(was_last_fill);
    let (l2, j) = ((l.0.push(x), l.1.push(s)), by.0 as int);
    let i = choose|i: int| #[trigger] fills_slot(l.0, r.addrs(), (j, i));
    assert(l2.0[j] == l.0[j] && l2.1[j] == l.1[j]);
    assert(fills_slot(l2.0, r.addrs(), (j, i)));
    assert forall|u: (int, int)| #[trigger] fills_slot(l2.0, r.addrs(), u) implies u.0 <= j by {
        if u.0 < l.0.len() {
            assert(l2.0[u.0] == l.0[u.0]);
            assert(fills_slot(l.0, r.addrs(), u));
        } else {
            assert(!fills_slot(l2.0, r.addrs(), (l.0.len() as int, u.1)));
        }
    }
}

/// **After a record that uses no host cache slot** the table is still right about who filled each
/// slot.
pub(super) proof fn lemma_table_quiet(
    host_cache_slots: Seq<HostCacheSlots>,
    l: Lists,
    x: InvocationSubmission<'static>,
    s: SubmittedInvocation,
)
    requires
        table_filled(host_cache_slots, l) && no_host_cache_slot(x.ws),
    ensures
        table_filled(host_cache_slots, (l.0.push(x), l.1.push(s))),
{
    reveal(table_filled);
    let l2 = (l.0.push(x), l.1.push(s));
    assert(l2.0[l.0.len() as int] == x);
    assert forall|d: int, n: int|
        0 <= d < host_cache_slots.len() && 0 <= n < host_cache_slots[d].last_fill@.len() implies n
        < host_cache_slots[d].homes@.len() && ((
    #[trigger] host_cache_slots[d].last_fill@[n]) matches Some(by) ==> was_last_fill(
        l2,
        host_cache_slots[d].homes@[n],
        by,
    )) by {
        if let Some(by) = host_cache_slots[d].last_fill@[n] {
            let r = host_cache_slots[d].homes@[n];
            assert forall|i: int|
                !#[trigger] fills_slot(l2.0, r.addrs(), (l.0.len() as int, i)) by {
                reveal(no_host_cache_slot);
            }
            lemma_filled_quiet(l, x, s, r, by);
        }
    }
}

/// **A copy that was submitted**, as the lemmas below read it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only the proofs read it"))]
pub(super) ghost struct SentCopy {
    /// The plan's takes, the side indices, and the caller's list.
    pub slot_context: (Seq<SlotTake>, SideIndices, Seq<HostCacheSlot>),
    /// The homes that its buffers were given.
    pub slot_homes: Seq<(int, AllocationRange)>,
    /// The lists before it.
    pub lists_before: Lists,
    /// Its entry on each.
    pub sent_record: InvocationSubmission<'static>,
    /// What it was written from.
    pub submitted_record: SubmittedInvocation,
    /// Its arguments before the slots.
    pub args: Args,
}

/// The slots that the copy took and its work list agree with the table and with the caller's list.
pub(super) open spec fn copy_fits_table(c: SentCopy, table: Seq<HostCacheSlots>) -> bool {
    let (t, at) = (c.slot_context, c.slot_homes);
    &&& t.0.len() == t.2.len() && at.len() == t.0.len() && took_listed(t.0, at)
        && c.submitted_record.args == args_with_slots(c.args, at) && c.sent_record.placed.len()
        == c.sent_record.ws.len()
    &&& forall|j: int|
        0 <= j < at.len() ==> take_has_named_slot(
            t.1,
            table,
            t.0[t.0.len() - 1 - j],
            t.2[t.0.len() - 1 - j],
            (#[trigger] at[j]).1,
        )
    &&& forall|a: int, b: int|
        0 <= a < b < t.0.len() ==> (#[trigger] t.0[a]).buffer != (#[trigger] t.0[b]).buffer
    &&& copies_named((t.1, table, t.0, t.2), c.sent_record.ws)
}

/// The buffer of entry `m` lies at the slot that the entry names.
proof fn lemma_named_base(g: SentCopy, table: Seq<HostCacheSlots>, m: int)
    requires
        copy_fits_table(g, table),
        0 <= m < g.slot_context.0.len(),
    ensures
        ({
            let (d, n, b) = (
                dev_of(g.slot_context.1, g.slot_context.0[m]),
                g.slot_context.2[m].slot as int,
                BufferId(g.slot_context.2[m].buffer as nat),
            );
            &&& 0 <= d < table.len() && n < table[d].homes@.len() && n < table[d].last_fill@.len()
                && g.slot_context.2[m].buffer == g.slot_context.0[m].buffer
            &&& g.submitted_record.args.base.contains_key(b) && g.submitted_record.args.base[b]
                == range_of_take(
                g.slot_context.1,
                table,
                g.slot_context.0,
                g.slot_context.2,
                m,
            ).addr()
            &&& g.slot_context.2[m].last_fill is Some ==> table[d].last_fill@[n]
                == g.slot_context.2[m].last_fill
        }),
{
    let (t, at, l, x, s, args) = (
        g.slot_context,
        g.slot_homes,
        g.lists_before,
        g.sent_record,
        g.submitted_record,
        g.args,
    );
    let j = t.0.len() - 1 - m;
    reveal(took_listed);
    assert(at[j].0 == t.0[m].buffer);
    assert(take_has_named_slot(t.1, table, t.0[m], t.2[m], at[j].1));
    assert forall|a: int, b: int| 0 <= a < b < at.len() implies (#[trigger] at[a]).0 != (
    #[trigger] at[b]).0 by {
        assert(at[a].0 == t.0[t.0.len() - 1 - a].buffer && at[b].0 == t.0[t.0.len() - 1
            - b].buffer);
    }
    lemma_base_at(args, at, j);
}

/// The copy was the last to fill each slot that it filled.
proof fn lemma_newly_filled(g: SentCopy, table: Seq<HostCacheSlots>, k: u64, m: int)
    requires
        copy_fits_table(g, table) && 0 <= m < g.slot_context.0.len()
            && g.slot_context.2[m].last_fill is None && g.lists_before.0.len() == k
            && g.lists_before.1.len() == k,
    ensures
        was_last_fill(
            (g.lists_before.0.push(g.sent_record), g.lists_before.1.push(g.submitted_record)),
            range_of_take(g.slot_context.1, table, g.slot_context.0, g.slot_context.2, m),
            (k, g.slot_context.2[m].buffer),
        ),
{
    let (l2, r) = (
        (g.lists_before.0.push(g.sent_record), g.lists_before.1.push(g.submitted_record)),
        range_of_take(g.slot_context.1, table, g.slot_context.0, g.slot_context.2, m),
    );
    assert(l2.0[k as int] == g.sent_record && l2.1[k as int] == g.submitted_record);
    lemma_named_base(g, table, m);
    let i = lemma_copy_of(
        (g.slot_context.1, table, g.slot_context.0, g.slot_context.2),
        g.sent_record.ws,
        m,
    );
    reveal(is_copy);
    assert(fills_slot(l2.0, r.addrs(), (k as int, i)));
    reveal(was_last_fill);
}

/// An item that fills slot `n` of GPU `d` is the copy that an entry for that slot asked for.
proof fn lemma_fill_named(g: SentCopy, table: Seq<HostCacheSlots>, d: int, n: int, i: int)
    requires
        slot_ranges_distinct(table) && copy_fits_table(g, table),
        0 <= d < table.len() && 0 <= n < table[d].homes@.len() && 0 <= i < g.sent_record.ws.len(),
        g.sent_record.ws[i].work matches Doing::Keep { dst, .. } && dst.addrs()
            == table[d].homes@[n].addrs(),
    ensures
        exists|c: u64| #[trigger]
            fills_it(
                g.slot_context.1,
                g.slot_context.0,
                g.slot_context.2,
                g.slot_context.2.len() as int,
                d,
                n,
                c,
            ),
{
    let m = lemma_entry_of(
        (g.slot_context.1, table, g.slot_context.0, g.slot_context.2),
        g.sent_record.ws,
        i,
    );
    lemma_named_base(g, table, m);
    let (e, q) = (dev_of(g.slot_context.1, g.slot_context.0[m]), g.slot_context.2[m].slot as int);
    assert(g.slot_context.2[m].last_fill is None && table[e].homes@[q].addrs()
        == table[d].homes@[n].addrs()) by {
        reveal(is_copy);
    }
    assert(e == d && q == n) by {
        reveal(slot_ranges_distinct);
    }
    assert(fills_it(
        g.slot_context.1,
        g.slot_context.0,
        g.slot_context.2,
        g.slot_context.2.len() as int,
        d,
        n,
        g.slot_context.2[m].buffer,
    ));
}

/// A slot that the copy did not fill still has the filler that it had.
proof fn lemma_not_filled(g: SentCopy, table: Seq<HostCacheSlots>, d: int, n: int, by: (u64, u64))
    requires
        table_filled(table, g.lists_before) && slot_ranges_distinct(table) && copy_fits_table(
            g,
            table,
        ),
        0 <= d < table.len() && 0 <= n < table[d].last_fill@.len() && table[d].last_fill@[n]
            == Some(by),
        forall|c: u64|
            !#[trigger] fills_it(
                g.slot_context.1,
                g.slot_context.0,
                g.slot_context.2,
                g.slot_context.2.len() as int,
                d,
                n,
                c,
            ),
    ensures
        n < table[d].homes@.len() && was_last_fill(
            (g.lists_before.0.push(g.sent_record), g.lists_before.1.push(g.submitted_record)),
            table[d].homes@[n],
            by,
        ),
{
    let (l2, k) = (g.lists_before.0.push(g.sent_record), g.lists_before.0.len() as int);
    assert(n < table[d].homes@.len() && was_last_fill(g.lists_before, table[d].homes@[n], by)) by {
        reveal(table_filled);
    }
    let r = table[d].homes@[n];
    assert(l2[k] == g.sent_record);
    assert forall|i: int| !#[trigger] fills_slot(l2, r.addrs(), (k, i)) by {
        if fills_slot(l2, r.addrs(), (k, i)) {
            lemma_fill_named(g, table, d, n, i);
        }
    }
    lemma_filled_quiet(g.lists_before, g.sent_record, g.submitted_record, r, by);
}

/// **After a copy**, the copy is the filler of each slot that it filled, and each other slot has
/// the filler that it had. `by_gpu`: the table before the copy's fills were noted, and after.
pub(super) proof fn lemma_table_copied(
    g: SentCopy,
    by_gpu: (Seq<HostCacheSlots>, Seq<HostCacheSlots>),
    k: u64,
)
    requires
        table_filled(by_gpu.0, g.lists_before) && slot_ranges_distinct(by_gpu.0) && copy_fits_table(
            g,
            by_gpu.0,
        ),
        filled_by_now(
            g.slot_context.1,
            g.slot_context.0,
            g.slot_context.2,
            k,
            g.slot_context.2.len() as int,
            by_gpu.0,
            by_gpu.1,
        ),
        g.lists_before.0.len() == k && g.lists_before.1.len() == k,
    ensures
        table_filled(
            by_gpu.1,
            (g.lists_before.0.push(g.sent_record), g.lists_before.1.push(g.submitted_record)),
        ) && slot_ranges_distinct(by_gpu.1),
{
    let (t, l2, all) = (
        g.slot_context,
        (g.lists_before.0.push(g.sent_record), g.lists_before.1.push(g.submitted_record)),
        g.slot_context.2.len() as int,
    );
    assert(by_gpu.1.len() == by_gpu.0.len() && forall|d: int|
        0 <= d < by_gpu.0.len() ==> (#[trigger] by_gpu.1[d]).homes@ == by_gpu.0[d].homes@
            && by_gpu.1[d].last_fill@.len() == by_gpu.0[d].last_fill@.len()) by {
        reveal(filled_by_now);
    }
    assert(slot_ranges_distinct(by_gpu.1)) by {
        reveal(slot_ranges_distinct);
        assert forall|d: int, n: int, e: int, m: int|
            0 <= d < by_gpu.1.len() && 0 <= e < by_gpu.1.len() && 0 <= n < by_gpu.1[d].homes@.len()
                && 0 <= m < by_gpu.1[e].homes@.len() && (#[trigger] by_gpu.1[d].homes@[n]).addrs()
                == (#[trigger] by_gpu.1[e].homes@[m]).addrs() implies d == e && n == m by {
            assert(by_gpu.0[d].homes@[n].addrs() == by_gpu.0[e].homes@[m].addrs());
        }
    }
    assert forall|d: int, n: int|
        0 <= d < by_gpu.1.len() && 0 <= n < by_gpu.1[d].last_fill@.len() implies n
        < by_gpu.1[d].homes@.len() && ((#[trigger] by_gpu.1[d].last_fill@[n]) matches Some(by)
        ==> was_last_fill(l2, by_gpu.1[d].homes@[n], by)) by {
        assert(n < by_gpu.0[d].homes@.len()) by {
            reveal(table_filled);
            let _ = by_gpu.0[d].last_fill@[n];
        }
        if let Some(by) = by_gpu.1[d].last_fill@[n] {
            if exists|c: u64| by == (k, c) && #[trigger] fills_it(t.1, t.0, t.2, all, d, n, c) {
                let c = choose|c: u64|
                    by == (k, c) && #[trigger] fills_it(t.1, t.0, t.2, all, d, n, c);
                let m = choose|m: int|
                    0 <= m < all && (#[trigger] t.2[m]).last_fill is None && dev_of(t.1, t.0[m])
                        == d && t.2[m].slot == n && t.2[m].buffer == c;
                lemma_newly_filled(g, by_gpu.0, k, m);
            } else {
                assert(by_gpu.0[d].last_fill@[n] == Some(by) && forall|c: u64|
                    !#[trigger] fills_it(t.1, t.0, t.2, all, d, n, c)) by {
                    reveal(filled_by_now);
                }
                lemma_not_filled(g, by_gpu.0, d, n, by);
            }
        }
    }
    reveal(table_filled);
}

/// **What a copy restored is what the named record left there**: `restored_from_named_slots`, for
/// the path `p` whose last record is the copy.
pub(super) proof fn lemma_sent_back<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    plan: int,
    g: SentCopy,
    table: Seq<HostCacheSlots>,
)
    requires
        table_filled(table, g.lists_before) && slot_ranges_distinct(table) && copy_fits_table(
            g,
            table,
        ),
        g.lists_before.0.len() == g.lists_before.1.len() && p.lists.0 == g.lists_before.0.push(
            g.sent_record,
        ) && p.lists.2 == g.lists_before.1.push(g.submitted_record),
        // The slot is as long as its buffer.
        forall|m: int, n: int|
            0 <= m < g.slot_context.0.len() && #[trigger] const_len(
                p.opened.1.raw.plans@[plan].frame,
                (#[trigger] g.slot_context.0[m]).buffer as int,
                n,
            ) ==> n == range_of_take(
                g.slot_context.1,
                table,
                g.slot_context.0,
                g.slot_context.2,
                m,
            ).len() && n > 0,
    ensures
        restored_from_named_slots(p, g.lists_before.0.len() as int, plan, g.slot_context.2),
{
    let (t, at, l, x, s, args) = (
        g.slot_context,
        g.slot_homes,
        g.lists_before,
        g.sent_record,
        g.submitted_record,
        g.args,
    );
    reveal(restored_from_named_slots);
    let k = l.0.len() as int;
    assert(p.lists.0[k] == x && p.lists.2[k] == s);
    assert forall|m: int, n: int|
        0 <= m < t.2.len() && (#[trigger] t.2[m]).last_fill is Some && #[trigger] const_len(
            p.opened.1.raw.plans@[plan].frame,
            t.2[m].buffer as int,
            n,
        ) implies restored_from_slot(
        p,
        (t.2[m].last_fill->Some_0.0 as int, k),
        (BufferId(t.2[m].buffer as nat), BufferId(t.2[m].last_fill->Some_0.1 as nat)),
        n as nat,
    ) by {
        lemma_named_base(g, table, m);
        let (d, q, by) = (dev_of(t.1, t.0[m]), t.2[m].slot as int, t.2[m].last_fill->Some_0);
        let (r, j) = (table[d].homes@[q], by.0 as int);
        assert(const_len(p.opened.1.raw.plans@[plan].frame, t.0[m].buffer as int, n));
        assert(was_last_fill(l, r, by)) by {
            reveal(table_filled);
            assert(table[d].last_fill@[q] == Some(by));
        }
        reveal(was_last_fill);
        let i0 = choose|i: int| #[trigger] fills_slot(l.0, r.addrs(), (j, i));
        assert(p.lists.0[j] == l.0[j] && p.lists.2[j] == l.1[j]);
        assert(fills_slot(p.lists.0, r.addrs(), (j, i0)));
        let i1 = lemma_copy_of(
            (g.slot_context.1, table, g.slot_context.0, g.slot_context.2),
            g.sent_record.ws,
            m,
        );
        assert(g.sent_record.ws[i1].work matches Doing::RestoreCopy { src, .. } && src == r) by {
            reveal(is_copy);
        }
        assert(sends_slot(p.lists.0, r.addrs(), (k, i1)));
        assert forall|q2: int, i: int| j < q2 < k implies !(#[trigger] fills_slot(
            p.lists.0,
            r.addrs(),
            (q2, i),
        )) by {
            assert(p.lists.0[q2] == l.0[q2]);
            assert(!fills_slot(l.0, r.addrs(), (q2, i)));
        }
        reveal(restored_from_slot);
    }
}

} // verus!
