//! **The home of every allocation of every plan** ([`allocation_ranges_of_plans`]). An allocation
//! on a GPU has the home that the caller placed it at, and a slot has one of the homes of the
//! slots. An inbox or a weight has a home of its own without memory: a record names the bytes that
//! it reads there.
use super::refusal::PathRefused;
use super::sizes::{count_of, find_need, SlotNeed};
#[cfg(verus_keep_ghost)]
use super::{
    memory::slot_place,
    sizes::{alloc_proposed, range_indices_valid, lemma_proposed_more},
};
use crate::session::homes::kept::Ragged;
use crate::session::homes::{AllocationRangeKind, AllocationRange};
use crate::session::opened::load_ints::top_ints;
use crate::session::path::place::is_host_row;
use crate::session::path::take::{PlanTakes, SlotTake};
use coral_plan_ir::data::{DeploymentData, FrameData};
use coral_plan_analysis::frame_sizes::frame_sizes;
use coral_runtime_plugin::plugin::host_sources::HostAddresses;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    crate::session::{
        homes::{is_source, opened::host_row, slots::alone_first},
        host_writes::range_is_no_source,
        path::take::{slotless, take_asked, takes_asked},
    },
    coral_plan_analysis::frame_sizes::{sizes_of, span_ok},
    coral_spec::execution::memory::Args,
};

verus! {

/// **Each slot of plan `of.1` has the home of a slot of its length, and no other buffer needs a
/// slot.** This is `takes_right` without the plan's own facts, which `takes_asked` states, and
/// without the handles' GPUs.
#[verifier::opaque]
pub(super) open spec fn slots_have_ranges(
    of: (DeploymentData, int),
    list: Seq<AllocationRange>,
    at: Seq<usize>,
    ts: Seq<SlotTake>,
) -> bool {
    let f = of.0.plans@[of.1].frame;
    &&& at.len() == f.allocs@.len()
    &&& forall|i: int|
        0 <= i < ts.len() ==> range_is_no_source(f, at, list, (#[trigger] ts[i]).buffer as int)
            && list[at[f.buffers@[ts[i].buffer as int].alloc as int] as int].size == ts[i].len
    &&& forall|b: int|
        0 <= b < f.buffers@.len() && (forall|i: int|
            0 <= i < ts.len() ==> (#[trigger] ts[i]).buffer != b) ==> #[trigger] slotless(
            of,
            list,
            at,
            b,
        )
}

/// Slot `t` lies in allocation `a` of a plan with frame `f`.
// verus-lint: allow(no-new-open-spec): one lookup
pub(super) open spec fn slot_in_alloc(f: FrameData, t: SlotTake, a: int) -> bool {
    t.buffer < f.buffers@.len() && f.buffers@[t.buffer as int].alloc == a
}

/// Home `h` suits allocation `a` of plan `of.1`. For an allocation on a host, that is the
/// home of a slot of the same length as the slot that lies in it; if no slot lies in it, it is an
/// inbox or a weight.
#[verifier::opaque]
spec fn allocation_has_range(
    of: (DeploymentData, int),
    list: Seq<AllocationRange>,
    ts: Seq<SlotTake>,
    a: int,
    h: usize,
) -> bool {
    let f = of.0.plans@[of.1].frame;
    &&& h < list.len()
    &&& host_row(of.0, f.allocs@[a].device) ==> {
        ||| is_source(list[h as int]) && forall|i: int|
            0 <= i < ts.len() ==> !slot_in_alloc(f, #[trigger] ts[i], a)
        ||| !is_source(list[h as int]) && exists|i: int|
            0 <= i < ts.len() && slot_in_alloc(f, #[trigger] ts[i], a) && list[h as int].size
                == ts[i].len
    }
}

/// Each allocation of the plan has a suitable home (`allocation_has_range`), and each buffer lies
/// in an allocation.
#[verifier::opaque]
spec fn plan_placed(
    of: (DeploymentData, int),
    list: Seq<AllocationRange>,
    at: Seq<usize>,
    ts: Seq<SlotTake>,
) -> bool {
    let f = of.0.plans@[of.1].frame;
    &&& at.len() == f.allocs@.len()
    &&& forall|b: int|
        0 <= b < f.buffers@.len() ==> (#[trigger] f.buffers@[b]).alloc < f.allocs@.len()
    &&& forall|a: int| 0 <= a < at.len() ==> allocation_has_range(of, list, ts, a, #[trigger] at[a])
}

/// `b` is `a` followed by homes without memory: inboxes and weights on hosts.
// verus-lint: allow(no-new-open-spec): the promise of homes_of_plans on its list
pub(super) open spec fn more_sources(
    raw: DeploymentData,
    a: Seq<AllocationRange>,
    b: Seq<AllocationRange>,
) -> bool {
    a.is_prefix_of(b) && forall|i: int|
        a.len() <= i < b.len() ==> host_row(raw, (#[trigger] b[i]).device) && is_source(b[i])
}

/// `b` is `a` with more addresses reserved. No name was given yet.
// verus-lint: allow(no-new-open-spec): the promise of homes_of_plans on the names
pub(super) open spec fn set_aside(a: HostAddresses, b: HostAddresses) -> bool {
    &&& b.start() == b.next() && b.names().len() == 0 && b.sid() == a.sid()
    &&& b.loaded() == a.loaded() && a.start() <= b.start()
}

/// Homes added at the end leave `allocation_has_range` and `plan_placed` true.
proof fn lemma_longer(
    of: (DeploymentData, int),
    l: (Seq<AllocationRange>, Seq<AllocationRange>),
    at: Seq<usize>,
    ts: Seq<SlotTake>,
)
    requires
        l.0.is_prefix_of(l.1),
    ensures
        forall|a: int, h: usize| #[trigger]
            allocation_has_range(of, l.0, ts, a, h) ==> allocation_has_range(of, l.1, ts, a, h),
        plan_placed(of, l.0, at, ts) ==> plan_placed(of, l.1, at, ts),
{
    assert forall|a: int, h: usize| #[trigger]
        allocation_has_range(of, l.0, ts, a, h) implies allocation_has_range(of, l.1, ts, a, h) by {
        reveal(allocation_has_range);
        assert(l.1.subrange(0, l.0.len() as int)[h as int] == l.1[h as int]);
    }
    reveal(plan_placed);
}

/// **`slots_have_ranges` follows from the homes of the allocations.** A slot is alone in its
/// allocation, so the slot that the allocation's home was chosen for is this one.
proof fn lemma_slots_have_ranges(
    of: (DeploymentData, int),
    list: Seq<AllocationRange>,
    at: Seq<usize>,
    ts: Seq<SlotTake>,
)
    requires
        plan_placed(of, list, at, ts) && takes_asked(of, ts),
    ensures
        slots_have_ranges(of, list, at, ts),
{
    let f = of.0.plans@[of.1].frame;
    reveal(plan_placed);
    reveal(takes_asked);
    assert forall|i: int| 0 <= i < ts.len() implies range_is_no_source(
        f,
        at,
        list,
        (#[trigger] ts[i]).buffer as int,
    ) && list[at[f.buffers@[ts[i].buffer as int].alloc as int] as int].size == ts[i].len by {
        assert(take_asked(of, ts[i]));
        reveal(take_asked);
        reveal(alone_first);
        let a = f.buffers@[ts[i].buffer as int].alloc as int;
        assert(allocation_has_range(of, list, ts, a, at[a]));
        reveal(allocation_has_range);
        assert(slot_in_alloc(f, ts[i], a));
        let j = choose|j: int|
            0 <= j < ts.len() && slot_in_alloc(f, #[trigger] ts[j], a) && list[at[a] as int].size
                == ts[j].len;
        assert(ts[j].buffer == ts[i].buffer);
        assert(i == j);
    }
    assert forall|b: int|
        0 <= b < f.buffers@.len() && (forall|i: int|
            0 <= i < ts.len() ==> (#[trigger] ts[i]).buffer != b) implies #[trigger] slotless(
        of,
        list,
        at,
        b,
    ) by {
        let a = f.buffers@[b].alloc as int;
        assert(allocation_has_range(of, list, ts, a, at[a]));
        reveal(allocation_has_range);
        reveal(slotless);
        if host_row(of.0, f.allocs@[a].device) && !is_source(list[at[a] as int]) {
            let j = choose|j: int|
                0 <= j < ts.len() && slot_in_alloc(f, #[trigger] ts[j], a)
                    && list[at[a] as int].size == ts[j].len;
            assert(take_asked(of, ts[j]));
            reveal(take_asked);
            reveal(alone_first);
            assert(f.buffers@[b].alloc == f.buffers@[ts[j].buffer as int].alloc);
        }
    }
    reveal(slots_have_ranges);
}

/// The home of the slot that lies in allocation `a` of a plan with frame `f` and slots `ts`. If `n`
/// earlier slots of the plan are of the same kind, it is home `n` of that kind. `Ok(None)`: no slot
/// lies there. `Err`: too few homes of the slot's kind; the value is its index in `ts`.
fn find_slot_range(
    f: &FrameData,
    ts: &[SlotTake],
    a: usize,
    slots: (&[SlotNeed], &[usize]),
    list: Ghost<Seq<AllocationRange>>,
) -> (r: Result<Option<usize>, usize>)
    requires
        slots.0@.len() == slots.1@.len(),
        forall|i: int, n: int|
            0 <= i < slots.0@.len() && 0 <= n < slots.0@[i].count ==> #[trigger] slot_place(
                (list@, slots.1@),
                slots.0@,
                i,
                n,
            ),
    ensures
        r matches Ok(None) ==> forall|i: int|
            0 <= i < ts@.len() ==> !slot_in_alloc(*f, #[trigger] ts@[i], a as int),
        r matches Ok(Some(h)) ==> h < list@.len() && !is_source(list@[h as int]) && exists|i: int|
            0 <= i < ts@.len() && slot_in_alloc(*f, #[trigger] ts@[i], a as int)
                && list@[h as int].size == ts@[i].len,
        r matches Err(i) ==> i < ts@.len() && slot_in_alloc(*f, ts@[i as int], a as int),
{
    let (needs, first) = slots;
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len() && needs@.len() == first@.len() && slots.0@ == needs@ && slots.1@
                == first@,
            forall|i: int, n: int|
                0 <= i < needs@.len() && 0 <= n < needs@[i].count ==> #[trigger] slot_place(
                    (list@, first@),
                    needs@,
                    i,
                    n,
                ),
            forall|j: int| 0 <= j < i ==> !slot_in_alloc(*f, #[trigger] ts@[j], a as int),
        decreases ts@.len() - i,
    {
        let b = ts[i].buffer;
        if b < f.buffers.len() as u64 && f.buffers[b as usize].alloc == a as u64 {
            assert(slot_in_alloc(*f, ts@[i as int], a as int));
            let n = match find_need(needs, &ts[i]) {
                Some(n) => n,
                None => return Err(i),
            };
            let before = count_of(vstd::slice::slice_subrange(ts, 0, i), &ts[i]);
            if before >= needs[n].count {
                return Err(i);
            }
            assert(slot_place((list@, first@), needs@, n as int, before as int));
            return match first[n].checked_add(before) {
                Some(h) => Ok(Some(h)),
                None => Err(i),
            };
        }
        i += 1;
    }
    Ok(None)
}

/// **The home of slot `i` of a plan that copies.** No count includes the slots of such a plan. The
/// home is a host cache slot of the same length on the same host; the list has these after
/// the counted slots. The plan's earlier slots of that length and host take the homes before
/// it. Each record names its own host cache slots, so this home only gives the length. `Err`: too
/// few homes; the value is how many slots of that length and host the plan has, and how many
/// homes there are.
fn find_host_cache_slot_range(
    list: &[AllocationRange],
    slots: (&[SlotNeed], &[usize]),
    ts: &[SlotTake],
    i: usize,
) -> (r: Result<usize, (usize, usize)>)
    requires
        i < ts@.len(),
    ensures
        r matches Ok(h) ==> h < list@.len() && !is_source(list@[h as int]) && list@[h as int].size
            == ts@[i as int].len,
{
    let (needs, first) = slots;
    let t = &ts[i];
    let mut h: usize = 0;
    let mut k: usize = 0;
    while k < needs.len() && k < first.len()
        decreases needs@.len() - k,
    {
        if let Some(end) = first[k].checked_add(needs[k].count) {
            if end > h {
                h = end;
            }
        }
        k += 1;
    }
    let (mut before, mut all): (usize, usize) = (0, 0);
    let mut j: usize = 0;
    while j < ts.len()
        invariant
            before <= all <= j <= ts@.len(),
        decreases ts@.len() - j,
    {
        if ts[j].host == t.host && ts[j].len == t.len {
            if j < i {
                before += 1;
            }
            all += 1;
        }
        j += 1;
    }
    let mut has: usize = 0;
    while h < list.len()
        invariant
            i < ts@.len() && *t == ts@[i as int] && has <= before,
        decreases list@.len() - h,
    {
        let x = &list[h];
        if x.device == t.host && x.size == t.len && matches!(x.kind, AllocationRangeKind::Slot) {
            if has == before {
                return Ok(h);
            }
            has += 1;
        }
        h += 1;
    }
    Err((all, has))
}

/// Whether one of `buffers` lies in allocation `a`.
fn alloc_has_buffer(f: &FrameData, buffers: &[u64], a: usize) -> (r: bool) {
    let mut i: usize = 0;
    while i < buffers.len()
        decreases buffers@.len() - i,
    {
        let b = buffers[i];
        if b < f.buffers.len() as u64 && f.buffers[b as usize].alloc == a as u64 {
            return true;
        }
        i += 1;
    }
    false
}

/// The homes of the allocations of plan `q`. `of`: the homes that the caller asked for on the GPUs,
/// and the buffers that hold a weight.
fn find_plan_allocation_ranges(
    d: &DeploymentData,
    q: usize,
    of: (&[usize], &[u64]),
    ts: &[SlotTake],
    slots: (&[SlotNeed], &[usize]),
    list: &mut Vec<AllocationRange>,
    names: &mut HostAddresses,
) -> (r: Result<Vec<usize>, PathRefused>)
    requires
        q < d.plans@.len(),
        old(names).start() == old(names).next() && old(names).names().len() == 0,
        forall|a: int|
            0 <= a < d.plans@[q as int].frame.allocs@.len() ==> #[trigger] alloc_proposed(
                *d,
                q as int,
                of.0@,
                old(list)@.len(),
                a,
            ),
        forall|i: int, n: int|
            0 <= i < slots.0@.len() && 0 <= n < slots.0@[i].count ==> #[trigger] slot_place(
                (old(list)@, slots.1@),
                slots.0@,
                i,
                n,
            ),
        slots.0@.len() == slots.1@.len(),
    ensures
        set_aside(*old(names), *final(names)) && more_sources(*d, old(list)@, final(list)@),
        r matches Ok(row) ==> plan_placed((*d, q as int), final(list)@, row@, ts@),
{
    let (at, weights) = of;
    let f = &d.plans[q].frame;
    let ints = top_ints(f);
    let sizes = match frame_sizes(f, ints.as_slice()) {
        Ok(s) => s,
        Err(_) => return Err(PathRefused::Sizes { plan: q }),
    };
    let ghost l0 = list@;
    proof {
        let g = Args { ints: coral_plan_analysis::args::ints_den(ints@), base: IMap::empty() };
        assert(sizes_of(*f, g, sizes));
        reveal(sizes_of);
        assert forall|b: int| 0 <= b < f.buffers@.len() implies (#[trigger] f.buffers@[b]).alloc
            < f.allocs@.len() by {
            assert(span_ok(*f, g, sizes, b));
        }
    }
    let mut row: Vec<usize> = Vec::with_capacity(f.allocs.len());
    let mut a: usize = 0;
    while a < f.allocs.len()
        invariant
            q < d.plans@.len() && *f == d.plans@[q as int].frame && a <= f.allocs@.len()
                && row@.len() == a,
            sizes.alloc_bytes@.len() == f.allocs@.len(),
            set_aside(*old(names), *names) && l0 == old(list)@ && more_sources(*d, l0, list@),
            forall|a: int|
                0 <= a < f.allocs@.len() ==> #[trigger] alloc_proposed(
                    *d,
                    q as int,
                    at@,
                    l0.len(),
                    a,
                ),
            forall|i: int, n: int|
                0 <= i < slots.0@.len() && 0 <= n < slots.0@[i].count ==> #[trigger] slot_place(
                    (l0, slots.1@),
                    slots.0@,
                    i,
                    n,
                ),
            slots.0@.len() == slots.1@.len(),
            forall|b: int|
                0 <= b < a ==> allocation_has_range(
                    (*d, q as int),
                    list@,
                    ts@,
                    b,
                    #[trigger] row@[b],
                ),
        decreases f.allocs@.len() - a,
    {
        let device = f.allocs[a].device;
        let ghost (before, had) = (list@, row@);
        assert(alloc_proposed(*d, q as int, at@, l0.len(), a as int));
        assert(l0.len() <= before.len() && forall|x: int|
            0 <= x < l0.len() ==> l0[x] == #[trigger] before[x]) by {
            assert forall|x: int| 0 <= x < l0.len() implies l0[x] == #[trigger] before[x] by {
                assert(before.subrange(0, l0.len() as int)[x] == before[x]);
            }
        }
        if !is_host_row(d, device) {
            row.push(at[a]);
        } else {
            let found = match find_slot_range(f, ts, a, slots, Ghost(l0)) {
                Ok(x) => x,
                Err(i) => match find_host_cache_slot_range(list.as_slice(), slots, ts, i) {
                    Ok(h) => Some(h),
                    Err((needs, has)) => return Err(
                        PathRefused::TooFewSlots { plan: q, needs, has },
                    ),
                },
            };
            if let Some(h) = found {
                row.push(h);
            } else {
                let n = sizes.alloc_bytes[a];
                if n < 0 {
                    return Err(PathRefused::Sizes { plan: q });
                }
                let first = match names.reserve(n as u64) {
                    Some(x) => x,
                    None => return Err(PathRefused::AddressesExhausted),
                };
                let kind = if alloc_has_buffer(f, weights, a) {
                    AllocationRangeKind::Weight
                } else {
                    AllocationRangeKind::Inbox
                };
                row.push(list.len());
                list.push(AllocationRange { device, first, size: n as u64, kind });
            }
        }
        proof {
            assert(before.is_prefix_of(list@));
            assert(more_sources(*d, l0, list@));
            assert(allocation_has_range((*d, q as int), list@, ts@, a as int, row@[a as int])) by {
                reveal(allocation_has_range);
            }
            lemma_longer((*d, q as int), (before, list@), had, ts@);
            assert forall|b: int| 0 <= b < a implies allocation_has_range(
                (*d, q as int),
                list@,
                ts@,
                b,
                #[trigger] row@[b],
            ) by {
                assert(row@[b] == had[b]);
            }
        }
        a += 1;
    }
    assert(plan_placed((*d, q as int), list@, row@, ts@)) by {
        reveal(plan_placed);
    }
    Ok(row)
}

/// **The home of every allocation of every plan.** On a GPU it is the one that the caller asked
/// for, and for a slot it is one of the homes of the slots. Every other allocation on a host,
/// which is a record's inbox or a weight, gets a home of its own without memory. The new
/// homes are added to `list`.
pub(super) fn allocation_ranges_of_plans(
    d: &DeploymentData,
    of: &Ragged<usize>,
    load: (usize, &[u64]),
    takes: &[PlanTakes],
    slots: (&[SlotNeed], &[usize]),
    list: &mut Vec<AllocationRange>,
    names: &mut HostAddresses,
) -> (r: Result<Ragged<usize>, PathRefused>)
    requires
        takes@.len() == d.plans@.len() && of@.len() == d.plans@.len(),
        old(names).start() == old(names).next() && old(names).names().len() == 0,
        range_indices_valid(*d, *of, old(list)@.len()),
        forall|q: int|
            0 <= q < d.plans@.len() ==> takes_asked((*d, q), (#[trigger] takes@[q]).takes@),
        forall|i: int, n: int|
            0 <= i < slots.0@.len() && 0 <= n < slots.0@[i].count ==> #[trigger] slot_place(
                (old(list)@, slots.1@),
                slots.0@,
                i,
                n,
            ),
        slots.0@.len() == slots.1@.len(),
    ensures
        final(names).start() == final(names).next() && final(names).names().len() == 0
            && final(names).sid() == old(names).sid(),
        final(names).loaded() == old(names).loaded() && old(names).start() <= final(names).start(),
        old(list)@.is_prefix_of(final(list)@) && forall|i: int|
            old(list)@.len() <= i < final(list)@.len() ==> host_row(
                *d,
                (#[trigger] final(list)@[i]).device,
            ) && is_source(final(list)@[i]),
        r matches Ok(at) ==> at@.len() == d.plans@.len() && forall|q: int|
            0 <= q < d.plans@.len() ==> slots_have_ranges(
                (*d, q),
                final(list)@,
                at@[q],
                #[trigger] takes@[q].takes@,
            ),
{
    let ghost l0 = list@;
    let mut out: Ragged<usize> = Ragged::with_capacity(d.plans.len(), 0);
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len() && out@.len() == q,
            takes@.len() == d.plans@.len() && of@.len() == d.plans@.len(),
            set_aside(*old(names), *names) && l0 == old(list)@ && more_sources(*d, l0, list@),
            range_indices_valid(*d, *of, l0.len()),
            forall|i: int, n: int|
                0 <= i < slots.0@.len() && 0 <= n < slots.0@[i].count ==> #[trigger] slot_place(
                    (l0, slots.1@),
                    slots.0@,
                    i,
                    n,
                ),
            slots.0@.len() == slots.1@.len(),
            forall|p: int|
                0 <= p < q ==> plan_placed((*d, p), list@, #[trigger] out@[p], takes@[p].takes@),
        decreases d.plans@.len() - q,
    {
        let ghost (before, had) = (list@, out@);
        let weights: &[u64] = if q == load.0 {
            load.1
        } else {
            &[]
        };
        proof {
            lemma_places_stay(l0, before, slots.0@, slots.1@);
            lemma_proposed_more(*d, *of, l0.len(), before.len());
            reveal(range_indices_valid);
        }
        let row = find_plan_allocation_ranges(
            d,
            q,
            (of.row(q), weights),
            takes[q].takes.as_slice(),
            slots,
            list,
            names,
        );
        proof {
            lemma_sources_add(*d, l0, before, list@);
        }
        let row = row?;
        out.push_row(row.as_slice());
        proof {
            assert forall|p: int| 0 <= p < q + 1 implies plan_placed(
                (*d, p),
                list@,
                #[trigger] out@[p],
                takes@[p].takes@,
            ) by {
                if p < q {
                    assert(out@[p] == had[p]);
                    lemma_longer((*d, p), (before, list@), out@[p], takes@[p].takes@);
                }
            }
        }
        q += 1;
    }
    proof {
        assert forall|q: int| 0 <= q < d.plans@.len() implies slots_have_ranges(
            (*d, q),
            list@,
            out@[q],
            #[trigger] takes@[q].takes@,
        ) by {
            assert(plan_placed((*d, q), list@, out@[q], takes@[q].takes@));
            lemma_slots_have_ranges((*d, q), list@, out@[q], takes@[q].takes@);
        }
    }
    Ok(out)
}

/// Homes added at the end leave each slot at its index.
proof fn lemma_places_stay(
    a: Seq<AllocationRange>,
    b: Seq<AllocationRange>,
    needs: Seq<SlotNeed>,
    first: Seq<usize>,
)
    requires
        a.is_prefix_of(b),
        forall|i: int, n: int|
            0 <= i < needs.len() && 0 <= n < needs[i].count ==> #[trigger] slot_place(
                (a, first),
                needs,
                i,
                n,
            ),
    ensures
        a.len() <= b.len(),
        forall|i: int, n: int|
            0 <= i < needs.len() && 0 <= n < needs[i].count ==> #[trigger] slot_place(
                (b, first),
                needs,
                i,
                n,
            ),
{
    assert forall|i: int, n: int|
        0 <= i < needs.len() && 0 <= n < needs[i].count implies #[trigger] slot_place(
        (b, first),
        needs,
        i,
        n,
    ) by {
        assert(slot_place((a, first), needs, i, n));
        let l = first[i] + n;
        assert(b.subrange(0, a.len() as int)[l] == b[l]);
    }
}

/// `more_sources` is transitive.
proof fn lemma_sources_add(
    raw: DeploymentData,
    a: Seq<AllocationRange>,
    b: Seq<AllocationRange>,
    c: Seq<AllocationRange>,
)
    requires
        more_sources(raw, a, b) && more_sources(raw, b, c),
    ensures
        more_sources(raw, a, c),
{
    assert(c.subrange(0, a.len() as int) =~= b.subrange(0, a.len() as int)) by {
        assert forall|x: int| 0 <= x < a.len() implies c[x] == b[x] by {
            assert(c.subrange(0, b.len() as int)[x] == c[x]);
        }
    }
    assert forall|i: int| a.len() <= i < c.len() implies host_row(raw, (#[trigger] c[i]).device)
        && is_source(c[i]) by {
        if i < b.len() {
            assert(c.subrange(0, b.len() as int)[i] == c[i]);
            assert(b[i] == c[i]);
        }
    }
}

} // verus!
