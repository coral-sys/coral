//! **Taking the slots of one record from the free ones by their length** (`take_slots`). What the
//! records of a plan take (`SlotTake`) is computed once at startup. While `ask_right` holds, there
//! is a free slot of each length that the record needs (`groups::enough::lemma_room_free`). So the
//! search always finds one, and no record is refused for lack of a slot.
//!
//! One premise is proved elsewhere: `takes_right`, that the list belongs to the plan. It does not
//! change after startup: `open` proves it, and the path's invariant keeps it beside `path_state`.
use crate::session::homes::opened::SessionAllocations;
use crate::session::homes::AllocationRange;
#[cfg(verus_keep_ghost)]
use crate::session::path::groups::enough::{lemma_room_free, lemma_slots_ready};
#[cfg(verus_keep_ghost)]
use crate::session::path::groups::*;
use crate::session::path::send::GhostInvocationRequest;
use crate::session::path::view::PathView;
use crate::session::path::InFlightSubmission;
use coral_runtime_runner::runner::event_work::SideIndices;
use coral_runtime_runner::runner::plan_events::sources::PlanSources;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::host_cache_slot_ranges;
use coral_runtime_runner::runner::record::between::FinishedReadback;
use coral_runtime_runner::runner::record::{Outbox, TransferSlots, StagingSlot};
use coral_runtime_runner::runner::sides::Sides;
use coral_plan_ir::data::DeploymentData;
use coral_runtime_plugin::plugin::backend::{Backend, DevRange, HostKernel, InvocationFrame};
use coral_spec::execution::plan_verifier::Deployment;
use vstd::prelude::*;

pub(super) mod host_cache_slots;
pub(super) mod retire;
#[cfg(verus_keep_ghost)]
use {
    crate::session::args_given::{in_host_list, slots_from_list},
    crate::session::homes::fixed::bases_in_order,
    crate::session::homes::opened::{
        framed, allocation_ranges_since_open, host_row, is_renamed_allocation_range,
    },
    crate::session::homes::slots::{alone_first, args_with_slots, at_slot, slot_holds},
    crate::session::homes::{
        buffer_placed, allocation_fits_range, allocation_ranges_disjoint, allocation_ranges_ok,
        is_source, one_memory_apart, placed, ranges_apart,
    },
    crate::session::host_writes::range_is_no_source,
    crate::session::host_writes::placed::marks::slots_off_sources,
    crate::session::inbox_names::allocation_ranges_below,
    crate::session::names::plan_takes::copies_plan,
    crate::session::opened_ok::lemma_copies_plan,
    crate::session::path::send::{ask_right, slots_give, slots_split},
    coral_runtime_runner::runner::record::between::{
        lemma_slots_none, lemma_slots_one, lemma_slots_set, ready_for_record,
        slots_ready_for_record,
    },
    coral_runtime_runner::runner::side_indices,
    coral_plan_ir::data::FrameData,
    coral_runtime_plugin::plugin::arena::{all_apart, offsets_apart},
    coral_runtime_plugin::plugin::backend::{base_of, frame_args},
    coral_spec::execution::memory::{Addr, BufferId, DeviceId},
};

verus! {

// ---------------------------------------------------------------- What a plan's records take
/// One slot that each record of a plan takes, for one of its copies.
#[derive(Clone, Copy)]
pub struct SlotTake {
    /// The GPU of the copy, by its index in the device table.
    pub gpu: u64,
    /// The host on which the slot lies.
    pub host: u64,
    /// The plan's host buffer that lies in the slot.
    pub buffer: u64,
    /// The length of the slot in bytes.
    pub len: u64,
    /// Whether it is an outbox, for a readback. Otherwise it is a staging slot, for an upload.
    pub is_outbox: bool,
}

impl SlotTake {
    /// Whether one slot can serve both.
    pub fn same_kind(&self, o: &SlotTake) -> (r: bool)
        ensures
            r == (self.gpu == o.gpu && self.host == o.host && self.len == o.len && self.is_outbox
                == o.is_outbox),
    {
        self.gpu == o.gpu && self.host == o.host && self.len == o.len && self.is_outbox
            == o.is_outbox
    }
}

/// What a plan's records need from the host, computed once at startup.
pub struct PlanTakes {
    /// Where each event reads on the host. This holds for the plan's own list and for the list with
    /// each GPU's launches together, since only launches were moved.
    pub read_sources: PlanSources,
    /// The host on which the plan's host units run, by its index in `OpenedPlans::hosts`.
    pub host: usize,
    /// The slots: those of the uploads in the order of the events, then those of the readbacks.
    pub takes: Vec<SlotTake>,
    /// The buffer and the index of each entry fact that states a client leaf (`leaf_places`).
    pub leaves: Vec<(u64, usize)>,
}

/// `t` is a slot that plan `of.1` takes. Its buffer belongs to a copy on an opened GPU, has the
/// length of `t` in every record, is alone in its allocation, and is on the host of `t`. The
/// buffer's home at startup is a slot of that length, so neither an inbox nor a weight. `at`: the
/// homes of the plan's allocations.
#[verifier::opaque]
pub open(super) spec fn take_right(
    of: (DeploymentData, int),
    made: Seq<AllocationRange>,
    at: Seq<usize>,
    side_indices: SideIndices,
    t: SlotTake,
) -> bool {
    let (f, b) = (of.0.plans@[of.1].frame, t.buffer as int);
    &&& alone_first(f, b) && takes_slot(of.0, of.1, t.gpu, t.len as int, t.is_outbox, b)
    &&& f.allocs@[f.buffers@[b].alloc as int].device == t.host && range_is_no_source(f, at, made, b)
    &&& made[at[f.buffers@[b].alloc as int] as int].size == t.len
    &&& t.gpu < side_indices.devices@.len() && side_indices.devices@[t.gpu as int] is Some
}

/// No slot can overlap buffer `b`: it is on a GPU, or it is an inbox or a weight.
#[verifier::opaque]
pub open(super) spec fn slotless(
    of: (DeploymentData, int),
    made: Seq<AllocationRange>,
    at: Seq<usize>,
    b: int,
) -> bool {
    let (f, a) = (of.0.plans@[of.1].frame, of.0.plans@[of.1].frame.buffers@[b].alloc as int);
    &&& a < f.allocs@.len() && a < at.len() && at[a] < made.len()
    &&& host_row(of.0, f.allocs@[a].device) ==> is_source(made[at[a] as int])
}

/// **`takes` are the slots that each record of plan `of.1` takes**: at most one for each buffer,
/// and every buffer without one needs none (`slotless`).
#[verifier::opaque]
pub open(super) spec fn takes_right(
    of: (DeploymentData, int),
    made: Seq<AllocationRange>,
    at: Seq<usize>,
    side_indices: SideIndices,
    takes: Seq<SlotTake>,
) -> bool {
    &&& forall|i: int|
        0 <= i < takes.len() ==> take_right(of, made, at, side_indices, #[trigger] takes[i])
    &&& forall|i: int, j: int|
        0 <= i < j < takes.len() ==> (#[trigger] takes[i]).buffer != (#[trigger] takes[j]).buffer
    &&& forall|b: int|
        0 <= b < of.0.plans@[of.1].frame.buffers@.len() && (forall|i: int|
            0 <= i < takes.len() ==> (#[trigger] takes[i]).buffer != b) ==> #[trigger] slotless(
            of,
            made,
            at,
            b,
        )
}

/// `t` is a slot that plan `of.1` takes, whatever home it gets: `take_right` without the homes and
/// the map of the devices.
#[verifier::opaque]
pub(super) open spec fn take_asked(of: (DeploymentData, int), t: SlotTake) -> bool {
    let (f, b) = (of.0.plans@[of.1].frame, t.buffer as int);
    &&& alone_first(f, b) && takes_slot(of.0, of.1, t.gpu, t.len as int, t.is_outbox, b) && t.len
        > 0
    &&& f.allocs@[f.buffers@[b].alloc as int].device == t.host && host_row(of.0, t.host)
    &&& t.gpu < of.0.devices@.len() && !host_row(of.0, t.gpu)
}

/// **`ts` are the slots that a record of plan `of.1` takes**: one entry for each buffer that takes
/// a slot, and none for any other buffer.
#[verifier::opaque]
pub(super) open spec fn takes_asked(of: (DeploymentData, int), ts: Seq<SlotTake>) -> bool {
    &&& forall|i: int| 0 <= i < ts.len() ==> take_asked(of, #[trigger] ts[i])
    &&& forall|i: int, j: int|
        0 <= i < j < ts.len() ==> (#[trigger] ts[i]).buffer != (#[trigger] ts[j]).buffer
    &&& forall|x: u64, n: int, back: bool, b: int| #[trigger]
        takes_slot(of.0, of.1, x, n, back, b) ==> exists|i: int|
            0 <= i < ts.len() && (#[trigger] ts[i]).buffer == b && of_kind(ts[i], x, n, back)
}

// ---------------------------------------------------------------- Counts
/// `t` is a slot of `n` bytes for device `x`: an outbox (`back`) or a staging slot.
// verus-lint: allow(no-new-open-spec): three comparisons
pub open(super) spec fn of_kind(t: SlotTake, x: u64, n: int, back: bool) -> bool {
    t.gpu == x && t.len == n && t.is_outbox == back
}

/// How many of `ts` are of that kind.
#[verifier::opaque]
pub open(super) spec fn kind_count(ts: Seq<SlotTake>, x: u64, n: int, back: bool) -> nat
    decreases ts.len(),
{
    if ts.len() == 0 {
        0
    } else {
        kind_count(ts.drop_last(), x, n, back) + if of_kind(ts.last(), x, n, back) {
            1nat
        } else {
            0
        }
    }
}

/// The number of elements that `p` accepts in `s` is that in `s` without entry `i`, plus one if `p`
/// accepts that entry.
proof fn lemma_filter_out<A>(s: Seq<A>, i: int, p: spec_fn(A) -> bool)
    requires
        0 <= i < s.len(),
    ensures
        s.filter(p).len() == s.remove(i).filter(p).len() + if p(s[i]) {
            1nat
        } else {
            0
        },
{
    let (a, b) = (s.subrange(0, i), s.subrange(i + 1, s.len() as int));
    assert(s =~= a.push(s[i]) + b);
    Seq::filter_distributes_over_add(a.push(s[i]), b, p);
    Seq::filter_distributes_over_add(a, b, p);
    lemma_filter_in(a, s[i], p);
}

/// The same for an element added at the end.
proof fn lemma_filter_in<A>(s: Seq<A>, x: A, p: spec_fn(A) -> bool)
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

/// If `p` accepts some element of `s`, there is an index of one.
proof fn lemma_filter_some<A>(s: Seq<A>, p: spec_fn(A) -> bool) -> (i: int)
    requires
        s.filter(p).len() > 0,
    ensures
        0 <= i < s.len() && p(s[i]),
    decreases s.len(),
{
    reveal(Seq::filter);
    if p(s.last()) {
        s.len() - 1
    } else {
        lemma_filter_some(s.drop_last(), p)
    }
}

/// The buffers of those slots in `ts` that are of one kind.
spec fn kind_buffers(ts: Seq<SlotTake>, x: u64, n: int, back: bool) -> Set<int>
    decreases ts.len(),
{
    if ts.len() == 0 {
        Set::empty()
    } else if of_kind(ts.last(), x, n, back) {
        kind_buffers(ts.drop_last(), x, n, back).insert(ts.last().buffer as int)
    } else {
        kind_buffers(ts.drop_last(), x, n, back)
    }
}

/// There are as many buffers as slots of the kind, since no buffer occurs twice, and each of them
/// takes a slot of that kind.
proof fn lemma_kind_buffers(ts: Seq<SlotTake>, x: u64, n: int, back: bool)
    requires
        forall|i: int, j: int|
            0 <= i < j < ts.len() ==> (#[trigger] ts[i]).buffer != (#[trigger] ts[j]).buffer,
    ensures
        kind_buffers(ts, x, n, back).finite() && kind_buffers(ts, x, n, back).len() == kind_count(
            ts,
            x,
            n,
            back,
        ),
        forall|b: int| #[trigger]
            kind_buffers(ts, x, n, back).contains(b) ==> exists|i: int|
                0 <= i < ts.len() && (#[trigger] ts[i]).buffer == b && of_kind(ts[i], x, n, back),
    decreases ts.len(),
{
    reveal(kind_count);
    if ts.len() > 0 {
        let (less, t) = (ts.drop_last(), ts.last());
        assert forall|i: int, j: int| 0 <= i < j < less.len() implies (#[trigger] less[i]).buffer
            != (#[trigger] less[j]).buffer by {
            assert(less[i] == ts[i] && less[j] == ts[j]);
        }
        lemma_kind_buffers(less, x, n, back);
        assert(ts[ts.len() - 1] == t);
        assert forall|b: int| #[trigger] kind_buffers(ts, x, n, back).contains(b) implies exists|
            i: int,
        |
            0 <= i < ts.len() && (#[trigger] ts[i]).buffer == b && of_kind(ts[i], x, n, back) by {
            if kind_buffers(less, x, n, back).contains(b) {
                let i = choose|i: int|
                    0 <= i < less.len() && (#[trigger] less[i]).buffer == b && of_kind(
                        less[i],
                        x,
                        n,
                        back,
                    );
                assert(ts[i] == less[i]);
            }
        }
        if kind_buffers(less, x, n, back).contains(t.buffer as int) {
            let i = choose|i: int|
                0 <= i < less.len() && (#[trigger] less[i]).buffer == t.buffer && of_kind(
                    less[i],
                    x,
                    n,
                    back,
                );
            assert(ts[i] == less[i]);
        }
    }
}

/// **A record takes no more slots of a kind than `plan_slot_count` counts for its plan.**
proof fn lemma_takes_within<B: Backend>(k: SlotTakingContext<B>, x: u64, n: int, back: bool)
    requires
        takes_right(k.plan, k.made, k.at, k.side_indices, k.takes),
    ensures
        kind_count(k.takes, x, n, back) <= plan_slot_count(k.plan.0, k.plan.1, x, n, back),
{
    let (of, ts) = (k.plan, k.takes);
    reveal(takes_right);
    lemma_kind_buffers(ts, x, n, back);
    let all = Seq::new(of.0.plans@[of.1].frame.buffers@.len(), |b: int| b);
    let p = |b: int| takes_slot(of.0, of.1, x, n, back, b);
    let (s, l) = (kind_buffers(ts, x, n, back), all.filter(p));
    assert forall|b: int| #[trigger] s.contains(b) implies l.to_set().contains(b) by {
        let i = choose|i: int|
            0 <= i < ts.len() && (#[trigger] ts[i]).buffer == b && of_kind(ts[i], x, n, back);
        assert(take_right(of, k.made, k.at, k.side_indices, ts[i]));
        assert(p(b) && 0 <= b < all.len()) by {
            reveal(take_right);
            reveal(alone_first);
        }
        all.lemma_filter_contains(p, b);
        assert(l.contains(all[b]));
    }
    l.lemma_cardinality_of_set();
    vstd::set_lib::lemma_len_subset(s, l.to_set());
}

// ---------------------------------------------------------------- One slot out of the free ones
/// `free_ranges` of two joined lists is that of the first followed by that of the second.
proof fn lemma_ranges_add<B: Backend>(a: Seq<TransferSlots<B>>, b: Seq<TransferSlots<B>>)
    ensures
        free_ranges(a + b) == free_ranges(a) + free_ranges(b),
    decreases b.len(),
{
    if b.len() == 0 {
        assert(a + b =~= a);
        assert(free_ranges(a) + free_ranges(b) =~= free_ranges(a));
    } else {
        assert((a + b).drop_last() =~= a + b.drop_last());
        assert((a + b).last() == b.last());
        lemma_ranges_add(a, b.drop_last());
        assert(free_ranges(a + b) =~= free_ranges(a) + free_ranges(b));
    }
}

/// `free_ranges` in three parts: the devices before `d`, device `d`, which has the slots `x`, and
/// the devices after it.
proof fn lemma_ranges_at<B: Backend>(sl: Seq<TransferSlots<B>>, d: int, x: TransferSlots<B>)
    requires
        0 <= d < sl.len(),
    ensures
        free_ranges(sl.update(d, x)) == free_ranges(sl.take(d)) + slot_ranges(x) + free_ranges(
            sl.skip(d + 1),
        ),
{
    let (a, b) = (sl.take(d), sl.skip(d + 1));
    assert(sl.update(d, x) =~= a.push(x) + b);
    lemma_ranges_add(a.push(x), b);
    assert(a.push(x).drop_last() =~= a);
}

/// `y` is `x` without slot `n`, an outbox (`back`) or a staging slot.
spec fn slot_removed<B: Backend>(
    x: TransferSlots<B>,
    y: TransferSlots<B>,
    n: int,
    back: bool,
) -> bool {
    if back {
        0 <= n < x.reads@.len() && y.reads@ == x.reads@.remove(n) && y.stage@ == x.stage@ && y.kept@
            == x.kept@
    } else {
        0 <= n < x.stage@.len() && y.stage@ == x.stage@.remove(n) && y.reads@ == x.reads@ && y.kept@
            == x.kept@
    }
}

/// The range of that slot.
spec fn range_of<B: Backend>(x: TransferSlots<B>, n: int, back: bool) -> DevRange {
    if back {
        B::slot(&x.reads@[n].slot).range
    } else {
        B::slot(&x.stage@[n].slot).range
    }
}

/// `y` is `x` with slot `n` of `from` added at the end.
spec fn slot_in<B: Backend>(
    x: TransferSlots<B>,
    y: TransferSlots<B>,
    from: TransferSlots<B>,
    n: int,
    back: bool,
) -> bool {
    if back {
        y.reads@ == x.reads@.push(from.reads@[n]) && y.stage@ == x.stage@ && y.kept@ == x.kept@
    } else {
        y.stage@ == x.stage@.push(from.stage@[n]) && y.reads@ == x.reads@ && y.kept@ == x.kept@
    }
}

/// Removing an entry from the middle one of three lists removes it from the joined list. This gives
/// its index there.
proof fn lemma_middle_out<A>(a: Seq<A>, x: Seq<A>, c: Seq<A>, i: int)
    requires
        0 <= i < x.len(),
    ensures
        a + x.remove(i) + c == (a + x + c).remove(a.len() + i),
        (a + x + c)[a.len() + i] == x[i],
{
    assert(a + x.remove(i) + c =~= (a + x + c).remove(a.len() + i));
}

/// The same for an entry of the first list.
proof fn lemma_first_out<A>(x: Seq<A>, b: Seq<A>, c: Seq<A>, i: int)
    requires
        0 <= i < x.len(),
    ensures
        x.remove(i) + b + c == (x + b + c).remove(i),
        (x + b + c)[i] == x[i],
{
    assert(x.remove(i) + b + c =~= (x + b + c).remove(i));
}

/// Removing an entry and mapping the rest is mapping all and removing that entry.
proof fn lemma_mapped_out<A, C>(x: Seq<A>, f: spec_fn(A) -> C, i: int)
    requires
        0 <= i < x.len(),
    ensures
        x.remove(i).map_values(f) == x.map_values(f).remove(i),
{
    assert(x.remove(i).map_values(f) =~= x.map_values(f).remove(i));
}

/// The same for the list of one device, in which the staging slots come before the outboxes.
proof fn lemma_device_out<B: Backend>(
    x: TransferSlots<B>,
    y: TransferSlots<B>,
    n: int,
    back: bool,
) -> (i: int)
    requires
        slot_removed(x, y, n, back),
    ensures
        0 <= i < slot_ranges(x).len() && slot_ranges(x)[i] == range_of(x, n, back) && slot_ranges(y)
            == slot_ranges(x).remove(i),
{
    let (of_stage, of_reads) = (
        |x: StagingSlot<B>| B::slot(&x.slot).range,
        |x: Outbox<B>| B::slot(&x.slot).range,
    );
    let (stage, reads, kept) = (
        x.stage@.map_values(of_stage),
        x.reads@.map_values(of_reads),
        host_cache_slot_ranges(x),
    );
    if back {
        lemma_mapped_out(x.reads@, of_reads, n);
        lemma_middle_out(stage, reads, kept, n);
        x.stage@.len() + n
    } else {
        lemma_mapped_out(x.stage@, of_stage, n);
        lemma_first_out(stage, reads, kept, n);
        n
    }
}

/// The index `k` of the range of slot `n` in `free_ranges`. Without the slot, the list has all its
/// other ranges.
proof fn lemma_ranges_out<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    d: int,
    y: TransferSlots<B>,
    n: int,
    back: bool,
) -> (k: int)
    requires
        0 <= d < sl.len(),
        slot_removed(sl[d], y, n, back),
    ensures
        0 <= k < free_ranges(sl).len() && free_ranges(sl)[k] == range_of(sl[d], n, back),
        free_ranges(sl.update(d, y)) == free_ranges(sl).remove(k),
{
    lemma_ranges_at(sl, d, y);
    lemma_ranges_at(sl, d, sl[d]);
    assert(sl.update(d, sl[d]) =~= sl);
    let (a, c) = (free_ranges(sl.take(d)), free_ranges(sl.skip(d + 1)));
    let i = lemma_device_out(sl[d], y, n, back);
    lemma_middle_out(a, slot_ranges(sl[d]), c, i);
    a.len() + i
}

/// The index in the whole list of entry `i` of the list without entry `k`.
spec fn past(i: int, k: int) -> int {
    if i < k {
        i
    } else {
        i + 1
    }
}

/// If ranges are apart, they are still apart without one of them, and that one is apart from the
/// others.
proof fn lemma_apart_out(s: Seq<DevRange>, k: int)
    requires
        all_apart(s),
        0 <= k < s.len(),
    ensures
        all_apart(s.remove(k)),
        forall|i: int| 0 <= i < s.len() - 1 ==> offsets_apart(#[trigger] s.remove(k)[i], s[k]),
{
    reveal(all_apart);
    let t = s.remove(k);
    assert forall|i: int, j: int| 0 <= i < j < t.len() implies offsets_apart(
        #[trigger] t[i],
        #[trigger] t[j],
    ) by {
        assert(t[i] == s[past(i, k)] && t[j] == s[past(j, k)]);
    }
    assert forall|i: int| 0 <= i < t.len() implies offsets_apart(#[trigger] t[i], s[k]) by {
        assert(t[i] == s[past(i, k)]);
        if i < k {
            assert(offsets_apart(s[i], s[k]));
        } else {
            assert(offsets_apart(s[k], s[i + 1]));
        }
    }
}

/// The arena gave `r`, it is not empty, and it is a whole home made at startup. `slots_owned` says
/// this of each range.
spec fn range_owned(
    raw: DeploymentData,
    made: Seq<AllocationRange>,
    given: Seq<DevRange>,
    r: DevRange,
) -> bool {
    given.contains(r) && r.len() > 0 && exists|l: int| #[trigger]
        host_entry(raw, made, l) && is_entry(made, r, l)
}

/// `range_owned` holds for each of the ranges.
#[verifier::opaque]
spec fn all_owned(
    raw: DeploymentData,
    made: Seq<AllocationRange>,
    given: Seq<DevRange>,
    s: Seq<DevRange>,
) -> bool {
    forall|i: int| 0 <= i < s.len() ==> range_owned(raw, made, given, #[trigger] s[i])
}

/// `slots_owned` in terms of `all_apart` and `all_owned`.
proof fn lemma_owned<B: Backend>(
    raw: DeploymentData,
    sl: Seq<TransferSlots<B>>,
    of: (Seq<DevRange>, Seq<DevRange>, Seq<AllocationRange>),
)
    ensures
        slots_owned(raw, sl, of.0, of.1, of.2) == (all_apart(free_ranges(sl) + of.0) && all_owned(
            raw,
            of.2,
            of.1,
            free_ranges(sl) + of.0,
        )),
{
    reveal(slots_owned);
    reveal(all_owned);
    let all = free_ranges(sl) + of.0;
    if all_owned(raw, of.2, of.1, all) {
        assert forall|i: int| 0 <= i < all.len() implies of.1.contains(#[trigger] all[i])
            && all[i].len() > 0 && exists|l: int| #[trigger]
            host_entry(raw, of.2, l) && is_entry(of.2, all[i], l) by {
            assert(range_owned(raw, of.2, of.1, all[i]));
        }
    }
}

/// Every range of `s` except entry `k` is apart from entry `k`.
#[verifier::opaque]
spec fn others_clear(s: Seq<DevRange>, k: int) -> bool {
    forall|i: int| 0 <= i < s.len() - 1 ==> clear_of(#[trigger] s.remove(k)[i], s[k])
}

/// Ranges that are owned and apart are still so without entry `k` of the first list, and the others
/// of that list are apart from it.
proof fn lemma_owned_out(
    of: (DeploymentData, Seq<AllocationRange>, Seq<DevRange>),
    a: Seq<DevRange>,
    busy: Seq<DevRange>,
    k: int,
)
    requires
        all_apart(a + busy) && all_owned(of.0, of.1, of.2, a + busy),
        0 <= k < a.len(),
    ensures
        all_apart(a.remove(k) + busy) && all_owned(of.0, of.1, of.2, a.remove(k) + busy),
        range_owned(of.0, of.1, of.2, a[k]) && others_clear(a, k),
{
    reveal(all_owned);
    let all = a + busy;
    let less = all.remove(k);
    assert(a.remove(k) + busy =~= less);
    assert(all[k] == a[k]);
    lemma_apart_out(all, k);
    assert forall|i: int| 0 <= i < less.len() implies range_owned(
        of.0,
        of.1,
        of.2,
        #[trigger] less[i],
    ) by {
        assert(less[i] == all[past(i, k)]);
    }
    assert(others_clear(a, k)) by {
        reveal(others_clear);
        assert forall|i: int| 0 <= i < a.len() - 1 implies clear_of(
            #[trigger] a.remove(k)[i],
            a[k],
        ) by {
            assert(a.remove(k)[i] == less[i]);
            assert(range_owned(of.0, of.1, of.2, less[i]));
        }
    }
}

/// **Taking a slot from the free ones**: the others are still owned, the slot is a whole home made
/// at startup, and it is apart from every slot that is still free. Returns the slot's index in
/// `free_ranges`.
proof fn lemma_slot_leaves<B: Backend>(x: SlotTakingContext<B>, l: Leaves<B>, back: bool) -> (k:
    int)
    requires
        x.owns(l.free),
        0 <= l.device < l.free.len(),
        slot_removed(l.free[l.device], l.after, l.slot_index, back),
    ensures
        x.owns(l.free.update(l.device, l.after)),
        0 <= k < free_ranges(l.free).len() && free_ranges(l.free)[k] == range_of(
            l.free[l.device],
            l.slot_index,
            back,
        ),
        free_ranges(l.free.update(l.device, l.after)) == free_ranges(l.free).remove(k),
        range_owned(x.plan.0, x.made, x.given, range_of(l.free[l.device], l.slot_index, back))
            && others_clear(free_ranges(l.free), k),
{
    let k = lemma_ranges_out(l.free, l.device, l.after, l.slot_index, back);
    lemma_owned(x.plan.0, l.free, (x.busy, x.given, x.made));
    lemma_owned(x.plan.0, l.free.update(l.device, l.after), (x.busy, x.given, x.made));
    lemma_owned_out((x.plan.0, x.made, x.given), free_ranges(l.free), x.busy, k);
    k
}

/// The two ranges share no address, whatever their devices are.
spec fn clear_of(a: DevRange, b: DevRange) -> bool {
    a.base() + a.len() <= b.base() || b.base() + b.len() <= a.base()
}

// ---------------------------------------------------------------- What is taken so far
/// What does not change while the slots of one record are taken.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only the proofs read it"))]
ghost struct SlotTakingContext<B: Backend> {
    /// The plans, and the record's plan.
    plan: (DeploymentData, int),
    /// The sides, and the next record's number.
    sides: Sides<B>,
    next_record: nat,
    /// The homes made at startup, those of the plan's allocations, and the map of the devices.
    made: Seq<AllocationRange>,
    at: Seq<usize>,
    side_indices: SideIndices,
    /// The ranges in use, and those that the arena gave.
    busy: Seq<DevRange>,
    given: Seq<DevRange>,
    /// The slots that the record takes.
    takes: Seq<SlotTake>,
    /// The submissions in flight, and the outboxes that wait. They do not change.
    out: Seq<InFlightSubmission<B>>,
    landed: Seq<((nat, int), FinishedReadback<B>)>,
    /// The free slots and the frame before the first slot was taken.
    free: Seq<TransferSlots<B>>,
    frame: InvocationFrame,
}

/// What does not change, and the home of each slot taken so far.
type TakenSoFar<B> = (SlotTakingContext<B>, Seq<(int, AllocationRange)>);

impl<B: Backend> SlotTakingContext<B> {
    /// The index in the device table of the GPU of handle `d`.
    spec fn row(self, d: int) -> u64 {
        self.sides.devices()[d].view().device.0 as u64
    }

    /// Each free slot lies on the host of the buffers that take it.
    spec fn on_rows(self, free: Seq<TransferSlots<B>>) -> bool {
        slots_on_rows(self.plan.0, self.sides.devices(), free, self.out, self.landed)
    }

    /// Every free slot and every one in use lies where the arena put it, and no two of them
    /// overlap.
    spec fn owns(self, free: Seq<TransferSlots<B>>) -> bool {
        slots_owned(self.plan.0, free, self.busy, self.given, self.made)
    }

    /// The list belongs to the plan, and the map finds the handle of each GPU.
    spec fn right(self) -> bool {
        &&& takes_right(self.plan, self.made, self.at, self.side_indices, self.takes) && 0
            <= self.plan.1 < self.plan.0.plans@.len()
        &&& side_indices::indices_right(self.side_indices, self.sides) && self.free.len()
            == self.sides.devices().len() <= usize::MAX
    }
}

/// For each kind: each device has enough free slots for the takes that are left, and the slots
/// already taken are the other takes.
#[verifier::opaque]
spec fn counts_right<B: Backend>(
    x: SlotTakingContext<B>,
    i: int,
    free: Seq<TransferSlots<B>>,
    took: Seq<TransferSlots<B>>,
) -> bool {
    forall|d: int, n: int, back: bool|
        #![trigger free_slot_count(free[d], n, back)]
        #![trigger free_slot_count(took[d], n, back)]
        0 <= d < free.len() ==> free_slot_count(free[d], n, back) >= kind_count(
            x.takes.take(i),
            x.row(d),
            n,
            back,
        ) && free_slot_count(took[d], n, back) + kind_count(x.takes.take(i), x.row(d), n, back)
            == kind_count(x.takes, x.row(d), n, back)
}

/// **The lists once all but the first `i` slots are taken**: each slot is in one of the two lists,
/// and fits its device.
#[verifier::opaque]
spec fn lists_part<B: Backend>(
    x: SlotTakingContext<B>,
    i: int,
    free: Seq<TransferSlots<B>>,
    took: Seq<TransferSlots<B>>,
) -> bool {
    &&& 0 <= i <= x.takes.len() && free.len() == x.free.len() && took.len() == x.free.len()
    &&& forall|d: int| 0 <= d < x.free.len() ==> slots_split(#[trigger] x.free[d], free[d], took[d])
    &&& x.owns(free) && x.on_rows(free)
    &&& slots_ready_for_record(x.sides, free, x.next_record) && slots_ready_for_record(
        x.sides,
        took,
        x.next_record,
    ) && counts_right(
        x,
        i,
        free,
        took,
    )
    // No host cache slot is touched: those are taken by name (`host_cache_slots`).
    &&& forall|d: int|
        0 <= d < x.free.len() ==> (#[trigger] free[d]).kept@ == x.free[d].kept@
            && took[d].kept@.len() == 0
}

/// `s` is the slot of `t`: the buffer, and one whole home made at startup, of the take's length and
/// on its host.
#[verifier::opaque]
spec fn slot_of_take<B: Backend>(
    x: SlotTakingContext<B>,
    t: SlotTake,
    s: (int, AllocationRange),
) -> bool {
    &&& s.0 == t.buffer && s.1.device == t.host && s.1.size == t.len
    &&& exists|l: int| #[trigger] host_entry(x.plan.0, x.made, l) && s.1 == x.made[l]
}

/// **The buffers and homes of the slots taken so far**, the last take of the list first. Each home
/// is apart from the others and from every free slot, and the frame has their addresses.
#[verifier::opaque]
spec fn taken_slot_ranges<B: Backend>(
    x: SlotTakingContext<B>,
    i: int,
    free: Seq<TransferSlots<B>>,
    frame: InvocationFrame,
    at: Seq<(int, AllocationRange)>,
) -> bool {
    &&& 0 <= i <= x.takes.len() && at.len() == x.takes.len() - i
    &&& forall|j: int|
        0 <= j < at.len() ==> slot_of_take(x, x.takes[x.takes.len() - 1 - j], #[trigger] at[j])
    &&& slot_ranges_clear(at, free_ranges(free))
    &&& frame_args(frame) == args_with_slots(frame_args(x.frame), at) && bases_in_order(
        x.plan.0.plans@[x.plan.1].frame,
        frame,
    )
}

/// **Each slot of the list was taken for its own buffer, and no other slot was taken.** `at` has
/// them from the last to the first.
#[verifier::opaque]
pub open(super) spec fn took_listed(takes: Seq<SlotTake>, at: Seq<(int, AllocationRange)>) -> bool {
    at.len() == takes.len() && forall|j: int|
        0 <= j < at.len() ==> (#[trigger] at[j]).0 == takes[takes.len() - 1 - j].buffer
}

/// Home `h` shares no address with `r`, whatever their devices are.
spec fn off_range(h: AllocationRange, r: DevRange) -> bool {
    h.first + h.size <= r.base() || r.base() + r.len() <= h.first
}

/// `r` can serve `t`.
spec fn range_fits_slot(r: DevRange, t: SlotTake) -> bool {
    r.device() == DeviceId(t.host as nat) && r.len() == t.len
}

/// `kind_count` with one more entry.
proof fn lemma_count_next(ts: Seq<SlotTake>, i: int, x: u64, n: int, back: bool)
    requires
        0 <= i < ts.len(),
    ensures
        kind_count(ts.take(i + 1), x, n, back) == kind_count(ts.take(i), x, n, back) + if of_kind(
            ts[i],
            x,
            n,
            back,
        ) {
            1nat
        } else {
            0
        },
{
    reveal(kind_count);
    assert(ts.take(i + 1).drop_last() =~= ts.take(i));
}

/// The one handle for the GPU of take `i`.
proof fn lemma_handle<B: Backend>(x: SlotTakingContext<B>, i: int) -> (d: int)
    requires
        x.right(),
        0 <= i < x.takes.len(),
    ensures
        0 <= d < x.free.len() && x.takes[i].gpu < x.side_indices.devices@.len()
            && x.side_indices.devices@[x.takes[i].gpu as int] == Some(d as usize),
        d <= usize::MAX,
        forall|e: int| 0 <= e < x.free.len() ==> (x.row(e) == x.takes[i].gpu <==> e == d),
{
    reveal(takes_right);
    reveal(take_right);
    reveal(side_indices::indices_right);
    reveal(side_indices::ids_mapped);
    let (t, ids) = (x.takes[i], side_indices::device_ids(x.sides));
    assert(take_right(x.plan, x.made, x.at, x.side_indices, t));
    let d = x.side_indices.devices@[t.gpu as int]->Some_0;
    assert(d < ids.len() && ids[d as int] == t.gpu);
    assert forall|e: int| 0 <= e < x.free.len() implies (x.row(e) == t.gpu <==> e == d) by {
        assert(ids[e] == x.row(e));
        assert(x.side_indices.devices@[ids[e] as int] == Some(e as usize));
    }
    d as int
}

/// **There is a slot for the next take**: one of its device's free slots can serve take `i - 1`.
proof fn lemma_one_free<B: Backend>(
    x: SlotTakingContext<B>,
    i: int,
    free: Seq<TransferSlots<B>>,
    took: Seq<TransferSlots<B>>,
    d: int,
) -> (n: int)
    requires
        x.right() && !copies_plan(x.plan.0, x.plan.1),
        0 < i <= x.takes.len(),
        lists_part(x, i, free, took),
        0 <= d < x.free.len() && x.row(d) == x.takes[i - 1].gpu,
    ensures
        0 <= n < if x.takes[i - 1].is_outbox {
            free[d].reads@.len()
        } else {
            free[d].stage@.len()
        },
        range_fits_slot(range_of(free[d], n, x.takes[i - 1].is_outbox), x.takes[i - 1]),
{
    let t = x.takes[i - 1];
    reveal(lists_part);
    assert(free_slot_count(free[d], t.len as int, t.is_outbox) > 0) by {
        reveal(counts_right);
        lemma_count_next(x.takes, i - 1, t.gpu, t.len as int, t.is_outbox);
    }
    let n = if t.is_outbox {
        lemma_filter_some(
            free[d].reads@,
            |y: Outbox<B>| B::slot(&y.slot).range.len() == t.len as int,
        )
    } else {
        lemma_filter_some(
            free[d].stage@,
            |y: StagingSlot<B>| B::slot(&y.slot).range.len() == t.len as int,
        )
    };
    let r = range_of(free[d], n, t.is_outbox);
    assert(on_its_row(x.plan.0, t.gpu, r, t.is_outbox)) by {
        reveal(slots_on_rows);
        if t.is_outbox {
            let _ = free[d].reads@[n];
        } else {
            let _ = free[d].stage@[n];
        }
    }
    reveal(takes_right);
    reveal(take_right);
    assert(take_right(x.plan, x.made, x.at, x.side_indices, t));
    reveal(on_its_row);
    assert(takes_slot(x.plan.0, x.plan.1, t.gpu, r.len() as int, t.is_outbox, t.buffer as int));
    n
}

/// If one slot moves from `s0` to `t0`, each slot is still in one of the two lists.
proof fn lemma_split_moves<A>(s: Seq<A>, s0: Seq<A>, t0: Seq<A>, n: int)
    requires
        0 <= n < s0.len(),
        s.to_multiset() == s0.to_multiset().add(t0.to_multiset()),
    ensures
        s.to_multiset() == s0.remove(n).to_multiset().add(t0.push(s0[n]).to_multiset()),
{
    broadcast use vstd::seq_lib::group_to_multiset_ensures;

    let (a, b) = (s0.remove(n).to_multiset(), t0.push(s0[n]).to_multiset());
    assert(s0.contains(s0[n]) && s0.to_multiset().count(s0[n]) > 0);
    assert(a == s0.to_multiset().remove(s0[n]));
    assert(b == t0.to_multiset().insert(s0[n]));
    assert(s.to_multiset() =~= a.add(b));
}

/// `counts_right` after take `i - 1`, whose slot `n` moved from `free[d]` to `took[d]`.
proof fn lemma_counts_next<B: Backend>(
    x: SlotTakingContext<B>,
    i: int,
    l: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    d: int,
    y: (TransferSlots<B>, TransferSlots<B>),
    n: int,
)
    requires
        0 < i <= x.takes.len() && l.0.len() == x.free.len() && l.1.len() == x.free.len(),
        counts_right(x, i, l.0, l.1),
        0 <= d < x.free.len(),
        forall|e: int| 0 <= e < x.free.len() ==> (x.row(e) == x.takes[i - 1].gpu <==> e == d),
        slot_removed(l.0[d], y.0, n, x.takes[i - 1].is_outbox) && slot_in(
            l.1[d],
            y.1,
            l.0[d],
            n,
            x.takes[i - 1].is_outbox,
        ),
        range_fits_slot(range_of(l.0[d], n, x.takes[i - 1].is_outbox), x.takes[i - 1]),
    ensures
        counts_right(x, i - 1, l.0.update(d, y.0), l.1.update(d, y.1)),
{
    reveal(counts_right);
    let (t, free, took) = (x.takes[i - 1], l.0.update(d, y.0), l.1.update(d, y.1));
    assert forall|e: int, m: int, back: bool|
        #![trigger free_slot_count(free[e], m, back)]
        #![trigger free_slot_count(took[e], m, back)]
        0 <= e < free.len() implies free_slot_count(free[e], m, back) >= kind_count(
        x.takes.take(i - 1),
        x.row(e),
        m,
        back,
    ) && free_slot_count(took[e], m, back) + kind_count(x.takes.take(i - 1), x.row(e), m, back)
        == kind_count(x.takes, x.row(e), m, back) by {
        lemma_count_next(x.takes, i - 1, x.row(e), m, back);
        assert(free_slot_count(l.0[e], m, back) >= kind_count(x.takes.take(i), x.row(e), m, back));
        if e == d {
            if back {
                let p = |z: Outbox<B>| B::slot(&z.slot).range.len() == m;
                if t.is_outbox {
                    lemma_filter_out(l.0[d].reads@, n, p);
                    lemma_filter_in(l.1[d].reads@, l.0[d].reads@[n], p);
                }
            } else {
                let p = |z: StagingSlot<B>| B::slot(&z.slot).range.len() == m;
                if !t.is_outbox {
                    lemma_filter_out(l.0[d].stage@, n, p);
                    lemma_filter_in(l.1[d].stage@, l.0[d].stage@[n], p);
                }
            }
        }
    }
}

/// No host cache slot is taken with it. These are two statements, so that each has its own trigger.
proof fn lemma_kept_next<B: Backend>(
    x: SlotTakingContext<B>,
    i: int,
    l: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    d: int,
    y: (TransferSlots<B>, TransferSlots<B>),
)
    requires
        lists_part(x, i, l.0, l.1) && 0 <= d < x.free.len(),
        y.0.kept@ == l.0[d].kept@ && y.1.kept@ == l.1[d].kept@,
    ensures
        forall|e: int|
            0 <= e < x.free.len() ==> (#[trigger] l.0.update(d, y.0)[e]).kept@ == x.free[e].kept@,
        forall|e: int|
            0 <= e < x.free.len() ==> (#[trigger] l.1.update(d, y.1)[e]).kept@.len() == 0,
{
    reveal(lists_part);
    assert forall|e: int| 0 <= e < x.free.len() implies (#[trigger] l.0.update(d, y.0)[e]).kept@
        == x.free[e].kept@ by {
        assert(l.0[e].kept@ == x.free[e].kept@);
    }
    assert forall|e: int| 0 <= e < x.free.len() implies (#[trigger] l.1.update(
        d,
        y.1,
    )[e]).kept@.len() == 0 by {
        assert(l.0[e].kept@ == x.free[e].kept@);
        assert(l.1[e].kept@.len() == 0);
    }
}

/// The slots that are still free and those that are taken lie on the right hosts, and the
/// clauses about their evidence still hold.
proof fn lemma_rest_next<B: Backend>(
    x: SlotTakingContext<B>,
    i: int,
    l: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    d: int,
    y: (TransferSlots<B>, TransferSlots<B>),
    n: int,
)
    requires
        x.right(),
        0 < i <= x.takes.len(),
        lists_part(x, i, l.0, l.1),
        0 <= d < x.free.len(),
        forall|e: int| 0 <= e < x.free.len() ==> (x.row(e) == x.takes[i - 1].gpu <==> e == d),
        slot_removed(l.0[d], y.0, n, x.takes[i - 1].is_outbox) && slot_in(
            l.1[d],
            y.1,
            l.0[d],
            n,
            x.takes[i - 1].is_outbox,
        ),
        range_fits_slot(range_of(l.0[d], n, x.takes[i - 1].is_outbox), x.takes[i - 1]),
    ensures
        x.on_rows(l.0.update(d, y.0)) && slots_ready_for_record(
            x.sides,
            l.0.update(d, y.0),
            x.next_record,
        ) && slots_ready_for_record(x.sides, l.1.update(d, y.1), x.next_record),
{
    reveal(lists_part);
    let (read, a, b) = (x.takes[i - 1].is_outbox, l.0[d], l.1[d]);
    // Every slot still free was free before.
    assert forall|j: int| 0 <= j < y.0.stage@.len() implies a.stage@.contains(
        #[trigger] y.0.stage@[j],
    ) by {
        let j2 = if read || j < n {
            j
        } else {
            j + 1
        };
        assert(y.0.stage@[j] == a.stage@[j2]);
    }
    assert forall|j: int| 0 <= j < y.0.reads@.len() implies a.reads@.contains(
        #[trigger] y.0.reads@[j],
    ) by {
        let j2 = if !read || j < n {
            j
        } else {
            j + 1
        };
        assert(y.0.reads@[j] == a.reads@[j2]);
    }
    lemma_rows_less((x.plan.0, x.sides.devices()), (x.out, x.landed), l.0, d, y.0);
    lemma_slots_set(x.sides, l.0, d, y.0, x.next_record);
    lemma_slots_one(x.sides, l.0, x.next_record, d);
    assert forall|j: int| 0 <= j < y.1.stage@.len() && j < b.stage@.len() implies b.stage@.contains(
        #[trigger] y.1.stage@[j],
    ) by {
        assert(y.1.stage@[j] == b.stage@[j]);
    }
    assert forall|j: int| 0 <= j < y.1.reads@.len() && j < b.reads@.len() implies b.reads@.contains(
        #[trigger] y.1.reads@[j],
    ) by {
        assert(y.1.reads@[j] == b.reads@[j]);
    }
    lemma_slots_set(x.sides, l.1, d, y.1, x.next_record);
}

/// **`lists_part` after one more slot is taken.**
proof fn lemma_lists_next<B: Backend>(
    x: SlotTakingContext<B>,
    i: int,
    l: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    d: int,
    y: (TransferSlots<B>, TransferSlots<B>),
    n: int,
)
    requires
        x.right(),
        0 < i <= x.takes.len(),
        lists_part(x, i, l.0, l.1),
        0 <= d < x.free.len(),
        forall|e: int| 0 <= e < x.free.len() ==> (x.row(e) == x.takes[i - 1].gpu <==> e == d),
        slot_removed(l.0[d], y.0, n, x.takes[i - 1].is_outbox) && slot_in(
            l.1[d],
            y.1,
            l.0[d],
            n,
            x.takes[i - 1].is_outbox,
        ),
        range_fits_slot(range_of(l.0[d], n, x.takes[i - 1].is_outbox), x.takes[i - 1]),
    ensures
        lists_part(x, i - 1, l.0.update(d, y.0), l.1.update(d, y.1)),
{
    reveal(lists_part);
    let (read, a, b) = (x.takes[i - 1].is_outbox, l.0[d], l.1[d]);
    let (free, took) = (l.0.update(d, y.0), l.1.update(d, y.1));
    lemma_counts_next(x, i, l, d, y, n);
    let _ = lemma_slot_leaves(
        x,
        Leaves { free: l.0, device: d, after: y.0, slot_index: n, range: range_of(a, n, read) },
        read,
    );
    assert forall|e: int| 0 <= e < x.free.len() implies slots_split(
        #[trigger] x.free[e],
        free[e],
        took[e],
    ) by {
        if e == d {
            if read {
                lemma_split_moves(x.free[d].reads@, a.reads@, b.reads@, n);
            } else {
                lemma_split_moves(x.free[d].stage@, a.stage@, b.stage@, n);
            }
        }
    }
    lemma_kept_next(x, i, l, d, y);
    lemma_rest_next(x, i, l, d, y, n);
    lemma_lists_put(x, i - 1, free, took);
}

/// `lists_part` from its clauses.
proof fn lemma_lists_put<B: Backend>(
    x: SlotTakingContext<B>,
    i: int,
    free: Seq<TransferSlots<B>>,
    took: Seq<TransferSlots<B>>,
)
    requires
        0 <= i <= x.takes.len() && free.len() == x.free.len() && took.len() == x.free.len(),
        forall|d: int|
            0 <= d < x.free.len() ==> slots_split(#[trigger] x.free[d], free[d], took[d]),
        x.owns(free) && x.on_rows(free),
        slots_ready_for_record(x.sides, free, x.next_record) && slots_ready_for_record(
            x.sides,
            took,
            x.next_record,
        ),
        counts_right(x, i, free, took),
        forall|d: int| 0 <= d < x.free.len() ==> (#[trigger] free[d]).kept@ == x.free[d].kept@,
        forall|d: int| 0 <= d < x.free.len() ==> (#[trigger] took[d]).kept@.len() == 0,
    ensures
        lists_part(x, i, free, took),
{
    reveal(lists_part);
}

/// Fewer free slots still lie on the right hosts.
proof fn lemma_rows_less<B: Backend>(
    of: (DeploymentData, Seq<B>),
    used: (Seq<InFlightSubmission<B>>, Seq<((nat, int), FinishedReadback<B>)>),
    sl: Seq<TransferSlots<B>>,
    d: int,
    y: TransferSlots<B>,
)
    requires
        slots_on_rows(of.0, of.1, sl, used.0, used.1),
        0 <= d < sl.len(),
        forall|j: int| 0 <= j < y.stage@.len() ==> sl[d].stage@.contains(#[trigger] y.stage@[j]),
        forall|j: int| 0 <= j < y.reads@.len() ==> sl[d].reads@.contains(#[trigger] y.reads@[j]),
    ensures
        slots_on_rows(of.0, of.1, sl.update(d, y), used.0, used.1),
{
    reveal(slots_on_rows);
    let s2 = sl.update(d, y);
    assert forall|e: int, j: int|
        0 <= e < s2.len() && 0 <= j < s2[e].stage@.len() implies on_its_row(
        of.0,
        of.1[e].view().device.0 as u64,
        B::slot(&(#[trigger] s2[e].stage@[j]).slot).range,
        false,
    ) by {
        if e == d {
            let m = choose|m: int| 0 <= m < sl[d].stage@.len() && sl[d].stage@[m] == y.stage@[j];
            let _ = sl[d].stage@[m];
        } else {
            let _ = sl[e].stage@[j];
        }
    }
    assert forall|e: int, j: int|
        0 <= e < s2.len() && 0 <= j < s2[e].reads@.len() implies on_its_row(
        of.0,
        of.1[e].view().device.0 as u64,
        B::slot(&(#[trigger] s2[e].reads@[j]).slot).range,
        true,
    ) by {
        if e == d {
            let m = choose|m: int| 0 <= m < sl[d].reads@.len() && sl[d].reads@[m] == y.reads@[j];
            let _ = sl[d].reads@[m];
        } else {
            let _ = sl[e].reads@[j];
        }
    }
}

/// The bases after buffer `b` got another one, in a list that has one for each buffer in order.
proof fn lemma_base_set(s: Seq<(u64, u64, u64)>, e: (u64, u64, u64), c: nat)
    requires
        e.0 < s.len(),
        forall|i: int| 0 <= i < s.len() ==> (#[trigger] s[i]).0 == i,
    ensures
        base_of(s.update(e.0 as int, e), c) == if c == e.0 {
            Some(Addr { device: DeviceId(e.1 as nat), offset: e.2 as int })
        } else {
            base_of(s, c)
        },
    decreases s.len(),
{
    let (n, t) = (s.len() - 1, s.update(e.0 as int, e));
    let less = s.drop_last();
    assert(s.last() == s[n] && t.last() == t[n]);
    if e.0 == n {
        assert(t.drop_last() =~= less);
    } else {
        assert forall|i: int| 0 <= i < less.len() implies (#[trigger] less[i]).0 == i by {
            assert(less[i] == s[i]);
        }
        assert(t.drop_last() =~= less.update(e.0 as int, e));
        lemma_base_set(less, e, c);
    }
}

/// A frame in which a buffer's base is replaced by its slot's address has the arguments `at_slot`.
proof fn lemma_frame_set(
    f: FrameData,
    x: InvocationFrame,
    y: InvocationFrame,
    b: u64,
    h: AllocationRange,
)
    requires
        bases_in_order(f, x),
        b < f.buffers@.len(),
        y.params == x.params && y.bases@ == x.bases@.update(b as int, (b, h.device, h.first)),
    ensures
        bases_in_order(f, y),
        frame_args(y) == at_slot(frame_args(x), b as int, h),
{
    reveal(bases_in_order);
    let (u, v) = (frame_args(y), at_slot(frame_args(x), b as int, h));
    assert forall|c: BufferId| #[trigger]
        u.base.contains_key(c) == v.base.contains_key(c) && (u.base.contains_key(c) ==> u.base[c]
            == v.base[c]) by {
        lemma_base_set(x.bases@, (b, h.device, h.first), c.0);
    }
    assert(u.base =~= v.base);
}

/// One slot that is taken from the free ones.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only the proofs read it"))]
ghost struct Leaves<B: Backend> {
    /// The free slots before.
    free: Seq<TransferSlots<B>>,
    /// The device, and its free slots afterwards.
    device: int,
    after: TransferSlots<B>,
    /// The slot's index in the device's list, and its range.
    slot_index: int,
    range: DevRange,
}

/// `y` is `x` with the base of buffer `b` at the first byte of `r`.
spec fn base_moved(x: InvocationFrame, y: InvocationFrame, b: u64, r: DevRange) -> bool {
    y.params == x.params && exists|dev: u64, first: u64|
        DeviceId(dev as nat) == r.device() && first == r.base() && y.bases@
            == #[trigger] x.bases@.update(b as int, (b, dev, first))
}

/// **`taken_slot_ranges` after one more slot is taken.** `h`: the slot's home.
proof fn lemma_homes_next<B: Backend>(
    x: SlotTakingContext<B>,
    i: int,
    l: Leaves<B>,
    frames: (InvocationFrame, InvocationFrame),
    at: Seq<(int, AllocationRange)>,
) -> (h: AllocationRange)
    requires
        x.right(),
        0 < i <= x.takes.len(),
        taken_slot_ranges(x, i, l.free, frames.0, at),
        x.owns(l.free),
        0 <= l.device < l.free.len(),
        slot_removed(l.free[l.device], l.after, l.slot_index, x.takes[i - 1].is_outbox) && l.range
            == range_of(l.free[l.device], l.slot_index, x.takes[i - 1].is_outbox),
        range_fits_slot(l.range, x.takes[i - 1]) && base_moved(
            frames.0,
            frames.1,
            x.takes[i - 1].buffer,
            l.range,
        ),
    ensures
        taken_slot_ranges(
            x,
            i - 1,
            l.free.update(l.device, l.after),
            frames.1,
            at.push((x.takes[i - 1].buffer as int, h)),
        ),
{
    let k = lemma_slot_leaves(x, l, x.takes[i - 1].is_outbox);
    assert forall|s: (int, AllocationRange)|
        s.1.first == l.range.base() && s.1.size
            == l.range.len() implies #[trigger] slot_ranges_clear(
        at.push(s),
        free_ranges(l.free.update(l.device, l.after)),
    ) by {
        reveal(taken_slot_ranges);
        lemma_homes_more(at, s, free_ranges(l.free), k);
    }
    lemma_homes_put(x, i, (l.free, l.free.update(l.device, l.after)), l.range, frames, at)
}

/// The same, from what it needs of the ranges alone: `r` is owned, and a home there is apart from
/// the ranges `free.1` that are still free and from the homes taken before.
proof fn lemma_homes_put<B: Backend>(
    x: SlotTakingContext<B>,
    i: int,
    free: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    r: DevRange,
    frames: (InvocationFrame, InvocationFrame),
    at: Seq<(int, AllocationRange)>,
) -> (h: AllocationRange)
    requires
        x.right() && 0 < i <= x.takes.len() && taken_slot_ranges(x, i, free.0, frames.0, at),
        range_owned(x.plan.0, x.made, x.given, r),
        range_fits_slot(r, x.takes[i - 1]) && base_moved(
            frames.0,
            frames.1,
            x.takes[i - 1].buffer,
            r,
        ),
        forall|s: (int, AllocationRange)|
            s.1.first == r.base() && s.1.size == r.len() ==> #[trigger] slot_ranges_clear(
                at.push(s),
                free_ranges(free.1),
            ),
    ensures
        taken_slot_ranges(x, i - 1, free.1, frames.1, at.push((x.takes[i - 1].buffer as int, h))),
        r.device() == DeviceId(h.device as nat) && r.base() == h.first && r.len() == h.size,
{
    let t = x.takes[i - 1];
    let e = choose|e: int| #[trigger] host_entry(x.plan.0, x.made, e) && is_entry(x.made, r, e);
    let h = x.made[e];
    let s = (t.buffer as int, h);
    let f = x.plan.0.plans@[x.plan.1].frame;
    reveal(taken_slot_ranges);
    assert(slot_of_take(x, t, s)) by {
        reveal(slot_of_take);
        assert(host_entry(x.plan.0, x.made, e));
    }
    lemma_buffer_listed(x, i, free.0, frames.0, at);
    assert(slot_ranges_clear(at.push(s), free_ranges(free.1)));
    lemma_frame_set(f, frames.0, frames.1, t.buffer, h);
    assert(at.push(s).drop_last() =~= at);
    assert forall|j: int| 0 <= j < at.push(s).len() implies slot_of_take(
        x,
        x.takes[x.takes.len() - 1 - j],
        #[trigger] at.push(s)[j],
    ) by {
        if j < at.len() {
            assert(at.push(s)[j] == at[j]);
        }
    }
    h
}

/// The homes of the slots taken are apart from each other and from the free ranges `rs`.
#[verifier::opaque]
spec fn slot_ranges_clear(at: Seq<(int, AllocationRange)>, rs: Seq<DevRange>) -> bool {
    &&& forall|j: int, m: int|
        0 <= j < m < at.len() ==> allocation_ranges_disjoint(#[trigger] at[j].1, #[trigger] at[m].1)
    &&& forall|j: int, m: int|
        0 <= j < at.len() && 0 <= m < rs.len() ==> off_range((#[trigger] at[j]).1, #[trigger] rs[m])
}

/// `slot_ranges_clear` with one more slot, whose range was entry `k` of the free ones.
proof fn lemma_homes_more(
    at: Seq<(int, AllocationRange)>,
    s: (int, AllocationRange),
    rs: Seq<DevRange>,
    k: int,
)
    requires
        slot_ranges_clear(at, rs),
        0 <= k < rs.len(),
        s.1.first == rs[k].base() && s.1.size == rs[k].len(),
        others_clear(rs, k),
    ensures
        slot_ranges_clear(at.push(s), rs.remove(k)),
{
    reveal(slot_ranges_clear);
    reveal(others_clear);
    let to = at.push(s);
    assert forall|j: int, m: int| 0 <= j < m < to.len() implies allocation_ranges_disjoint(
        #[trigger] to[j].1,
        #[trigger] to[m].1,
    ) by {
        assert(to[j] == at[j]);
        if m == at.len() {
            assert(off_range(at[j].1, rs[k]));
        } else {
            assert(to[m] == at[m]);
        }
    }
    assert forall|j: int, m: int|
        0 <= j < to.len() && 0 <= m < rs.remove(k).len() implies off_range(
        (#[trigger] to[j]).1,
        #[trigger] rs.remove(k)[m],
    ) by {
        assert(rs.remove(k)[m] == rs[past(m, k)]);
        if j < at.len() {
            assert(to[j] == at[j]);
        }
    }
}

// ---------------------------------------------------------------- The code
/// The first staging slot of `of` that can serve `t`.
fn find_staging_slot<B: Backend>(of: &[StagingSlot<B>], t: &SlotTake) -> (r: usize)
    requires
        exists|j: int|
            0 <= j < of@.len() && range_fits_slot(B::slot(&(#[trigger] of@[j]).slot).range, *t),
    ensures
        r < of@.len() && range_fits_slot(B::slot(&of@[r as int].slot).range, *t),
{
    let mut n: usize = 0;
    loop
        invariant
            n < of@.len(),
            exists|j: int|
                n <= j < of@.len() && range_fits_slot(B::slot(&(#[trigger] of@[j]).slot).range, *t),
        decreases of@.len() - n,
    {
        let at = B::slot_range(&of[n].slot);
        let fits = at.length() == t.len;
        if at.device_id() == t.host && fits {
            return n;
        }
        n += 1;
    }
}

/// The first outbox of `of` that can serve `t`.
fn outbox_for<B: Backend>(of: &[Outbox<B>], t: &SlotTake) -> (r: usize)
    requires
        exists|j: int|
            0 <= j < of@.len() && range_fits_slot(B::slot(&(#[trigger] of@[j]).slot).range, *t),
    ensures
        r < of@.len() && range_fits_slot(B::slot(&of@[r as int].slot).range, *t),
{
    let mut n: usize = 0;
    loop
        invariant
            n < of@.len(),
            exists|j: int|
                n <= j < of@.len() && range_fits_slot(B::slot(&(#[trigger] of@[j]).slot).range, *t),
        decreases of@.len() - n,
    {
        let at = B::slot_range(&of[n].slot);
        if at.device_id() == t.host && at.length() == t.len {
            return n;
        }
        n += 1;
    }
}

/// The index of a slot of `from` that can serve `t`.
proof fn lemma_one_serves<B: Backend>(from: TransferSlots<B>, t: SlotTake) -> (r: int)
    requires
        exists|n: int|
            0 <= n < (if t.is_outbox {
                from.reads@.len()
            } else {
                from.stage@.len()
            }) && #[trigger] range_fits_slot(range_of(from, n, t.is_outbox), t),
    ensures
        0 <= r < (if t.is_outbox {
            from.reads@.len()
        } else {
            from.stage@.len()
        }) && range_fits_slot(range_of(from, r, t.is_outbox), t),
{
    choose|n: int|
        0 <= n < (if t.is_outbox {
            from.reads@.len()
        } else {
            from.stage@.len()
        }) && #[trigger] range_fits_slot(range_of(from, n, t.is_outbox), t)
}

/// Moves one slot for `t` from `from` to the end of `to`: of those that can serve it, the one that
/// was returned first. Returns the slot's range and its index in `from`.
fn take_one<B: Backend>(from: &mut TransferSlots<B>, t: &SlotTake, to: &mut TransferSlots<B>) -> (r:
    (DevRange, Ghost<int>))
    requires
        exists|n: int|
            0 <= n < (if t.is_outbox {
                old(from).reads@.len()
            } else {
                old(from).stage@.len()
            }) && #[trigger] range_fits_slot(range_of(*old(from), n, t.is_outbox), *t),
    ensures
        slot_removed(*old(from), *final(from), r.1@, t.is_outbox) && slot_in(
            *old(to),
            *final(to),
            *old(from),
            r.1@,
            t.is_outbox,
        ),
        r.0 == range_of(*old(from), r.1@, t.is_outbox) && range_fits_slot(r.0, *t),
{
    let ghost n0 = lemma_one_serves::<B>(*from, *t);
    if t.is_outbox {
        assert(range_fits_slot(B::slot(&from.reads@[n0].slot).range, *t));
        let n = outbox_for::<B>(from.reads.as_slice(), t);
        let x = from.reads.remove(n);
        let at = B::slot_range(&x.slot);
        to.reads.push(x);
        (at, Ghost(n as int))
    } else {
        assert(range_fits_slot(B::slot(&from.stage@[n0].slot).range, *t));
        let n = find_staging_slot::<B>(from.stage.as_slice(), t);
        let x = from.stage.remove(n);
        let at = B::slot_range(&x.slot);
        to.stage.push(x);
        (at, Ghost(n as int))
    }
}

/// Empties the lists of device `d`.
fn clear_device_lists<B: Backend>(v: &mut Vec<TransferSlots<B>>, d: usize)
    requires
        d < old(v)@.len(),
    ensures
        final(v)@.len() == old(v)@.len(),
        final(v)@[d as int].stage@.len() == 0 && final(v)@[d as int].reads@.len() == 0
            && final(v)@[d as int].kept@.len() == 0,
        forall|e: int| 0 <= e < d ==> #[trigger] final(v)@[e] == old(v)@[e],
{
    let mut x = v.remove(d);
    x.stage.clear();
    x.reads.clear();
    x.kept.clear();
    v.insert(d, x);
}

/// Makes `v` a list of `n` empty lists. The path keeps `v` between records for its capacity. The
/// lists are empty already: what the last record did not use was returned to the free ones
/// (`give_rest`).
fn no_slots<B: Backend>(v: &mut Vec<TransferSlots<B>>, n: usize)
    ensures
        final(v)@.len() == n,
        forall|d: int|
            0 <= d < n ==> (#[trigger] final(v)@[d]).stage@.len() == 0 && final(v)@[d].reads@.len()
                == 0 && final(v)@[d].kept@.len() == 0,
{
    v.truncate(n);
    let mut d: usize = 0;
    while d < n
        invariant
            d <= n && v@.len() <= n && (d <= v@.len()),
            forall|e: int|
                0 <= e < d ==> (#[trigger] v@[e]).stage@.len() == 0 && v@[e].reads@.len() == 0
                    && v@[e].kept@.len() == 0,
        decreases n - d,
    {
        if d == v.len() {
            v.push(TransferSlots { stage: Vec::new(), reads: Vec::new(), kept: Vec::new() });
        } else {
            clear_device_lists::<B>(v, d);
        }
        d += 1;
    }
}

/// Moves one slot for `t` from the free ones of device `d` to those taken there. Returns the slot's
/// range and the index that it had.
fn move_slot<B: Backend>(
    free: &mut Vec<TransferSlots<B>>,
    took: &mut Vec<TransferSlots<B>>,
    d: usize,
    t: &SlotTake,
) -> (r: (DevRange, Ghost<int>))
    requires
        d < old(free)@.len() && d < old(took)@.len(),
        exists|n: int|
            0 <= n < (if t.is_outbox {
                old(free)@[d as int].reads@.len()
            } else {
                old(free)@[d as int].stage@.len()
            }) && #[trigger] range_fits_slot(range_of(old(free)@[d as int], n, t.is_outbox), *t),
    ensures
        final(free)@ == old(free)@.update(d as int, final(free)@[d as int]) && final(took)@ == old(
            took,
        )@.update(d as int, final(took)@[d as int]),
        slot_removed(old(free)@[d as int], final(free)@[d as int], r.1@, t.is_outbox),
        slot_in(
            old(took)@[d as int],
            final(took)@[d as int],
            old(free)@[d as int],
            r.1@,
            t.is_outbox,
        ),
        r.0 == range_of(old(free)@[d as int], r.1@, t.is_outbox) && range_fits_slot(r.0, *t),
{
    let ghost l0 = (free@, took@);
    let mut from = free.remove(d);
    let mut to = took.remove(d);
    let r = take_one::<B>(&mut from, t, &mut to);
    free.insert(d, from);
    took.insert(d, to);
    assert(free@ =~= l0.0.update(d as int, from) && took@ =~= l0.1.update(d as int, to));
    r
}

/// Sets the base of buffer `b` in the frame to the slot at `r`.
fn set_base(frame: &mut InvocationFrame, b: u64, r: &DevRange)
    requires
        b < old(frame).bases@.len(),
    ensures
        base_moved(*old(frame), *final(frame), b, *r),
{
    assert(b < frame.bases.len());
    let (dev, first) = (r.device_id(), r.base_addr());
    let ghost f0 = *frame;
    frame.bases.set(b as usize, (b, dev, first));
    assert(frame.bases@ == f0.bases@.update(b as int, (b, dev, first)));
}

/// The index of the handle for the GPU of take `i`.
fn handle_of<B: Backend>(
    side_indices: &SideIndices,
    t: &SlotTake,
    x: Ghost<SlotTakingContext<B>>,
    i: Ghost<int>,
) -> (d: usize)
    requires
        x@.right() && x@.side_indices == *side_indices,
        0 <= i@ < x@.takes.len() && x@.takes[i@] == *t,
    ensures
        d < x@.free.len(),
        forall|e: int| 0 <= e < x@.free.len() ==> (x@.row(e) == t.gpu <==> e == d),
{
    let ghost d0 = lemma_handle(x@, i@);
    assert(t.gpu < side_indices.devices.len() && side_indices.devices@[t.gpu as int] == Some(
        d0 as usize,
    ));
    match side_indices.devices[t.gpu as usize] {
        Some(d) => d,
        None => vstd::pervasive::unreached(),
    }
}

/// Takes the slot of take `i - 1`.
fn take_next<B: Backend>(
    free: &mut Vec<TransferSlots<B>>,
    took: &mut Vec<TransferSlots<B>>,
    from: (&[SlotTake], &SideIndices),
    i: usize,
    frame: &mut InvocationFrame,
    x: Ghost<TakenSoFar<B>>,
) -> (r: Ghost<Seq<(int, AllocationRange)>>)
    requires
        0 < i <= from.0@.len() && !copies_plan(x@.0.plan.0, x@.0.plan.1) && x@.0.right()
            && x@.0.takes == from.0@ && x@.0.side_indices == *from.1,
        lists_part(x@.0, i as int, old(free)@, old(took)@),
        taken_slot_ranges(x@.0, i as int, old(free)@, *old(frame), x@.1),
    ensures
        lists_part(x@.0, i - 1, final(free)@, final(took)@),
        taken_slot_ranges(x@.0, i - 1, final(free)@, *final(frame), r@),
{
    let t = from.0[i - 1];
    let ghost (y, at, l0, f0) = (x@.0, x@.1, (free@, took@), *frame);
    let d = handle_of::<B>(from.1, &t, Ghost(y), Ghost(i - 1));
    proof {
        let _ = lemma_one_free(y, i as int, free@, took@, d as int);
        assert(free@.len() == y.free.len() && took@.len() == y.free.len() && y.owns(free@)) by {
            reveal(lists_part);
        }
        lemma_buffer_listed(y, i as int, free@, *frame, at);
    }
    let (r, n) = move_slot::<B>(free, took, d, &t);
    set_base(frame, t.buffer, &r);
    let ghost (a, b) = (free@[d as int], took@[d as int]);
    let ghost h = lemma_homes_next(
        y,
        i as int,
        Leaves { free: l0.0, device: d as int, after: a, slot_index: n@, range: r },
        (f0, *frame),
        at,
    );
    proof {
        lemma_lists_next(y, i as int, l0, d as int, (a, b), n@);
    }
    Ghost(at.push((t.buffer as int, h)))
}

/// Takes all slots, the last of the list first, since the runner takes a device's slots from the
/// end.
fn take_all<B: Backend>(
    free: &mut Vec<TransferSlots<B>>,
    took: &mut Vec<TransferSlots<B>>,
    from: (&[SlotTake], &SideIndices),
    frame: InvocationFrame,
    x: Ghost<SlotTakingContext<B>>,
) -> (r: (InvocationFrame, Ghost<Seq<(int, AllocationRange)>>))
    requires
        !copies_plan(x@.plan.0, x@.plan.1) && x@.right() && x@.takes == from.0@ && x@.side_indices
            == *from.1,
        lists_part(x@, from.0@.len() as int, old(free)@, old(took)@),
        taken_slot_ranges(x@, from.0@.len() as int, old(free)@, frame, Seq::empty()),
    ensures
        lists_part(x@, 0, final(free)@, final(took)@),
        taken_slot_ranges(x@, 0, final(free)@, r.0, r.1@),
{
    let mut frame = frame;
    let mut at: Ghost<Seq<(int, AllocationRange)>> = Ghost(Seq::empty());
    let mut i = from.0.len();
    while i > 0
        invariant
            i <= from.0@.len(),
            !copies_plan(x@.plan.0, x@.plan.1) && x@.right() && x@.takes == from.0@
                && x@.side_indices == *from.1,
            lists_part(x@, i as int, free@, took@),
            taken_slot_ranges(x@, i as int, free@, frame, at@),
        decreases i,
    {
        at = take_next::<B>(free, took, from, i, &mut frame, Ghost((x@, at@)));
        i -= 1;
    }
    (frame, at)
}

/// The frame has a base for the buffer of the next take.
proof fn lemma_buffer_listed<B: Backend>(
    x: SlotTakingContext<B>,
    i: int,
    free: Seq<TransferSlots<B>>,
    frame: InvocationFrame,
    at: Seq<(int, AllocationRange)>,
)
    requires
        x.right(),
        0 < i <= x.takes.len(),
        taken_slot_ranges(x, i, free, frame, at),
    ensures
        x.takes[i - 1].buffer < frame.bases@.len()
            == x.plan.0.plans@[x.plan.1].frame.buffers@.len(),
{
    reveal(taken_slot_ranges);
    reveal(bases_in_order);
    reveal(takes_right);
    reveal(take_right);
    reveal(alone_first);
    assert(take_right(x.plan, x.made, x.at, x.side_indices, x.takes[i - 1]));
}

// ---------------------------------------------------------------- What all of them give
/// The slot of a take can hold its buffer: the buffer's home at startup has the slot's length, and
/// the frame put the buffer in that home.
proof fn lemma_take_holds<B: Backend>(
    x: SlotTakingContext<B>,
    homes: SessionAllocations,
    t: SlotTake,
    s: (int, AllocationRange),
)
    requires
        take_right(x.plan, x.made, x.at, x.side_indices, t) && slot_of_take(x, t, s),
        0 <= x.plan.1 < x.plan.0.plans@.len(),
        homes.fits(x.plan.0) && homes.at_open() == x.made && homes.of_plan(x.plan.1) == x.at,
        placed(x.plan.0.plans@[x.plan.1].frame, homes.homes(), x.at, frame_args(x.frame)),
    ensures
        slot_holds(
            x.plan.0.plans@[x.plan.1].frame,
            homes.homes(),
            x.at,
            frame_args(x.frame),
            s.0,
            s.1,
        ),
{
    reveal(take_right);
    reveal(slot_of_take);
    reveal(alone_first);
    let (f, b) = (x.plan.0.plans@[x.plan.1].frame, t.buffer as int);
    let a = f.buffers@[b].alloc as int;
    homes.lemma_fits(x.plan.0, x.plan.1);
    assert(allocation_fits_range(f, homes.homes(), x.at, a)) by {
        reveal(allocation_ranges_ok);
    }
    let (h, h0) = (homes.homes()[x.at[a] as int], x.made[x.at[a] as int]);
    assert(h == h0 || is_renamed_allocation_range(x.plan.0, h0, h, homes.first_name())) by {
        reveal(allocation_ranges_since_open);
    }
    assert(buffer_placed(f, homes.homes(), x.at, frame_args(x.frame), b)) by {
        reveal(placed);
    }
    reveal(buffer_placed);
    let l = choose|l: int| #[trigger] host_entry(x.plan.0, x.made, l) && s.1 == x.made[l];
    assert(s.1.first + s.1.size <= u64::MAX) by {
        lemma_entry_end(x.plan.0, homes, x.plan.1, l);
    }
}

/// A home made at startup that is no source still exists, and ends inside the address space, below
/// every name.
proof fn lemma_entry_end(d: DeploymentData, homes: SessionAllocations, q: int, l: int)
    requires
        homes.fits(d) && 0 <= q < d.plans@.len(),
        0 <= l < homes.at_open().len() && !is_source(homes.at_open()[l]),
    ensures
        homes.at_open()[l].first + homes.at_open()[l].size <= u64::MAX,
        homes.at_open()[l].first + homes.at_open()[l].size <= homes.first_name(),
{
    homes.lemma_fits(d, q);
    reveal(allocation_ranges_since_open);
    reveal(allocation_ranges_below);
    reveal(ranges_apart);
    assert(homes.homes()[l] == homes.at_open()[l] || is_renamed_allocation_range(
        d,
        homes.at_open()[l],
        homes.homes()[l],
        homes.first_name(),
    ));
    let _ = homes.at_open()[l];
}

/// A slot is apart from the home of a buffer that takes none. That home is on a GPU, or it is an
/// inbox or a weight, which has a name above all memory or lies where it was made.
proof fn lemma_slotless_apart<B: Backend>(
    x: SlotTakingContext<B>,
    homes: SessionAllocations,
    b: int,
    t: SlotTake,
    s: (int, AllocationRange),
)
    requires
        slotless(x.plan, x.made, x.at, b) && slot_of_take(x, t, s),
        0 <= x.plan.1 < x.plan.0.plans@.len(),
        homes.fits(x.plan.0) && homes.at_open() == x.made && homes.of_plan(x.plan.1) == x.at,
    ensures
        allocation_ranges_disjoint(
            homes.homes()[x.at[x.plan.0.plans@[x.plan.1].frame.buffers@[b].alloc as int] as int],
            s.1,
        ),
{
    reveal(slotless);
    reveal(slot_of_take);
    let (d, q) = x.plan;
    let f = d.plans@[q].frame;
    let a = f.buffers@[b].alloc as int;
    homes.lemma_fits(d, q);
    assert(allocation_fits_range(f, homes.homes(), x.at, a)) by {
        reveal(allocation_ranges_ok);
    }
    let i = x.at[a] as int;
    let (h, h0) = (homes.homes()[i], x.made[i]);
    let l = choose|l: int| #[trigger] host_entry(d, x.made, l) && s.1 == x.made[l];
    lemma_entry_end(d, homes, q, l);
    assert(h == h0 || is_renamed_allocation_range(d, h0, h, homes.first_name())) by {
        reveal(allocation_ranges_since_open);
    }
    if h.device == s.1.device && h == h0 {
        assert(i != l);
        reveal(one_memory_apart);
        if i < l {
            let _ = (x.made[i], x.made[l]);
        } else {
            let _ = (x.made[l], x.made[i]);
        }
    }
}

/// Each slot is one whole home made at startup, on a host.
proof fn lemma_whole_homes<B: Backend>(x: SlotTakingContext<B>, at: Seq<(int, AllocationRange)>)
    requires
        at.len() == x.takes.len(),
        forall|j: int|
            0 <= j < at.len() ==> slot_of_take(x, x.takes[x.takes.len() - 1 - j], #[trigger] at[j]),
    ensures
        slots_from_list(x.plan.0, at, x.made),
{
    assert forall|j: int| 0 <= j < at.len() implies in_host_list(
        x.plan.0,
        (#[trigger] at[j]).1,
        x.made,
    ) by {
        reveal(slot_of_take);
        assert(slot_of_take(x, x.takes[x.takes.len() - 1 - j], at[j]));
        let m = choose|m: int| #[trigger] host_entry(x.plan.0, x.made, m) && at[j].1 == x.made[m];
        assert(at[j].1 == x.made[m]);
        reveal(in_host_list);
    }
    reveal(slots_from_list);
}

/// No slot is taken for a buffer whose home is an inbox or a weight.
proof fn lemma_off_sources<B: Backend>(x: SlotTakingContext<B>, at: Seq<(int, AllocationRange)>)
    requires
        at.len() == x.takes.len(),
        takes_right(x.plan, x.made, x.at, x.side_indices, x.takes),
        forall|j: int|
            0 <= j < at.len() ==> slot_of_take(x, x.takes[x.takes.len() - 1 - j], #[trigger] at[j]),
    ensures
        slots_off_sources(x.plan.0.plans@[x.plan.1].frame, x.made, x.at, at),
{
    let f = x.plan.0.plans@[x.plan.1].frame;
    reveal(slots_off_sources);
    assert forall|j: int| 0 <= j < at.len() implies {
        let b = (#[trigger] at[j]).0;
        let a = f.buffers@[b].alloc as int;
        0 <= b < f.buffers@.len() && a < x.at.len() && x.at[a] < x.made.len() && !is_source(
            x.made[x.at[a] as int],
        )
    } by {
        reveal(slot_of_take);
        reveal(takes_right);
        reveal(take_right);
        reveal(alone_first);
        assert(slot_of_take(x, x.takes[x.takes.len() - 1 - j], at[j]));
        assert(take_right(x.plan, x.made, x.at, x.side_indices, x.takes[x.takes.len() - 1 - j]));
    }
}

/// **The lists once every slot is taken**: each slot is in one of the two, those taken fit their
/// devices, and no more were taken than the plan has buffers for.
#[verifier::opaque]
spec fn lists_end<B: Backend>(
    x: SlotTakingContext<B>,
    free: Seq<TransferSlots<B>>,
    took: Seq<TransferSlots<B>>,
) -> bool {
    &&& free.len() == x.free.len() && took.len() == x.free.len() && slots_ready_for_record(
        x.sides,
        took,
        x.next_record,
    )
    &&& forall|d: int| 0 <= d < x.free.len() ==> slots_split(#[trigger] x.free[d], free[d], took[d])
    &&& forall|d: int, n: int, back: bool|
        0 <= d < x.sides.devices().len() ==> #[trigger] free_slot_count(took[d], n, back)
            <= plan_slot_count(x.plan.0, x.plan.1, x.row(d), n, back)
}

/// `lists_end` follows once a slot was taken for each entry of the list.
proof fn lemma_lists_end<B: Backend>(
    x: SlotTakingContext<B>,
    l: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
)
    requires
        x.right() && lists_part(x, 0, l.0, l.1),
    ensures
        lists_end(x, l.0, l.1),
{
    reveal(lists_part);
    reveal(lists_end);
    assert forall|d: int, n: int, back: bool|
        0 <= d < x.sides.devices().len() implies #[trigger] free_slot_count(l.1[d], n, back)
        <= plan_slot_count(x.plan.0, x.plan.1, x.row(d), n, back) by {
        reveal(counts_right);
        lemma_takes_within(x, x.row(d), n, back);
    }
}

/// **After all slots are taken**, `slots_give` holds.
proof fn lemma_all_taken<B: Backend>(
    x: SlotTakingContext<B>,
    homes: SessionAllocations,
    l: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    frame: InvocationFrame,
    at: Seq<(int, AllocationRange)>,
)
    requires
        x.right(),
        lists_end(x, l.0, l.1),
        taken_slot_ranges(x, 0, l.0, frame, at),
        homes.fits(x.plan.0) && homes.at_open() == x.made && homes.of_plan(x.plan.1) == x.at,
        placed(x.plan.0.plans@[x.plan.1].frame, homes.homes(), x.at, frame_args(x.frame)),
    ensures
        slots_give(x.plan, x.sides.devices(), homes, (x.free, l.0), l.1, (x.frame, frame), at),
        slots_ready_for_record(x.sides, l.1, x.next_record),
{
    let f = x.plan.0.plans@[x.plan.1].frame;
    let last = x.takes.len() - 1;
    reveal(lists_end);
    reveal(taken_slot_ranges);
    assert forall|i: int, j: int| 0 <= i < j < at.len() implies allocation_ranges_disjoint(
        #[trigger] at[i].1,
        #[trigger] at[j].1,
    ) by {
        reveal(slot_ranges_clear);
    }
    assert forall|j: int| 0 <= j < at.len() implies take_right(
        x.plan,
        x.made,
        x.at,
        x.side_indices,
        #[trigger] x.takes[last - j],
    ) && slot_of_take(x, x.takes[last - j], at[j]) by {
        reveal(takes_right);
        let _ = at[j];
    }
    assert forall|j: int| 0 <= j < at.len() implies (#[trigger] at[j]).0 == x.takes[last - j].buffer
        && alone_first(f, at[j].0) by {
        let _ = x.takes[last - j];
        reveal(slot_of_take);
        reveal(take_right);
    }
    lemma_whole_homes(x, at);
    lemma_off_sources(x, at);
    assert forall|i: int, j: int| 0 <= i < j < at.len() implies #[trigger] at[i].0
        != #[trigger] at[j].0 by {
        reveal(takes_right);
        assert(x.takes[last - j].buffer != x.takes[last - i].buffer);
    }
    assert forall|j: int| 0 <= j < at.len() implies #[trigger] slot_holds(
        f,
        homes.homes(),
        x.at,
        frame_args(x.frame),
        at[j].0,
        at[j].1,
    ) by {
        lemma_take_holds(x, homes, x.takes[last - j], at[j]);
    }
    assert forall|j: int, b: int|
        0 <= j < at.len() && 0 <= b < f.buffers@.len() && (forall|i: int|
            0 <= i < at.len() ==> (#[trigger] at[i]).0 != b) implies allocation_ranges_disjoint(
        homes.homes()[#[trigger] x.at[f.buffers@[b].alloc as int] as int],
        (#[trigger] at[j]).1,
    ) by {
        assert(slotless(x.plan, x.made, x.at, b)) by {
            assert forall|i: int| 0 <= i < x.takes.len() implies (#[trigger] x.takes[i]).buffer
                != b by {
                assert(at[last - i].0 == x.takes[last - (last - i)].buffer);
            }
            reveal(takes_right);
        }
        lemma_slotless_apart(x, homes, b, x.takes[last - j], at[j]);
    }
    reveal(slots_give);
}

/// Before the first take all slots are free, and there are enough of each kind.
proof fn lemma_none_taken<B: Backend>(x: SlotTakingContext<B>, took: Seq<TransferSlots<B>>)
    requires
        x.right(),
        took.len() == x.free.len(),
        forall|d: int|
            0 <= d < took.len() ==> (#[trigger] took[d]).stage@.len() == 0 && took[d].reads@.len()
                == 0 && took[d].kept@.len() == 0,
        x.owns(x.free) && x.on_rows(x.free),
        slots_ready_for_record(x.sides, x.free, x.next_record) && bases_in_order(
            x.plan.0.plans@[x.plan.1].frame,
            x.frame,
        ),
        forall|d: int, n: int, back: bool|
            0 <= d < x.free.len() ==> #[trigger] free_slot_count(x.free[d], n, back)
                >= plan_slot_count(x.plan.0, x.plan.1, x.row(d), n, back),
    ensures
        lists_part(x, x.takes.len() as int, x.free, took),
        taken_slot_ranges(x, x.takes.len() as int, x.free, x.frame, Seq::empty()),
{
    assert(x.takes.take(x.takes.len() as int) =~= x.takes);
    lemma_slots_none(x.sides, took, x.next_record);
    assert(counts_right(x, x.takes.len() as int, x.free, took)) by {
        reveal(counts_right);
        assert forall|d: int, n: int, back: bool|
            #![trigger free_slot_count(x.free[d], n, back)]
            #![trigger free_slot_count(took[d], n, back)]
            0 <= d < x.free.len() implies free_slot_count(x.free[d], n, back) >= kind_count(
            x.takes,
            x.row(d),
            n,
            back,
        ) && free_slot_count(took[d], n, back) == 0 by {
            lemma_takes_within(x, x.row(d), n, back);
            let _ = took[d];
            if back {
                took[d].reads@.lemma_filter_len(|y: Outbox<B>| B::slot(&y.slot).range.len() == n);
            } else {
                took[d].stage@.lemma_filter_len(
                    |y: StagingSlot<B>| B::slot(&y.slot).range.len() == n,
                );
            }
        }
    }
    assert forall|d: int| 0 <= d < x.free.len() implies slots_split(
        #[trigger] x.free[d],
        x.free[d],
        took[d],
    ) by {
        broadcast use vstd::seq_lib::group_to_multiset_ensures;

        assert(took[d].stage@ =~= Seq::empty() && took[d].reads@ =~= Seq::empty() && took[d].kept@
            =~= Seq::empty());
        assert(x.free[d].kept@.to_multiset() =~= x.free[d].kept@.to_multiset().add(
            took[d].kept@.to_multiset(),
        ));
        assert(x.free[d].stage@.to_multiset() =~= x.free[d].stage@.to_multiset().add(
            took[d].stage@.to_multiset(),
        ));
        assert(x.free[d].reads@.to_multiset() =~= x.free[d].reads@.to_multiset().add(
            took[d].reads@.to_multiset(),
        ));
    }
    reveal(lists_part);
    reveal(taken_slot_ranges);
    reveal(slot_ranges_clear);
}

/// `took_listed` holds once all slots are taken.
proof fn lemma_took_listed<B: Backend>(
    x: SlotTakingContext<B>,
    free: Seq<TransferSlots<B>>,
    frame: InvocationFrame,
    at: Seq<(int, AllocationRange)>,
)
    requires
        taken_slot_ranges(x, 0, free, frame, at),
    ensures
        took_listed(x.takes, at),
{
    reveal(taken_slot_ranges);
    reveal(took_listed);
    assert forall|j: int| 0 <= j < at.len() implies (#[trigger] at[j]).0 == x.takes[x.takes.len()
        - 1 - j].buffer by {
        reveal(slot_of_take);
        assert(slot_of_take(x, x.takes[x.takes.len() - 1 - j], at[j]));
    }
}

// ---------------------------------------------------------------- The call
/// **Takes the slots of the record that `p.3` asks for** from the free ones into `took`, and
/// returns the frame with their addresses. The second result says for which buffer each slot was
/// taken. `p`: the path before the record, the deployment, the homes with the record's names, and
/// what is asked.
///
/// It refuses nothing: with `ask_right` there is a free slot of every kind (`lemma_room_free`).
pub(super) fn take_slots<B: Backend, K: HostKernel<B>>(
    free: &mut Vec<TransferSlots<B>>,
    took: &mut Vec<TransferSlots<B>>,
    takes: &[SlotTake],
    side_indices: &SideIndices,
    frame: InvocationFrame,
    p: Ghost<(PathView<B, K>, Deployment, SessionAllocations, GhostInvocationRequest)>,
) -> (r: (InvocationFrame, Ghost<Seq<(int, AllocationRange)>>))
    requires
        path_state(p@.0, p@.1) && ask_right(p@.0, p@.1, p@.3)
            && !crate::session::path::outs::is_copy(p@.0, p@.3.plan),
        p@.0.free == old(free)@ && p@.0.side_indices == *side_indices,
        p@.2.fits(p@.0.opened.1.raw) && p@.2.at_open() == p@.0.homes.at_open(),
        framed(p@.0.opened.1.raw, p@.3.plan, p@.3.ints, p@.0.homes, p@.2, frame),
        takes_right(
            (p@.0.opened.1.raw, p@.3.plan),
            p@.2.at_open(),
            p@.2.of_plan(p@.3.plan),
            *side_indices,
            takes@,
        ),
    ensures
        final(free)@.len() == old(free)@.len(),
        slots_give(
            (p@.0.opened.1.raw, p@.3.plan),
            p@.0.sides.devices(),
            p@.2,
            (old(free)@, final(free)@),
            final(took)@,
            (frame, r.0),
            r.1@,
        ),
        took_listed(takes@, r.1@),
        ready_for_record(p@.0.sides, None, p@.0.next) && slots_ready_for_record(
            p@.0.sides,
            final(took)@,
            p@.0.next,
        ),
        final(took)@.len() == old(free)@.len() && forall|d: int|
            0 <= d < old(free)@.len() ==> (#[trigger] final(free)@[d]).kept@ == old(free)@[d].kept@
                && final(took)@[d].kept@.len() == 0,
{
    let ghost (q, a, homes) = (p@.0, p@.3, p@.2);
    let ghost x = SlotTakingContext {
        plan: (q.opened.1.raw, a.plan),
        sides: q.sides,
        next_record: q.next,
        made: homes.at_open(),
        at: homes.of_plan(a.plan),
        side_indices: *side_indices,
        busy: q.busy,
        given: q.sides.arena().given(),
        takes: takes@,
        out: q.in_flight,
        landed: q.landed,
        free: free@,
        frame,
    };
    no_slots::<B>(took, free.len());
    proof {
        assert(q.sides.live() && 0 <= a.plan < q.opened.1.raw.plans@.len()) by {
            reveal(ask_right);
        }
        lemma_slots_ready(q, p@.1);
        // Neither the load nor a step is a plan that copies, by its data too.
        assert(!copies_plan(q.opened.1.raw, a.plan)) by {
            reveal(slots_enough);
            lemma_state(q, p@.1);
            lemma_copies_plan::<B, K>(q.opened.0, q.opened.1, q.host.0, a.plan);
        }
        assert(free.len() == x.free.len());
        assert forall|d: int, n: int, back: bool|
            0 <= d < x.free.len() implies #[trigger] free_slot_count(x.free[d], n, back)
            >= plan_slot_count(x.plan.0, x.plan.1, x.row(d), n, back) by {
            lemma_room_free(q, p@.1, a, d, n, back);
        }
        reveal(framed);
        lemma_none_taken(x, took@);
    }
    let r = take_all::<B>(free, took, (takes, side_indices), frame, Ghost(x));
    proof {
        reveal(lists_part);
        assert forall|d: int| 0 <= d < x.free.len() implies (#[trigger] free@[d]).kept@
            == x.free[d].kept@ && took@[d].kept@.len() == 0 by {}
        lemma_lists_end(x, (free@, took@));
        lemma_all_taken(x, homes, (free@, took@), r.0, r.1@);
        lemma_took_listed(x, free@, r.0, r.1@);
    }
    r
}

} // verus!
