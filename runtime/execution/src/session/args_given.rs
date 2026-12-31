//! **A record's buffers lie in memory that the backend gave, and one address names one byte**: the
//! proofs of `buffers_aligned_in_allocations` and `addresses_apart`, two conjuncts of
//! `invocations_args_ok`. A device is here an entry of the deployment's device table, a GPU or a
//! host.
//!
//! Each record's arguments place its plan's buffers over that record's homes (`records_placed`,
//! from `frame_of`), so a buffer lies in its home.
//!
//! `lemma_buffers_given`: a GPU home is a range that the backend gave the run and starts at a
//! multiple of 256 (`device_ranges_given_by_backend`). The plan verifier's `frames_aligned` says
//! that a GPU buffer starts at a multiple of 256 inside its allocation. So every GPU buffer is
//! aligned and inside one given range.
//!
//! `lemma_addresses_apart`: two homes on different devices of one node share no address
//! (`rows_apart`), and placed arguments name only buffers of the frame (`placed`). So two buffers
//! on different devices of one node share no address.
//!
//! `lemma_rows_apart`: `rows_apart` follows from the session's one list of memory. Every home of a
//! record is in the list or is an inbox name at or above `start` (`homes_listed`). No two ranges of
//! the list share an address, whatever their devices (`one_memory_apart`), and the list ends below
//! `start` (`allocation_ranges_below`). Two names on different devices of one node share none
//! (`names_apart`, `HostAddresses`).
//!
//! The session's homes (`SessionAllocations`) give the rest, record by record.
//! `lemma_homes_listed`: a home is what it was at startup, a name, or a whole entry of the list
//! made at startup (`ranges_from_open`). `lemma_names_apart`: each name lies above the names given
//! before it. `lemma_device_ranges_given_by_backend`: a GPU home never changes after startup, when
//! it was a range that the backend gave.
//!
//! For a record with a staging slot, `take_slots` puts the slot into the frame after `frame()` made
//! it. Its homes are then the session's homes with its slots (`with_slots`), and its arguments are
//! `args_with_slots(..)`. `lemma_slots_home` gives `records_placed` over them.
//! `lemma_slots_from_open` gives `ranges_from_open`, since each slot is a whole entry, on a host,
//! of the list made at startup (`slots_from_list`). The code that writes the record has to
//! show those two equalities and `slots_from_list`.
#[cfg(verus_keep_ghost)]
use super::homes::{
    buffer_placed, allocation_bytes, allocation_fits_range, allocation_ranges_ok, lemma_in_home,
    lemma_placed_named, one_memory_apart, placed, AllocationRange,
};
#[cfg(verus_keep_ghost)]
use super::homes::opened::{allocation_ranges_since_open, host_row, is_renamed_allocation_range};
#[cfg(verus_keep_ghost)]
use super::homes::slots::{alone_first, lemma_with_slots_len, lemma_with_slots_shape, with_slots};
#[cfg(verus_keep_ghost)]
use super::host_writes::{records_placed, SessionPlaces};
#[cfg(verus_keep_ghost)]
use super::inbox_names::allocation_ranges_below;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::aligned::{alloc_start, frames_aligned, lemma_bases_aligned};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{DeploymentData, FrameData};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The home of allocation `a` of plan `q` in record `k`.
// verus-lint: allow(no-new-open-spec): two lookups, named
pub open spec fn home_at(p: SessionPlaces, k: int, q: int, a: int) -> AllocationRange {
    (p.invocation_homes)(k)[(p.allocation_homes)(q)[a] as int]
}

/// Home `h` lies in one range that the backend gave the run, and starts at a multiple of 256.
#[verifier::opaque]
pub open spec fn range_given_by_backend(r: Run, h: AllocationRange) -> bool {
    &&& h.first % 256 == 0
    &&& exists|g: int|
        0 <= g < r.given.len() && #[trigger] r.given[g].0 == DeviceId(h.device as nat)
            && r.given[g].1 <= h.first && h.first + h.size <= r.given[g].1 + r.given[g].2
}

/// **Every GPU allocation's home is memory that the backend gave**: in every record, the home of an
/// allocation that is not on a host lies in one range that the backend gave the run, and starts at
/// a multiple of 256. Startup has to show it: it makes each GPU home from one allocation of the
/// backend (`OpenedPlans`) and keeps it for the session.
#[verifier::opaque]
pub open spec fn device_ranges_given_by_backend(d: Deployment, r: Run, p: SessionPlaces) -> bool {
    forall|k: int, a: int|
        0 <= k < r.invocations.len() && 0 <= a
            < p.frames[r.invocations[k].plan as int].allocs@.len() && !is_host(
            d.devices,
            DeviceId(p.frames[r.invocations[k].plan as int].allocs@[a].device as nat),
        ) ==> #[trigger] range_given_by_backend(r, home_at(p, k, r.invocations[k].plan as int, a))
}

/// Buffer `b` of record `k`'s frame lies in its allocation's home: its span `(lo, hi)` is within
/// the home's size, and its base is the home's first byte plus `lo`, on the home's device.
proof fn lemma_buffer_home(d: Deployment, r: Run, p: SessionPlaces, k: int, b: BufferId)
    requires
        records_placed(d, r, p),
        0 <= k < r.invocations.len(),
        d.plans[r.invocations[k].plan as int].frame.buffers.contains_key(b),
    ensures
        ({
            let q = r.invocations[k].plan as int;
            let f = d.plans[q].frame;
            let args = r.invocations[k].args;
            let fd = p.frames[q];
            let a = fd.buffers@[b.0 as int].alloc as int;
            let h = home_at(p, k, q, a);
            &&& b.0 < fd.buffers@.len() && 0 <= a < fd.allocs@.len()
            &&& f.buffers[b].alloc == AllocId(a as nat) && f.allocs[AllocId(a as nat)].device
                == DeviceId(fd.allocs@[a].device as nat)
            &&& args.base.contains_key(b) && args.base[b].device == DeviceId(h.device as nat)
            &&& buffer_span(args, f, f.buffers[b]) is Some
            &&& 0 <= buffer_span(args, f, f.buffers[b])->Some_0.0 <= buffer_span(
                args,
                f,
                f.buffers[b],
            )->Some_0.1 <= h.size
            &&& args.base[b].offset == h.first + buffer_span(args, f, f.buffers[b])->Some_0.0
        }),
{
    let q = r.invocations[k].plan as int;
    let args = r.invocations[k].args;
    reveal(records_placed);
    let fd = p.frames[q];
    assert(fd.den() == d.plans[q].frame);
    reveal(FrameData::den);
    let bi = b.0 as int;
    assert(BufferId(bi as nat) == b);
    assert(0 <= bi < fd.buffers@.len());
    reveal(placed);
    assert(buffer_placed(fd, (p.invocation_homes)(k), (p.allocation_homes)(q), args, bi));
    reveal(buffer_placed);
    reveal(allocation_ranges_ok);
}

/// **GPU buffers lie in memory that the backend gave, aligned to 256 bytes**
/// (`buffers_aligned_in_allocations`).
pub proof fn lemma_buffers_given(d: Deployment, r: Run, p: SessionPlaces)
    requires
        records_placed(d, r, p),
        device_ranges_given_by_backend(d, r, p),
        frames_aligned(d),
        forall|k: int|
            0 <= k < r.invocations.len() ==> invocation_args_ok(d, #[trigger] r.invocations[k]),
    ensures
        buffers_aligned_in_allocations(d, r),
{
    reveal(buffers_aligned_in_allocations);
    assert forall|k: int| 0 <= k < r.invocations.len() implies bases_aligned(
        #[trigger] r.invocations[k].args,
        d.plans[r.invocations[k].plan as int].frame,
        d.devices,
    ) by {
        let q = r.invocations[k].plan;
        let args = r.invocations[k].args;
        let f = d.plans[q as int].frame;
        assert(invocation_args_ok(d, r.invocations[k]));
        assert forall|b: BufferId|
            f.buffers.contains_key(b) && !is_host(
                d.devices,
                f.allocs[f.buffers[b].alloc].device,
            ) implies #[trigger] alloc_start(d, q, args, b) % 256 == 0 by {
            lemma_buffer_home(d, r, p, k, b);
            reveal(device_ranges_given_by_backend);
            let a = p.frames[q as int].buffers@[b.0 as int].alloc as int;
            assert(range_given_by_backend(r, home_at(p, k, q as int, a)));
            reveal(range_given_by_backend);
        }
        lemma_bases_aligned(d, q, args);
    }
    assert forall|k: int, b: BufferId|
        0 <= k < r.invocations.len() && #[trigger] is_placed_device_buffer(d, r, k, b) implies {
        let f = d.plans[r.invocations[k].plan as int].frame;
        let args = r.invocations[k].args;
        let (a, e) = buffer_span(args, f, f.buffers[b])->Some_0;
        in_one_allocation(
            r,
            args.base[b].device,
            args.base[b].offset,
            args.base[b].offset + (e - a),
        )
    } by {
        let q = r.invocations[k].plan as int;
        lemma_buffer_home(d, r, p, k, b);
        reveal(device_ranges_given_by_backend);
        let a = p.frames[q].buffers@[b.0 as int].alloc as int;
        let h = home_at(p, k, q, a);
        assert(range_given_by_backend(r, h));
        reveal(range_given_by_backend);
        let g = choose|g: int|
            0 <= g < r.given.len() && #[trigger] r.given[g].0 == DeviceId(h.device as nat)
                && r.given[g].1 <= h.first && h.first + h.size <= r.given[g].1 + r.given[g].2;
        reveal(in_one_allocation);
        assert(r.given[g].0 == DeviceId(h.device as nat));
    }
}

/// `x` and `y` are different devices of one node.
// verus-lint: allow(no-new-open-spec): three comparisons, `addresses_apart`'s hypothesis on two rows
pub open spec fn rows_of_one_node(d: Deployment, x: DeviceId, y: DeviceId) -> bool {
    x != y && x.0 < d.devices.len() && y.0 < d.devices.len() && d.devices[x.0 as int].node
        == d.devices[y.0 as int].node
}

/// The address offsets of `h` and `g` do not overlap.
// verus-lint: allow(no-new-open-spec): two comparisons
pub open spec fn offsets_apart(h: AllocationRange, g: AllocationRange) -> bool {
    h.first + h.size <= g.first || g.first + g.size <= h.first
}

/// **Two homes on different devices of one node share no address**, over the homes of all records.
#[verifier::opaque]
pub open spec fn rows_apart(d: Deployment, r: Run, p: SessionPlaces) -> bool {
    forall|k: int, k2: int, i: int, i2: int|
        0 <= k < r.invocations.len() && 0 <= k2 < r.invocations.len() && 0 <= i < (
        p.invocation_homes)(k).len() && 0 <= i2 < (p.invocation_homes)(k2).len()
            && rows_of_one_node(
            d,
            DeviceId((#[trigger] (p.invocation_homes)(k)[i]).device as nat),
            DeviceId((#[trigger] (p.invocation_homes)(k2)[i2]).device as nat),
        ) ==> offsets_apart((p.invocation_homes)(k)[i], (p.invocation_homes)(k2)[i2])
}

/// A byte of buffer `b` of record `k` lies in the home of its allocation, which is one of the
/// record's homes.
proof fn lemma_byte_home(d: Deployment, r: Run, p: SessionPlaces, k: int, b: BufferId, x: Addr)
    requires
        records_placed(d, r, p),
        0 <= k < r.invocations.len(),
        buffer_bytes(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            b,
        ).contains(x),
    ensures
        exists|i: int|
            0 <= i < (p.invocation_homes)(k).len() && #[trigger] allocation_bytes(
                (p.invocation_homes)(k)[i],
            ).contains(x),
{
    let q = r.invocations[k].plan as int;
    let args = r.invocations[k].args;
    let f = d.plans[q].frame;
    assert(args.base.contains_key(b));
    reveal(records_placed);
    let fd = p.frames[q];
    assert(fd.den() == f);
    lemma_placed_named(fd, (p.invocation_homes)(k), (p.allocation_homes)(q), args, b);
    reveal(FrameData::den);
    let bi = b.0 as int;
    assert(BufferId(bi as nat) == b);
    lemma_in_home(fd, (p.invocation_homes)(k), (p.allocation_homes)(q), args, bi);
    let a = fd.buffers@[bi].alloc as int;
    reveal(placed);
    assert(buffer_placed(fd, (p.invocation_homes)(k), (p.allocation_homes)(q), args, bi));
    reveal(buffer_placed);
    reveal(allocation_ranges_ok);
    assert(allocation_fits_range(fd, (p.invocation_homes)(k), (p.allocation_homes)(q), a));
    let i = (p.allocation_homes)(q)[a] as int;
    assert(allocation_bytes((p.invocation_homes)(k)[i]).contains(x));
}

/// **One address names one byte** (`addresses_apart`): two buffers on different devices of one node
/// share no address, over all records.
pub proof fn lemma_addresses_apart(d: Deployment, r: Run, p: SessionPlaces)
    requires
        records_placed(d, r, p),
        rows_apart(d, r, p),
    ensures
        addresses_apart(d, r),
{
    reveal(addresses_apart);
    assert forall|k: int, k2: int, b: BufferId, b2: BufferId, x: Addr, y: Addr|
        0 <= k < r.invocations.len() && 0 <= k2 < r.invocations.len() && #[trigger] buffer_bytes(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            b,
        ).contains(x) && #[trigger] buffer_bytes(
            r.invocations[k2].args,
            d.plans[r.invocations[k2].plan as int].frame,
            b2,
        ).contains(y) && x.device != y.device && x.device.0 < d.devices.len() && y.device.0
            < d.devices.len() && d.devices[x.device.0 as int].node
            == d.devices[y.device.0 as int].node implies x.offset != y.offset by {
        lemma_byte_home(d, r, p, k, b, x);
        lemma_byte_home(d, r, p, k2, b2, y);
        let i = choose|i: int|
            0 <= i < (p.invocation_homes)(k).len() && #[trigger] allocation_bytes(
                (p.invocation_homes)(k)[i],
            ).contains(x);
        let i2 = choose|i2: int|
            0 <= i2 < (p.invocation_homes)(k2).len() && #[trigger] allocation_bytes(
                (p.invocation_homes)(k2)[i2],
            ).contains(y);
        let h = (p.invocation_homes)(k)[i];
        let h2 = (p.invocation_homes)(k2)[i2];
        assert(x.device == DeviceId(h.device as nat));
        assert(y.device == DeviceId(h2.device as nat));
        assert(rows_of_one_node(d, DeviceId(h.device as nat), DeviceId(h2.device as nat)));
        reveal(rows_apart);
        assert(offsets_apart(h, h2));
    }
}

/// **Every home of a record is in the session's list or is an inbox name** at or above `start`. The
/// session's homes have to show it: a record's list is the session's list with its inbox homes
/// renamed (`inbox_names::rename`).
#[verifier::opaque]
pub open spec fn homes_listed(r: Run, p: SessionPlaces, list: Seq<AllocationRange>) -> bool {
    forall|k: int, i: int|
        0 <= k < r.invocations.len() && 0 <= i < (p.invocation_homes)(k).len() ==> p.start <= (
        #[trigger] (p.invocation_homes)(k)[i]).first || exists|l: int|
            0 <= l < list.len() && (p.invocation_homes)(k)[i] == #[trigger] list[l]
}

/// **Two inbox names on different devices of one node share no address.** `HostAddresses` has to
/// show it: every name is fresh.
#[verifier::opaque]
pub open spec fn names_apart(d: Deployment, r: Run, p: SessionPlaces) -> bool {
    forall|k: int, k2: int, i: int, i2: int|
        0 <= k < r.invocations.len() && 0 <= k2 < r.invocations.len() && 0 <= i < (
        p.invocation_homes)(k).len() && 0 <= i2 < (p.invocation_homes)(k2).len() && p.start <= (
        #[trigger] (p.invocation_homes)(k)[i]).first && p.start <= (#[trigger] (p.invocation_homes)(
            k2,
        )[i2]).first && rows_of_one_node(
            d,
            DeviceId((p.invocation_homes)(k)[i].device as nat),
            DeviceId((p.invocation_homes)(k2)[i2].device as nat),
        ) ==> offsets_apart((p.invocation_homes)(k)[i], (p.invocation_homes)(k2)[i2])
}

/// A home of a record is in the list and ends below `start`, or it is a name at or above `start`.
proof fn lemma_listed_or_name(r: Run, p: SessionPlaces, list: Seq<AllocationRange>, k: int, i: int)
    requires
        homes_listed(r, p, list),
        allocation_ranges_below(list, p.start),
        0 <= k < r.invocations.len(),
        0 <= i < (p.invocation_homes)(k).len(),
    ensures
        p.start <= (p.invocation_homes)(k)[i].first || exists|l: int|
            0 <= l < list.len() && (p.invocation_homes)(k)[i] == list[l] && #[trigger] list[l].first
                + list[l].size <= p.start,
{
    reveal(homes_listed);
    reveal(allocation_ranges_below);
    if !(p.start <= (p.invocation_homes)(k)[i].first) {
        let l = choose|l: int|
            0 <= l < list.len() && (p.invocation_homes)(k)[i] == #[trigger] list[l];
        assert(list[l].first + list[l].size <= p.start);
    }
}

/// **`rows_apart` from the session's one list of memory** and its inbox names.
pub proof fn lemma_rows_apart(d: Deployment, r: Run, p: SessionPlaces, list: Seq<AllocationRange>)
    requires
        homes_listed(r, p, list),
        one_memory_apart(list),
        allocation_ranges_below(list, p.start),
        names_apart(d, r, p),
    ensures
        rows_apart(d, r, p),
{
    reveal(rows_apart);
    assert forall|k: int, k2: int, i: int, i2: int|
        0 <= k < r.invocations.len() && 0 <= k2 < r.invocations.len() && 0 <= i < (
        p.invocation_homes)(k).len() && 0 <= i2 < (p.invocation_homes)(k2).len()
            && rows_of_one_node(
            d,
            DeviceId((#[trigger] (p.invocation_homes)(k)[i]).device as nat),
            DeviceId((#[trigger] (p.invocation_homes)(k2)[i2]).device as nat),
        ) implies offsets_apart((p.invocation_homes)(k)[i], (p.invocation_homes)(k2)[i2]) by {
        let h = (p.invocation_homes)(k)[i];
        let h2 = (p.invocation_homes)(k2)[i2];
        lemma_listed_or_name(r, p, list, k, i);
        lemma_listed_or_name(r, p, list, k2, i2);
        if p.start <= h.first && p.start <= h2.first {
            reveal(names_apart);
        } else if p.start <= h.first {
            let l2 = choose|l: int|
                0 <= l < list.len() && h2 == list[l] && #[trigger] list[l].first + list[l].size
                    <= p.start;
            assert(h2.first + h2.size <= h.first);
        } else if p.start <= h2.first {
            let l = choose|l: int|
                0 <= l < list.len() && h == list[l] && #[trigger] list[l].first + list[l].size
                    <= p.start;
            assert(h.first + h.size <= h2.first);
        } else {
            let l = choose|l: int|
                0 <= l < list.len() && h == list[l] && #[trigger] list[l].first + list[l].size
                    <= p.start;
            let l2 = choose|l: int|
                0 <= l < list.len() && h2 == list[l] && #[trigger] list[l].first + list[l].size
                    <= p.start;
            assert(l != l2);
            reveal(one_memory_apart);
            if l < l2 {
                assert(list[l].first + list[l].size <= list[l2].first || list[l2].first
                    + list[l2].size <= list[l].first);
            } else {
                assert(list[l2].first + list[l2].size <= list[l].first || list[l].first
                    + list[l].size <= list[l2].first);
            }
        }
    }
}

// ---------------------------------------------------------------- From the session's homes
/// Home `h` of a record, at the index where `g` was made at startup, is `g` itself, an inbox name
/// for it, or a whole entry, on a host, of the list made at startup (a slot that
/// `take_slots` put in after the frame was made). So a home on a GPU is the one made at its index.
#[verifier::opaque]
pub open spec fn range_from_open(
    d: DeploymentData,
    made: Seq<AllocationRange>,
    g: AllocationRange,
    h: AllocationRange,
    start: int,
) -> bool {
    h == g || is_renamed_allocation_range(d, g, h, start) || host_row(d, h.device) && exists|l: int|

        0 <= l < made.len() && h == #[trigger] made[l]
}

/// **Every record's homes come from the homes made at startup**: each is the one made at its index,
/// an inbox name at or above `start`, or a whole entry of that list on a host (a staging
/// slot or an outbox). The session has to show it at each record: `SessionAllocations::fits` gives
/// `allocation_ranges_since_open` at the record's frame (`lemma_home_since`), and adding the slots
/// (`take_slots`, `with_slots`) puts in only whole entries of the list that are host memory.
#[verifier::opaque]
pub open spec fn ranges_from_open(
    d: DeploymentData,
    r: Run,
    p: SessionPlaces,
    made: Seq<AllocationRange>,
) -> bool {
    forall|k: int|
        #![trigger (p.invocation_homes)(k)]
        0 <= k < r.invocations.len() ==> (p.invocation_homes)(k).len() == made.len() && forall|
            i: int,
        |
            0 <= i < made.len() ==> #[trigger] range_from_open(
                d,
                made,
                made[i],
                (p.invocation_homes)(k)[i],
                p.start,
            )
}

/// What `allocation_ranges_since_open` says of each home, before slots are put in.
pub proof fn lemma_home_since(
    d: DeploymentData,
    made: Seq<AllocationRange>,
    hs: Seq<AllocationRange>,
    start: int,
)
    requires
        allocation_ranges_since_open(d, made, hs, start),
    ensures
        hs.len() == made.len(),
        forall|i: int|
            0 <= i < made.len() ==> #[trigger] range_from_open(d, made, made[i], hs[i], start),
{
    reveal(allocation_ranges_since_open);
    reveal(range_from_open);
    assert forall|i: int| 0 <= i < made.len() implies #[trigger] range_from_open(
        d,
        made,
        made[i],
        hs[i],
        start,
    ) by {
        assert(hs[i] == made[i] || is_renamed_allocation_range(d, made[i], hs[i], start));
    }
}

/// `homes_listed` over the homes made at startup.
pub proof fn lemma_homes_listed(
    d: DeploymentData,
    r: Run,
    p: SessionPlaces,
    made: Seq<AllocationRange>,
)
    requires
        ranges_from_open(d, r, p, made),
    ensures
        homes_listed(r, p, made),
{
    reveal(homes_listed);
    assert forall|k: int, i: int|
        0 <= k < r.invocations.len() && 0 <= i < (p.invocation_homes)(k).len() implies p.start <= (
    #[trigger] (p.invocation_homes)(k)[i]).first || exists|l: int|
        0 <= l < made.len() && (p.invocation_homes)(k)[i] == #[trigger] made[l] by {
        reveal(ranges_from_open);
        assert(range_from_open(d, made, made[i], (p.invocation_homes)(k)[i], p.start));
        reveal(range_from_open);
    }
}

/// Every slot handed to a record is a whole entry, on a host, of the list made at startup.
/// The code that writes the record has to show it: `take_slots` hands out the slots and outboxes
/// made at startup, which are all host memory.
#[verifier::opaque]
pub open spec fn slots_from_list(
    d: DeploymentData,
    slots: Seq<(int, AllocationRange)>,
    made: Seq<AllocationRange>,
) -> bool {
    forall|j: int| 0 <= j < slots.len() ==> in_host_list(d, (#[trigger] slots[j]).1, made)
}

/// `h` is a whole entry of the list, on a host. It has a name so that a proof can conclude
/// `slots_from_list` of each slot.
#[verifier::opaque]
pub open spec fn in_host_list(
    d: DeploymentData,
    h: AllocationRange,
    made: Seq<AllocationRange>,
) -> bool {
    exists|l: int| 0 <= l < made.len() && h == #[trigger] made[l] && host_row(d, made[l].device)
}

/// **Slots keep `range_from_open`**: the record's homes with its slots (`with_slots`) still come
/// from the homes made at startup, since each slot is a whole entry of that list.
pub proof fn lemma_slots_from_open(
    d: DeploymentData,
    made: Seq<AllocationRange>,
    hs: Seq<AllocationRange>,
    start: int,
    f: FrameData,
    at: Seq<usize>,
    slots: Seq<(int, AllocationRange)>,
)
    requires
        hs.len() == made.len(),
        forall|i: int|
            0 <= i < made.len() ==> #[trigger] range_from_open(d, made, made[i], hs[i], start),
        allocation_ranges_ok(f, hs, at),
        forall|j: int| 0 <= j < slots.len() ==> alone_first(f, #[trigger] slots[j].0),
        slots_from_list(d, slots, made),
    ensures
        with_slots(f, hs, at, slots).len() == made.len(),
        forall|i: int|
            0 <= i < made.len() ==> #[trigger] range_from_open(
                d,
                made,
                made[i],
                with_slots(f, hs, at, slots)[i],
                start,
            ),
{
    let ws = with_slots(f, hs, at, slots);
    lemma_with_slots_len(f, hs, at, slots);
    assert forall|i: int| 0 <= i < made.len() implies #[trigger] range_from_open(
        d,
        made,
        made[i],
        ws[i],
        start,
    ) by {
        lemma_with_slots_shape(f, hs, at, slots, i);
        if ws[i] != hs[i] {
            let j = choose|j: int| 0 <= j < slots.len() && ws[i] == #[trigger] slots[j].1;
            reveal(slots_from_list);
            reveal(in_host_list);
            let l = choose|l: int|
                0 <= l < made.len() && (#[trigger] slots[j]).1 == #[trigger] made[l] && host_row(
                    d,
                    made[l].device,
                );
            reveal(range_from_open);
            assert(ws[i] == made[l]);
        }
    }
}

/// **The inbox names in the order in which they were given**: every home of a record at or above
/// `start` is one of `names`, and each name ends at or below the start of every later one. The
/// session has to show it. It logs each name that `name_allocation_range` gives, and by that
/// function's `ensures` the new name starts at or above the counter before, ends at or below the
/// counter after, and the counter only grows.
#[verifier::opaque]
pub open spec fn names_logged(r: Run, p: SessionPlaces, names: Seq<AllocationRange>) -> bool {
    &&& forall|k: int, i: int|
        0 <= k < r.invocations.len() && 0 <= i < (p.invocation_homes)(k).len() && p.start <= (
        #[trigger] (p.invocation_homes)(k)[i]).first ==> exists|c: int|
            0 <= c < names.len() && (p.invocation_homes)(k)[i] == #[trigger] names[c]
    &&& forall|c: int, c2: int|
        0 <= c < c2 < names.len() ==> (#[trigger] names[c]).first + names[c].size <= (
        #[trigger] names[c2]).first
}

/// `names_apart` from the log of names.
pub proof fn lemma_names_apart(d: Deployment, r: Run, p: SessionPlaces, names: Seq<AllocationRange>)
    requires
        names_logged(r, p, names),
    ensures
        names_apart(d, r, p),
{
    reveal(names_apart);
    assert forall|k: int, k2: int, i: int, i2: int|
        0 <= k < r.invocations.len() && 0 <= k2 < r.invocations.len() && 0 <= i < (
        p.invocation_homes)(k).len() && 0 <= i2 < (p.invocation_homes)(k2).len() && p.start <= (
        #[trigger] (p.invocation_homes)(k)[i]).first && p.start <= (#[trigger] (p.invocation_homes)(
            k2,
        )[i2]).first && rows_of_one_node(
            d,
            DeviceId((p.invocation_homes)(k)[i].device as nat),
            DeviceId((p.invocation_homes)(k2)[i2].device as nat),
        ) implies offsets_apart((p.invocation_homes)(k)[i], (p.invocation_homes)(k2)[i2]) by {
        reveal(names_logged);
        let c = choose|c: int|
            0 <= c < names.len() && (p.invocation_homes)(k)[i] == #[trigger] names[c];
        let c2 = choose|c: int|
            0 <= c < names.len() && (p.invocation_homes)(k2)[i2] == #[trigger] names[c];
        assert(c != c2);
        if c < c2 {
            assert(names[c].first + names[c].size <= names[c2].first);
        } else {
            assert(names[c2].first + names[c2].size <= names[c].first);
        }
    }
}

/// **A record's home on a GPU is the one made at its index at startup**: only host homes get names
/// or slots.
pub proof fn lemma_device_home_made(
    d: DeploymentData,
    r: Run,
    p: SessionPlaces,
    made: Seq<AllocationRange>,
    k: int,
    i: int,
)
    requires
        ranges_from_open(d, r, p, made),
        0 <= k < r.invocations.len(),
        0 <= i < (p.invocation_homes)(k).len(),
        !host_row(d, (p.invocation_homes)(k)[i].device),
    ensures
        i < made.len() && (p.invocation_homes)(k)[i] == made[i],
{
    reveal(ranges_from_open);
    assert(range_from_open(d, made, made[i], (p.invocation_homes)(k)[i], p.start));
    reveal(range_from_open);
}

/// **Every home made at startup that is not on a host is a range that the backend gave, at a
/// multiple of 256.** Startup has to show it: it makes each GPU home from one allocation of its
/// backend (the `ensures` of `alloc`).
#[verifier::opaque]
pub open spec fn made_given(d: DeploymentData, r: Run, made: Seq<AllocationRange>) -> bool {
    forall|i: int|
        0 <= i < made.len() && !host_row(d, made[i].device) ==> #[trigger] range_given_by_backend(
            r,
            made[i],
        )
}

/// `device_ranges_given_by_backend`: a GPU home never changes after startup
/// (`allocation_ranges_since_open`), and at startup it was a given range.
pub proof fn lemma_device_ranges_given_by_backend(
    d: DeploymentData,
    r: Run,
    p: SessionPlaces,
    made: Seq<AllocationRange>,
)
    requires
        records_placed(d.den(), r, p),
        ranges_from_open(d, r, p, made),
        made_given(d, r, made),
    ensures
        device_ranges_given_by_backend(d.den(), r, p),
{
    reveal(device_ranges_given_by_backend);
    assert forall|k: int, a: int|
        0 <= k < r.invocations.len() && 0 <= a
            < p.frames[r.invocations[k].plan as int].allocs@.len() && !is_host(
            d.den().devices,
            DeviceId(p.frames[r.invocations[k].plan as int].allocs@[a].device as nat),
        ) implies #[trigger] range_given_by_backend(
        r,
        home_at(p, k, r.invocations[k].plan as int, a),
    ) by {
        let q = r.invocations[k].plan as int;
        reveal(records_placed);
        reveal(allocation_ranges_ok);
        assert(allocation_fits_range(
            p.frames[q],
            (p.invocation_homes)(k),
            (p.allocation_homes)(q),
            a,
        ));
        let i = (p.allocation_homes)(q)[a] as int;
        lemma_device_home_made(d, r, p, made, k, i);
        reveal(made_given);
        assert(range_given_by_backend(r, made[i]));
    }
}

} // verus!
