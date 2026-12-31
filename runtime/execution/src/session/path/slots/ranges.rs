//! **Each slot still has one owner after a record is submitted.** By range, the free slots and
//! those in use are together the same as before (`lemma_ranges_kept`), so none is in two places,
//! and each is exactly one home of the list made at startup.
#[cfg(verus_keep_ghost)]
use {
    super::counts::*,
    super::lists::*,
    crate::session::homes::{allocation_bytes, AllocationRange},
    crate::session::path::groups::*,
    crate::session::path::send::*,
    crate::session::path::view::PathView,
    crate::session::path::{busy_ranges, ticket_slot_ranges, InFlightSubmission},
    coral_runtime_runner::runner::record::between::{
        back_at, tickets_on, readback_ticket_ranges, box_at, box_ranges, host_cache_ticket_ranges,
        host_cache_slot_ranges, lemma_back_ticket, lemma_grew_facts, lemma_kept_ranges,
        lemma_up_ticket, stage_at, stage_ranges, up_ranges, DeviceTickets, SubmissionStates,
        FinishedReadback,
    },
    coral_runtime_runner::runner::record::between::kept_rest::lemma_kept_slot,
    coral_runtime_runner::runner::record::last_use::sent::{lemma_slots_apart, slot_among},
    coral_runtime_runner::runner::record::last_use::kept_last::lemma_kept_apart_of,
    coral_runtime_runner::runner::record::last_use::{kept_apart, slots_apart},
    coral_runtime_runner::runner::record::{TrackedHostCacheSlot, TransferSlots},
    coral_plan_ir::data::DeploymentData,
    coral_runtime_plugin::plugin::arena::{all_apart, offsets_apart},
    coral_runtime_plugin::plugin::backend::{Backend, DevRange, HostKernel},
    coral_spec::execution::plan_verifier::Deployment,
    coral_spec::execution::memory::Addr,
    vstd::multiset::group_multiset_axioms,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Ranges apart
/// No two of the ranges share an address, and none is empty.
pub(in crate::session::path) open spec fn apart_whole(rs: Seq<DevRange>) -> bool {
    all_apart(rs) && forall|i: int| 0 <= i < rs.len() ==> (#[trigger] rs[i]).len() > 0
}

/// Two ranges that are apart and not empty have different addresses.
proof fn lemma_other_bytes(a: DevRange, b: DevRange)
    requires
        offsets_apart(a, b),
        a.len() > 0 && b.len() > 0,
    ensures
        a.addrs() != b.addrs(),
{
    assert(a.addrs().contains(a.addr()) && b.addrs().contains(b.addr()));
}

/// The ranges at two indices of such a list have different addresses.
pub(in crate::session::path) proof fn lemma_places_apart(rs: Seq<DevRange>, i: int, j: int)
    requires
        apart_whole(rs),
        0 <= i < rs.len() && 0 <= j < rs.len() && i != j,
    ensures
        rs[i].addrs() != rs[j].addrs(),
{
    reveal(all_apart);
    if i < j {
        lemma_other_bytes(rs[i], rs[j]);
    } else {
        lemma_other_bytes(rs[j], rs[i]);
    }
}

/// A part of the ranges, in any order, is apart too.
pub(in crate::session::path) proof fn lemma_part_apart(a: Seq<DevRange>, b: Seq<DevRange>)
    requires
        apart_whole(a),
        b.to_multiset().subset_of(a.to_multiset()),
    ensures
        apart_whole(b),
{
    assert forall|i: int| 0 <= i < b.len() implies (#[trigger] b[i]).len() > 0 by {
        lemma_part_has(a, b, b[i]);
    }
    assert(all_apart(b)) by {
        reveal(all_apart);
        assert forall|i: int, j: int| 0 <= i < j < b.len() implies offsets_apart(
            #[trigger] b[i],
            #[trigger] b[j],
        ) by {
            let (i2, j2) = lemma_two_places(a, b, i, j);
            if i2 < j2 {
                assert(offsets_apart(a[i2], a[j2]));
            } else {
                assert(offsets_apart(a[j2], a[i2]));
            }
        }
    }
}

/// A range of one list and a range of the other have different addresses if the joined list is
/// apart.
pub(in crate::session::path) proof fn lemma_sides_apart(
    a: Seq<DevRange>,
    b: Seq<DevRange>,
    r: DevRange,
    q: DevRange,
)
    requires
        apart_whole(a + b),
        a.contains(r) && b.contains(q),
    ensures
        r.addrs() != q.addrs(),
{
    let i = choose|i: int| 0 <= i < a.len() && a[i] == r;
    let j = choose|j: int| 0 <= j < b.len() && b[j] == q;
    assert((a + b)[i] == r && (a + b)[a.len() + j] == q);
    lemma_places_apart(a + b, i, a.len() + j);
}

// ---------------------------------------------------------------- The ranges of lists of slots
/// The ranges of one device's slots, in the runner's terms.
proof fn lemma_slot_ranges<B: Backend>(s: TransferSlots<B>)
    ensures
        slot_ranges(s) == stage_ranges(s) + box_ranges(s) + host_cache_slot_ranges(s),
{
    lemma_any_map(s.stage@, stage_at::<B>());
    lemma_any_map(s.reads@, box_at::<B>());
}

/// The index in the list of all ranges at which those of device `d` start.
spec fn starts_at<B: Backend>(sl: Seq<TransferSlots<B>>, d: int) -> int {
    free_ranges(sl.take(d)).len() as int
}

/// The list of all ranges begins with the ranges of its first `n` devices.
proof fn lemma_first_devices<B: Backend>(sl: Seq<TransferSlots<B>>, n: int)
    requires
        0 <= n <= sl.len(),
    ensures
        starts_at(sl, n) <= free_ranges(sl).len(),
        forall|i: int|
            0 <= i < starts_at(sl, n) ==> free_ranges(sl)[i] == #[trigger] free_ranges(
                sl.take(n),
            )[i],
    decreases sl.len(),
{
    if n == sl.len() {
        assert(sl.take(n) =~= sl);
    } else {
        let less = sl.drop_last();
        lemma_first_devices(less, n);
        assert(less.take(n) =~= sl.take(n));
        assert(free_ranges(sl) == free_ranges(less) + slot_ranges(sl.last()));
    }
}

/// The ranges of device `d` lie between its start and that of the next device.
proof fn lemma_start<B: Backend>(sl: Seq<TransferSlots<B>>, d: int)
    requires
        0 <= d < sl.len(),
    ensures
        starts_at(sl, d + 1) == starts_at(sl, d) + sl[d].stage@.len() + sl[d].reads@.len()
            + sl[d].kept@.len(),
        starts_at(sl, d + 1) <= free_ranges(sl).len(),
        forall|j: int|
            0 <= j < sl[d].stage@.len() ==> free_ranges(sl)[starts_at(sl, d) + j]
                == #[trigger] stage_ranges(sl[d])[j],
        forall|j: int|
            0 <= j < sl[d].reads@.len() ==> free_ranges(sl)[starts_at(sl, d) + sl[d].stage@.len()
                + j] == #[trigger] box_ranges(sl[d])[j],
        forall|j: int|
            0 <= j < sl[d].kept@.len() ==> free_ranges(sl)[starts_at(sl, d) + sl[d].stage@.len()
                + sl[d].reads@.len() + j] == #[trigger] host_cache_slot_ranges(sl[d])[j],
{
    let first = sl.take(d + 1);
    let (a, s) = (free_ranges(sl.take(d)), sl[d]);
    assert(first.drop_last() =~= sl.take(d) && first.last() == s);
    assert(free_ranges(first) == a + slot_ranges(s));
    lemma_slot_ranges(s);
    lemma_first_devices(sl, d + 1);
    let (n, m) = (a.len() as int, s.stage@.len() as int);
    assert forall|j: int| 0 <= j < m implies free_ranges(sl)[starts_at(sl, d) + j]
        == #[trigger] stage_ranges(s)[j] by {
        assert(free_ranges(first)[n + j] == stage_ranges(s)[j]);
    }
    assert forall|j: int| 0 <= j < s.reads@.len() implies free_ranges(sl)[starts_at(sl, d) + m + j]
        == #[trigger] box_ranges(s)[j] by {
        assert(free_ranges(first)[n + m + j] == box_ranges(s)[j]);
    }
    assert forall|j: int| 0 <= j < s.kept@.len() implies free_ranges(sl)[starts_at(sl, d) + m
        + s.reads@.len() + j] == #[trigger] host_cache_slot_ranges(s)[j] by {
        assert(free_ranges(first)[n + m + s.reads@.len() + j] == host_cache_slot_ranges(s)[j]);
    }
}

/// A later device starts at the same index or later.
proof fn lemma_starts_later<B: Backend>(sl: Seq<TransferSlots<B>>, d: int, e: int)
    requires
        0 <= d <= e <= sl.len(),
    ensures
        starts_at(sl, d) <= starts_at(sl, e),
    decreases e - d,
{
    if d < e {
        lemma_starts_later(sl, d, e - 1);
        lemma_start(sl, e - 1);
    }
}

/// The index of slot `x.1` of device `x.0` in the list of all ranges. `x.2`: it is an outbox.
spec fn place_of<B: Backend>(sl: Seq<TransferSlots<B>>, x: (int, int, bool)) -> int {
    starts_at(sl, x.0) + x.1 + if x.2 {
        sl[x.0].stage@.len() as int
    } else {
        0
    }
}

/// There is such a slot.
spec fn slot_in<B: Backend>(sl: Seq<TransferSlots<B>>, x: (int, int, bool)) -> bool {
    0 <= x.0 < sl.len() && 0 <= x.1 < if x.2 {
        sl[x.0].reads@.len()
    } else {
        sl[x.0].stage@.len()
    }
}

/// The range of that slot.
spec fn range_in<B: Backend>(sl: Seq<TransferSlots<B>>, x: (int, int, bool)) -> DevRange {
    if x.2 {
        B::slot(&sl[x.0].reads@[x.1].slot).range
    } else {
        B::slot(&sl[x.0].stage@[x.1].slot).range
    }
}

/// The list of all ranges has the slot's range at the index `place_of`.
proof fn lemma_place<B: Backend>(sl: Seq<TransferSlots<B>>, x: (int, int, bool))
    requires
        slot_in(sl, x),
    ensures
        0 <= place_of(sl, x) < free_ranges(sl).len(),
        free_ranges(sl)[place_of(sl, x)] == range_in(sl, x),
        free_ranges(sl).contains(range_in(sl, x)),
{
    lemma_start(sl, x.0);
    if x.2 {
        assert(box_ranges(sl[x.0])[x.1] == range_in(sl, x));
    } else {
        assert(stage_ranges(sl[x.0])[x.1] == range_in(sl, x));
    }
    assert(free_ranges(sl)[place_of(sl, x)] == range_in(sl, x));
}

/// Two different slots have different addresses.
proof fn lemma_two_slots<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    x: (int, int, bool),
    y: (int, int, bool),
)
    requires
        slot_in(sl, x) && slot_in(sl, y),
        x != y,
        apart_whole(free_ranges(sl)),
    ensures
        range_in(sl, x).addrs() != range_in(sl, y).addrs(),
{
    lemma_place(sl, x);
    lemma_place(sl, y);
    lemma_start(sl, x.0);
    lemma_start(sl, y.0);
    if x.0 < y.0 {
        lemma_starts_later(sl, x.0 + 1, y.0);
    } else if y.0 < x.0 {
        lemma_starts_later(sl, y.0 + 1, x.0);
    }
    lemma_places_apart(free_ranges(sl), place_of(sl, x), place_of(sl, y));
}

/// The index of host cache slot `x.1` of device `x.0` in the list of all ranges, after the device's
/// staging slots and outboxes.
proof fn lemma_kept_place<B: Backend>(sl: Seq<TransferSlots<B>>, x: (int, int)) -> (at: int)
    requires
        0 <= x.0 < sl.len() && 0 <= x.1 < sl[x.0].kept@.len(),
    ensures
        at == starts_at(sl, x.0) + sl[x.0].stage@.len() + sl[x.0].reads@.len() + x.1,
        0 <= at < free_ranges(sl).len() && free_ranges(sl)[at] == B::slot(
            &sl[x.0].kept@[x.1].slot,
        ).range,
        free_ranges(sl).contains(B::slot(&sl[x.0].kept@[x.1].slot).range),
{
    lemma_start(sl, x.0);
    let at = starts_at(sl, x.0) + sl[x.0].stage@.len() + sl[x.0].reads@.len() + x.1;
    assert(host_cache_slot_ranges(sl[x.0])[x.1] == B::slot(&sl[x.0].kept@[x.1].slot).range);
    assert(free_ranges(sl)[at] == B::slot(&sl[x.0].kept@[x.1].slot).range);
    at
}

/// A host cache slot and a slot of another kind have different addresses.
proof fn lemma_kept_and_other<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    x: (int, int),
    y: (int, int, bool),
)
    requires
        0 <= x.0 < sl.len() && 0 <= x.1 < sl[x.0].kept@.len(),
        slot_in(sl, y),
        apart_whole(free_ranges(sl)),
    ensures
        B::slot(&sl[x.0].kept@[x.1].slot).range.addrs() != range_in(sl, y).addrs(),
{
    let at = lemma_kept_place(sl, x);
    lemma_place(sl, y);
    lemma_start(sl, x.0);
    lemma_start(sl, y.0);
    if x.0 < y.0 {
        lemma_starts_later(sl, x.0 + 1, y.0);
    } else if y.0 < x.0 {
        lemma_starts_later(sl, y.0 + 1, x.0);
    }
    lemma_places_apart(free_ranges(sl), at, place_of(sl, y));
}

/// **If the ranges of all slots are apart, the host cache slots are apart as the runner states it**
/// (`kept_apart`).
pub(in crate::session::path) proof fn lemma_host_cache_slots_apart<B: Backend>(
    sl: Seq<TransferSlots<B>>,
)
    requires
        apart_whole(free_ranges(sl)),
    ensures
        kept_apart(sl),
{
    assert forall|d: int, j: int| 0 <= d < sl.len() && 0 <= j < sl[d].kept@.len() implies B::slot(
        &(#[trigger] sl[d].kept@[j]).slot,
    ).range.len() > 0 by {
        let _ = lemma_kept_place(sl, (d, j));
    }
    assert forall|d: int, j: int, d2: int, j2: int|
        0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].kept@.len() && 0 <= j2
            < sl[d2].kept@.len() && B::slot(&(#[trigger] sl[d].kept@[j]).slot).range.addrs()
            == B::slot(&(#[trigger] sl[d2].kept@[j2]).slot).range.addrs() implies d == d2 && j
        == j2 by {
        if !(d == d2 && j == j2) {
            let (a, b) = (lemma_kept_place(sl, (d, j)), lemma_kept_place(sl, (d2, j2)));
            lemma_start(sl, d);
            lemma_start(sl, d2);
            if d < d2 {
                lemma_starts_later(sl, d + 1, d2);
            } else if d2 < d {
                lemma_starts_later(sl, d2 + 1, d);
            }
            lemma_places_apart(free_ranges(sl), a, b);
        }
    }
    assert forall|d: int, j: int, d2: int, j2: int|
        0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].kept@.len() && 0 <= j2
            < sl[d2].stage@.len() implies B::slot(&(#[trigger] sl[d].kept@[j]).slot).range.addrs()
        != B::slot(&(#[trigger] sl[d2].stage@[j2]).slot).range.addrs() by {
        lemma_kept_and_other(sl, (d, j), (d2, j2, false));
    }
    assert forall|d: int, j: int, d2: int, j2: int|
        0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].kept@.len() && 0 <= j2
            < sl[d2].reads@.len() implies B::slot(&(#[trigger] sl[d].kept@[j]).slot).range.addrs()
        != B::slot(&(#[trigger] sl[d2].reads@[j2]).slot).range.addrs() by {
        lemma_kept_and_other(sl, (d, j), (d2, j2, true));
    }
    lemma_kept_apart_of(sl);
}

/// Two host cache slots with the same addresses are the same slot.
pub(in crate::session::path) proof fn lemma_two_host_cache_slots<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    x: (int, int),
    y: (int, int),
)
    requires
        apart_whole(free_ranges(sl)),
        0 <= x.0 < sl.len() && 0 <= x.1 < sl[x.0].kept@.len() && 0 <= y.0 < sl.len() && 0 <= y.1
            < sl[y.0].kept@.len(),
        B::slot(&sl[x.0].kept@[x.1].slot).range.addrs() == B::slot(
            &sl[y.0].kept@[y.1].slot,
        ).range.addrs(),
    ensures
        x == y,
{
    if x != y {
        let (a, b) = (lemma_kept_place(sl, x), lemma_kept_place(sl, y));
        lemma_start(sl, x.0);
        lemma_start(sl, y.0);
        if x.0 < y.0 {
            lemma_starts_later(sl, x.0 + 1, y.0);
        } else if y.0 < x.0 {
            lemma_starts_later(sl, y.0 + 1, x.0);
        }
        lemma_places_apart(free_ranges(sl), a, b);
    }
}

/// If the ranges of all slots are apart, the slots are apart as the runner states it
/// (`slots_apart`).
pub(in crate::session::path) proof fn lemma_lists_apart<B: Backend>(sl: Seq<TransferSlots<B>>)
    requires
        apart_whole(free_ranges(sl)),
    ensures
        slots_apart(sl),
{
    assert forall|d: int, j: int| 0 <= d < sl.len() && 0 <= j < sl[d].stage@.len() implies B::slot(
        &(#[trigger] sl[d].stage@[j]).slot,
    ).range.len() > 0 by {
        lemma_place(sl, (d, j, false));
    }
    assert forall|d: int, j: int| 0 <= d < sl.len() && 0 <= j < sl[d].reads@.len() implies B::slot(
        &(#[trigger] sl[d].reads@[j]).slot,
    ).range.len() > 0 by {
        lemma_place(sl, (d, j, true));
    }
    assert forall|d: int, j: int, d2: int, j2: int|
        0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].stage@.len() && 0 <= j2
            < sl[d2].stage@.len() && B::slot(&(#[trigger] sl[d].stage@[j]).slot).range.addrs()
            == B::slot(&(#[trigger] sl[d2].stage@[j2]).slot).range.addrs() implies d == d2 && j
        == j2 by {
        if !(d == d2 && j == j2) {
            lemma_two_slots(sl, (d, j, false), (d2, j2, false));
        }
    }
    assert forall|d: int, j: int, d2: int, j2: int|
        0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].reads@.len() && 0 <= j2
            < sl[d2].reads@.len() && B::slot(&(#[trigger] sl[d].reads@[j]).slot).range.addrs()
            == B::slot(&(#[trigger] sl[d2].reads@[j2]).slot).range.addrs() implies d == d2 && j
        == j2 by {
        if !(d == d2 && j == j2) {
            lemma_two_slots(sl, (d, j, true), (d2, j2, true));
        }
    }
    assert forall|d: int, j: int, d2: int, j2: int|
        0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].stage@.len() && 0 <= j2
            < sl[d2].reads@.len() implies B::slot(&(#[trigger] sl[d].stage@[j]).slot).range.addrs()
        != B::slot(&(#[trigger] sl[d2].reads@[j2]).slot).range.addrs() by {
        lemma_two_slots(sl, (d, j, false), (d2, j2, true));
    }
    lemma_slots_apart(sl);
}

/// If a slot of `sl` lies at the addresses `at`, its range is in the list of all ranges.
pub(in crate::session::path) proof fn lemma_among<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    at: vstd::iset::ISet<Addr>,
) -> (r: DevRange)
    requires
        slot_among(sl, at),
    ensures
        r.addrs() == at && free_ranges(sl).contains(r),
{
    reveal(slot_among);
    if exists|d: int, j: int|
        0 <= d < sl.len() && 0 <= j < sl[d].stage@.len() && B::slot(
            &(#[trigger] sl[d].stage@[j]).slot,
        ).range.addrs() == at {
        let (d, j) = choose|d: int, j: int|
            0 <= d < sl.len() && 0 <= j < sl[d].stage@.len() && B::slot(
                &(#[trigger] sl[d].stage@[j]).slot,
            ).range.addrs() == at;
        lemma_place(sl, (d, j, false));
        range_in(sl, (d, j, false))
    } else if exists|d: int, j: int|
        0 <= d < sl.len() && 0 <= j < sl[d].kept@.len() && B::slot(
            &(#[trigger] sl[d].kept@[j]).slot,
        ).range.addrs() == at {
        let (d, j) = choose|d: int, j: int|
            0 <= d < sl.len() && 0 <= j < sl[d].kept@.len() && B::slot(
                &(#[trigger] sl[d].kept@[j]).slot,
            ).range.addrs() == at;
        let _ = lemma_kept_place(sl, (d, j));
        B::slot(&sl[d].kept@[j].slot).range
    } else {
        let (d, j) = choose|d: int, j: int|
            0 <= d < sl.len() && 0 <= j < sl[d].reads@.len() && B::slot(
                &(#[trigger] sl[d].reads@[j]).slot,
            ).range.addrs() == at;
        lemma_place(sl, (d, j, true));
        range_in(sl, (d, j, true))
    }
}

/// The range of each slot is in the list of all ranges.
pub(in crate::session::path) proof fn lemma_listed_ranges<B: Backend>(sl: Seq<TransferSlots<B>>)
    ensures
        forall|d: int, j: int|
            0 <= d < sl.len() && 0 <= j < sl[d].stage@.len() ==> free_ranges(sl).contains(
                B::slot(&(#[trigger] sl[d].stage@[j]).slot).range,
            ),
        forall|d: int, j: int|
            0 <= d < sl.len() && 0 <= j < sl[d].reads@.len() ==> free_ranges(sl).contains(
                B::slot(&(#[trigger] sl[d].reads@[j]).slot).range,
            ),
        forall|d: int, j: int|
            0 <= d < sl.len() && 0 <= j < sl[d].kept@.len() ==> free_ranges(sl).contains(
                B::slot(&(#[trigger] sl[d].kept@[j]).slot).range,
            ),
{
    assert forall|d: int, j: int|
        0 <= d < sl.len() && 0 <= j < sl[d].kept@.len() implies free_ranges(sl).contains(
        B::slot(&(#[trigger] sl[d].kept@[j]).slot).range,
    ) by {
        let _ = lemma_kept_place(sl, (d, j));
    }
    assert forall|d: int, j: int|
        0 <= d < sl.len() && 0 <= j < sl[d].stage@.len() implies free_ranges(sl).contains(
        B::slot(&(#[trigger] sl[d].stage@[j]).slot).range,
    ) by {
        lemma_place(sl, (d, j, false));
    }
    assert forall|d: int, j: int|
        0 <= d < sl.len() && 0 <= j < sl[d].reads@.len() implies free_ranges(sl).contains(
        B::slot(&(#[trigger] sl[d].reads@[j]).slot).range,
    ) by {
        lemma_place(sl, (d, j, true));
    }
}

/// If the slots of each device are split into two parts, so are the ranges of all slots.
pub(in crate::session::path) proof fn lemma_split_all<B: Backend>(
    a: Seq<TransferSlots<B>>,
    b: Seq<TransferSlots<B>>,
    c: Seq<TransferSlots<B>>,
)
    requires
        a.len() == b.len() && a.len() == c.len(),
        forall|d: int|
            0 <= d < a.len() ==> slot_ranges(#[trigger] a[d]).to_multiset() == slot_ranges(
                b[d],
            ).to_multiset().add(slot_ranges(c[d]).to_multiset()),
    ensures
        free_ranges(a).to_multiset() == free_ranges(b).to_multiset().add(
            free_ranges(c).to_multiset(),
        ),
    decreases a.len(),
{
    broadcast use group_multiset_axioms;

    if a.len() == 0 {
        lemma_joined(free_ranges(b), free_ranges(c));
        assert(free_ranges(a) =~= free_ranges(b) + free_ranges(c));
    } else {
        let (a1, b1, c1, d) = (a.drop_last(), b.drop_last(), c.drop_last(), a.len() - 1);
        assert forall|e: int| 0 <= e < a1.len() implies slot_ranges(#[trigger] a1[e]).to_multiset()
            == slot_ranges(b1[e]).to_multiset().add(slot_ranges(c1[e]).to_multiset()) by {
            assert(a1[e] == a[e] && b1[e] == b[e] && c1[e] == c[e]);
        }
        lemma_split_all(a1, b1, c1);
        lemma_joined(free_ranges(a1), slot_ranges(a[d]));
        lemma_joined(free_ranges(b1), slot_ranges(b[d]));
        lemma_joined(free_ranges(c1), slot_ranges(c[d]));
        assert(free_ranges(a).to_multiset() =~= free_ranges(b).to_multiset().add(
            free_ranges(c).to_multiset(),
        ));
    }
}

/// The ranges of one device's slots when these are split into two parts.
proof fn lemma_split_one<B: Backend>(
    s0: TransferSlots<B>,
    s1: TransferSlots<B>,
    t: TransferSlots<B>,
)
    requires
        slots_split(s0, s1, t),
    ensures
        slot_ranges(s0).to_multiset() == slot_ranges(s1).to_multiset().add(
            slot_ranges(t).to_multiset(),
        ),
{
    broadcast use group_multiset_axioms;

    lemma_split_map(s0.stage@, s1.stage@, t.stage@, stage_at::<B>());
    lemma_split_map(s0.reads@, s1.reads@, t.reads@, box_at::<B>());
    lemma_split_map(s0.kept@, s1.kept@, t.kept@, host_cache_slot_range::<B>());
    lemma_sum_ranges(s0);
    lemma_sum_ranges(s1);
    lemma_sum_ranges(t);
    assert(slot_ranges(s0).to_multiset() =~= slot_ranges(s1).to_multiset().add(
        slot_ranges(t).to_multiset(),
    ));
}

/// The ranges of a device's slots are those of its three lists together.
proof fn lemma_sum_ranges<B: Backend>(s: TransferSlots<B>)
    ensures
        slot_ranges(s).to_multiset() == stage_ranges(s).to_multiset().add(
            box_ranges(s).to_multiset(),
        ).add(host_cache_slot_ranges(s).to_multiset()),
        host_cache_slot_ranges(s) == s.kept@.map_values(host_cache_slot_range::<B>()),
{
    lemma_slot_ranges(s);
    lemma_any_map(s.kept@, host_cache_slot_range::<B>());
    lemma_joined(stage_ranges(s), box_ranges(s));
    lemma_joined(stage_ranges(s) + box_ranges(s), host_cache_slot_ranges(s));
}

/// The range of a host cache slot.
pub(in crate::session::path) open spec fn host_cache_slot_range<B: Backend>() -> spec_fn(
    TrackedHostCacheSlot<B>,
) -> DevRange {
    |x: TrackedHostCacheSlot<B>| B::slot(&x.slot).range
}

/// The ranges of one device's slots when each of its lists is two lists joined.
proof fn lemma_joined_one<B: Backend>(s: TransferSlots<B>, a: TransferSlots<B>, b: TransferSlots<B>)
    requires
        s.stage@ == a.stage@ + b.stage@,
        s.reads@ == a.reads@ + b.reads@,
        s.kept@ == a.kept@ + b.kept@,
    ensures
        slot_ranges(s).to_multiset() == slot_ranges(a).to_multiset().add(
            slot_ranges(b).to_multiset(),
        ),
{
    lemma_joined(a.stage@, b.stage@);
    lemma_joined(a.reads@, b.reads@);
    lemma_joined(a.kept@, b.kept@);
    lemma_split_one(s, a, b);
}

// ---------------------------------------------------------------- The ranges of one record's
// tickets
/// The ticket is on a device before `d`.
spec fn back_below<B: Backend>(d: int) -> spec_fn((usize, B::Ticket)) -> bool {
    |t: (usize, B::Ticket)| t.0 < d
}

/// The ranges of the slots that the tickets hold on the devices before `d`.
spec fn below<B: Backend>(f: DeviceTickets<B>, d: int) -> Seq<DevRange> {
    f.uploads@.filter(back_below::<B>(d)).map_values(back_at::<B>()) + f.reads@.filter(
        back_below::<B>(d),
    ).map_values(back_at::<B>()) + f.kept@.filter(back_below::<B>(d)).map_values(back_at::<B>())
}

/// `below` with one more device.
proof fn lemma_below_next<B: Backend>(f: DeviceTickets<B>, d: int)
    ensures
        below(f, d + 1).to_multiset() == below(f, d).to_multiset().add(
            up_ranges(f, d).to_multiset().add(readback_ticket_ranges(f, d).to_multiset()).add(
                host_cache_ticket_ranges::<B>(f.kept@, d).to_multiset(),
            ),
        ),
{
    broadcast use group_multiset_axioms;

    lemma_either(
        f.uploads@,
        back_below::<B>(d),
        tickets_on::<B>(d),
        back_below::<B>(d + 1),
        back_at::<B>(),
    );
    lemma_either(
        f.reads@,
        back_below::<B>(d),
        tickets_on::<B>(d),
        back_below::<B>(d + 1),
        back_at::<B>(),
    );
    lemma_either(
        f.kept@,
        back_below::<B>(d),
        tickets_on::<B>(d),
        back_below::<B>(d + 1),
        back_at::<B>(),
    );
    let (u, b, c) = (f.uploads@, f.reads@, f.kept@);
    let (u0, b0, c0) = (
        u.filter(back_below::<B>(d)).map_values(back_at::<B>()),
        b.filter(back_below::<B>(d)).map_values(back_at::<B>()),
        c.filter(back_below::<B>(d)).map_values(back_at::<B>()),
    );
    let (u1, b1, c1) = (
        u.filter(back_below::<B>(d + 1)).map_values(back_at::<B>()),
        b.filter(back_below::<B>(d + 1)).map_values(back_at::<B>()),
        c.filter(back_below::<B>(d + 1)).map_values(back_at::<B>()),
    );
    lemma_joined(u0, b0);
    lemma_joined(u0 + b0, c0);
    lemma_joined(u1, b1);
    lemma_joined(u1 + b1, c1);
    assert(below(f, d + 1).to_multiset() =~= below(f, d).to_multiset().add(
        up_ranges(f, d).to_multiset().add(readback_ticket_ranges(f, d).to_multiset()).add(
            host_cache_ticket_ranges::<B>(f.kept@, d).to_multiset(),
        ),
    ));
}

/// On the first `m` devices together, the slots given are those left and those in the tickets.
proof fn lemma_took_below<B: Backend>(
    took: Seq<TransferSlots<B>>,
    left: Seq<TransferSlots<B>>,
    f: DeviceTickets<B>,
    m: int,
)
    requires
        0 <= m <= took.len() && left.len() == took.len(),
        forall|x: int|
            #![trigger took[x]]
            0 <= x < took.len() ==> stage_ranges(took[x]).to_multiset() == stage_ranges(
                left[x],
            ).to_multiset().add(up_ranges(f, x).to_multiset()) && box_ranges(took[x]).to_multiset()
                == box_ranges(left[x]).to_multiset().add(readback_ticket_ranges(f, x).to_multiset())
                && host_cache_slot_ranges(took[x]).to_multiset() == host_cache_slot_ranges(
                left[x],
            ).to_multiset().add(host_cache_ticket_ranges::<B>(f.kept@, x).to_multiset()),
    ensures
        free_ranges(took.take(m)).to_multiset() == free_ranges(left.take(m)).to_multiset().add(
            below(f, m).to_multiset(),
        ),
    decreases m,
{
    broadcast use group_multiset_axioms;

    if m == 0 {
        lemma_filter_none(f.uploads@, back_below::<B>(0));
        lemma_filter_none(f.reads@, back_below::<B>(0));
        lemma_filter_none(f.kept@, back_below::<B>(0));
        assert(below(f, 0) =~= Seq::empty());
        lemma_joined(free_ranges(left.take(0)), below(f, 0));
        assert(free_ranges(took.take(0)) =~= free_ranges(left.take(0)) + below(f, 0));
    } else {
        let d = m - 1;
        lemma_took_below(took, left, f, d);
        lemma_below_next(f, d);
        assert(took.take(m).drop_last() =~= took.take(d) && took.take(m).last() == took[d]);
        assert(left.take(m).drop_last() =~= left.take(d) && left.take(m).last() == left[d]);
        lemma_joined(free_ranges(took.take(d)), slot_ranges(took[d]));
        lemma_joined(free_ranges(left.take(d)), slot_ranges(left[d]));
        lemma_sum_ranges(took[d]);
        lemma_sum_ranges(left[d]);
        assert(free_ranges(took.take(m)).to_multiset() =~= free_ranges(
            left.take(m),
        ).to_multiset().add(below(f, m).to_multiset()));
    }
}

/// `ticket_slot_ranges` in terms of these tests.
pub(in crate::session::path) proof fn lemma_flying_ranges<B: Backend>(f: DeviceTickets<B>)
    ensures
        ticket_slot_ranges(f) == f.uploads@.map_values(back_at::<B>()) + f.reads@.map_values(
            back_at::<B>(),
        ) + f.kept@.map_values(back_at::<B>()),
{
    lemma_any_map(f.kept@, back_at::<B>());
    lemma_any_map(f.uploads@, back_at::<B>());
    lemma_any_map(f.reads@, back_at::<B>());
}

/// The range of each ticket's slot is in `ticket_slot_ranges`.
pub(in crate::session::path) proof fn lemma_flying_has<B: Backend>(f: DeviceTickets<B>)
    ensures
        forall|j: int|
            #![trigger f.uploads@[j]]
            0 <= j < f.uploads@.len() ==> ticket_slot_ranges(f).contains(
                B::ticket_slot(&f.uploads@[j].1)->Some_0.range,
            ),
        forall|j: int|
            0 <= j < f.reads@.len() ==> ticket_slot_ranges(f).contains(
                B::ticket_slot(&(#[trigger] f.reads@[j]).1)->Some_0.range,
            ),
        forall|j: int|
            0 <= j < f.kept@.len() ==> ticket_slot_ranges(f).contains(
                B::ticket_slot(&(#[trigger] f.kept@[j]).1)->Some_0.range,
            ),
{
    lemma_flying_ranges(f);
    let (us, bs, ks) = (
        f.uploads@.map_values(back_at::<B>()),
        f.reads@.map_values(back_at::<B>()),
        f.kept@.map_values(back_at::<B>()),
    );
    assert forall|j: int| 0 <= j < f.kept@.len() implies ticket_slot_ranges(f).contains(
        B::ticket_slot(&(#[trigger] f.kept@[j]).1)->Some_0.range,
    ) by {
        assert((us + bs + ks)[us.len() + bs.len() + j] == ks[j] && ks[j] == B::ticket_slot(
            &f.kept@[j].1,
        )->Some_0.range);
    }
    assert forall|j: int|
        #![trigger f.uploads@[j]]
        0 <= j < f.uploads@.len() implies ticket_slot_ranges(f).contains(
        B::ticket_slot(&f.uploads@[j].1)->Some_0.range,
    ) by {
        assert((us + bs + ks)[j] == us[j] && us[j] == B::ticket_slot(
            &f.uploads@[j].1,
        )->Some_0.range);
    }
    assert forall|j: int| 0 <= j < f.reads@.len() implies ticket_slot_ranges(f).contains(
        B::ticket_slot(&(#[trigger] f.reads@[j]).1)->Some_0.range,
    ) by {
        assert((us + bs + ks)[us.len() + j] == bs[j] && bs[j] == B::ticket_slot(
            &f.reads@[j].1,
        )->Some_0.range);
    }
}

/// If every ticket is on one of the first `m` devices, `below` has all ranges that they hold.
proof fn lemma_all_below<B: Backend>(f: DeviceTickets<B>, m: int)
    requires
        forall|j: int| 0 <= j < f.uploads@.len() ==> (#[trigger] f.uploads@[j]).0 < m,
        forall|j: int| 0 <= j < f.reads@.len() ==> (#[trigger] f.reads@[j]).0 < m,
        forall|j: int| 0 <= j < f.kept@.len() ==> (#[trigger] f.kept@[j]).0 < m,
    ensures
        below(f, m) == ticket_slot_ranges(f),
{
    lemma_flying_ranges(f);
    lemma_filter_all(f.uploads@, back_below::<B>(m));
    lemma_filter_all(f.reads@, back_below::<B>(m));
    lemma_filter_all(f.kept@, back_below::<B>(m));
}

// ---------------------------------------------------------------- The ranges in use
/// The ranges that one record's tickets hold, as a named function.
pub(in crate::session::path) open spec fn record_slot_ranges<B: Backend>() -> spec_fn(
    DeviceTickets<B>,
) -> Seq<DevRange> {
    |f: DeviceTickets<B>| ticket_slot_ranges(f)
}

/// The ranges that one submission's tickets hold.
pub(in crate::session::path) open spec fn held_at<B: Backend>() -> spec_fn(
    InFlightSubmission<B>,
) -> Seq<DevRange> {
    |x: InFlightSubmission<B>| flat(x.tickets_by_record@, record_slot_ranges::<B>())
}

/// The range of an outbox that waits.
pub(in crate::session::path) open spec fn unread_outbox_range<B: Backend>() -> spec_fn(
    FinishedReadback<B>,
) -> DevRange {
    |x: FinishedReadback<B>| B::slot(&x.slot).range
}

/// `busy_ranges` in terms of these functions.
pub(in crate::session::path) proof fn lemma_busy<B: Backend>(
    out: Seq<InFlightSubmission<B>>,
    landed: Seq<FinishedReadback<B>>,
)
    ensures
        busy_ranges(out, landed) == flat(out, held_at::<B>()) + landed.map_values(
            unread_outbox_range::<B>(),
        ),
{
    lemma_any_map(landed, unread_outbox_range::<B>());
    lemma_flat(out, held_at::<B>());
    assert forall|x: InFlightSubmission<B>, g: spec_fn(DeviceTickets<B>) -> Seq<DevRange>|
        (forall|f: DeviceTickets<B>| #[trigger] g(f) == ticket_slot_ranges(f)) implies (
    #[trigger] x.tickets_by_record@.map_values(g)).flatten() == flat(
        x.tickets_by_record@,
        record_slot_ranges::<B>(),
    ) by {
        lemma_flat(x.tickets_by_record@, record_slot_ranges::<B>());
        assert(x.tickets_by_record@.map_values(g) =~= x.tickets_by_record@.map_values(
            record_slot_ranges::<B>(),
        ));
    }
    lemma_any_map(out, held_at::<B>());
}

/// The slot of each ticket in flight and of each outbox that waits is among the ranges in use.
pub(in crate::session::path) proof fn lemma_busy_has<B: Backend>(
    out: Seq<InFlightSubmission<B>>,
    landed: Seq<FinishedReadback<B>>,
)
    ensures
        forall|i: int, j: int, r: DevRange|
            0 <= i < out.len() && 0 <= j < out[i].tickets_by_record@.len()
                && #[trigger] ticket_slot_ranges(out[i].tickets_by_record@[j]).contains(r)
                ==> busy_ranges(out, landed).contains(r),
        forall|i: int|
            0 <= i < landed.len() ==> busy_ranges(out, landed).contains(
                B::slot(&(#[trigger] landed[i]).slot).range,
            ),
{
    lemma_busy(out, landed);
    let (a, b) = (flat(out, held_at::<B>()), landed.map_values(unread_outbox_range::<B>()));
    assert forall|i: int, j: int, r: DevRange|
        0 <= i < out.len() && 0 <= j < out[i].tickets_by_record@.len()
            && #[trigger] ticket_slot_ranges(out[i].tickets_by_record@[j]).contains(
            r,
        ) implies busy_ranges(out, landed).contains(r) by {
        lemma_flat_has(out[i].tickets_by_record@, record_slot_ranges::<B>(), j, r);
        lemma_flat_has(out, held_at::<B>(), i, r);
        let q = choose|q: int| 0 <= q < a.len() && a[q] == r;
        assert((a + b)[q] == r);
    }
    assert forall|i: int| 0 <= i < landed.len() implies busy_ranges(out, landed).contains(
        B::slot(&(#[trigger] landed[i]).slot).range,
    ) by {
        assert((a + b)[a.len() + i] == b[i] && b[i] == B::slot(&landed[i].slot).range);
    }
}

/// A record adds the ranges of its tickets to those in use.
proof fn lemma_busy_sent<B: Backend>(
    o0: Seq<InFlightSubmission<B>>,
    o1: Seq<InFlightSubmission<B>>,
    first: bool,
    k: nat,
    f: DeviceTickets<B>,
    landed: Seq<FinishedReadback<B>>,
)
    requires
        in_flight_extended(o0, o1, first, k, f),
    ensures
        busy_ranges(o1, landed).to_multiset() == busy_ranges(o0, landed).to_multiset().add(
            ticket_slot_ranges(f).to_multiset(),
        ),
{
    broadcast use group_multiset_axioms;

    reveal(in_flight_extended);
    lemma_busy(o0, landed);
    lemma_busy(o1, landed);
    let (h, g, ls) = (
        held_at::<B>(),
        record_slot_ranges::<B>(),
        landed.map_values(unread_outbox_range::<B>()),
    );
    let (fs1, all0, all1) = (o1.last().tickets_by_record@, flat(o0, h), flat(o1, h));
    let fs0 = if first {
        Seq::empty()
    } else {
        o0.last().tickets_by_record@
    };
    assert(fs1 =~= fs0.push(f));
    assert(fs1.drop_last() =~= fs0 && fs1.last() == f);
    assert(flat(fs1, g) == flat(fs0, g) + ticket_slot_ranges(f));
    assert(all1 =~= all0 + ticket_slot_ranges(f));
    lemma_joined(all0, ticket_slot_ranges(f));
    lemma_joined(all0, ls);
    lemma_joined(all1, ls);
    assert(busy_ranges(o1, landed).to_multiset() =~= busy_ranges(o0, landed).to_multiset().add(
        ticket_slot_ranges(f).to_multiset(),
    ));
}

// ---------------------------------------------------------------- One record
/// **What a record took came from the free slots**, even if it was not submitted whole.
pub(in crate::session::path) proof fn lemma_took_ranges<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        submitted_record_applied(p0, p1, d, w),
    ensures
        free_ranges(p0.free).to_multiset() == free_ranges(w.free).to_multiset().add(
            free_ranges(w.runner_call.slots.0).to_multiset(),
        ),
{
    reveal(submitted_record_applied);
    reveal(slots_give);
    assert forall|x: int| 0 <= x < p0.free.len() implies slot_ranges(
        #[trigger] p0.free[x],
    ).to_multiset() == slot_ranges(w.free[x]).to_multiset().add(
        slot_ranges(w.runner_call.slots.0[x]).to_multiset(),
    ) by {
        lemma_split_one(p0.free[x], w.free[x], w.runner_call.slots.0[x]);
    }
    lemma_split_all(p0.free, w.free, w.runner_call.slots.0);
}

/// Every ticket is on one of the path's devices.
pub(in crate::session::path) proof fn lemma_tickets_devs<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some,
    ensures
        forall|j: int|
            0 <= j < w.runner_call.tickets->Some_0.1.uploads@.len() ==> (
            #[trigger] w.runner_call.tickets->Some_0.1.uploads@[j]).0 < w.runner_call.slots.0.len(),
        forall|j: int|
            0 <= j < w.runner_call.tickets->Some_0.1.reads@.len() ==> (
            #[trigger] w.runner_call.tickets->Some_0.1.reads@[j]).0 < w.runner_call.slots.0.len(),
        forall|j: int|
            0 <= j < w.runner_call.tickets->Some_0.1.kept@.len() ==> (
            #[trigger] w.runner_call.tickets->Some_0.1.kept@[j]).0 < w.runner_call.slots.0.len(),
        w.runner_call.slots.1.len() == w.runner_call.slots.0.len() && w.free.len()
            == w.runner_call.slots.0.len(),
{
    reveal(submitted_record_applied);
    reveal(runner_said);
    reveal(whole_said);
    let (h, t) = (w.runner_call, w.runner_call.tickets->Some_0);
    let hand = SubmissionStates { s: h.sides, k: h.record.k, sl: h.slots, n: h.host.1.len() };
    lemma_took_len(h);
    lemma_grew_facts(h.sides.0, h.sides.1);
    assert(w.free.len() == h.slots.0.len()) by {
        reveal(slots_give);
    }
    assert forall|j: int| 0 <= j < t.1.uploads@.len() implies (#[trigger] t.1.uploads@[j]).0
        < h.slots.0.len() by {
        lemma_up_ticket(hand, h.record.ws, t.0, t.1, j);
    }
    assert forall|j: int| 0 <= j < t.1.reads@.len() implies (#[trigger] t.1.reads@[j]).0
        < h.slots.0.len() by {
        lemma_back_ticket(hand, h.record.ws, t.0, t.1, j);
    }
    assert forall|j: int| 0 <= j < t.1.kept@.len() implies (#[trigger] t.1.kept@[j]).0
        < h.slots.0.len() by {
        lemma_kept_slot(hand, h.record.ws, t.0, j);
    }
}

/// The host cache slots of device `x` that the record was given are those that it left and those in
/// its tickets.
proof fn lemma_host_cache_slots_left_or_taken<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
    x: int,
)
    requires
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some,
        0 <= x < w.runner_call.slots.0.len(),
    ensures
        host_cache_slot_ranges(w.runner_call.slots.0[x]).to_multiset() == host_cache_slot_ranges(
            w.runner_call.slots.1[x],
        ).to_multiset().add(
            host_cache_ticket_ranges::<B>(w.runner_call.tickets->Some_0.1.kept@, x).to_multiset(),
        ),
{
    reveal(submitted_record_applied);
    reveal(runner_said);
    reveal(whole_said);
    let (h, t) = (w.runner_call, w.runner_call.tickets->Some_0);
    p0.sides.lemma_counts();
    lemma_took_len(h);
    lemma_kept_ranges(
        SubmissionStates { s: h.sides, k: h.record.k, sl: h.slots, n: h.host.1.len() },
        h.record.ws,
        t.0,
        x as usize,
    );
}

/// **The ranges that are free or in use are together the same as before**, in another order.
pub(in crate::session::path) proof fn lemma_ranges_kept<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some,
    ensures
        (free_ranges(p1.free) + p1.busy).to_multiset() == (free_ranges(p0.free)
            + p0.busy).to_multiset(),
{
    broadcast use group_multiset_axioms;

    let (h, f) = (w.runner_call, w.runner_call.tickets->Some_0.1);
    let (took, left, n) = (h.slots.0, h.slots.1, h.slots.0.len() as int);
    lemma_took_ranges(p0, p1, d, w);
    lemma_tickets_devs(p0, p1, d, w);
    assert forall|x: int| #![trigger took[x]] 0 <= x < n implies stage_ranges(took[x]).to_multiset()
        == stage_ranges(left[x]).to_multiset().add(up_ranges(f, x).to_multiset()) && box_ranges(
        took[x],
    ).to_multiset() == box_ranges(left[x]).to_multiset().add(
        readback_ticket_ranges(f, x).to_multiset(),
    ) && host_cache_slot_ranges(took[x]).to_multiset() == host_cache_slot_ranges(
        left[x],
    ).to_multiset().add(host_cache_ticket_ranges::<B>(f.kept@, x).to_multiset()) by {
        lemma_ranges_took(p0, p1, d, w, x);
        lemma_host_cache_slots_left_or_taken(p0, p1, d, w, x);
    }
    lemma_took_below(took, left, f, n);
    lemma_all_below(f, n);
    assert(took.take(n) =~= took && left.take(n) =~= left);
    assert(free_ranges(p1.free).to_multiset() == free_ranges(w.free).to_multiset().add(
        free_ranges(left).to_multiset(),
    )) by {
        lemma_rest_ranges(p0, p1, d, w);
    }
    assert(p1.busy.to_multiset() == p0.busy.to_multiset().add(ticket_slot_ranges(f).to_multiset()))
        by {
        reveal(submitted_record_applied);
        let landed = p0.landed.map_values(|y: ((nat, int), FinishedReadback<B>)| y.1);
        lemma_any_map(p0.landed, |y: ((nat, int), FinishedReadback<B>)| y.1);
        lemma_busy_sent(
            p0.in_flight,
            p1.in_flight,
            w.request.starts_submission,
            p0.next,
            f,
            landed,
        );
    }
    lemma_joined(free_ranges(p1.free), p1.busy);
    lemma_joined(free_ranges(p0.free), p0.busy);
    assert((free_ranges(p1.free) + p1.busy).to_multiset() =~= (free_ranges(p0.free)
        + p0.busy).to_multiset());
}

/// What the runner did not use is free again.
proof fn lemma_rest_ranges<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some,
        w.runner_call.slots.1.len() == w.free.len(),
    ensures
        free_ranges(p1.free).to_multiset() == free_ranges(w.free).to_multiset().add(
            free_ranges(w.runner_call.slots.1).to_multiset(),
        ),
{
    reveal(submitted_record_applied);
    reveal(rest_back);
    assert forall|x: int| 0 <= x < p1.free.len() implies slot_ranges(
        #[trigger] p1.free[x],
    ).to_multiset() == slot_ranges(w.free[x]).to_multiset().add(
        slot_ranges(w.runner_call.slots.1[x]).to_multiset(),
    ) by {
        lemma_joined_one(p1.free[x], w.free[x], w.runner_call.slots.1[x]);
    }
    lemma_split_all(p1.free, w.free, w.runner_call.slots.1);
}

// ---------------------------------------------------------------- Part two
/// **The second part of `send_preserves_slots`**: each slot still has one owner and lies in its
/// home.
pub(in crate::session::path) proof fn lemma_owned_after<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
    given: Seq<DevRange>,
    made: Seq<AllocationRange>,
)
    requires
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some,
        slots_owned(p0.opened.1.raw, p0.free, p0.busy, given, made),
    ensures
        slots_owned(p0.opened.1.raw, p1.free, p1.busy, given, made),
        slots_apart(p1.free),
{
    let raw = p0.opened.1.raw;
    let (a, b) = (free_ranges(p0.free) + p0.busy, free_ranges(p1.free) + p1.busy);
    lemma_ranges_kept(p0, p1, d, w);
    reveal(slots_owned);
    lemma_part_apart(a, b);
    assert forall|i: int| 0 <= i < b.len() implies given.contains(#[trigger] b[i]) && b[i].len() > 0
        && exists|l: int| #[trigger] host_entry(raw, made, l) && is_entry(made, b[i], l) by {
        lemma_part_has(a, b, b[i]);
        let j = choose|j: int| 0 <= j < a.len() && a[j] == b[i];
        assert(given.contains(a[j]));
    }
    lemma_joined(free_ranges(p1.free), p1.busy);
    assert(free_ranges(p1.free).to_multiset().subset_of(b.to_multiset())) by {
        broadcast use group_multiset_axioms;

    }
    lemma_part_apart(b, free_ranges(p1.free));
    lemma_lists_apart(p1.free);
}

/// **What the record took is apart from the rest**: from what is still free and from what was in
/// use.
pub(in crate::session::path) proof fn lemma_took_apart<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
    given: Seq<DevRange>,
    made: Seq<AllocationRange>,
)
    requires
        submitted_record_applied(p0, p1, d, w),
        slots_owned(p0.opened.1.raw, p0.free, p0.busy, given, made),
    ensures
        slots_apart(w.runner_call.slots.0) && kept_apart(w.runner_call.slots.0),
        forall|r: DevRange| #[trigger]
            p0.busy.contains(r) ==> !slot_among(w.runner_call.slots.0, r.addrs()),
        forall|r: DevRange| #[trigger]
            free_ranges(w.free).contains(r) ==> !slot_among(w.runner_call.slots.0, r.addrs()),
        forall|at: vstd::iset::ISet<Addr>| #[trigger]
            slot_among(w.runner_call.slots.0, at) ==> exists|l: int| #[trigger]
                host_entry(p0.opened.1.raw, made, l) && at == allocation_bytes(made[l]),
{
    broadcast use group_multiset_axioms;

    let (raw, took) = (p0.opened.1.raw, w.runner_call.slots.0);
    let (fr, tr, wr) = (free_ranges(p0.free), free_ranges(took), free_ranges(w.free));
    let all = fr + p0.busy;
    reveal(slots_owned);
    lemma_took_ranges(p0, p1, d, w);
    lemma_joined(fr, p0.busy);
    lemma_joined(wr, tr);
    lemma_joined(tr, p0.busy);
    assert(tr.to_multiset().subset_of(all.to_multiset()));
    assert((wr + tr).to_multiset().subset_of(all.to_multiset()));
    assert((tr + p0.busy).to_multiset().subset_of(all.to_multiset()));
    lemma_part_apart(all, tr);
    lemma_part_apart(all, wr + tr);
    lemma_part_apart(all, tr + p0.busy);
    lemma_lists_apart(took);
    lemma_host_cache_slots_apart(took);
    assert forall|r: DevRange| #[trigger] p0.busy.contains(r) implies !slot_among(
        took,
        r.addrs(),
    ) by {
        if slot_among(took, r.addrs()) {
            let q = lemma_among(took, r.addrs());
            lemma_sides_apart(tr, p0.busy, q, r);
        }
    }
    assert forall|r: DevRange| #[trigger] wr.contains(r) implies !slot_among(took, r.addrs()) by {
        if slot_among(took, r.addrs()) {
            let q = lemma_among(took, r.addrs());
            lemma_sides_apart(wr, tr, r, q);
        }
    }
    assert forall|at: vstd::iset::ISet<Addr>| #[trigger] slot_among(took, at) implies exists|l: int|
     #[trigger]
        host_entry(raw, made, l) && at == allocation_bytes(made[l]) by {
        let q = lemma_among(took, at);
        lemma_part_has(all, tr, q);
        let i = choose|i: int| 0 <= i < all.len() && all[i] == q;
        let l = choose|l: int| #[trigger] host_entry(raw, made, l) && is_entry(made, all[i], l);
        assert(host_entry(raw, made, l) && at == allocation_bytes(made[l]));
    }
}

} // verus!
