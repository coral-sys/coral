//! **Where the slots of a finished record go** (`first_record_released`), and that none is lost:
//! each slot still has one owner, there are as many as before, and the other submissions are still
//! in order. Nothing here reads the sides.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use crate::session::homes::AllocationRange;
#[cfg(verus_keep_ghost)]
use crate::session::path::groups::*;
#[cfg(verus_keep_ghost)]
use crate::session::path::groups::enough::lemma_light_at;
#[cfg(verus_keep_ghost)]
use crate::session::path::outs::holds_none;
use crate::session::path::table_slots::SlotCountInputs;
#[cfg(verus_keep_ghost)]
use crate::session::path::slots::counts::{
    ticket_has_length, outbox_has_length, lemma_flying_push, lemma_free, staging_has_length,
};
#[cfg(verus_keep_ghost)]
use crate::session::path::slots::lists::*;
#[cfg(verus_keep_ghost)]
use crate::session::path::slots::ranges::*;
#[cfg(verus_keep_ghost)]
use crate::session::path::view::{is_load_record, PathView};
#[cfg(verus_keep_ghost)]
use crate::session::path::{busy_ranges, ticket_slot_ranges, InFlightSubmission};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::{
    back_at, host_cache_slot_ranges, listed_events, DeviceTickets, FinishedReadback,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::slots_apart;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{TrackedHostCacheSlot, Outbox, TransferSlots, StagingSlot};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::sides::Sides;
use coral_plan_ir::data::DeploymentData;
use coral_runtime_plugin::plugin::backend::{Backend, Device, DevRange, HostKernel};
#[cfg(verus_keep_ghost)]
use vstd::multiset::{group_multiset_axioms, Multiset};
use vstd::prelude::*;

verus! {

/// The tickets of a list of uploads.
pub(super) type UploadTickets<B> = Seq<(usize, <B as Device>::Ticket)>;

/// Adding the elements of an empty list changes nothing.
pub(super) proof fn lemma_and_none<X>(a: Seq<X>, b: Seq<X>)
    requires
        b.len() == 0,
    ensures
        a.to_multiset().add(b.to_multiset()) == a.to_multiset(),
{
    lemma_joined(a, b);
    assert(a + b =~= a);
}

// ---------------------------------------------------------------- One slot comes back
/// The ranges of all free slots, with one more on device `d`.
pub(super) proof fn lemma_free_put<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    d: int,
    to: TransferSlots<B>,
    r: DevRange,
)
    requires
        0 <= d < sl.len(),
        slot_ranges(to).to_multiset() == slot_ranges(sl[d]).to_multiset().insert(r),
    ensures
        free_ranges(sl.update(d, to)).to_multiset() == free_ranges(sl).to_multiset().insert(r),
    decreases sl.len(),
{
    broadcast use group_multiset_axioms;

    let (s2, less) = (sl.update(d, to), sl.drop_last());
    if d == sl.len() - 1 {
        assert(s2.drop_last() =~= less && s2.last() == to);
        lemma_joined(free_ranges(less), slot_ranges(to));
        lemma_joined(free_ranges(less), slot_ranges(sl.last()));
    } else {
        lemma_free_put(less, d, to, r);
        assert(s2.drop_last() =~= less.update(d, to) && s2.last() == sl.last());
        lemma_joined(free_ranges(less.update(d, to)), slot_ranges(sl.last()));
        lemma_joined(free_ranges(less), slot_ranges(sl.last()));
    }
    assert(free_ranges(s2).to_multiset() =~= free_ranges(sl).to_multiset().insert(r));
}

/// The ranges and the number of a device's free slots with one more staging slot.
pub(super) proof fn lemma_stage_push<B: Backend>(
    s0: TransferSlots<B>,
    s1: TransferSlots<B>,
    x: StagingSlot<B>,
)
    requires
        s1.stage@ == s0.stage@.push(x) && s1.reads@ == s0.reads@ && s1.kept@ == s0.kept@,
    ensures
        slot_ranges(s1).to_multiset() == slot_ranges(s0).to_multiset().insert(
            B::slot(&x.slot).range,
        ),
        forall|n: int| #[trigger]
            free_slot_count(s1, n, false) == free_slot_count(s0, n, false) + if B::slot(
                &x.slot,
            ).range.len() == n {
                1nat
            } else {
                0
            },
        forall|n: int| #[trigger] free_slot_count(s1, n, true) == free_slot_count(s0, n, true),
{
    broadcast use group_multiset_axioms;

    let g = |x: StagingSlot<B>| B::slot(&x.slot).range;
    let h = |x: Outbox<B>| B::slot(&x.slot).range;
    let (a, b, r) = (s0.stage@.map_values(g), s0.reads@.map_values(h), B::slot(&x.slot).range);
    lemma_any_map(s0.stage@, g);
    lemma_any_map(s1.stage@, g);
    lemma_any_map(s0.reads@, h);
    assert(s1.stage@.map_values(g) =~= a.push(r));
    let c = host_cache_slot_ranges(s0);
    assert(slot_ranges(s0) == a + b + c && slot_ranges(s1) == a.push(r) + b + c);
    lemma_joined(a.push(r), b);
    lemma_joined(a.push(r) + b, c);
    lemma_joined(a, b);
    lemma_joined(a + b, c);
    vstd::seq_lib::to_multiset_build(a, r);
    assert(slot_ranges(s1).to_multiset() =~= slot_ranges(s0).to_multiset().insert(r));
    assert forall|n: int| #[trigger]
        free_slot_count(s1, n, false) == free_slot_count(s0, n, false) + if r.len() == n {
            1nat
        } else {
            0
        } by {
        lemma_free(s0, n);
        lemma_free(s1, n);
        lemma_filter_push(s0.stage@, x, staging_has_length::<B>(n));
    }
    assert forall|n: int| #[trigger]
        free_slot_count(s1, n, true) == free_slot_count(s0, n, true) by {
        lemma_free(s0, n);
        lemma_free(s1, n);
    }
}

/// The same with one more outbox.
pub(super) proof fn lemma_box_push<B: Backend>(
    s0: TransferSlots<B>,
    s1: TransferSlots<B>,
    x: Outbox<B>,
)
    requires
        s1.reads@ == s0.reads@.push(x) && s1.stage@ == s0.stage@ && s1.kept@ == s0.kept@,
    ensures
        slot_ranges(s1).to_multiset() == slot_ranges(s0).to_multiset().insert(
            B::slot(&x.slot).range,
        ),
        forall|n: int| #[trigger]
            free_slot_count(s1, n, true) == free_slot_count(s0, n, true) + if B::slot(
                &x.slot,
            ).range.len() == n {
                1nat
            } else {
                0
            },
        forall|n: int| #[trigger] free_slot_count(s1, n, false) == free_slot_count(s0, n, false),
{
    broadcast use group_multiset_axioms;

    let r = B::slot(&x.slot).range;
    let (a, c) = (
        s0.stage@.map_values(|x: StagingSlot<B>| B::slot(&x.slot).range) + s0.reads@.map_values(
            |x: Outbox<B>| B::slot(&x.slot).range,
        ),
        host_cache_slot_ranges(s0),
    );
    assert(slot_ranges(s1) =~= a.push(r) + c && slot_ranges(s0) == a + c);
    lemma_joined(a.push(r), c);
    lemma_joined(a, c);
    vstd::seq_lib::to_multiset_build(a, r);
    assert(slot_ranges(s1).to_multiset() =~= slot_ranges(s0).to_multiset().insert(r));
    assert forall|n: int| #[trigger]
        free_slot_count(s1, n, true) == free_slot_count(s0, n, true) + if r.len() == n {
            1nat
        } else {
            0
        } by {
        lemma_free(s0, n);
        lemma_free(s1, n);
        lemma_filter_push(s0.reads@, x, outbox_has_length::<B>(n));
    }
    assert forall|n: int| #[trigger]
        free_slot_count(s1, n, false) == free_slot_count(s0, n, false) by {
        lemma_free(s0, n);
        lemma_free(s1, n);
    }
}

// ---------------------------------------------------------------- The staging slots of a record
/// The ranges that the uploads `us` hold.
pub(super) open spec fn held_ups<B: Backend>(us: UploadTickets<B>) -> Seq<DevRange> {
    us.map_values(back_at::<B>())
}

/// **The staging slots of the uploads `us` were added to the free ones**, each on its device, and
/// nothing else changed.
#[verifier::opaque]
pub(super) open spec fn staging_slots_released<B: Backend>(
    us: UploadTickets<B>,
    free0: Seq<TransferSlots<B>>,
    free1: Seq<TransferSlots<B>>,
) -> bool {
    &&& free1.len() == free0.len()
    &&& free_ranges(free1).to_multiset() == free_ranges(free0).to_multiset().add(
        held_ups::<B>(us).to_multiset(),
    )
    &&& forall|d: int, n: int|
        0 <= d < free0.len() ==> #[trigger] free_slot_count(free1[d], n, false) == free_slot_count(
            free0[d],
            n,
            false,
        ) + us.filter(ticket_has_length::<B>(d, n)).len()
    &&& forall|d: int|
        0 <= d < free0.len() ==> (#[trigger] free1[d]).reads@ == free0[d].reads@ && free1[d].kept@
            == free0[d].kept@
    &&& forall|d: int, j: int|
        0 <= d < free0.len() && 0 <= j < free1[d].stage@.len() ==> free0[d].stage@.contains(
            #[trigger] free1[d].stage@[j],
        ) || from_ups(us, d, free1[d].stage@[j])
}

/// The staging slot `x` of device `d` was held by one of the uploads.
pub(super) open spec fn from_ups<B: Backend>(
    us: UploadTickets<B>,
    d: int,
    x: StagingSlot<B>,
) -> bool {
    exists|m: int|
        0 <= m < us.len() && (#[trigger] us[m]).0 == d && B::ticket_slot(&us[m].1) == Some(
            B::slot(&x.slot),
        )
}

/// `staging_slots_released` for no uploads.
pub(super) proof fn lemma_gave_none<B: Backend>(free: Seq<TransferSlots<B>>)
    ensures
        staging_slots_released(Seq::empty(), free, free),
{
    broadcast use group_multiset_axioms;

    reveal(staging_slots_released);
    let none: UploadTickets<B> = Seq::empty();
    assert(held_ups::<B>(none) =~= Seq::empty());
    lemma_and_none(free_ranges(free), held_ups::<B>(none));
    assert forall|d: int, n: int| #[trigger]
        none.filter(ticket_has_length::<B>(d, n)).len() == 0 by {
        lemma_filter_none(none, ticket_has_length::<B>(d, n));
    }
    assert forall|d: int, j: int|
        0 <= d < free.len() && 0 <= j < free[d].stage@.len() implies free[d].stage@.contains(
        #[trigger] free[d].stage@[j],
    ) by {}
}

/// A slot held by one of the uploads is still that when the list gets one more, and so is the slot
/// of the new upload.
proof fn lemma_from_ups<B: Backend>(us: UploadTickets<B>, t: (usize, B::Ticket))
    ensures
        forall|d: int, x: StagingSlot<B>| #[trigger]
            from_ups(us, d, x) ==> from_ups(us.push(t), d, x),
        forall|x: StagingSlot<B>|
            B::ticket_slot(&t.1) == Some(B::slot(&x.slot)) ==> #[trigger] from_ups(
                us.push(t),
                t.0 as int,
                x,
            ),
{
    let u2 = us.push(t);
    assert forall|d: int, x: StagingSlot<B>| #[trigger] from_ups(us, d, x) implies from_ups(
        u2,
        d,
        x,
    ) by {
        let m = choose|m: int|
            0 <= m < us.len() && (#[trigger] us[m]).0 == d && B::ticket_slot(&us[m].1) == Some(
                B::slot(&x.slot),
            );
        assert(u2[m] == us[m]);
    }
    assert forall|x: StagingSlot<B>|
        B::ticket_slot(&t.1) == Some(B::slot(&x.slot)) implies #[trigger] from_ups(
        u2,
        t.0 as int,
        x,
    ) by {
        assert(u2[us.len() as int] == t);
    }
}

/// `staging_slots_released` with one more upload, whose slot was added to those of its device.
pub(super) proof fn lemma_gave_one<B: Backend>(
    us: UploadTickets<B>,
    t: (usize, B::Ticket),
    free: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    to: TransferSlots<B>,
    x: StagingSlot<B>,
)
    requires
        staging_slots_released(us, free.0, free.1),
        t.0 < free.1.len() && B::ticket_slot(&t.1) == Some(B::slot(&x.slot)),
        to.stage@ == free.1[t.0 as int].stage@.push(x) && to.reads@ == free.1[t.0 as int].reads@
            && to.kept@ == free.1[t.0 as int].kept@,
    ensures
        staging_slots_released(us.push(t), free.0, free.1.update(t.0 as int, to)),
{
    broadcast use group_multiset_axioms;

    reveal(staging_slots_released);
    let (free0, free1, e, r) = (free.0, free.1, t.0 as int, B::slot(&x.slot).range);
    let (free2, u2) = (free1.update(e, to), us.push(t));
    lemma_stage_push(free1[e], to, x);
    lemma_free_put(free1, e, to, r);
    assert(held_ups::<B>(u2) =~= held_ups::<B>(us).push(r));
    vstd::seq_lib::to_multiset_build(held_ups::<B>(us), r);
    assert(free_ranges(free2).to_multiset() =~= free_ranges(free0).to_multiset().add(
        held_ups::<B>(u2).to_multiset(),
    ));
    assert forall|d: int, n: int| 0 <= d < free0.len() implies #[trigger] free_slot_count(
        free2[d],
        n,
        false,
    ) == free_slot_count(free0[d], n, false) + u2.filter(ticket_has_length::<B>(d, n)).len() by {
        lemma_filter_push(us, t, ticket_has_length::<B>(d, n));
        assert(free_slot_count(free1[d], n, false) == free_slot_count(free0[d], n, false)
            + us.filter(ticket_has_length::<B>(d, n)).len());
        if d == e {
            assert(free_slot_count(to, n, false) == free_slot_count(free1[e], n, false) + if r.len()
                == n {
                1nat
            } else {
                0
            });
        }
    }
    lemma_from_ups::<B>(us, t);
    assert forall|d: int, j: int|
        0 <= d < free0.len() && 0 <= j < free2[d].stage@.len() implies free0[d].stage@.contains(
        #[trigger] free2[d].stage@[j],
    ) || from_ups(u2, d, free2[d].stage@[j]) by {
        if d == e && j == free1[e].stage@.len() {
            assert(from_ups(u2, e, x));
        } else {
            assert(free2[d].stage@[j] == free1[d].stage@[j]);
        }
    }
}

// ---------------------------------------------------------------- The host cache slots of a record
/// The ranges of a device's free slots with one more host cache slot.
proof fn lemma_host_cache_slot_pushed<B: Backend>(
    s0: TransferSlots<B>,
    s1: TransferSlots<B>,
    x: TrackedHostCacheSlot<B>,
)
    requires
        s1.kept@ == s0.kept@.push(x) && s1.stage@ == s0.stage@ && s1.reads@ == s0.reads@,
    ensures
        slot_ranges(s1).to_multiset() == slot_ranges(s0).to_multiset().insert(
            B::slot(&x.slot).range,
        ),
{
    let r = B::slot(&x.slot).range;
    assert(slot_ranges(s1) =~= slot_ranges(s0).push(r));
    vstd::seq_lib::to_multiset_build(slot_ranges(s0), r);
}

/// **The host cache slots of the copies `ks` were added to the free ones**, each on its device, and
/// nothing else changed.
#[verifier::opaque]
pub(super) open spec fn host_cache_slots_released<B: Backend>(
    ks: Seq<(usize, B::Ticket)>,
    free0: Seq<TransferSlots<B>>,
    free1: Seq<TransferSlots<B>>,
) -> bool {
    &&& free1.len() == free0.len()
    &&& free_ranges(free1).to_multiset() == free_ranges(free0).to_multiset().add(
        ks.map_values(back_at::<B>()).to_multiset(),
    )
    &&& forall|d: int|
        0 <= d < free0.len() ==> (#[trigger] free1[d]).stage@ == free0[d].stage@ && free1[d].reads@
            == free0[d].reads@ && free0[d].kept@.is_prefix_of(free1[d].kept@)
}

/// `host_cache_slots_released` for no copies.
pub(super) proof fn lemma_gave_kept_none<B: Backend>(free: Seq<TransferSlots<B>>)
    ensures
        host_cache_slots_released(Seq::<(usize, B::Ticket)>::empty(), free, free),
{
    reveal(host_cache_slots_released);
    assert forall|d: int| 0 <= d < free.len() implies free[d].kept@.is_prefix_of(
        (#[trigger] free[d]).kept@,
    ) by {
        assert(free[d].kept@.subrange(0, free[d].kept@.len() as int) =~= free[d].kept@);
    }
    let none = Seq::<(usize, B::Ticket)>::empty();
    assert(none.map_values(back_at::<B>()) =~= Seq::empty());
    lemma_and_none(free_ranges(free), none.map_values(back_at::<B>()));
}

/// `host_cache_slots_released` with one more copy, at the front of the list.
pub(super) proof fn lemma_gave_kept_one<B: Backend>(
    ks: Seq<(usize, B::Ticket)>,
    t: (usize, B::Ticket),
    free: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    to: TransferSlots<B>,
    x: TrackedHostCacheSlot<B>,
)
    requires
        host_cache_slots_released(ks, free.0, free.1),
        t.0 < free.1.len() && B::ticket_slot(&t.1) == Some(B::slot(&x.slot)),
        to.kept@ == free.1[t.0 as int].kept@.push(x) && to.stage@ == free.1[t.0 as int].stage@
            && to.reads@ == free.1[t.0 as int].reads@,
    ensures
        host_cache_slots_released(seq![t] + ks, free.0, free.1.update(t.0 as int, to)),
{
    broadcast use group_multiset_axioms;

    reveal(host_cache_slots_released);
    let (free1, e, r) = (free.1, t.0 as int, B::slot(&x.slot).range);
    let (a, b, one) = (
        seq![t] + ks,
        ks.map_values(back_at::<B>()),
        Seq::<DevRange>::empty().push(r),
    );
    lemma_host_cache_slot_pushed(free1[e], to, x);
    lemma_free_put(free1, e, to, r);
    assert(a.map_values(back_at::<B>()) =~= one + b);
    lemma_joined(one, b);
    vstd::seq_lib::to_multiset_build(Seq::<DevRange>::empty(), r);
    assert(Seq::<DevRange>::empty().to_multiset() =~= Multiset::empty()) by {
        Seq::<DevRange>::empty().to_multiset_ensures();
    }
    assert forall|d: int| 0 <= d < free.0.len() implies free.0[d].kept@.is_prefix_of(
        (#[trigger] free1.update(e, to)[d]).kept@,
    ) by {
        let (k0, k1, k2) = (free.0[d].kept@, free1[d].kept@, free1.update(e, to)[d].kept@);
        assert(k0.is_prefix_of(k1));
        assert(k2.subrange(0, k0.len() as int) =~= k1.subrange(0, k0.len() as int));
    }
    assert(free_ranges(free1.update(e, to)).to_multiset() =~= free_ranges(free.0).to_multiset().add(
        a.map_values(back_at::<B>()).to_multiset(),
    ));
}

/// **Each device's host cache slots are those of `a`, in their order, and maybe more after them.**
#[verifier::opaque]
pub(in crate::session::path) open spec fn host_cache_slots_extend<B: Backend>(
    a: Seq<TransferSlots<B>>,
    b: Seq<TransferSlots<B>>,
) -> bool {
    a.len() == b.len() && forall|d: int|
        0 <= d < a.len() ==> a[d].kept@.is_prefix_of((#[trigger] b[d]).kept@)
}

/// `host_cache_slots_extend` is reflexive.
pub(in crate::session::path) proof fn lemma_host_cache_slots_extend_same<B: Backend>(
    a: Seq<TransferSlots<B>>,
)
    ensures
        host_cache_slots_extend(a, a),
{
    reveal(host_cache_slots_extend);
    assert forall|d: int| 0 <= d < a.len() implies a[d].kept@.is_prefix_of(
        (#[trigger] a[d]).kept@,
    ) by {
        assert(a[d].kept@.subrange(0, a[d].kept@.len() as int) =~= a[d].kept@);
    }
}

/// `host_cache_slots_extend` is transitive.
pub(super) proof fn lemma_host_cache_slots_extend_trans<B: Backend>(
    a: Seq<TransferSlots<B>>,
    b: Seq<TransferSlots<B>>,
    c: Seq<TransferSlots<B>>,
)
    requires
        host_cache_slots_extend(a, b) && host_cache_slots_extend(b, c),
    ensures
        host_cache_slots_extend(a, c),
{
    reveal(host_cache_slots_extend);
    assert forall|d: int| 0 <= d < a.len() implies a[d].kept@.is_prefix_of(
        (#[trigger] c[d]).kept@,
    ) by {
        let (x, y, z) = (a[d].kept@, b[d].kept@, c[d].kept@);
        assert(x.is_prefix_of(y) && y.is_prefix_of(z));
        assert(z.subrange(0, x.len() as int) =~= y.subrange(0, x.len() as int));
    }
}

/// **All staging slots and host cache slots that record `f` held were added to the free ones**, the
/// staging slots first.
#[verifier::opaque]
pub(super) open spec fn gave_all<B: Backend>(
    f: DeviceTickets<B>,
    free0: Seq<TransferSlots<B>>,
    free1: Seq<TransferSlots<B>>,
) -> bool {
    exists|m: Seq<TransferSlots<B>>| #[trigger]
        staging_slots_released(f.uploads@, free0, m) && host_cache_slots_released(f.kept@, m, free1)
}

/// What `gave_all` implies about the ranges, the numbers and the lists of free slots.
pub(super) proof fn lemma_gave_all<B: Backend>(
    f: DeviceTickets<B>,
    free0: Seq<TransferSlots<B>>,
    free1: Seq<TransferSlots<B>>,
)
    requires
        gave_all(f, free0, free1),
    ensures
        free1.len() == free0.len() && host_cache_slots_extend(free0, free1),
        free_ranges(free1).to_multiset() == free_ranges(free0).to_multiset().add(
            held_ups::<B>(f.uploads@).to_multiset().add(
                f.kept@.map_values(back_at::<B>()).to_multiset(),
            ),
        ),
        forall|d: int, n: int|
            0 <= d < free0.len() ==> #[trigger] free_slot_count(free1[d], n, false)
                == free_slot_count(free0[d], n, false) + f.uploads@.filter(
                ticket_has_length::<B>(d, n),
            ).len(),
        forall|d: int| 0 <= d < free0.len() ==> (#[trigger] free1[d]).reads@ == free0[d].reads@,
        forall|d: int, j: int|
            0 <= d < free0.len() && 0 <= j < free1[d].stage@.len() ==> free0[d].stage@.contains(
                #[trigger] free1[d].stage@[j],
            ) || from_ups(f.uploads@, d, free1[d].stage@[j]),
{
    broadcast use group_multiset_axioms;

    reveal(gave_all);
    reveal(staging_slots_released);
    reveal(host_cache_slots_released);
    let m = choose|m: Seq<TransferSlots<B>>| #[trigger]
        staging_slots_released(f.uploads@, free0, m) && host_cache_slots_released(
            f.kept@,
            m,
            free1,
        );
    let (a, b, c) = (
        free_ranges(free0).to_multiset(),
        held_ups::<B>(f.uploads@).to_multiset(),
        f.kept@.map_values(back_at::<B>()).to_multiset(),
    );
    assert(a.add(b).add(c) =~= a.add(b.add(c)));
    assert(host_cache_slots_extend(free0, free1)) by {
        reveal(host_cache_slots_extend);
        assert forall|d: int| 0 <= d < free0.len() implies free0[d].kept@.is_prefix_of(
            (#[trigger] free1[d]).kept@,
        ) by {
            assert(m[d].kept@ == free0[d].kept@);
        }
    }
    assert forall|d: int, n: int| 0 <= d < free0.len() implies #[trigger] free_slot_count(
        free1[d],
        n,
        false,
    ) == free_slot_count(free0[d], n, false) + f.uploads@.filter(
        ticket_has_length::<B>(d, n),
    ).len() by {
        lemma_free(free1[d], n);
        lemma_free(m[d], n);
        assert(free_slot_count(m[d], n, false) == free_slot_count(free0[d], n, false)
            + f.uploads@.filter(ticket_has_length::<B>(d, n)).len());
    }
    assert forall|d: int, j: int|
        0 <= d < free0.len() && 0 <= j < free1[d].stage@.len() implies free0[d].stage@.contains(
        #[trigger] free1[d].stage@[j],
    ) || from_ups(f.uploads@, d, free1[d].stage@[j]) by {
        assert(free1[d].stage@[j] == m[d].stage@[j]);
    }
}

// ---------------------------------------------------------------- The outboxes of a record
/// `l` is the outbox that ticket `t` held, with its completion.
pub(super) open spec fn outbox_is_of_ticket<B: Backend>(
    t: (usize, B::Ticket),
    l: FinishedReadback<B>,
) -> bool {
    &&& l.dev == t.0 && B::ticket_slot(&t.1) == Some(B::slot(&l.slot))
    &&& coral_runtime_plugin::plugin::backend::dones_of(
        coral_runtime_plugin::plugin::held::tokens(&t.1),
        coral_runtime_plugin::plugin::held::dones(&l.done@),
    )
}

/// The outboxes `l` are those of the tickets `ts`, in order.
#[verifier::opaque]
pub(super) open spec fn outboxes_match_tickets<B: Backend>(
    ts: Seq<(usize, B::Ticket)>,
    l: Seq<FinishedReadback<B>>,
) -> bool {
    l.len() == ts.len() && forall|j: int|
        0 <= j < ts.len() ==> outbox_is_of_ticket(ts[j], #[trigger] l[j])
}

/// These outboxes have the ranges that the tickets held.
proof fn lemma_landed_ranges<B: Backend>(ts: Seq<(usize, B::Ticket)>, l: Seq<FinishedReadback<B>>)
    requires
        outboxes_match_tickets(ts, l),
    ensures
        l.map_values(unread_outbox_range::<B>()) == ts.map_values(back_at::<B>()),
{
    reveal(outboxes_match_tickets);
    assert(l.map_values(unread_outbox_range::<B>()) =~= ts.map_values(back_at::<B>())) by {
        assert forall|j: int| 0 <= j < ts.len() implies l.map_values(unread_outbox_range::<B>())[j]
            == ts.map_values(back_at::<B>())[j] by {
            assert(outbox_is_of_ticket(ts[j], l[j]));
        }
    }
}

/// The outbox has `n` bytes and belongs to device `d`.
spec fn unread_outbox_has_length<B: Backend>(d: int, n: int) -> spec_fn(
    ((nat, int), FinishedReadback<B>),
) -> bool {
    |x: ((nat, int), FinishedReadback<B>)| x.1.dev == d && B::slot(&x.1.slot).range.len() == n
}

/// As many of the outboxes that wait have `n` bytes on device `d` as the tickets held.
proof fn lemma_landed_count<B: Backend>(
    ts: Seq<(usize, B::Ticket)>,
    l: Seq<((nat, int), FinishedReadback<B>)>,
    d: int,
    n: int,
)
    requires
        l.len() == ts.len() && forall|j: int|
            0 <= j < ts.len() ==> outbox_is_of_ticket(ts[j], (#[trigger] l[j]).1),
    ensures
        landed_slots(l, d, n) == ts.filter(ticket_has_length::<B>(d, n)).len(),
    decreases ts.len(),
{
    lemma_any_filter(l, unread_outbox_has_length::<B>(d, n));
    if ts.len() == 0 {
        lemma_filter_none(l, unread_outbox_has_length::<B>(d, n));
        lemma_filter_none(ts, ticket_has_length::<B>(d, n));
    } else {
        let (t1, l1) = (ts.drop_last(), l.drop_last());
        assert forall|j: int| 0 <= j < t1.len() implies outbox_is_of_ticket(
            t1[j],
            (#[trigger] l1[j]).1,
        ) by {
            assert(outbox_is_of_ticket(ts[j], l[j].1));
        }
        lemma_landed_count(t1, l1, d, n);
        lemma_any_filter(l1, unread_outbox_has_length::<B>(d, n));
        assert(ts =~= t1.push(ts.last()) && l =~= l1.push(l.last()));
        assert(outbox_is_of_ticket(ts[ts.len() - 1], l[l.len() - 1].1));
        lemma_filter_push(t1, ts.last(), ticket_has_length::<B>(d, n));
        lemma_filter_push(l1, l.last(), unread_outbox_has_length::<B>(d, n));
    }
}

// ---------------------------------------------------------------- Lists by their first element
/// `flat`, split after its first element.
proof fn lemma_flat_first<X, Y>(xs: Seq<X>, g: spec_fn(X) -> Seq<Y>)
    requires
        xs.len() > 0,
    ensures
        flat(xs, g) == g(xs[0]) + flat(xs.drop_first(), g),
    decreases xs.len(),
{
    let (less, rest) = (xs.drop_last(), xs.drop_first());
    if less.len() == 0 {
        assert(flat(less, g) =~= Seq::empty() && flat(rest, g) =~= Seq::empty());
        assert(flat(xs, g) =~= g(xs[0]) + flat(rest, g));
    } else {
        lemma_flat_first(less, g);
        assert(less.drop_first() =~= rest.drop_last() && rest.last() == xs.last() && less[0]
            == xs[0]);
        assert(flat(xs, g) =~= g(xs[0]) + flat(rest, g));
    }
}

/// `flying_slots`, split after its first record.
proof fn lemma_flying_first<B: Backend>(fs: Seq<DeviceTickets<B>>, d: int, n: int, back: bool)
    requires
        fs.len() > 0,
    ensures
        flying_slots(fs, d, n, back) == flying_slots(seq![fs[0]], d, n, back) + flying_slots(
            fs.drop_first(),
            d,
            n,
            back,
        ),
    decreases fs.len(),
{
    let (less, rest) = (fs.drop_last(), fs.drop_first());
    if less.len() == 0 {
        assert(fs =~= seq![fs[0]]);
        assert(rest =~= Seq::empty());
        reveal_with_fuel(flying_slots, 1);
    } else {
        lemma_flying_first(less, d, n, back);
        assert(less.drop_first() =~= rest.drop_last() && rest.last() == fs.last() && less[0]
            == fs[0]);
        lemma_flying_push(less, fs.last(), d, n, back);
        lemma_flying_push(rest.drop_last(), fs.last(), d, n, back);
        assert(less.push(fs.last()) =~= fs && rest.drop_last().push(fs.last()) =~= rest);
    }
}

/// What one submission adds to `out_slots`.
spec fn out_one<B: Backend>(
    d: coral_spec::execution::plan_verifier::Deployment,
    x: InFlightSubmission<B>,
    e: int,
    n: int,
    back: bool,
) -> nat {
    if is_load_record(d, x.last as int) {
        0
    } else {
        flying_slots(x.tickets_by_record@, e, n, back)
    }
}

/// `out_slots`, split after its first submission.
proof fn lemma_out_first<B: Backend>(
    d: coral_spec::execution::plan_verifier::Deployment,
    out: Seq<InFlightSubmission<B>>,
    e: int,
    n: int,
    back: bool,
)
    requires
        out.len() > 0,
    ensures
        out_slots(d, out, e, n, back) == out_one(d, out[0], e, n, back) + out_slots(
            d,
            out.drop_first(),
            e,
            n,
            back,
        ),
    decreases out.len(),
{
    reveal_with_fuel(out_slots, 2);
    let (less, rest) = (out.drop_last(), out.drop_first());
    if less.len() > 0 {
        lemma_out_first(d, less, e, n, back);
        assert(less.drop_first() =~= rest.drop_last() && rest.last() == out.last() && less[0]
            == out[0]);
    }
}

/// The number of slots that one record's tickets hold.
proof fn lemma_flying_one<B: Backend>(f: DeviceTickets<B>, d: int, n: int)
    ensures
        flying_slots(seq![f], d, n, false) == f.uploads@.filter(ticket_has_length::<B>(d, n)).len(),
        flying_slots(seq![f], d, n, true) == f.reads@.filter(ticket_has_length::<B>(d, n)).len(),
{
    reveal_with_fuel(flying_slots, 2);
    assert(seq![f].drop_last() =~= Seq::empty() && seq![f].last() == f);
    lemma_any_filter(f.uploads@, ticket_has_length::<B>(d, n));
    lemma_any_filter(f.reads@, ticket_has_length::<B>(d, n));
}

// ---------------------------------------------------------------- One record of the oldest
// submission
/// **The first record of the oldest submission has returned its slots**: its staging slots and its
/// host cache slots are free, its outboxes wait to be read, and its tickets `f` are gone. No outbox
/// waited before.
#[verifier::opaque]
pub(super) open spec fn first_record_released<B: Backend, K: HostKernel<B>>(
    q0: PathView<B, K>,
    q1: PathView<B, K>,
    f: DeviceTickets<B>,
) -> bool {
    let k = first_of(q0.in_flight[0]);
    let rs = listed_events(q0.lists.0[k].ws, true, q0.lists.0[k].ws.len() as int);
    &&& q1 == PathView { free: q1.free, in_flight: q1.in_flight, landed: q1.landed, ..q0 }
    &&& q0.in_flight.len() > 0 && q0.in_flight[0].tickets_by_record@.len() > 0 && f
        == q0.in_flight[0].tickets_by_record@[0] && q0.landed.len() == 0
    &&& q1.in_flight.len() == q0.in_flight.len() && q1.in_flight.drop_first()
        == q0.in_flight.drop_first()
    &&& q1.in_flight[0].last == q0.in_flight[0].last && q1.in_flight[0].light
        == q0.in_flight[0].light && q1.in_flight[0].tickets_by_record@
        == q0.in_flight[0].tickets_by_record@.drop_first()
    &&& gave_all(f, q0.free, q1.free) && f.reads@.len() == rs.len()
    &&& q1.landed.len() == f.reads@.len() && forall|j: int|
        0 <= j < f.reads@.len() ==> outbox_is_of_ticket(f.reads@[j], (#[trigger] q1.landed[j]).1)
            && q1.landed[j].0 == (k as nat, rs[j] as int)
}

/// The outboxes that wait, without their record and event.
pub(super) open spec fn boxes<B: Backend>(l: Seq<((nat, int), FinishedReadback<B>)>) -> Seq<
    FinishedReadback<B>,
> {
    l.map_values(|y: ((nat, int), FinishedReadback<B>)| y.1)
}

/// The submissions in flight are in order, but the oldest one may have no record left.
#[verifier::opaque]
pub(super) open spec fn in_order_back<B: Backend>(
    out: Seq<InFlightSubmission<B>>,
    next: nat,
) -> bool {
    &&& forall|i: int|
        0 <= i < out.len() ==> 0 <= first_of(#[trigger] out[i]) <= out[i].last + 1 && (i > 0
            ==> first_of(out[i]) <= out[i].last)
    &&& forall|i: int|
        0 <= i && i + 1 < out.len() ==> first_of(#[trigger] out[i + 1]) == out[i].last + 1
    &&& out.len() > 0 ==> out.last().last + 1 == next
}

/// What the slots are counted against: the plans, the handles, the ranges that the arena gave and
/// the homes made at startup.
pub(super) ghost struct SlotCountContext<B: Backend> {
    /// The plans, the load plan's number and the shapes of the block tables.
    pub count_inputs: SlotCountInputs,
    /// The handles.
    pub devs: Seq<B>,
    /// Every range that the arena gave.
    pub given: Seq<DevRange>,
    /// The homes made at startup.
    pub made: Seq<AllocationRange>,
}

/// What the slots of path `p` are counted against, with the handles of `s`.
pub(super) open spec fn over_path<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    s: Sides<B>,
) -> SlotCountContext<B> {
    SlotCountContext {
        count_inputs: (p.opened.1.raw, p.opened.1.load_plan, p.shapes()),
        devs: s.devices(),
        given: s.arena().given(),
        made: p.homes.at_open(),
    }
}

/// **The clauses of `slots_right` that read no log**, while the records of the oldest submission
/// are being returned.
#[verifier::opaque]
pub(super) open spec fn counted<B: Backend, K: HostKernel<B>>(
    q: PathView<B, K>,
    o: SlotCountContext<B>,
) -> bool {
    &&& slots_owned(
        o.count_inputs.0,
        q.free,
        busy_ranges(q.in_flight, boxes(q.landed)),
        o.given,
        o.made,
    )
    &&& slots_on_rows(o.count_inputs.0, o.devs, q.free, q.in_flight, q.landed) && q.free.len()
        <= o.devs.len()
    &&& reads_last(o.count_inputs.0.den(), q.in_flight) && in_order_back(q.in_flight, q.next)
    &&& slots_enough(o.count_inputs, o.devs, q.free, (q.in_flight, q.landed), (q.depth, q.next))
}

/// The ranges in use, with those of the oldest submission apart.
proof fn lemma_busy_first<B: Backend>(
    out: Seq<InFlightSubmission<B>>,
    landed: Seq<FinishedReadback<B>>,
)
    requires
        out.len() > 0,
    ensures
        busy_ranges(out, landed).to_multiset() == flat(
            out[0].tickets_by_record@,
            record_slot_ranges::<B>(),
        ).to_multiset().add(flat(out.drop_first(), held_at::<B>()).to_multiset()).add(
            landed.map_values(unread_outbox_range::<B>()).to_multiset(),
        ),
{
    broadcast use group_multiset_axioms;

    lemma_busy(out, landed);
    lemma_flat_first(out, held_at::<B>());
    let (a, b, c) = (
        flat(out[0].tickets_by_record@, record_slot_ranges::<B>()),
        flat(out.drop_first(), held_at::<B>()),
        landed.map_values(unread_outbox_range::<B>()),
    );
    lemma_joined(a, b);
    lemma_joined(a + b, c);
}

/// If the free ranges and those in use are together the same in another order, each slot still has
/// one owner.
pub(in crate::session::path) proof fn lemma_owned_same<B: Backend>(
    raw: DeploymentData,
    a: (Seq<TransferSlots<B>>, Seq<DevRange>),
    b: (Seq<TransferSlots<B>>, Seq<DevRange>),
    given: Seq<DevRange>,
    made: Seq<AllocationRange>,
)
    requires
        slots_owned(raw, a.0, a.1, given, made),
        (free_ranges(b.0) + b.1).to_multiset() == (free_ranges(a.0) + a.1).to_multiset(),
    ensures
        slots_owned(raw, b.0, b.1, given, made),
        slots_apart(b.0),
{
    let (x, y) = (free_ranges(a.0) + a.1, free_ranges(b.0) + b.1);
    reveal(slots_owned);
    lemma_part_apart(x, y);
    assert forall|i: int| 0 <= i < y.len() implies given.contains(#[trigger] y[i]) && y[i].len() > 0
        && exists|l: int| #[trigger] host_entry(raw, made, l) && is_entry(made, y[i], l) by {
        lemma_part_has(x, y, y[i]);
        let j = choose|j: int| 0 <= j < x.len() && x[j] == y[i];
        assert(given.contains(x[j]));
    }
    lemma_joined(free_ranges(b.0), b.1);
    assert(free_ranges(b.0).to_multiset().subset_of(y.to_multiset())) by {
        broadcast use group_multiset_axioms;

    }
    lemma_part_apart(y, free_ranges(b.0));
    lemma_lists_apart(b.0);
}

/// What is free (`f`) and in use (`b`), before and after a record returned its slots: its staging
/// slots and host cache slots `u` became free, and its outboxes `r` began to wait. `h` and `rest`
/// belong to the other tickets.
proof fn lemma_shift(
    f: (Multiset<DevRange>, Multiset<DevRange>),
    b: (Multiset<DevRange>, Multiset<DevRange>),
    u: Multiset<DevRange>,
    r: Multiset<DevRange>,
    h: Multiset<DevRange>,
    rest: Multiset<DevRange>,
)
    requires
        f.1 == f.0.add(u),
        b.0 == u.add(r).add(h).add(rest),
        b.1 == h.add(rest).add(r),
    ensures
        f.1.add(b.1) == f.0.add(b.0),
{
    broadcast use group_multiset_axioms;

    assert(f.1.add(b.1) =~= f.0.add(b.0));
}

/// The ranges in use while record `f` was the oldest one in flight and no outbox waited.
proof fn lemma_busy_with<B: Backend, K: HostKernel<B>>(
    q0: PathView<B, K>,
    q1: PathView<B, K>,
    f: DeviceTickets<B>,
)
    requires
        first_record_released(q0, q1, f),
    ensures
        busy_ranges(q0.in_flight, boxes(q0.landed)).to_multiset() == held_ups::<B>(
            f.uploads@,
        ).to_multiset().add(f.kept@.map_values(back_at::<B>()).to_multiset()).add(
            f.reads@.map_values(back_at::<B>()).to_multiset(),
        ).add(
            flat(q1.in_flight[0].tickets_by_record@, record_slot_ranges::<B>()).to_multiset(),
        ).add(flat(q0.in_flight.drop_first(), held_at::<B>()).to_multiset()),
{
    broadcast use group_multiset_axioms;

    reveal(first_record_released);
    let l0 = boxes(q0.landed);
    lemma_busy_first(q0.in_flight, l0);
    lemma_flat_first(q0.in_flight[0].tickets_by_record@, record_slot_ranges::<B>());
    lemma_joined(
        ticket_slot_ranges(f),
        flat(q1.in_flight[0].tickets_by_record@, record_slot_ranges::<B>()),
    );
    lemma_flying_ranges(f);
    let (us, rs, ks) = (
        held_ups::<B>(f.uploads@),
        f.reads@.map_values(back_at::<B>()),
        f.kept@.map_values(back_at::<B>()),
    );
    lemma_joined(us, rs);
    lemma_joined(us + rs, ks);
    assert(us.to_multiset().add(rs.to_multiset()).add(ks.to_multiset()) =~= us.to_multiset().add(
        ks.to_multiset(),
    ).add(rs.to_multiset()));
    let (a, b) = (
        flat(q0.in_flight[0].tickets_by_record@, record_slot_ranges::<B>()),
        flat(q0.in_flight.drop_first(), held_at::<B>()),
    );
    lemma_joined(a, b);
    lemma_and_none(a + b, l0.map_values(unread_outbox_range::<B>()));
}

/// The ranges in use after the record returned its slots.
proof fn lemma_busy_without<B: Backend, K: HostKernel<B>>(
    q0: PathView<B, K>,
    q1: PathView<B, K>,
    f: DeviceTickets<B>,
)
    requires
        first_record_released(q0, q1, f),
    ensures
        busy_ranges(q1.in_flight, boxes(q1.landed)).to_multiset() == flat(
            q1.in_flight[0].tickets_by_record@,
            record_slot_ranges::<B>(),
        ).to_multiset().add(flat(q0.in_flight.drop_first(), held_at::<B>()).to_multiset()).add(
            f.reads@.map_values(back_at::<B>()).to_multiset(),
        ),
{
    reveal(first_record_released);
    let l1 = boxes(q1.landed);
    lemma_busy_first(q1.in_flight, l1);
    assert(outboxes_match_tickets(f.reads@, l1)) by {
        reveal(outboxes_match_tickets);
        assert forall|j: int| 0 <= j < f.reads@.len() implies outbox_is_of_ticket(
            f.reads@[j],
            #[trigger] l1[j],
        ) by {
            assert(l1[j] == q1.landed[j].1);
        }
    }
    lemma_landed_ranges(f.reads@, l1);
}

/// Each slot still has one owner after a record returned its slots.
proof fn lemma_gone_owned<B: Backend, K: HostKernel<B>>(
    q0: PathView<B, K>,
    q1: PathView<B, K>,
    f: DeviceTickets<B>,
    o: SlotCountContext<B>,
)
    requires
        first_record_released(q0, q1, f),
        slots_owned(
            o.count_inputs.0,
            q0.free,
            busy_ranges(q0.in_flight, boxes(q0.landed)),
            o.given,
            o.made,
        ),
    ensures
        slots_owned(
            o.count_inputs.0,
            q1.free,
            busy_ranges(q1.in_flight, boxes(q1.landed)),
            o.given,
            o.made,
        ),
{
    let (b0, b1) = (
        busy_ranges(q0.in_flight, boxes(q0.landed)),
        busy_ranges(q1.in_flight, boxes(q1.landed)),
    );
    lemma_busy_with(q0, q1, f);
    lemma_busy_without(q0, q1, f);
    let u = held_ups::<B>(f.uploads@).to_multiset().add(
        f.kept@.map_values(back_at::<B>()).to_multiset(),
    );
    assert(free_ranges(q1.free).to_multiset() == free_ranges(q0.free).to_multiset().add(u)) by {
        reveal(first_record_released);
        lemma_gave_all(f, q0.free, q1.free);
    }
    lemma_shift(
        (free_ranges(q0.free).to_multiset(), free_ranges(q1.free).to_multiset()),
        (b0.to_multiset(), b1.to_multiset()),
        u,
        f.reads@.map_values(back_at::<B>()).to_multiset(),
        flat(q1.in_flight[0].tickets_by_record@, record_slot_ranges::<B>()).to_multiset(),
        flat(q0.in_flight.drop_first(), held_at::<B>()).to_multiset(),
    );
    lemma_joined(free_ranges(q0.free), b0);
    lemma_joined(free_ranges(q1.free), b1);
    lemma_owned_same(o.count_inputs.0, (q0.free, b0), (q1.free, b1), o.given, o.made);
}

/// Each slot still lies on the right host after a record returned its slots.
proof fn lemma_gone_rows<B: Backend, K: HostKernel<B>>(
    q0: PathView<B, K>,
    q1: PathView<B, K>,
    f: DeviceTickets<B>,
    o: SlotCountContext<B>,
)
    requires
        first_record_released(q0, q1, f),
        slots_on_rows(o.count_inputs.0, o.devs, q0.free, q0.in_flight, q0.landed),
    ensures
        slots_on_rows(o.count_inputs.0, o.devs, q1.free, q1.in_flight, q1.landed),
{
    reveal(first_record_released);
    lemma_gave_all(f, q0.free, q1.free);
    reveal(slots_on_rows);
    let (raw, x) = (o.count_inputs.0, |d: int| o.devs[d].view().device.0 as u64);
    assert forall|d: int, j: int|
        0 <= d < q1.free.len() && 0 <= j < q1.free[d].stage@.len() implies on_its_row(
        raw,
        x(d),
        B::slot(&(#[trigger] q1.free[d].stage@[j]).slot).range,
        false,
    ) by {
        let y = q1.free[d].stage@[j];
        if q0.free[d].stage@.contains(y) {
            let i = choose|i: int| 0 <= i < q0.free[d].stage@.len() && q0.free[d].stage@[i] == y;
            assert(on_its_row(raw, x(d), B::slot(&q0.free[d].stage@[i].slot).range, false));
        } else {
            let us = f.uploads@;
            let m = choose|m: int|
                0 <= m < us.len() && (#[trigger] us[m]).0 == d && B::ticket_slot(&us[m].1) == Some(
                    B::slot(&y.slot),
                );
            assert(q0.in_flight[0].tickets_by_record@[0].uploads@[m] == us[m]);
        }
    }
    assert forall|d: int, j: int|
        0 <= d < q1.free.len() && 0 <= j < q1.free[d].reads@.len() implies on_its_row(
        raw,
        x(d),
        B::slot(&(#[trigger] q1.free[d].reads@[j]).slot).range,
        true,
    ) by {
        assert(q1.free[d].reads@ == q0.free[d].reads@);
        assert(on_its_row(raw, x(d), B::slot(&q0.free[d].reads@[j].slot).range, true));
    }
    assert forall|i: int, j: int, m: int|
        0 <= i < q1.in_flight.len() && 0 <= j < q1.in_flight[i].tickets_by_record@.len() && 0 <= m
            < q1.in_flight[i].tickets_by_record@[j].reads@.len() implies ({
        let t = #[trigger] q1.in_flight[i].tickets_by_record@[j].reads@[m];
        on_its_row(raw, x(t.0 as int), B::ticket_slot(&t.1)->Some_0.range, true)
    }) by {
        lemma_same_flying(q0, q1, f, i, j);
        let j0 = if i == 0 {
            j + 1
        } else {
            j
        };
        let t = q0.in_flight[i].tickets_by_record@[j0].reads@[m];
        assert(on_its_row(raw, x(t.0 as int), B::ticket_slot(&t.1)->Some_0.range, true));
    }
    assert forall|i: int, j: int, m: int|
        #![trigger q1.in_flight[i].tickets_by_record@[j].uploads@[m]]
        0 <= i < q1.in_flight.len() && 0 <= j < q1.in_flight[i].tickets_by_record@.len() && 0 <= m
            < q1.in_flight[i].tickets_by_record@[j].uploads@.len() implies on_its_row(
        raw,
        x(q1.in_flight[i].tickets_by_record@[j].uploads@[m].0 as int),
        B::ticket_slot(&q1.in_flight[i].tickets_by_record@[j].uploads@[m].1)->Some_0.range,
        false,
    ) by {
        lemma_same_flying(q0, q1, f, i, j);
        let j0 = if i == 0 {
            j + 1
        } else {
            j
        };
        assert(q0.in_flight[i].tickets_by_record@[j0].uploads@[m]
            == q1.in_flight[i].tickets_by_record@[j].uploads@[m]);
    }
    assert forall|m: int| 0 <= m < q1.landed.len() implies on_its_row(
        raw,
        x((#[trigger] q1.landed[m]).1.dev as int),
        B::slot(&q1.landed[m].1.slot).range,
        true,
    ) by {
        assert(outbox_is_of_ticket(f.reads@[m], q1.landed[m].1));
        let t = q0.in_flight[0].tickets_by_record@[0].reads@[m];
        assert(on_its_row(raw, x(t.0 as int), B::ticket_slot(&t.1)->Some_0.range, true));
    }
}

/// The tickets that are left were there before.
proof fn lemma_same_flying<B: Backend, K: HostKernel<B>>(
    q0: PathView<B, K>,
    q1: PathView<B, K>,
    f: DeviceTickets<B>,
    i: int,
    j: int,
)
    requires
        first_record_released(q0, q1, f),
        0 <= i < q1.in_flight.len() && 0 <= j < q1.in_flight[i].tickets_by_record@.len(),
    ensures
        i == 0 ==> j + 1 < q0.in_flight[0].tickets_by_record@.len()
            && q1.in_flight[0].tickets_by_record@[j] == q0.in_flight[0].tickets_by_record@[j + 1]
            && q1.in_flight[0].last == q0.in_flight[0].last,
        i > 0 ==> q1.in_flight[i] == q0.in_flight[i],
{
    reveal(first_record_released);
    if i > 0 {
        assert(q1.in_flight.drop_first()[i - 1] == q1.in_flight[i] && q0.in_flight.drop_first()[i
            - 1] == q0.in_flight[i]);
    }
}

/// The submissions are still in order, and only the last record of each reads back.
proof fn lemma_gone_order<B: Backend, K: HostKernel<B>>(
    q0: PathView<B, K>,
    q1: PathView<B, K>,
    f: DeviceTickets<B>,
    d: coral_spec::execution::plan_verifier::Deployment,
)
    requires
        first_record_released(q0, q1, f),
        reads_last(d, q0.in_flight) && in_order_back(q0.in_flight, q0.next),
    ensures
        reads_last(d, q1.in_flight) && in_order_back(q1.in_flight, q1.next),
        first_of(q1.in_flight[0]) == first_of(q0.in_flight[0]) + 1,
        f.reads@.len() > 0 ==> q1.in_flight[0].tickets_by_record@.len() == 0 && !is_load_record(
            d,
            q0.in_flight[0].last as int,
        ),
{
    reveal(first_record_released);
    reveal(reads_last);
    reveal(in_order_back);
    assert forall|i: int, j: int|
        0 <= i < q1.in_flight.len() && 0 <= j < q1.in_flight[i].tickets_by_record@.len() && (j + 1
            < q1.in_flight[i].tickets_by_record@.len() || is_load_record(
            d,
            q1.in_flight[i].last as int,
        )) implies (#[trigger] q1.in_flight[i].tickets_by_record@[j]).reads@.len() == 0 by {
        lemma_same_flying(q0, q1, f, i, j);
        if i == 0 {
            assert(q0.in_flight[0].tickets_by_record@[j + 1].reads@.len() == 0);
        } else {
            assert(q0.in_flight[i].tickets_by_record@[j].reads@.len() == 0);
        }
    }
    assert forall|i: int| 1 <= i < q0.in_flight.len() implies #[trigger] q1.in_flight[i]
        == q0.in_flight[i] by {
        assert(q1.in_flight.drop_first()[i - 1] == q1.in_flight[i] && q0.in_flight.drop_first()[i
            - 1] == q0.in_flight[i]);
    }
    assert(q0.in_flight[0].tickets_by_record@[0] == f);
}

/// There are still enough slots.
proof fn lemma_gone_enough<B: Backend, K: HostKernel<B>>(
    q0: PathView<B, K>,
    q1: PathView<B, K>,
    f: DeviceTickets<B>,
    o: SlotCountContext<B>,
)
    requires
        first_record_released(q0, q1, f),
        slots_enough(
            o.count_inputs,
            o.devs,
            q0.free,
            (q0.in_flight, q0.landed),
            (q0.depth, q0.next),
        ),
        reads_last(o.count_inputs.0.den(), q0.in_flight) && in_order_back(q0.in_flight, q0.next),
        o.devs.len() == q0.free.len(),
    ensures
        slots_enough(
            o.count_inputs,
            o.devs,
            q1.free,
            (q1.in_flight, q1.landed),
            (q1.depth, q1.next),
        ),
{
    let (of, devs, dd) = (o.count_inputs, o.devs, o.count_inputs.0.den());
    let load = is_load_record(dd, q0.in_flight[0].last as int);
    lemma_gone_order(q0, q1, f, dd);
    reveal(slots_enough);
    reveal(first_record_released);
    assert forall|d: int, n: int, back: bool| 0 <= d < devs.len() implies flying_slots(
        q0.in_flight[0].tickets_by_record@,
        d,
        n,
        back,
    ) == flying_slots(seq![f], d, n, back) + #[trigger] flying_slots(
        q1.in_flight[0].tickets_by_record@,
        d,
        n,
        back,
    ) by {
        lemma_flying_first(q0.in_flight[0].tickets_by_record@, d, n, back);
    }
    assert forall|d: int, n: int| 0 <= d < devs.len() implies #[trigger] landed_slots(
        q1.landed,
        d,
        n,
    ) == flying_slots(seq![f], d, n, true) && landed_slots(q1.landed, d, n) <= flying_slots(
        q0.in_flight[0].tickets_by_record@,
        d,
        n,
        true,
    ) by {
        lemma_landed_count(f.reads@, q1.landed, d, n);
        lemma_flying_one(f, d, n);
        assert(flying_slots(q1.in_flight[0].tickets_by_record@, d, n, true) >= 0);
    }
    assert forall|d: int, n: int, q: int|
        0 <= d < devs.len() && 0 <= q < of.0.plans@.len() && q
            != of.1 implies #[trigger] enough_for(
        of,
        devs,
        q1.free,
        (q1.in_flight, q1.landed),
        (q1.depth, q1.next),
        (d, n, q),
    ) by {
        assert(enough_for(
            of,
            devs,
            q0.free,
            (q0.in_flight, q0.landed),
            (q0.depth, q0.next),
            (d, n, q),
        ));
        reveal(enough_for);
        lemma_out_first(dd, q0.in_flight, d, n, false);
        lemma_out_first(dd, q0.in_flight, d, n, true);
        lemma_out_first(dd, q1.in_flight, d, n, false);
        lemma_out_first(dd, q1.in_flight, d, n, true);
        lemma_flying_one(f, d, n);
        assert(free_slot_count(q1.free[d], n, false) == free_slot_count(q0.free[d], n, false)
            + f.uploads@.filter(ticket_has_length::<B>(d, n)).len() && q1.free[d].reads@
            == q0.free[d].reads@) by {
            lemma_gave_all(f, q0.free, q1.free);
        }
        assert(free_slot_count(q1.free[d], n, true) == free_slot_count(q0.free[d], n, true)) by {
            lemma_free(q1.free[d], n);
            lemma_free(q0.free[d], n);
        }
        assert(landed_slots(q0.landed, d, n) == 0) by {
            lemma_any_filter(q0.landed, unread_outbox_has_length::<B>(d, n));
            lemma_filter_none(q0.landed, unread_outbox_has_length::<B>(d, n));
        }
        assert(landed_slots(q1.landed, d, n) == flying_slots(seq![f], d, n, true));
        assert(flying_slots(q0.in_flight[0].tickets_by_record@, d, n, false) == flying_slots(
            seq![f],
            d,
            n,
            false,
        ) + flying_slots(q1.in_flight[0].tickets_by_record@, d, n, false));
        assert(flying_slots(q0.in_flight[0].tickets_by_record@, d, n, true) == flying_slots(
            seq![f],
            d,
            n,
            true,
        ) + flying_slots(q1.in_flight[0].tickets_by_record@, d, n, true));
        if load {
            assert(f.reads@.len() == 0);
            lemma_filter_none(f.reads@, ticket_has_length::<B>(d, n));
        }
    }
    if !load && !q0.in_flight[0].light {
        let q = lemma_within_at(
            o.count_inputs,
            devs,
            q0.free,
            (q0.in_flight, q0.landed),
            (q0.depth, q0.next),
            0,
        );
        lemma_within_less(
            of,
            devs,
            q0.in_flight[0].tickets_by_record@,
            q1.in_flight[0].tickets_by_record@,
            q1.landed,
            q,
        );
    }
    // A copy uses no outbox, so none waits to be read after it.

    if q0.in_flight[0].light {
        reveal(holds_none);
        lemma_light_at(of, devs, q0.free, (q0.in_flight, q0.landed), (q0.depth, q0.next), 0);
        assert forall|d: int, n: int, back: bool|
            0 <= d < devs.len() implies #[trigger] flying_slots(
            q1.in_flight[0].tickets_by_record@,
            d,
            n,
            back,
        ) == 0 by {
            assert(flying_slots(q0.in_flight[0].tickets_by_record@, d, n, back) == 0);
        }
        let q = if of.1 == 0 {
            1int
        } else {
            0
        };
        assert(landed_within(of, devs, q1.landed, q)) by {
            reveal(landed_within);
            assert forall|d: int, n: int| 0 <= d < devs.len() implies #[trigger] landed_slots(
                q1.landed,
                d,
                n,
            ) <= max_submission_slots(of, q, devs[d].view().device.0 as u64, n, true) by {
                assert(flying_slots(q0.in_flight[0].tickets_by_record@, d, n, true) == 0);
            }
        }
    }
    assert forall|i: int|
        0 <= i < q1.in_flight.len() && (#[trigger] q1.in_flight[i]).light implies holds_none(
        devs.len() as int,
        q1.in_flight[i].tickets_by_record@,
    ) by {
        if i > 0 {
            lemma_same_later(q0, q1, f, i);
            lemma_light_at(of, devs, q0.free, (q0.in_flight, q0.landed), (q0.depth, q0.next), i);
        }
    }
    assert forall|i: int|
        0 <= i < q1.in_flight.len() && !is_load_record(dd, (#[trigger] q1.in_flight[i]).last as int)
            && !q1.in_flight[i].light implies exists|q: int| #[trigger]
        flying_within(of, devs, q1.in_flight[i].tickets_by_record@, q) by {
        if i > 0 {
            lemma_same_later(q0, q1, f, i);
            let q = lemma_within_at(
                o.count_inputs,
                devs,
                q0.free,
                (q0.in_flight, q0.landed),
                (q0.depth, q0.next),
                i,
            );
        }
    }
}

/// A later submission is unchanged.
proof fn lemma_same_later<B: Backend, K: HostKernel<B>>(
    q0: PathView<B, K>,
    q1: PathView<B, K>,
    f: DeviceTickets<B>,
    i: int,
)
    requires
        first_record_released(q0, q1, f),
        0 < i < q1.in_flight.len(),
    ensures
        q1.in_flight[i] == q0.in_flight[i] && i < q0.in_flight.len(),
{
    reveal(first_record_released);
    assert(q1.in_flight.drop_first()[i - 1] == q1.in_flight[i] && q0.in_flight.drop_first()[i - 1]
        == q0.in_flight[i]);
}

/// Some plan whose token record may take as many slots as submission `i` holds.
pub(super) proof fn lemma_within_at<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
    used: (Seq<InFlightSubmission<B>>, Seq<((nat, int), FinishedReadback<B>)>),
    at: (nat, nat),
    i: int,
) -> (q: int)
    requires
        slots_enough(of, devs, free, used, at),
        0 <= i < used.0.len() && !is_load_record(of.0.den(), used.0[i].last as int)
            && !used.0[i].light,
    ensures
        flying_within(of, devs, used.0[i].tickets_by_record@, q),
{
    reveal(slots_enough);
    assert(!is_load_record(of.0.den(), used.0[i].last as int) && !used.0[i].light);
    choose|q: int| #[trigger] flying_within(of, devs, used.0[i].tickets_by_record@, q)
}

/// Fewer tickets stay within what a submission may take, and so do the outboxes that they held.
proof fn lemma_within_less<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    fs0: Seq<DeviceTickets<B>>,
    fs1: Seq<DeviceTickets<B>>,
    landed: Seq<((nat, int), FinishedReadback<B>)>,
    q: int,
)
    requires
        flying_within(of, devs, fs0, q),
        forall|d: int, n: int, back: bool|
            0 <= d < devs.len() ==> #[trigger] flying_slots(fs1, d, n, back) <= flying_slots(
                fs0,
                d,
                n,
                back,
            ),
        forall|d: int, n: int|
            0 <= d < devs.len() ==> #[trigger] landed_slots(landed, d, n) <= flying_slots(
                fs0,
                d,
                n,
                true,
            ),
    ensures
        flying_within(of, devs, fs1, q) && landed_within(of, devs, landed, q),
{
    reveal(flying_within);
    reveal(landed_within);
    assert forall|d: int, n: int, back: bool| 0 <= d < devs.len() implies #[trigger] flying_slots(
        fs1,
        d,
        n,
        back,
    ) <= max_submission_slots(of, q, devs[d].view().device.0 as u64, n, back) by {
        assert(flying_slots(fs0, d, n, back) <= max_submission_slots(
            of,
            q,
            devs[d].view().device.0 as u64,
            n,
            back,
        ));
    }
    assert forall|d: int, n: int| 0 <= d < devs.len() implies #[trigger] landed_slots(landed, d, n)
        <= max_submission_slots(of, q, devs[d].view().device.0 as u64, n, true) by {
        assert(flying_slots(fs0, d, n, true) <= max_submission_slots(
            of,
            q,
            devs[d].view().device.0 as u64,
            n,
            true,
        ));
    }
}

/// **`counted` still holds after one record of the oldest submission returned its slots.**
pub(super) proof fn lemma_gone<B: Backend, K: HostKernel<B>>(
    q0: PathView<B, K>,
    q1: PathView<B, K>,
    f: DeviceTickets<B>,
    o: SlotCountContext<B>,
)
    requires
        first_record_released(q0, q1, f),
        counted(q0, o) && o.devs.len() == q0.free.len(),
    ensures
        counted(q1, o) && q1.free.len() == q0.free.len(),
        first_of(q1.in_flight[0]) == first_of(q0.in_flight[0]) + 1,
        q1.landed.len() > 0 ==> q1.in_flight[0].tickets_by_record@.len() == 0,
{
    reveal(counted);
    lemma_gone_owned(q0, q1, f, o);
    lemma_gone_rows(q0, q1, f, o);
    lemma_gone_order(q0, q1, f, o.count_inputs.0.den());
    lemma_gone_enough(q0, q1, f, o);
    reveal(first_record_released);
    lemma_gave_all(f, q0.free, q1.free);
}

/// The other submissions' slots still lie on the right hosts when the oldest submission is
/// removed.
proof fn lemma_rows_without<B: Backend>(
    raw: DeploymentData,
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
    out: Seq<InFlightSubmission<B>>,
    landed: Seq<((nat, int), FinishedReadback<B>)>,
)
    requires
        slots_on_rows(raw, devs, free, out, landed) && out.len() > 0,
    ensures
        slots_on_rows(raw, devs, free, out.drop_first(), landed),
{
    reveal(slots_on_rows);
    let (x, rest) = (|d: int| devs[d].view().device.0 as u64, out.drop_first());
    assert forall|i: int, j: int, m: int|
        0 <= i < rest.len() && 0 <= j < rest[i].tickets_by_record@.len() && 0 <= m
            < rest[i].tickets_by_record@[j].reads@.len() implies ({
        let t = #[trigger] rest[i].tickets_by_record@[j].reads@[m];
        on_its_row(raw, x(t.0 as int), B::ticket_slot(&t.1)->Some_0.range, true)
    }) by {
        assert(rest[i] == out[i + 1]);
        let t = out[i + 1].tickets_by_record@[j].reads@[m];
        assert(on_its_row(raw, x(t.0 as int), B::ticket_slot(&t.1)->Some_0.range, true));
    }
    assert forall|i: int, j: int, m: int|
        #![trigger rest[i].tickets_by_record@[j].uploads@[m]]
        0 <= i < rest.len() && 0 <= j < rest[i].tickets_by_record@.len() && 0 <= m
            < rest[i].tickets_by_record@[j].uploads@.len() implies ({
        let t = rest[i].tickets_by_record@[j].uploads@[m];
        on_its_row(raw, x(t.0 as int), B::ticket_slot(&t.1)->Some_0.range, false)
    }) by {
        assert(rest[i] == out[i + 1]);
        assert(out[i + 1].tickets_by_record@[j].uploads@[m]
            == rest[i].tickets_by_record@[j].uploads@[m]);
    }
}

/// **Removing the oldest submission, which has no record left**, gives the clauses of `slots_right`
/// that read no log.
pub(super) proof fn lemma_oldest_gone<B: Backend, K: HostKernel<B>>(
    q0: PathView<B, K>,
    q1: PathView<B, K>,
    o: SlotCountContext<B>,
)
    requires
        counted(q0, o),
        q0.in_flight.len() > 0 && q0.in_flight[0].tickets_by_record@.len() == 0,
        q1 == (PathView { in_flight: q0.in_flight.drop_first(), ..q0 }),
    ensures
        slots_owned(
            o.count_inputs.0,
            q1.free,
            busy_ranges(q1.in_flight, boxes(q1.landed)),
            o.given,
            o.made,
        ) && slots_apart(q1.free),
        slots_on_rows(o.count_inputs.0, o.devs, q1.free, q1.in_flight, q1.landed) && reads_last(
            o.count_inputs.0.den(),
            q1.in_flight,
        ),
        slots_enough(
            o.count_inputs,
            o.devs,
            q1.free,
            (q1.in_flight, q1.landed),
            (q1.depth, q1.next),
        ),
        out_in_order(q1.in_flight, q1.next) && first_waiting(q1.in_flight, q1.next)
            == q0.in_flight[0].last + 1,
{
    reveal(counted);
    let (x, l) = (q0.in_flight[0], boxes(q0.landed));
    let (b0, b1) = (busy_ranges(q0.in_flight, l), busy_ranges(q1.in_flight, l));
    lemma_busy(q0.in_flight, l);
    lemma_busy(q1.in_flight, l);
    lemma_flat_first(q0.in_flight, held_at::<B>());
    assert(flat(x.tickets_by_record@, record_slot_ranges::<B>()) =~= Seq::empty());
    assert(b1 =~= b0);
    lemma_owned_same(o.count_inputs.0, (q0.free, b0), (q1.free, b1), o.given, o.made);
    assert forall|i: int| 0 <= i < q1.in_flight.len() implies #[trigger] q1.in_flight[i]
        == q0.in_flight[i + 1] by {}
    lemma_rows_without(o.count_inputs.0, o.devs, q0.free, q0.in_flight, q0.landed);
    assert(reads_last(o.count_inputs.0.den(), q1.in_flight)) by {
        reveal(reads_last);
        let d = o.count_inputs.0.den();
        assert forall|i: int, j: int|
            0 <= i < q1.in_flight.len() && 0 <= j < q1.in_flight[i].tickets_by_record@.len() && (j
                + 1 < q1.in_flight[i].tickets_by_record@.len() || is_load_record(
                d,
                q1.in_flight[i].last as int,
            )) implies (#[trigger] q1.in_flight[i].tickets_by_record@[j]).reads@.len() == 0 by {
            assert(q1.in_flight[i] == q0.in_flight[i + 1]);
            assert(q0.in_flight[i + 1].tickets_by_record@[j].reads@.len() == 0);
        }
    }
    assert(out_in_order(q1.in_flight, q1.next) && first_waiting(q1.in_flight, q1.next) == x.last
        + 1) by {
        reveal(in_order_back);
        reveal(out_in_order);
        assert forall|i: int| 0 <= i && i + 1 < q1.in_flight.len() implies first_of(
            #[trigger] q1.in_flight[i + 1],
        ) == q1.in_flight[i].last + 1 by {
            assert(first_of(q0.in_flight[(i + 1) + 1]) == q0.in_flight[i + 1].last + 1);
        }
        if q1.in_flight.len() > 0 {
            assert(q1.in_flight.last() == q0.in_flight.last());
            assert(first_of(q0.in_flight[1int]) == q0.in_flight[0].last + 1);
        }
    }
    lemma_oldest_enough(q0, q1, o);
}

/// There are still enough slots without it.
proof fn lemma_oldest_enough<B: Backend, K: HostKernel<B>>(
    q0: PathView<B, K>,
    q1: PathView<B, K>,
    o: SlotCountContext<B>,
)
    requires
        slots_enough(
            o.count_inputs,
            o.devs,
            q0.free,
            (q0.in_flight, q0.landed),
            (q0.depth, q0.next),
        ),
        q0.in_flight.len() > 0 && q0.in_flight[0].tickets_by_record@.len() == 0,
        q1 == (PathView { in_flight: q0.in_flight.drop_first(), ..q0 }),
    ensures
        slots_enough(
            o.count_inputs,
            o.devs,
            q1.free,
            (q1.in_flight, q1.landed),
            (q1.depth, q1.next),
        ),
{
    let (of, devs, dd) = (o.count_inputs, o.devs, o.count_inputs.0.den());
    reveal(slots_enough);
    assert forall|d: int, n: int, q: int|
        0 <= d < devs.len() && 0 <= q < of.0.plans@.len() && q
            != of.1 implies #[trigger] enough_for(
        of,
        devs,
        q1.free,
        (q1.in_flight, q1.landed),
        (q1.depth, q1.next),
        (d, n, q),
    ) by {
        assert(enough_for(
            of,
            devs,
            q0.free,
            (q0.in_flight, q0.landed),
            (q0.depth, q0.next),
            (d, n, q),
        ));
        reveal(enough_for);
        lemma_out_first(dd, q0.in_flight, d, n, false);
        lemma_out_first(dd, q0.in_flight, d, n, true);
        reveal_with_fuel(flying_slots, 1);
    }
    assert forall|i: int|
        0 <= i < q1.in_flight.len() && (#[trigger] q1.in_flight[i]).light implies holds_none(
        devs.len() as int,
        q1.in_flight[i].tickets_by_record@,
    ) by {
        assert(q1.in_flight[i] == q0.in_flight[i + 1]);
        lemma_light_at(of, devs, q0.free, (q0.in_flight, q0.landed), (q0.depth, q0.next), i + 1);
    }
    assert forall|i: int|
        0 <= i < q1.in_flight.len() && !is_load_record(dd, (#[trigger] q1.in_flight[i]).last as int)
            && !q1.in_flight[i].light implies exists|q: int| #[trigger]
        flying_within(of, devs, q1.in_flight[i].tickets_by_record@, q) by {
        assert(q1.in_flight[i] == q0.in_flight[i + 1]);
        assert(!q0.in_flight[i + 1].light);
        let q = lemma_within_at(
            of,
            devs,
            q0.free,
            (q0.in_flight, q0.landed),
            (q0.depth, q0.next),
            i + 1,
        );
    }
}

} // verus!
