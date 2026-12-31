//! The frame that a record is lent when it is made ready, and that it stays the frame of what was
//! made ready.
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::event_work::SideIndices;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::EventWork;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::work_list::holds_unsliced_events;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{InvocationFrame, frame_args};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host_sources::LiveHostSlice;
#[cfg(verus_keep_ghost)]
use crate::session::homes::AllocationRange;
#[cfg(verus_keep_ghost)]
use crate::session::homes::fixed::bases_in_order;
#[cfg(verus_keep_ghost)]
use crate::session::homes::opened::{framed, names_grew};
#[cfg(verus_keep_ghost)]
use crate::session::homes::slots::{alone_first, args_with_slots};
#[cfg(verus_keep_ghost)]
use crate::session::path::frozen::{
    captured_places_on_gpus, lemma_always_whole, lemma_spare_back, slotted,
};
#[cfg(verus_keep_ghost)]
use crate::session::path::groups::*;
#[cfg(verus_keep_ghost)]
use crate::session::path::host_cache_slot_changes::{
    host_cache_slots_prepared, host_cache_table_right, lemma_rows_kept, no_host_cache_slot,
};
#[cfg(verus_keep_ghost)]
use crate::session::path::host_cache_slot_steps::{
    lemma_copy_made, lemma_plain_made, lemma_takes_mapped, lemma_took_free, lemma_took_good,
};
#[cfg(verus_keep_ghost)]
use crate::session::path::host_cache_slot_table::table_right;
#[cfg(verus_keep_ghost)]
use crate::session::path::prepare::{list_goes, plan_ready, slices_sent};
#[cfg(verus_keep_ghost)]
use crate::session::path::slots::in_flight_tickets::path_slots_valid;
#[cfg(verus_keep_ghost)]
use crate::session::path::take::{SlotTake, take_right, takes_right, took_listed};
#[cfg(verus_keep_ghost)]
use crate::session::path::take::host_cache_slots::took_named_slots;
#[cfg(verus_keep_ghost)]
use super::{
    GhostInvocationRequest, PreparedInvocation, ask_right, frame_gives, frame_lent, made_ready,
    names_give, names_moved, record_ready, slots_give, works_give,
};
#[cfg(verus_keep_ghost)]
use super::hands::{lemma_frame_fits_at, lemma_frame_given, lemma_slots_frame};
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_runner::runner::record::TransferSlots;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_runtime_plugin::plugin::host_sources::HostAddresses;
use coral_spec::execution::plan_verifier::Deployment;
use crate::session::homes::opened::SessionAllocations;
use crate::session::path::PathFault;
use crate::session::path::host_cache_slot_changes::{check_copy_counts, check_items};
use crate::session::path::host_cache_slot_table::{HostCacheSlotRefusal, HostCacheSlots};
use crate::session::path::prepare::{record_frame, build_work_list, replays};
use crate::session::path::take::take_slots;
use crate::session::path::take::host_cache_slots::take_host_cache_slots;
use crate::session::path::view::PathView;
use super::{Made, PlanParts, InvocationRequest, WorkListSources};
use vstd::prelude::*;

verus! {

/// **The three steps before the runner**: the frame, the slots and the work list, over the fields
/// that they write. `from`: the plans, the host kernel with the session's units, and the rows.
/// `slots`: the free ones, and those that the record takes.
pub(super) fn make_ready<'x, B: Backend, K: HostKernel<B>>(
    from: WorkListSources<'x, '_, B, K>,
    plan: PlanParts<'_, K::Unit>,
    a: &InvocationRequest<'x>,
    homes: &mut SessionAllocations,
    names: &mut HostAddresses,
    slots: (&mut Vec<TransferSlots<B>>, &mut Vec<TransferSlots<B>>, &mut Vec<HostCacheSlots>),
    p: Ghost<(PathView<B, K>, Deployment)>,
) -> (r: Result<Made<'x>, PathFault>)
    requires
        path_state(p@.0, p@.1) && ask_right(p@.0, p@.1, a.asked()),
        a.plan < p@.0.opened.1.raw.plans@.len(),
        *plan.0 == p@.0.opened.0.spec_plans()[a.plan as int] && *plan.1
            == p@.0.replays[a.plan as int],
        plan_ready(
            p@.0.opened.1.raw,
            p@.0.opened.0,
            (p@.0.sides.devices(), p@.0.host.1, p@.0.side_indices),
            p@.0.homes,
            a.plan as int,
            *plan.2,
        ),
        captured_places_on_gpus(
            p@.0.opened.1.raw,
            a.plan as int,
            p@.0.homes.at_open(),
            p@.0.homes.allocation_ranges_of_plans()@[a.plan as int],
            plan.1.places@,
        ),
        p@.0.opened.1.raw == *from.0 && p@.0.host == (*from.1.0, from.1.1@) && p@.0.side_indices
            == *from.2,
        p@.0.homes == *old(homes) && p@.0.names == *old(names) && p@.0.free == old(slots.0)@
            && host_cache_table_right(old(slots.2)@, p@.0),
    ensures
        names_moved(*from.0, (*old(homes), *old(names)), (*final(homes), *final(names))),
        final(slots.0)@.len() == old(slots.0)@.len(),
        r matches Err(e) ==> !(e is Submit),
        r matches Ok(y) ==> record_ready(
            p@.0,
            p@.1,
            a.asked(),
            (*final(homes), *final(names)),
            (final(slots.0)@, final(slots.1)@),
            (y.0, y.1@),
            y.3@,
        ) && list_goes(p@.0, a.plan as int, (y.0, y.1@), y.2) && holds_unsliced_events(
            y.1,
            slices_sent(*plan.1, y.2),
        ),
        r matches Ok(y) ==> frame_lent(
            *from.0,
            a.plan as int,
            *final(homes),
            plan.2.takes@,
            y.0,
            y.3@,
        ),
        r is Ok && final(slots.2)@.len() > 0 ==> table_right::<B>(final(slots.2)@, final(slots.0)@),
        r matches Ok(y) ==> host_cache_slots_prepared::<B>(
            plan.0.spec_plan_invocation_kind() is Copies,
            (plan.2.takes@, *from.2, a.named_slots@),
            (old(slots.2)@, final(slots.2)@),
            final(slots.1)@,
            y.1@,
            y.3@.slot_homes,
        ),
{
    let d = from.0;
    let (free, took, table) = slots;
    let copies = matches!(plan.0.plan_invocation_kind(), InvocationKind::Copies);
    proof {
        lemma_state(p@.0, p@.1);
        lemma_state_lists(p@.0, p@.1, a.plan as int);
        reveal(plan_ready);
    }
    let framed = record_frame(homes, names, d, a);
    proof {
        reveal(names_moved);
        assert(homes.fits(*d) && homes.at_open() == p@.0.homes.at_open()
            && homes.allocation_ranges_of_plans() == p@.0.homes.allocation_ranges_of_plans()) by {
            reveal(names_give);
            reveal(names_grew);
        }
    }
    let (frame, named) = match framed {
        Ok(x) => x,
        Err(e) => return Err(PathFault::Frame(e)),
    };
    let ghost f0 = frame;
    proof {
        lemma_frame_given(*d, a.asked(), (p@.0.homes, p@.0.names), (*homes, *names), frame, named@);
    }
    let takes = plan.2.takes.as_slice();
    proof {
        homes.lemma_fits(*d, a.plan as int);
    }
    let ghost table0 = table@;
    proof {
        reveal(host_cache_table_right);
        reveal(ask_right);
    }
    let (frame, at) = if copies {
        if table.is_empty() {
            return Err(PathFault::HostCacheSlot { at: 0, why: HostCacheSlotRefusal::TableLost });
        }
        match take_host_cache_slots::<B, K>(
            free,
            took,
            (takes, from.2, a.named_slots),
            frame,
            table,
            Ghost((p@.0, p@.1, *homes, a.asked())),
        ) {
            Ok(x) => x,
            Err((at, why)) => return Err(PathFault::HostCacheSlot { at, why }),
        }
    } else {
        take_slots::<B, K>(free, took, takes, from.2, frame, Ghost((p@.0, p@.1, *homes, a.asked())))
    };
    proof {
        let (q, h) = (p@.0, (*homes, *names));
        assert(path_state(q, p@.1) && frame_gives(
            q.opened.1.raw,
            a.asked(),
            (q.homes, q.names),
            h,
            f0,
            named@,
        ));
        assert(slots_give(
            (q.opened.1.raw, a.plan as int),
            q.sides.devices(),
            h.0,
            (q.free, free@),
            took@,
            (f0, frame),
            at@,
        ));
        lemma_frame_fits_at(q, p@.1, a.asked(), h, (f0, frame), named@, ((free@, took@), at@));
        lemma_slots_frame(
            (q.opened.1.raw, a.plan as int),
            q.sides.devices(),
            h.0,
            ((q.free, free@), took@),
            (f0, frame),
            at@,
        );
    }
    proof {
        lemma_frame_in_order(
            (*d, a.asked()),
            (p@.0.homes, p@.0.names),
            (*homes, *names),
            f0,
            named@,
        );
        lemma_frame_lent(
            *d,
            a.plan as int,
            *homes,
            (takes@, *from.2),
            (f0, frame),
            PreparedInvocation { framed: f0, named: named@, slot_homes: at@ },
        );
    }
    proof {
        lemma_goes_whole(
            (*d, a.asked()),
            (p@.0.homes, p@.0.names),
            (*homes, *names),
            plan.1.places@,
            (f0, frame),
            (named@, at@),
            (p@.0.sides.devices(), (p@.0.free, free@), took@),
        );
    }
    let whole = replays(plan.1, Ghost(frame));
    if !whole && !plan.1.loose {
        return Err(PathFault::LooseCollective { plan: a.plan });
    }
    let Some(works) = build_work_list(from, plan, a, named.as_slice(), &frame, whole, p) else {
        return Err(PathFault::WorkListRefused);
    };
    if copies {
        let ghost whole_at = slices_sent(*plan.1, whole);
        proof {
            reveal(took_named_slots);
            lemma_takes_mapped(
                (*d, a.plan as int),
                (homes.at_open(), homes.of_plan(a.plan as int)),
                (takes@, *from.2, a.named_slots@),
                (table0, table@),
                at@,
            );
        }
        if let Err((at, why)) = check_items(
            &works,
            (takes, from.2, a.named_slots),
            table.as_slice(),
            Ghost(whole_at),
        ) {
            return Err(PathFault::HostCacheSlot { at, why });
        }
        if !check_copy_counts::<B>(&works, took.as_slice(), Ghost(whole_at)) {
            return Err(
                PathFault::HostCacheSlot {
                    at: a.named_slots.len(),
                    why: HostCacheSlotRefusal::Count,
                },
            );
        }
    }
    proof {
        let t = (takes@, *from.2, a.named_slots@);
        lemma_took_free(
            (*d, a.plan as int),
            p@.0.sides.devices(),
            *homes,
            (p@.0.free, free@),
            took@,
            (f0, frame),
            at@,
        );
        assert(path_slots_valid(p@.0)) by {
            reveal(path_state);
        }
        lemma_took_good(p@.0, took@);
        assert(free@.len() == free.len());
        if copies {
            lemma_copy_made(p@.0, t, (table0, table@), took@, works@, at@);
        } else {
            assert(no_host_cache_slot(works@)) by {
                reveal(works_give);
            }
            assert forall|e: int| 0 <= e < took@.len() implies (#[trigger] took@[e]).kept@.len()
                == 0 by {
                let _ = free@[e];
            }
            lemma_plain_made::<B>(t, table0, took@, works@, at@);
            if table@.len() > 0 {
                lemma_rows_kept::<B>(table@, p@.0.free, free@);
            }
        }
    }
    let ghost y = PreparedInvocation { framed: f0, named: named@, slot_homes: at@ };
    proof {
        reveal(record_ready);
    }
    Ok((frame, works, whole, Ghost(y)))
}

/// The final frame of a record keeps the places at which its plan was captured. `n`: the given
/// names, and the buffers that the slots stand for; `s`: the handles, the free slots before and
/// after, and those taken.
pub(super) proof fn lemma_goes_whole<B: Backend>(
    x: (DeploymentData, GhostInvocationRequest),
    h0: (SessionAllocations, HostAddresses),
    h: (SessionAllocations, HostAddresses),
    places: Seq<(u64, u64, u64)>,
    frames: (InvocationFrame, InvocationFrame),
    n: (Seq<(u64, LiveHostSlice)>, Seq<(int, AllocationRange)>),
    s: (Seq<B>, (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>), Seq<TransferSlots<B>>),
)
    requires
        h.0.fits(x.0) && 0 <= x.1.plan < x.0.plans@.len() && h.0.at_open() == h0.0.at_open()
            && h.0.allocation_ranges_of_plans() == h0.0.allocation_ranges_of_plans(),
        captured_places_on_gpus(
            x.0,
            x.1.plan,
            h0.0.at_open(),
            h0.0.allocation_ranges_of_plans()@[x.1.plan],
            places,
        ),
        frame_gives(x.0, x.1, h0, h, frames.0, n.0) && slots_give(
            (x.0, x.1.plan),
            s.0,
            h.0,
            s.1,
            s.2,
            frames,
            n.1,
        ),
    ensures
        places_kept(places, frames.1.bases@),
{
    h.0.lemma_fits(x.0, x.1.plan);
    reveal(frame_gives);
    reveal(framed);
    reveal(slots_give);
    assert forall|i: int| 0 <= i < n.1.len() implies 0 <= (#[trigger] n.1[i]).0 by {
        assert(alone_first(x.0.plans@[x.1.plan].frame, n.1[i].0));
        reveal(alone_first);
    }
    lemma_always_whole(x.0, x.1.plan, h.0, places, frames, n.1);
}

/// The two clauses of `frame_lent`.
pub(super) proof fn lemma_lent_parts(
    d: DeploymentData,
    p: int,
    homes: SessionAllocations,
    takes: Seq<SlotTake>,
    frame: InvocationFrame,
    y: PreparedInvocation,
)
    requires
        frame_lent(d, p, homes, takes, frame, y),
    ensures
        0 <= p < d.plans@.len() && homes.lent(d, p, frame, slotted(y.slot_homes)) && took_listed(
            takes,
            y.slot_homes,
        ),
        forall|i: int|
            0 <= i < takes.len() ==> (#[trigger] takes[i]).buffer
                < d.plans@[p].frame.buffers@.len(),
{
    reveal(frame_lent);
}

/// The homes give the frame in the order of the buffers.
pub(super) proof fn lemma_frame_in_order(
    x: (DeploymentData, GhostInvocationRequest),
    h0: (SessionAllocations, HostAddresses),
    h: (SessionAllocations, HostAddresses),
    frame: InvocationFrame,
    named: Seq<(u64, LiveHostSlice)>,
)
    requires
        frame_gives(x.0, x.1, h0, h, frame, named),
    ensures
        bases_in_order(x.0.plans@[x.1.plan].frame, frame),
{
    reveal(frame_gives);
    reveal(framed);
}

/// `frame_lent` holds once the slots are taken.
pub(super) proof fn lemma_frame_lent(
    d: DeploymentData,
    p: int,
    homes: SessionAllocations,
    t: (Seq<SlotTake>, SideIndices),
    frames: (InvocationFrame, InvocationFrame),
    y: PreparedInvocation,
)
    requires
        0 <= p < d.plans@.len() && homes.lent(d, p, frames.0, ISet::empty()) && took_listed(
            t.0,
            y.slot_homes,
        ),
        takes_right((d, p), homes.at_open(), homes.of_plan(p), t.1, t.0),
        bases_in_order(d.plans@[p].frame, frames.0) && bases_in_order(d.plans@[p].frame, frames.1),
        frame_args(frames.1) == args_with_slots(frame_args(frames.0), y.slot_homes),
    ensures
        frame_lent(d, p, homes, t.0, frames.1, y),
{
    reveal(frame_lent);
    reveal(took_listed);
    homes.lemma_lent(d, p);
    assert forall|i: int| 0 <= i < t.0.len() implies (#[trigger] t.0[i]).buffer
        < d.plans@[p].frame.buffers@.len() by {
        reveal(takes_right);
        reveal(take_right);
        reveal(alone_first);
        assert(take_right((d, p), homes.at_open(), homes.of_plan(p), t.1, t.0[i]));
    }
    lemma_spare_back(d.plans@[p].frame, homes.stays(p), frames.0, frames.1, y.slot_homes);
}

/// The homes still fit the plans just before the runner.
pub(super) proof fn lemma_ready_homes<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p: PathView<B, K>,
    r: (
        Deployment,
        GhostInvocationRequest,
        Seq<TransferSlots<B>>,
        InvocationFrame,
        Seq<EventWork>,
        PreparedInvocation,
    ),
)
    requires
        made_ready(p0, p, Some(r)),
    ensures
        p.homes.fits(p0.opened.1.raw),
{
    reveal(made_ready);
    reveal(record_ready);
    reveal(names_give);
}

/// **Returning a lent frame changes nothing that a proof reads**: the record is just as ready
/// afterwards.
pub(super) proof fn lemma_ready_but_spare<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    ps: (PathView<B, K>, PathView<B, K>),
    r: (
        Deployment,
        GhostInvocationRequest,
        Seq<TransferSlots<B>>,
        InvocationFrame,
        Seq<EventWork>,
        PreparedInvocation,
    ),
)
    requires
        made_ready(p0, ps.0, Some(r)),
        ps.1 == (PathView { homes: ps.1.homes, ..ps.0 }),
        ps.1.homes.but_spare(&ps.0.homes) && ps.1.homes.fits(p0.opened.1.raw),
    ensures
        made_ready(p0, ps.1, Some(r)),
{
    let (raw, h0) = (p0.opened.1.raw, (p0.homes, p0.names));
    let (a, b) = ((ps.0.homes, ps.0.names), (ps.1.homes, ps.1.names));
    b.0.lemma_but_spare(&a.0, b.1);
    assert(b.0.of_plan(r.1.plan) == a.0.of_plan(r.1.plan));
    reveal(made_ready);
    reveal(record_ready);
    assert(names_give(raw, r.1.is_load, h0, b)) by {
        reveal(names_give);
        reveal(names_grew);
    }
    assert(names_moved(raw, h0, b)) by {
        reveal(names_moved);
    }
    assert(frame_gives(raw, r.1, h0, b, r.5.framed, r.5.named)) by {
        reveal(frame_gives);
        reveal(framed);
    }
    assert(slots_give(
        (raw, r.1.plan),
        p0.sides.devices(),
        b.0,
        (p0.free, ps.0.free),
        r.2,
        (r.5.framed, r.3),
        r.5.slot_homes,
    )) by {
        reveal(slots_give);
    }
}

} // verus!
