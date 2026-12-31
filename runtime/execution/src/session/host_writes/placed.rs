//! **Every host buffer that a plan never writes has the home of a source**: the check at startup
//! ([`check_sources_placed`]), and what a run gets from it (`lemma_sources_placed`).
//!
//! `check_sources_unwritten` says that no written buffer has its home in an inbox or a weight. This
//! is the other direction. A host buffer that no event of its plan writes has its home in a range
//! marked an inbox or, in the load plan alone, a weight, whether the weight is copied whole or cut
//! by a host unit for several devices. There is one exception: a buffer that a driver copy of its
//! plan reads, a slot that a copy of an earlier record filled (`kept_source`, which
//! `host_buffers_have_one_use` gives). A host buffer without such a home that is not written and
//! that no copy reads is refused by name, even if no event names it: no plan lists such a buffer.
//! The check reads the mark, not what the buffer holds. That a weight is marked a weight and not an
//! inbox is up to the code that makes the homes.
//!
//! No copy may name a buffer whose home is an inbox or a weight (`copies`), so a kept source lies
//! in memory made at startup (`lemma_kept_not_source`).
//!
//! In a run, a home with either mark has a name at or above `start` in every record whose plan uses
//! it (`marked_ranges`). From this the run has `sources_placed`, which `rules/host_homes.rs` uses.
pub mod copies;
pub mod marks;

use self::copies::{check_copies_placed, check_read_by_copy};
use crate::session::homes::{AllocationRangeKind, AllocationRange};
use coral_collections::ragged::Ragged;
use coral_plan_ir::data::{ContractData, DeploymentData, DeviceKindData, EventData, PlanData};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    self::copies::{copied_homed, copy_touches},
    super::{buffer_written, range_is_no_source, SessionPlaces},
    crate::session::args_given::home_at,
    crate::session::homes::is_source,
    crate::session::homes::opened::host_row,
    crate::session::kept_args::memory_of,
    crate::session::rules::host_homes::{buffer_allocation, slot_or_outbox, sources_placed},
    coral_plan_ir::data::{cells_den, views_den, FrameData, ViewData},
    coral_plan_devices::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract},
    coral_plan_ir::facts::lemma_event_den,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::memory::BufferId,
    coral_spec::execution::run::host_static::{
        copies_fit, copies_only, driver_copy, host_buffer_one_use, host_buffer_users,
        host_buffer_written, host_buffers_have_one_use, kept_source, names_host_buffer,
        ReadbackBuffer,
    },
    coral_spec::execution::run::{event_writes_buffer, Run},
};

verus! {

// ---------------------------------------------------------------- The check at open
/// **An unwritten host buffer without a source's home**: no event of plan `plan` writes buffer
/// `buffer`, no driver copy of the plan reads it, and its home is not marked an inbox nor, in the
/// load plan, a weight. Or the reverse: a driver copy names the buffer, and its home is marked one
/// of the two. It is also the answer if the buffer names no allocation of its plan, or its
/// allocation names no device of the table.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SourceUnplaced {
    /// The index of the plan.
    pub plan: usize,
    /// The index of the buffer.
    pub buffer: usize,
}

/// Home `h` is marked an inbox or, for the load plan (`load`), a weight.
// verus-lint: allow(no-new-open-spec): two comparisons of a mark
pub open spec fn marked_source(h: AllocationRange, load: bool) -> bool {
    is_source(h) && (h.kind is Weight ==> load)
}

/// Plan `q` is the load plan `load`, if there is one.
// verus-lint: allow(no-new-open-spec): one comparison with an optional index
pub open spec fn is_load(load: Option<usize>, q: int) -> bool {
    load matches Some(l) && l == q
}

/// Buffer `b` of plan `q` is on a GPU, or an event of the plan writes it, or a driver copy of the
/// plan touches it, or its home is marked a source.
#[verifier::opaque]
pub open spec fn source_or_written(
    x: DeploymentData,
    ats: Ragged<usize>,
    hs: Seq<AllocationRange>,
    load: Option<usize>,
    q: int,
    b: int,
) -> bool {
    let f = x.plans@[q].frame;
    let a = f.buffers@[b].alloc as int;
    &&& a < f.allocs@.len() && f.allocs@[a].device < x.devices@.len()
    &&& host_row(x, f.allocs@[a].device) ==> buffer_written(x.den(), q as nat, BufferId(b as nat))
        || copy_touches(x.den(), q as nat, BufferId(b as nat)) || (q < ats@.len() && a
        < ats@[q].len() && ats@[q][a] < hs.len() && marked_source(
        hs[ats@[q][a] as int],
        is_load(load, q),
    ))
}

/// **Every host buffer of every plan is written by its plan, touched by a driver copy of it, or has
/// a source's home** in `hs`, and no buffer that a copy touches has a source's home. `load` is the
/// load plan, if there is one.
#[verifier::opaque]
pub open spec fn unwritten_placed(
    x: DeploymentData,
    ats: Ragged<usize>,
    hs: Seq<AllocationRange>,
    load: Option<usize>,
) -> bool {
    &&& copied_homed(x, ats, hs)
    &&& forall|q: int, b: int|
        0 <= q < x.plans@.len() && 0 <= b < x.plans@[q].frame.buffers@.len()
            ==> #[trigger] source_or_written(x, ats, hs, load, q, b)
}

/// If a write unit of the data names buffer `b`, the event writes `b`.
proof fn lemma_unit_writes(e: EventData, i: int, k: int)
    requires
        0 <= i < e.writes@.len(),
        0 <= k < e.writes@[i].write_units@.len(),
    ensures
        event_writes_buffer(e.den(), BufferId(e.writes@[i].write_units@[k].buffer.0 as nat)),
{
    let v = e.writes@[i];
    lemma_event_den(e);
    assert(views_den(e.writes@)[i] == v.den());
    reveal(ViewData::den);
    assert(v.den().write_units == cells_den(v.write_units@));
    assert(cells_den(v.write_units@)[k] == v.write_units@[k].den());
    reveal(event_writes_buffer);
    assert(cells_in(e.den().writes[i].write_units, BufferId(v.write_units@[k].buffer.0 as nat)));
}

/// Whether event `e` writes buffer `b`. A `false` proves nothing.
fn check_event_writes_buffer(e: &EventData, b: u64) -> (r: bool)
    ensures
        r ==> event_writes_buffer(e.den(), BufferId(b as nat)),
{
    let mut i: usize = 0;
    while i < e.writes.len()
        decreases e.writes@.len() - i,
    {
        let v = &e.writes[i];
        let mut k: usize = 0;
        while k < v.write_units.len()
            invariant
                i < e.writes@.len(),
                *v == e.writes@[i as int],
            decreases v.write_units@.len() - k,
        {
            if v.write_units[k].buffer.0 == b {
                proof {
                    lemma_unit_writes(*e, i as int, k as int);
                }
                return true;
            }
            k += 1;
        }
        i += 1;
    }
    false
}

/// An event of `c` that writes buffer `b`, if one is found.
fn find_event_writing_buffer(c: &ContractData, b: u64) -> (r: Option<usize>)
    ensures
        r matches Some(j) ==> j < c.events@.len() && event_writes_buffer(
            c.events@[j as int].den(),
            BufferId(b as nat),
        ),
{
    let mut j: usize = 0;
    while j < c.events.len()
        decreases c.events@.len() - j,
    {
        if check_event_writes_buffer(&c.events[j], b) {
            return Some(j);
        }
        j += 1;
    }
    None
}

/// Whether an event of plan `q` writes buffer `b`. A `false` proves nothing.
fn check_buffer_written(d: &DeploymentData, q: usize, b: u64) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> buffer_written(d.den(), q as nat, BufferId(b as nat)),
{
    let p: &PlanData = &d.plans[q];
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            q < d.plans@.len(),
            *p == d.plans@[q as int],
        decreases p.units@.len() - u,
    {
        let c = p.units[u].contract.0;
        if c < d.contracts.len() as u64 {
            if let Some(j) = find_event_writing_buffer(&d.contracts[c as usize], b) {
                proof {
                    lemma_unit_contract(*d, q as int, u as int);
                    lemma_contract_den(d.contracts@[c as int]);
                    lemma_plan_den(*p);
                    assert(d.den().plans[q as int] == p.den());
                    reveal(buffer_written);
                    assert(plan_event(d.den(), q as nat, u as int, j as int) && event_writes_buffer(
                        contract_of(d.den(), q as nat, u as int).events[j as int],
                        BufferId(b as nat),
                    ));
                }
                return true;
            }
        }
        u += 1;
    }
    false
}

/// Whether the home of allocation `a` of plan `q` is marked a source.
fn check_marked_source(
    ats: &Ragged<usize>,
    hs: &[AllocationRange],
    q: usize,
    a: usize,
    load: bool,
) -> (r: bool)
    ensures
        r ==> q < ats@.len() && a < ats@[q as int].len() && ats@[q as int][a as int] < hs@.len()
            && marked_source(hs@[ats@[q as int][a as int] as int], load),
{
    if q >= ats.rows() || a >= ats.row(q).len() || ats.row(q)[a] >= hs.len() {
        return false;
    }
    match hs[ats.row(q)[a]].kind {
        AllocationRangeKind::Inbox => true,
        AllocationRangeKind::Weight => load,
        _ => false,
    }
}

/// **The check at startup: every host buffer that its plan never writes has its home in an inbox
/// or, in the load plan `load`, in a weight, or a driver copy of its plan reads it; and no copy
/// names a buffer whose home is either** (`unwritten_placed`). If `load` is `None`, the deployment
/// has no load plan, so no plan may use a weight. `ats[q]` has the home in `hs` of each allocation
/// of plan `q`; `hs` has the mark of each home. The events are searched only for a host buffer
/// without such a home. A refusal names the plan and the buffer.
pub fn check_sources_placed(
    d: &DeploymentData,
    ats: &Ragged<usize>,
    hs: &[AllocationRange],
    load: Option<usize>,
) -> (r: Result<(), SourceUnplaced>)
    ensures
        r is Ok ==> unwritten_placed(*d, *ats, hs@, load),
{
    if let Err((plan, buffer)) = check_copies_placed(d, ats, hs) {
        return Err(SourceUnplaced { plan, buffer });
    }
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|q2: int, b: int|
                0 <= q2 < q && 0 <= b < d.plans@[q2].frame.buffers@.len()
                    ==> #[trigger] source_or_written(*d, *ats, hs@, load, q2, b),
        decreases d.plans@.len() - q,
    {
        let f = &d.plans[q].frame;
        let mut b: usize = 0;
        while b < f.buffers.len()
            invariant
                q < d.plans@.len(),
                *f == d.plans@[q as int].frame,
                b <= f.buffers@.len(),
                forall|q2: int, b2: int|
                    0 <= q2 < q && 0 <= b2 < d.plans@[q2].frame.buffers@.len()
                        ==> #[trigger] source_or_written(*d, *ats, hs@, load, q2, b2),
                forall|b2: int|
                    0 <= b2 < b ==> #[trigger] source_or_written(*d, *ats, hs@, load, q as int, b2),
            decreases f.buffers@.len() - b,
        {
            let a = f.buffers[b].alloc;
            if a >= f.allocs.len() as u64 {
                return Err(SourceUnplaced { plan: q, buffer: b });
            }
            let on = f.allocs[a as usize].device;
            if on >= d.devices.len() as u64 {
                return Err(SourceUnplaced { plan: q, buffer: b });
            }
            let host = matches!(d.devices[on as usize].kind, DeviceKindData::Host);
            let loads = matches!(load, Some(l) if l == q);
            if host && !check_marked_source(ats, hs, q, a as usize, loads) && !check_buffer_written(
                d,
                q,
                b as u64,
            ) && !check_read_by_copy(d, q, b as u64) {
                return Err(SourceUnplaced { plan: q, buffer: b });
            }
            assert(source_or_written(*d, *ats, hs@, load, q as int, b as int)) by {
                reveal(source_or_written);
            }
            b += 1;
        }
        q += 1;
    }
    proof {
        reveal(unwritten_placed);
    }
    Ok(())
}

// ---------------------------------------------------------------- What a run gets
/// **What a mark means for one record** with the homes `hs`, whose plan has its allocations in the
/// homes `at`: a home that was marked a source at startup (`made`) has a name at or above `start`.
#[verifier::opaque]
pub open spec fn record_marked(
    made: Seq<AllocationRange>,
    start: int,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
) -> bool {
    forall|a: int|
        0 <= a < at.len() && (#[trigger] at[a]) < made.len() ==> at[a] < hs.len() && (is_source(
            made[at[a] as int],
        ) ==> start <= hs[at[a] as int].first)
}

/// **What a mark means in a run**: `record_marked` for every record and the homes that its own plan
/// uses. The session shows it as it makes the homes of each record (`marks::lemma_marked_grow`).
#[verifier::opaque]
pub open spec fn marked_ranges(r: Run, p: SessionPlaces, made: Seq<AllocationRange>) -> bool {
    forall|k: int|
        0 <= k < r.invocations.len() ==> record_marked(
            made,
            p.start,
            #[trigger] (p.invocation_homes)(k),
            (p.allocation_homes)(r.invocations[k].plan as int),
        )
}

/// A host buffer that an event of the plan writes is in a slot or an outbox, since only host code
/// and driver copies name it.
proof fn lemma_written_is_slot(d: Deployment, q: nat, b: BufferId)
    requires
        host_buffers_have_one_use(d),
        q < d.plans.len(),
        buffer_written(d, q, b),
        d.plans[q as int].frame.buffers.contains_key(b),
        is_host(d.devices, buffer_device(d.plans[q as int].frame, b)),
    ensures
        slot_or_outbox(d, q, b),
{
    reveal(buffer_written);
    let (u, j) = choose|u: int, j: int|
        plan_event(d, q, u, j) && #[trigger] event_writes_buffer(contract_of(d, q, u).events[j], b);
    let e = contract_of(d, q, u).events[j];
    assert(event_touches(e, b)) by {
        reveal(event_writes_buffer);
        let k = choose|k: int|
            0 <= k < e.writes.len() && cells_in(#[trigger] e.writes[k].write_units, b);
        let c = choose|c: int|
            0 <= c < e.writes[k].write_units.len() && (#[trigger] e.writes[k].write_units[c]).buffer
                == b;
        assert(cells_touch(e.writes[k].write_units, b));
        assert(view_touches(e.writes[k], b));
    }
    assert(names_host_buffer(d, q, u, j, b)) by {
        reveal(names_host_buffer);
    }
    reveal(host_buffers_have_one_use);
    assert(host_buffer_users(d, q, b) && host_buffer_one_use(d, q, b));
    reveal(host_buffer_users);
    reveal(host_buffer_written);
}

/// A host buffer that a driver copy touches is a staging slot, an outbox or a kept source.
proof fn lemma_copied_is_slot(d: Deployment, q: nat, b: BufferId)
    requires
        host_buffers_have_one_use(d),
        q < d.plans.len(),
        copy_touches(d, q, b),
        d.plans[q as int].frame.buffers.contains_key(b),
        is_host(d.devices, buffer_device(d.plans[q as int].frame, b)),
    ensures
        slot_or_outbox(d, q, b),
{
    assert(host_buffer_users(d, q, b)) by {
        reveal(host_buffers_have_one_use);
    }
    reveal(copy_touches);
    let (u, j) = choose|u: int, j: int|
        plan_event(d, q, u, j) && #[trigger] event_touches(contract_of(d, q, u).events[j], b)
            && driver_copy(d, contract_of(d, q, u).events[j]);
    assert(names_host_buffer(d, q, u, j, b)) by {
        reveal(names_host_buffer);
    }
    if event_writes_buffer(contract_of(d, q, u).events[j], b) {
        assert(host_buffer_written(d, q, b, false)) by {
            reveal(host_buffer_written);
        }
    } else {
        reveal(host_buffer_users);
    }
}

/// **The home of a host cache slot from which a plan restores is neither an inbox nor a weight**: a
/// driver copy names the slot's buffer, and the check at startup allows no copy to name a buffer
/// whose home is one of these.
pub proof fn lemma_kept_not_source(
    x: DeploymentData,
    ats: Ragged<usize>,
    hs: Seq<AllocationRange>,
    load: Option<usize>,
    q: int,
    b: int,
)
    requires
        host_buffers_have_one_use(x.den()),
        unwritten_placed(x, ats, hs, load),
        0 <= q < x.plans@.len(),
        0 <= b < x.plans@[q].frame.buffers@.len(),
        kept_source(x.den(), q as nat, BufferId(b as nat)),
    ensures
        q < ats@.len() && range_is_no_source(x.plans@[q].frame, ats@[q], hs, b),
{
    let (d, bb) = (x.den(), BufferId(b as nat));
    assert(copied_homed(x, ats, hs)) by {
        reveal(unwritten_placed);
    }
    assert(copy_touches(d, q as nat, bb)) by {
        reveal(kept_source);
        let s = choose|s: ReadbackBuffer| #[trigger] copies_fit(d, q as nat, bb, s);
        reveal(copies_fit);
        reveal(copies_only);
        let (u, j) = choose|u: int, j: int| #[trigger] names_host_buffer(d, q as nat, u, j, bb);
        reveal(names_host_buffer);
        reveal(copy_touches);
        assert(plan_event(d, q as nat, u, j) && event_touches(
            contract_of(d, q as nat, u).events[j],
            bb,
        ));
    }
    reveal(copied_homed);
}

/// In every record, the home of a source is a name.
proof fn lemma_marked_home(r: Run, p: SessionPlaces, made: Seq<AllocationRange>, k: int, a: int)
    requires
        marked_ranges(r, p, made),
        0 <= k < r.invocations.len(),
        0 <= a < (p.allocation_homes)(r.invocations[k].plan as int).len(),
        (p.allocation_homes)(r.invocations[k].plan as int)[a] < made.len(),
        is_source(made[(p.allocation_homes)(r.invocations[k].plan as int)[a] as int]),
    ensures
        p.start <= home_at(p, k, r.invocations[k].plan as int, a).first,
{
    reveal(marked_ranges);
    reveal(record_marked);
    assert(record_marked(
        made,
        p.start,
        (p.invocation_homes)(k),
        (p.allocation_homes)(r.invocations[k].plan as int),
    ));
}

/// **`sources_placed` for a run**, from the check at startup and from what a mark means in a run.
pub proof fn lemma_sources_placed(
    x: DeploymentData,
    r: Run,
    p: SessionPlaces,
    ats: Ragged<usize>,
    made: Seq<AllocationRange>,
    load: Option<usize>,
)
    requires
        host_buffers_have_one_use(x.den()),
        memory_of(x, p, ats),
        unwritten_placed(x, ats, made, load),
        marked_ranges(r, p, made),
    ensures
        sources_placed(x.den(), r, p),
{
    let d = x.den();
    reveal(sources_placed);
    assert forall|k: int, u: int, j: int, b: BufferId|
        0 <= k < r.invocations.len() && #[trigger] names_host_buffer(
            d,
            r.invocations[k].plan,
            u,
            j,
            b,
        ) && !slot_or_outbox(d, r.invocations[k].plan, b) implies p.start <= buffer_allocation(
        r,
        p,
        k,
        b,
    ).first by {
        let q = r.invocations[k].plan as int;
        assert(q < d.plans.len() && d.plans[q].frame.buffers.contains_key(b) && is_host(
            d.devices,
            buffer_device(d.plans[q].frame, b),
        )) by {
            reveal(names_host_buffer);
        }
        let f = x.plans@[q].frame;
        lemma_plan_den(x.plans@[q]);
        assert(d.plans[q] == x.plans@[q].den());
        reveal(FrameData::den);
        let bi = b.0 as int;
        assert(BufferId(bi as nat) == b && bi < f.buffers@.len());
        assert(source_or_written(x, ats, made, load, q, bi)) by {
            reveal(unwritten_placed);
        }
        reveal(source_or_written);
        let a = f.buffers@[bi].alloc as int;
        let on = f.allocs@[a].device;
        assert(buffer_device(d.plans[q].frame, b).0 == on);
        assert(d.devices[on as int] == x.devices@[on as int].den());
        assert(host_row(x, on));
        if buffer_written(d, q as nat, b) {
            lemma_written_is_slot(d, q as nat, b);
        }
        if copy_touches(d, q as nat, b) {
            lemma_copied_is_slot(d, q as nat, b);
        }
        reveal(memory_of);
        assert(p.frames[q] == f && (p.allocation_homes)(q) == ats@[q]);
        lemma_marked_home(r, p, made, k, a);
    }
}

} // verus!
