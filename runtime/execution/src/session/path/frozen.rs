//! **What the path keeps of a plan's records from verified startup** (the kept plan). The frame of
//! a record serves the next one (`homes::again`), after the bases of its slots are put back
//! (`reset_frame`).
//!
//! A buffer on a GPU never moves: only homes on hosts get names, and only host buffers get
//! slots. So a plan whose launches were captured is submitted as its graph in every record, and no
//! record compares an address (`lemma_always_whole`).
use crate::session::homes::opened::SessionAllocations;
use crate::session::homes::AllocationRange;
use crate::session::opened::load_ints::top_ints;
use crate::session::path::place::is_host_row;
use crate::session::path::take::SlotTake;
use crate::session::path::PlanRuns;
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::FrameData;
use coral_runtime_plugin::plugin::backend::InvocationFrame;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    crate::session::homes::again::{lemma_spare_on, spare_right, written, StartupLayout},
    crate::session::args_given::{in_host_list, slots_from_list},
    crate::session::homes::fixed::{bases_in_order, offset_fixed, offsets_fixed},
    crate::session::homes::opened::{
        allocation_ranges_since_open, host_row, is_renamed_allocation_range,
    },
    crate::session::homes::{
        buffer_placed, allocation_fits_range, allocation_ranges_ok, params_fit, placed,
    },
    crate::session::homes::lemma_bases_listed,
    crate::session::homes::slots::{args_with_slots, slot_holds},
    crate::session::path::groups::places_kept,
    crate::session::path::prepare::lemma_place_listed,
    crate::session::path::take::took_listed,
    coral_runtime_plugin::plugin::backend::{base_of, frame_args},
    coral_spec::execution::memory::{Addr, Args, BufferId, DeviceId},
};

verus! {

// ---------------------------------------------------------------- After the record
/// A buffer that no slot replaces keeps its place.
proof fn lemma_not_slotted(args: Args, slots: Seq<(int, AllocationRange)>, b: nat)
    requires
        forall|i: int| 0 <= i < slots.len() ==> 0 <= (#[trigger] slots[i]).0 && slots[i].0 != b,
    ensures
        args_with_slots(args, slots).base.contains_key(BufferId(b)) == args.base.contains_key(
            BufferId(b),
        ),
        args_with_slots(args, slots).base[BufferId(b)] == args.base[BufferId(b)],
    decreases slots.len(),
{
    if slots.len() > 0 {
        let t = slots.drop_last();
        assert forall|i: int| 0 <= i < t.len() implies 0 <= (#[trigger] t[i]).0 && t[i].0 != b by {
            assert(t[i] == slots[i]);
        }
        lemma_not_slotted(args, t, b);
        assert(slots.last() == slots[slots.len() - 1]);
        assert(BufferId(slots.last().0 as nat) != BufferId(b));
    }
}

/// The buffers that slots replace.
#[verifier::opaque]
pub open(super) spec fn slotted(took: Seq<(int, AllocationRange)>) -> ISet<int> {
    ISet::new(|c: int| exists|i: int| 0 <= i < took.len() && (#[trigger] took[i]).0 == c)
}

/// **The frame of a record may be used again** once the buffers of its slots have their bases back.
/// `a`: the frame as the homes gave it. `b`: the frame after `take_slots`, with slots for the
/// buffers of `took`.
pub(super) proof fn lemma_spare_back(
    f: FrameData,
    x: StartupLayout,
    a: InvocationFrame,
    b: InvocationFrame,
    took: Seq<(int, AllocationRange)>,
)
    requires
        spare_right(f, x, a, ISet::empty()) && bases_in_order(f, a) && bases_in_order(f, b),
        frame_args(b) == args_with_slots(frame_args(a), took),
        forall|i: int| 0 <= i < took.len() ==> 0 <= (#[trigger] took[i]).0,
    ensures
        spare_right(f, x, b, slotted(took)),
{
    reveal(bases_in_order);
    reveal(slotted);
    assert forall|c: int|
        0 <= c < a.bases@.len() && !written(x, c) && !slotted(took).contains(
            c,
        ) implies #[trigger] b.bases@[c] == a.bases@[c] by {
        lemma_not_slotted(frame_args(a), took, c as nat);
        lemma_bases_listed(a.bases@, c as nat);
        lemma_bases_listed(b.bases@, c as nat);
        let id = BufferId(c as nat);
        assert(frame_args(a).base[id] == Addr {
            device: DeviceId(a.bases@[c].1 as nat),
            offset: a.bases@[c].2 as int,
        });
        assert(frame_args(b).base[id] == Addr {
            device: DeviceId(b.bases@[c].1 as nat),
            offset: b.bases@[c].2 as int,
        });
        assert(a.bases@[c].0 == c && b.bases@[c].0 == c);
    }
    lemma_spare_on(f, x, a, b, slotted(took));
}

/// Each buffer of `out` belongs to an entry of `takes` from index `n` on.
#[verifier::opaque]
spec fn listed_from(takes: Seq<SlotTake>, out: ISet<int>, n: int) -> bool {
    forall|c: int| #[trigger]
        out.contains(c) ==> exists|i: int| n <= i < takes.len() && (#[trigger] takes[i]).buffer == c
}

/// At first, each buffer that a slot replaces belongs to some entry of the list.
proof fn lemma_slotted_listed(takes: Seq<SlotTake>, took: Seq<(int, AllocationRange)>)
    requires
        took_listed(takes, took),
    ensures
        listed_from(takes, slotted(took), 0),
{
    reveal(took_listed);
    reveal(listed_from);
    reveal(slotted);
    assert forall|c: int| #[trigger] slotted(took).contains(c) implies exists|i: int|
        0 <= i < takes.len() && (#[trigger] takes[i]).buffer == c by {
        let i = choose|i: int| 0 <= i < took.len() && (#[trigger] took[i]).0 == c;
        assert(takes[takes.len() - 1 - i].buffer == c);
    }
}

/// After one more buffer has its base back, the rest belong to the entries after it.
proof fn lemma_one_back(takes: Seq<SlotTake>, out: ISet<int>, n: int)
    requires
        0 <= n < takes.len() && listed_from(takes, out, n),
    ensures
        listed_from(takes, out.remove(takes[n].buffer as int), n + 1),
{
    reveal(listed_from);
    let less = out.remove(takes[n].buffer as int);
    assert forall|c: int| #[trigger] less.contains(c) implies exists|i: int|
        n + 1 <= i < takes.len() && (#[trigger] takes[i]).buffer == c by {
        assert(out.contains(c) && c != takes[n].buffer);
        let i = choose|i: int| n <= i < takes.len() && (#[trigger] takes[i]).buffer == c;
        assert(i != n);
    }
}

/// **Puts the frame back after a record**: each buffer that a slot replaced gets back its base from
/// verified startup, and the homes keep the frame for the next record. Nothing else in the homes
/// changes.
pub(super) fn reset_frame(
    homes: &mut SessionAllocations,
    d: Ghost<DeploymentData>,
    p: usize,
    frame: InvocationFrame,
    takes: &[SlotTake],
    took: Ghost<Seq<(int, AllocationRange)>>,
)
    requires
        old(homes).fits(d@) && p < d@.plans@.len(),
        old(homes).lent(d@, p as int, frame, slotted(took@)),
        took_listed(takes@, took@),
        forall|i: int|
            0 <= i < takes@.len() ==> (#[trigger] takes@[i]).buffer
                < d@.plans@[p as int].frame.buffers@.len(),
    ensures
        final(homes).fits(d@) && final(homes).but_spare(old(homes)),
{
    let mut frame = frame;
    let ghost mut out = slotted(took@);
    let mut n: usize = 0;
    proof {
        lemma_slotted_listed(takes@, took@);
    }
    while n < takes.len()
        invariant
            n <= takes@.len() && homes.fits(d@) && p < d@.plans@.len() && *homes == *old(homes),
            homes.lent(d@, p as int, frame, out),
            forall|i: int|
                0 <= i < takes@.len() ==> (#[trigger] takes@[i]).buffer
                    < d@.plans@[p as int].frame.buffers@.len(),
            listed_from(takes@, out, n as int),
        decreases takes@.len() - n,
    {
        let b = takes[n].buffer;
        assert(b < d@.plans@[p as int].frame.buffers.len());
        homes.base_back(d, p, &mut frame, b as usize, Ghost(out));
        proof {
            lemma_one_back(takes@, out, n as int);
            out = out.remove(b as int);
        }
        n += 1;
    }
    assert(out =~= ISet::empty()) by {
        reveal(listed_from);
    }
    homes.return_spare_frame(d, p, frame);
}

// ---------------------------------------------------------------- The captured launches
/// The homes `hs` are those made at startup, except for some on hosts.
#[verifier::opaque]
pub open(super) spec fn gpu_homes_unchanged(
    d: DeploymentData,
    made: Seq<AllocationRange>,
    hs: Seq<AllocationRange>,
) -> bool {
    hs.len() == made.len() && forall|i: int|
        0 <= i < hs.len() ==> #[trigger] hs[i] == made[i] || host_row(d, hs[i].device)
}

/// `p` names a buffer of `f` on a GPU, and the place that `args` give it.
// verus-lint: allow(no-new-open-spec): three comparisons
pub open(super) spec fn place_of(
    d: DeploymentData,
    f: FrameData,
    args: Args,
    p: (u64, u64, u64),
) -> bool {
    &&& p.0 < f.buffers@.len() && !host_row(d, p.1)
    &&& args.base[BufferId(p.0 as nat)] == Addr { device: DeviceId(p.1 as nat), offset: p.2 as int }
}

/// **The places in the capture of plan `q` are those of buffers on GPUs**, under arguments that
/// were placed over the homes made at startup.
#[verifier::opaque]
pub open(super) spec fn captured_places_on_gpus(
    d: DeploymentData,
    q: int,
    made: Seq<AllocationRange>,
    at: Seq<usize>,
    places: Seq<(u64, u64, u64)>,
) -> bool {
    places.len() == 0 || exists|hs: Seq<AllocationRange>, args: Args| #[trigger]
        placed(d.plans@[q].frame, hs, at, args) && gpu_homes_unchanged(d, made, hs) && forall|
            j: int,
        |
            0 <= j < places.len() ==> place_of(d, d.plans@[q].frame, args, #[trigger] places[j])
}

/// `captured_places_on_gpus` holds for every plan.
#[verifier::opaque]
pub open(super) spec fn runs_home(
    d: DeploymentData,
    homes: SessionAllocations,
    runs: Seq<PlanRuns>,
) -> bool {
    &&& runs.len() == d.plans@.len()
    &&& forall|q: int|
        0 <= q < runs.len() ==> captured_places_on_gpus(
            d,
            q,
            homes.at_open(),
            homes.allocation_ranges_of_plans()@[q],
            (#[trigger] runs[q]).places@,
        )
}

/// Homes that fit the plans differ from those made at startup only on hosts.
pub(super) proof fn lemma_gpu_homes(d: DeploymentData, q: int, homes: SessionAllocations)
    requires
        homes.fits(d) && 0 <= q < d.plans@.len(),
    ensures
        gpu_homes_unchanged(d, homes.at_open(), homes.homes()),
{
    homes.lemma_fits(d, q);
    reveal(allocation_ranges_since_open);
    reveal(gpu_homes_unchanged);
}

/// Places from a frame over the homes, each on a GPU, satisfy `captured_places_on_gpus`.
proof fn lemma_captured_places_on_gpus(
    d: DeploymentData,
    q: int,
    homes: SessionAllocations,
    frame: InvocationFrame,
    places: Seq<(u64, u64, u64)>,
)
    requires
        homes.fits(d) && 0 <= q < d.plans@.len(),
        placed(d.plans@[q].frame, homes.homes(), homes.of_plan(q), frame_args(frame))
            && bases_in_order(d.plans@[q].frame, frame),
        forall|j: int|
            0 <= j < places.len() ==> (#[trigger] places[j]).0 < frame.bases@.len() && places[j]
                == frame.bases@[places[j].0 as int] && !host_row(d, places[j].1),
    ensures
        captured_places_on_gpus(
            d,
            q,
            homes.at_open(),
            homes.allocation_ranges_of_plans()@[q],
            places,
        ),
{
    reveal(captured_places_on_gpus);
    reveal(bases_in_order);
    homes.lemma_fits(d, q);
    lemma_gpu_homes(d, q, homes);
    let f = d.plans@[q].frame;
    assert forall|j: int| 0 <= j < places.len() implies place_of(
        d,
        f,
        frame_args(frame),
        #[trigger] places[j],
    ) by {
        lemma_bases_listed(frame.bases@, places[j].0 as nat);
        assert(frame_args(frame).base.contains_key(BufferId(places[j].0 as nat)));
    }
}

/// Whether each place in the capture of plan `q` is on a GPU, where the homes have its buffer. It
/// makes the frame from the homes again, in the same way as the capture did.
fn at_home(
    d: &DeploymentData,
    q: usize,
    homes: &SessionAllocations,
    places: &[(u64, u64, u64)],
) -> (r: bool)
    requires
        homes.fits(*d) && q < d.plans@.len(),
    ensures
        r ==> captured_places_on_gpus(
            *d,
            q as int,
            homes.at_open(),
            homes.allocation_ranges_of_plans()@[q as int],
            places@,
        ),
{
    if places.is_empty() {
        proof {
            reveal(captured_places_on_gpus);
        }
        return true;
    }
    let Ok(frame) = homes.frame(d, q, top_ints(&d.plans[q].frame).as_slice()) else { return false };
    let mut j: usize = 0;
    while j < places.len()
        invariant
            j <= places@.len(),
            forall|k: int|
                0 <= k < j ==> (#[trigger] places@[k]).0 < frame.bases@.len() && places@[k]
                    == frame.bases@[places@[k].0 as int] && !host_row(*d, places@[k].1),
        decreases places@.len() - j,
    {
        let p = places[j];
        if p.0 >= frame.bases.len() as u64 || is_host_row(d, p.1) {
            return false;
        }
        let b = frame.bases[p.0 as usize];
        if b.0 != p.0 || b.1 != p.1 || b.2 != p.2 {
            return false;
        }
        j += 1;
    }
    proof {
        lemma_captured_places_on_gpus(*d, q as int, *homes, frame, places@);
    }
    true
}

/// **The first plan whose capture has a buffer at another place than the homes**, checked once
/// after the capture. None is expected, since both take the places from the same homes, and startup
/// is refused if there is one. Because of this check no record has to compare an address
/// ([`lemma_always_whole`]).
pub(super) fn find_moved_plan(
    d: &DeploymentData,
    homes: &SessionAllocations,
    runs: &[PlanRuns],
) -> (r: Option<usize>)
    requires
        homes.fits(*d),
    ensures
        r is None ==> runs_home(*d, *homes, runs@),
{
    if runs.len() != d.plans.len() {
        return Some(runs.len());
    }
    let mut q: usize = 0;
    while q < runs.len()
        invariant
            q <= runs@.len() == d.plans@.len() && homes.fits(*d),
            forall|p: int|
                0 <= p < q ==> captured_places_on_gpus(
                    *d,
                    p,
                    homes.at_open(),
                    homes.allocation_ranges_of_plans()@[p],
                    (#[trigger] runs@[p]).places@,
                ),
        decreases runs@.len() - q,
    {
        if !at_home(d, q, homes, runs[q].places.as_slice()) {
            return Some(q);
        }
        q += 1;
    }
    proof {
        reveal(runs_home);
    }
    None
}

/// A buffer on a GPU has the same place under all homes that agree on the GPUs with those made at
/// startup.
proof fn lemma_place_stays(
    d: DeploymentData,
    q: int,
    homes: SessionAllocations,
    was: (Seq<AllocationRange>, Args),
    now: Args,
    p: (u64, u64, u64),
)
    requires
        homes.fits(d) && 0 <= q < d.plans@.len(),
        placed(d.plans@[q].frame, was.0, homes.of_plan(q), was.1) && gpu_homes_unchanged(
            d,
            homes.at_open(),
            was.0,
        ),
        placed(d.plans@[q].frame, homes.homes(), homes.of_plan(q), now),
        place_of(d, d.plans@[q].frame, was.1, p),
    ensures
        now.base.contains_key(BufferId(p.0 as nat)) && now.base[BufferId(p.0 as nat)]
            == was.1.base[BufferId(p.0 as nat)],
        homes.homes()[homes.of_plan(
            q,
        )[d.plans@[q].frame.buffers@[p.0 as int].alloc as int] as int].device == p.1,
{
    let (f, at, b) = (d.plans@[q].frame, homes.of_plan(q), p.0 as int);
    lemma_gpu_homes(d, q, homes);
    reveal(gpu_homes_unchanged);
    homes.lemma_fits(d, q);
    homes.lemma_offsets(d, q);
    reveal(placed);
    assert(buffer_placed(f, was.0, at, was.1, b) && buffer_placed(f, homes.homes(), at, now, b));
    reveal(buffer_placed);
    assert(offset_fixed(f, homes.homes(), at, b, homes.stays(q).buffer_offsets[b])) by {
        reveal(offsets_fixed);
    }
    reveal(offset_fixed);
    assert(params_fit(f, was.1) && params_fit(f, now));
    let i = at[f.buffers@[b].alloc as int] as int;
    assert(allocation_fits_range(f, homes.homes(), at, f.buffers@[b].alloc as int)) by {
        reveal(allocation_ranges_ok);
    }
    assert(was.0[i].device == p.1);
    assert(was.0[i] == homes.at_open()[i]);
    assert(homes.homes()[i] == homes.at_open()[i]) by {
        reveal(allocation_ranges_since_open);
        assert(homes.homes()[i] == homes.at_open()[i] || is_renamed_allocation_range(
            d,
            homes.at_open()[i],
            homes.homes()[i],
            homes.first_name(),
        ));
    }
}

/// No slot is for a buffer whose home is on a GPU.
proof fn lemma_no_slot(
    d: DeploymentData,
    q: int,
    homes: SessionAllocations,
    args: Args,
    took: Seq<(int, AllocationRange)>,
    p: (u64, u64, u64),
)
    requires
        slots_from_list(d, took, homes.at_open()) && !host_row(d, p.1),
        homes.homes()[homes.of_plan(
            q,
        )[d.plans@[q].frame.buffers@[p.0 as int].alloc as int] as int].device == p.1,
        forall|i: int|
            0 <= i < took.len() ==> 0 <= (#[trigger] took[i]).0 && slot_holds(
                d.plans@[q].frame,
                homes.homes(),
                homes.of_plan(q),
                args,
                took[i].0,
                took[i].1,
            ),
    ensures
        forall|i: int| 0 <= i < took.len() ==> 0 <= (#[trigger] took[i]).0 && took[i].0 != p.0,
{
    reveal(slots_from_list);
    assert forall|i: int| 0 <= i < took.len() implies 0 <= (#[trigger] took[i]).0 && took[i].0
        != p.0 by {
        assert(in_host_list(d, took[i].1, homes.at_open()));
        reveal(in_host_list);
    }
}

/// **A captured plan is submitted as its graph in every record**: names and slots are only on
/// hosts, so the record's frame has every buffer of the capture where it was. No comparison is
/// needed. `frames`: the record's frame over its homes, and the same frame with its slots, which
/// are for the buffers of `took`.
pub(super) proof fn lemma_always_whole(
    d: DeploymentData,
    q: int,
    homes: SessionAllocations,
    places: Seq<(u64, u64, u64)>,
    frames: (InvocationFrame, InvocationFrame),
    took: Seq<(int, AllocationRange)>,
)
    requires
        homes.fits(d) && 0 <= q < d.plans@.len() && captured_places_on_gpus(
            d,
            q,
            homes.at_open(),
            homes.of_plan(q),
            places,
        ),
        placed(d.plans@[q].frame, homes.homes(), homes.of_plan(q), frame_args(frames.0)),
        bases_in_order(d.plans@[q].frame, frames.1) && frame_args(frames.1) == args_with_slots(
            frame_args(frames.0),
            took,
        ),
        slots_from_list(d, took, homes.at_open()),
        forall|i: int|
            0 <= i < took.len() ==> 0 <= (#[trigger] took[i]).0 && slot_holds(
                d.plans@[q].frame,
                homes.homes(),
                homes.of_plan(q),
                frame_args(frames.0),
                took[i].0,
                took[i].1,
            ),
    ensures
        places_kept(places, frames.1.bases@),
{
    reveal(places_kept);
    reveal(captured_places_on_gpus);
    let f = d.plans@[q].frame;
    if places.len() > 0 {
        let (hs, args) = choose|hs: Seq<AllocationRange>, args: Args| #[trigger]
            placed(f, hs, homes.of_plan(q), args) && gpu_homes_unchanged(d, homes.at_open(), hs)
                && forall|j: int|
                0 <= j < places.len() ==> place_of(d, f, args, #[trigger] places[j]);
        assert forall|b: nat| (#[trigger] base_of(places, b)) is Some implies base_of(
            frames.1.bases@,
            b,
        ) == base_of(places, b) by {
            let j = lemma_place_listed(places, b);
            let p = places[j];
            assert(place_of(d, f, args, p));
            lemma_place_stays(d, q, homes, (hs, args), frame_args(frames.0), p);
            lemma_no_slot(d, q, homes, frame_args(frames.0), took, p);
            lemma_not_slotted(frame_args(frames.0), took, b);
            reveal(bases_in_order);
            lemma_bases_listed(frames.1.bases@, b);
            assert(frame_args(frames.1).base[BufferId(b)] == args.base[BufferId(b)] && frame_args(
                frames.1,
            ).base.contains_key(BufferId(b)));
            assert(base_of(frames.1.bases@, b) is Some);
        }
    } else {
        assert forall|b: nat| (#[trigger] base_of(places, b)) is Some implies base_of(
            frames.1.bases@,
            b,
        ) == base_of(places, b) by {
            let j = lemma_place_listed(places, b);
        }
    }
}

} // verus!
