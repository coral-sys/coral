//! Rule::Devices: the device table is well formed (`devices_ok`, in `device_table.rs`), every event
//! touches only the memory of its own launches' devices, and every contract cites only what its
//! events touch (`events_touch_own_devices`).
//!
//! One pass over each unit's contract. For every buffer an event's views and integer facts name:
//! one frame lookup and one search of the event's launches. For every buffer the contract's ports
//! (zero guards included), counts, body lengths, live guards and output index words name: one
//! search of its events' reads. For every buffer an output's write units name: one search of its
//! events' writes.
//!
//! The rule is the core's (`coral_spec::execution::plan_verifier::events_touch_own_devices`): an
//! event touches only devices it may touch, its launches' own or, for a copy's one launch, its peer
//! (`may_touch`); only a contract with no body names a peer (`peers_copy_only`).
//!
//! Each refusal names its clause (the cause functions), the plan, the unit, the buffer, and the
//! event in `values`. It runs after `check_input_bounds`, so every unit names a contract and every
//! buffer is in its frame's allocations.
mod cites;

#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_launch_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_event_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_buffer, lemma_bounds_unit};
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use crate::device_table::*;
use crate::launch_args::check_args;
#[cfg(verus_keep_ghost)]
use crate::launch_args::{contract_args_ok, lemma_contract_args};
use coral_plan_ir::ids::{BufferIx, UnitIx};
use coral_plan_ir::refusal::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

use cites::check_cites_own_events;

verus! {

// ---------------------------------------------------------------- What den gives (its opaque
// parts, field by field)
pub proof fn lemma_view_den(v: ViewData)
    ensures
        v.den().cells == cells_den(v.cells@),
        v.den().write_units == cells_den(v.write_units@),
        v.den().guards == affines_den(v.guards@),
{
    reveal(ViewData::den);
}

/// The events part of `lemma_contract_den`, for proofs that read only the events.
proof fn lemma_contract_events_den(k: ContractData)
    ensures
        k.den().events.len() == k.events@.len(),
        forall|j: int|
            0 <= j < k.events@.len() ==> #[trigger] k.den().events[j] == k.events@[j].den(),
{
    lemma_contract_den(k);
}

pub proof fn lemma_contract_den(k: ContractData)
    ensures
        k.den().events.len() == k.events@.len(),
        forall|j: int|
            0 <= j < k.events@.len() ==> #[trigger] k.den().events[j] == k.events@[j].den(),
        k.den().items == k.items.den(),
        k.den().inputs.len() == k.inputs@.len(),
        forall|p: int|
            0 <= p < k.inputs@.len() ==> #[trigger] k.den().inputs[p] == k.inputs@[p].den(),
        k.den().body.len() == k.body@.len(),
        forall|n: int| 0 <= n < k.body@.len() ==> #[trigger] k.den().body[n] == k.body@[n].den(),
        k.den().outputs.len() == k.outputs@.len(),
        forall|o: int|
            0 <= o < k.outputs@.len() ==> #[trigger] k.den().outputs[o] == k.outputs@[o].den(),
{
    reveal(ContractData::den);
}

proof fn lemma_frame_buffer(f: FrameData, b: u64)
    ensures
        f.den().buffers.contains_key(BufferId(b as nat)) <==> b < f.buffers@.len(),
        b < f.buffers@.len() ==> f.den().buffers[BufferId(b as nat)] == f.buffers@[b as int].den(),
{
    reveal(FrameData::den);
}

pub proof fn lemma_frame_alloc(f: FrameData, a: u64)
    ensures
        f.den().allocs.contains_key(AllocId(a as nat)) <==> a < f.allocs@.len(),
        a < f.allocs@.len() ==> f.den().allocs[AllocId(a as nat)] == f.allocs@[a as int].den(),
{
    reveal(FrameData::den);
}

pub proof fn lemma_plan_den(p: PlanData)
    ensures
        p.den().units.len() == p.units@.len(),
        forall|u: int| 0 <= u < p.units@.len() ==> #[trigger] p.den().units[u] == p.units@[u].den(),
        p.den().frame == p.frame.den(),
{
    reveal(PlanData::den);
}

// ---------------------------------------------------------------- Why a check failed
/// Where and why the device check failed: the unit, the event, the buffer, and whether the buffer
/// is missing from the frame rather than on another device.
pub struct Fail {
    /// The buffer is not in the frame.
    pub missing: bool,
    /// The fixed phrase of the clause that failed (one of the cause functions below).
    pub cause: &'static str,
    /// The unit of the plan.
    pub unit: Option<UnitIx>,
    /// The event of the unit's contract.
    pub event: Option<u64>,
    /// The frame buffer.
    pub buffer: Option<BufferIx>,
    /// The read and the write of an event at which the check found its last buffer: it looks for
    /// the next one from there on.
    pub near: (usize, usize),
}

/// A launch names a peer in a contract with a body: only a copy touches another device.
pub fn peer_in_kernel() -> &'static str {
    "a launch names a peer device in a contract with a body"
}

/// An event's view touches a buffer on a device that is none of its launches' own, nor the peer of
/// a copy's one launch.
pub fn view_off_device() -> &'static str {
    "an event's view touches a buffer on no device of its launches"
}

/// An event states a fact about a buffer on a device that it may not touch: none of its launches
/// runs there, and it is not the peer of a copy's one launch.
pub fn fact_off_device() -> &'static str {
    "an event states a fact about a buffer off its launches' devices"
}

/// The contract cites a buffer (port, count, body length, live guard or output index word) that no
/// event reads, and no event asks for a fact that ties its words to what the unit reads.
pub fn cites_unread() -> &'static str {
    "the contract cites a buffer no event reads"
}

/// An output stores to a buffer no event writes.
pub fn stores_unwritten() -> &'static str {
    "an output stores to a buffer no event writes"
}

/// A view or fact names a buffer the frame does not list (the core's `event_on_devices` asks it be
/// listed).
pub fn not_in_frame() -> &'static str {
    "a buffer the frame does not list"
}

// ---------------------------------------------------------------- One buffer
/// Every buffer of `f` names a listed allocation (Rule::InputBounds, `lemma_bounds_buffer`).
pub closed spec fn frame_allocs_ok(f: FrameData) -> bool {
    forall|b: int| 0 <= b < f.buffers@.len() ==> (#[trigger] f.buffers@[b]).alloc < f.allocs@.len()
}

/// Buffer `b` is in the frame, on the device of a launch of one of the events `lo..hi`.
pub closed spec fn good(f: FrameData, es: Seq<EventData>, lo: int, hi: int, b: BufferId) -> bool {
    f.den().buffers.contains_key(b) && exists|j: int|
        lo <= j < hi && may_touch(#[trigger] es[j].den(), buffer_device(f.den(), b))
}

pub closed spec fn affine_good(
    f: FrameData,
    es: Seq<EventData>,
    lo: int,
    hi: int,
    a: Affine,
) -> bool {
    forall|b: BufferId| #[trigger] affine_uses_buffer(a, b) ==> good(f, es, lo, hi, b)
}

pub closed spec fn view_good(f: FrameData, es: Seq<EventData>, lo: int, hi: int, v: View) -> bool {
    forall|b: BufferId| #[trigger] view_touches(v, b) ==> good(f, es, lo, hi, b)
}

pub closed spec fn fact_good(
    f: FrameData,
    es: Seq<EventData>,
    lo: int,
    hi: int,
    a: MemAssert,
) -> bool {
    forall|b: BufferId| #[trigger] fact_loads(a, b) ==> good(f, es, lo, hi, b)
}

fn check_may_touch_device(e: &EventData, dev: u64, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> may_touch(e.den(), DeviceId(dev as nat)),
{
    proof {
        lemma_event_den(*e);
    }
    let mut l: usize = 0;
    while l < e.launches.len()
        invariant
            l <= e.launches@.len(),
            e.den().launches.len() == e.launches@.len(),
            forall|i: int|
                0 <= i < e.launches@.len() ==> #[trigger] e.den().launches[i]
                    == e.launches@[i].den(),
        decreases e.launches@.len() - l,
    {
        *steps = steps.saturating_add(1);
        if e.launches[l].device == dev {
            proof {
                lemma_launch_den(e.launches@[l as int]);
            }
            assert(e.den().launches[l as int] == e.launches@[l as int].den());
            return true;
        }
        l += 1;
    }
    // A copy's one launch may also touch its peer.
    if e.launches.len() == 1 {
        if let Some(p) = e.launches[0].peer {
            if p == dev {
                proof {
                    lemma_launch_den(e.launches@[0]);
                }
                assert(e.den().launches[0] == e.launches@[0].den());
                return true;
            }
        }
    }
    false
}

fn check_buffer_on_event_device(
    f: &FrameData,
    es: &[EventData],
    lo: usize,
    hi: usize,
    b: u64,
    steps: &mut u64,
    fail: &mut Fail,
) -> (ok: bool)
    requires
        frame_allocs_ok(*f),
        lo <= hi <= es@.len(),
    ensures
        ok ==> good(*f, es@, lo as int, hi as int, BufferId(b as nat)),
{
    if b >= f.buffers.len() as u64 {
        fail.cause = not_in_frame();
        fail.missing = true;
        fail.buffer = Some(BufferIx(b));
        return false;
    }
    let al = f.buffers[b as usize].alloc;
    // The allocation count is a `usize`, so an allocation index below it fits one.
    let na = f.allocs.len();
    proof {
        assert(na as int == f.allocs@.len());
        assert(b as usize as int == b as int);
        assert(al == f.buffers@[b as int].alloc);
        assert(f.buffers@[b as int].alloc < f.allocs@.len());
        assert(al as usize as int == al as int);
    }
    let dev = f.allocs[al as usize].device;
    proof {
        assert(dev == f.allocs@[al as int].device);
        lemma_frame_buffer(*f, b);
        lemma_frame_alloc(*f, al);
        let g = f.den();
        assert(g.buffers.contains_key(BufferId(b as nat)));
        assert(g.buffers[BufferId(b as nat)] == f.buffers@[b as int].den());
        assert(g.allocs.contains_key(AllocId(al as nat)));
        assert(g.allocs[AllocId(al as nat)] == f.allocs@[al as int].den());
        assert(g.buffers[BufferId(b as nat)].alloc == AllocId(al as nat));
        assert(f.allocs@[al as int].den().device == DeviceId(dev as nat));
        assert(buffer_device(g, BufferId(b as nat)) == DeviceId(dev as nat));
    }
    let mut j: usize = lo;
    while j < hi
        invariant
            frame_allocs_ok(*f),
            lo <= j <= hi <= es@.len(),
            f.den().buffers.contains_key(BufferId(b as nat)),
            buffer_device(f.den(), BufferId(b as nat)) == DeviceId(dev as nat),
        decreases hi - j,
    {
        if check_may_touch_device(&es[j], dev, steps) {
            assert(may_touch(es@[j as int].den(), buffer_device(f.den(), BufferId(b as nat))));
            return true;
        }
        j += 1;
    }
    fail.buffer = Some(BufferIx(b));
    false
}

// ---------------------------------------------------------------- Terms, views and facts
fn check_affine_on_event_devices(
    f: &FrameData,
    es: &[EventData],
    lo: usize,
    hi: usize,
    a: &AffineData,
    steps: &mut u64,
    fail: &mut Fail,
) -> (ok: bool)
    requires
        frame_allocs_ok(*f),
        lo <= hi <= es@.len(),
    ensures
        ok ==> affine_good(*f, es@, lo as int, hi as int, a.den()),
{
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            frame_allocs_ok(*f),
            lo <= hi <= es@.len(),
            k <= a.words@.len(),
            forall|x: int|
                0 <= x < k ==> good(
                    *f,
                    es@,
                    lo as int,
                    hi as int,
                    BufferId((#[trigger] a.words@[x]).1.buffer.0 as nat),
                ),
        decreases a.words@.len() - k,
    {
        *steps = steps.saturating_add(1);
        if !check_buffer_on_event_device(f, es, lo, hi, a.words[k].1.buffer.0, steps, fail) {
            return false;
        }
        k += 1;
    }
    proof {
        assert forall|b: BufferId| #[trigger] affine_uses_buffer(a.den(), b) implies good(
            *f,
            es@,
            lo as int,
            hi as int,
            b,
        ) by {
            assert(forall|x: int|
                0 <= x < a.den().words.len() && (#[trigger] a.den().words[x]).1.buffer == b ==> b
                    == BufferId(a.words@[x].1.buffer.0 as nat));
        }
    }
    true
}

fn check_affines_on_event_devices(
    f: &FrameData,
    es: &[EventData],
    lo: usize,
    hi: usize,
    gs: &[AffineData],
    steps: &mut u64,
    fail: &mut Fail,
) -> (ok: bool)
    requires
        frame_allocs_ok(*f),
        lo <= hi <= es@.len(),
    ensures
        ok ==> forall|k: int|
            0 <= k < gs@.len() ==> affine_good(
                *f,
                es@,
                lo as int,
                hi as int,
                #[trigger] affines_den(gs@)[k],
            ),
{
    let mut k: usize = 0;
    while k < gs.len()
        invariant
            frame_allocs_ok(*f),
            lo <= hi <= es@.len(),
            k <= gs@.len(),
            forall|x: int|
                0 <= x < k ==> affine_good(
                    *f,
                    es@,
                    lo as int,
                    hi as int,
                    #[trigger] affines_den(gs@)[x],
                ),
        decreases gs@.len() - k,
    {
        assert(affines_den(gs@)[k as int] == gs@[k as int].den());
        if !check_affine_on_event_devices(f, es, lo, hi, &gs[k], steps, fail) {
            return false;
        }
        k += 1;
    }
    true
}

fn check_cells_on_event_devices(
    f: &FrameData,
    es: &[EventData],
    lo: usize,
    hi: usize,
    cs: &[CellData],
    steps: &mut u64,
    fail: &mut Fail,
) -> (ok: bool)
    requires
        frame_allocs_ok(*f),
        lo <= hi <= es@.len(),
    ensures
        ok ==> forall|b: BufferId| #[trigger]
            cells_touch(cells_den(cs@), b) ==> good(*f, es@, lo as int, hi as int, b),
{
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            frame_allocs_ok(*f),
            lo <= hi <= es@.len(),
            k <= cs@.len(),
            forall|x: int|
                0 <= x < k ==> good(
                    *f,
                    es@,
                    lo as int,
                    hi as int,
                    (#[trigger] cells_den(cs@)[x]).buffer,
                ) && affine_good(*f, es@, lo as int, hi as int, cells_den(cs@)[x].offset),
        decreases cs@.len() - k,
    {
        assert(cells_den(cs@)[k as int] == cs@[k as int].den());
        if !check_buffer_on_event_device(f, es, lo, hi, cs[k].buffer.0, steps, fail)
            || !check_affine_on_event_devices(f, es, lo, hi, &cs[k].offset, steps, fail) {
            return false;
        }
        k += 1;
    }
    proof {
        let ds = cells_den(cs@);
        assert forall|b: BufferId| #[trigger] cells_touch(ds, b) implies good(
            *f,
            es@,
            lo as int,
            hi as int,
            b,
        ) by {
            assert(forall|x: int|
                0 <= x < ds.len() && ((#[trigger] ds[x]).buffer == b || affine_uses_buffer(
                    ds[x].offset,
                    b,
                )) ==> affine_good(*f, es@, lo as int, hi as int, ds[x].offset));
        }
    }
    true
}

fn check_view_on_event_devices(
    f: &FrameData,
    es: &[EventData],
    lo: usize,
    hi: usize,
    v: &ViewData,
    steps: &mut u64,
    fail: &mut Fail,
) -> (ok: bool)
    requires
        frame_allocs_ok(*f),
        lo <= hi <= es@.len(),
    ensures
        ok ==> view_good(*f, es@, lo as int, hi as int, v.den()),
{
    proof {
        lemma_view_den(*v);
    }
    if !check_cells_on_event_devices(f, es, lo, hi, &v.cells, steps, fail)
        || !check_cells_on_event_devices(f, es, lo, hi, &v.write_units, steps, fail)
        || !check_affines_on_event_devices(f, es, lo, hi, &v.guards, steps, fail) {
        return false;
    }
    proof {
        let w = v.den();
        assert forall|b: BufferId| #[trigger] view_touches(w, b) implies good(
            *f,
            es@,
            lo as int,
            hi as int,
            b,
        ) by {
            if !cells_touch(w.cells, b) && !cells_touch(w.write_units, b) {
                assert(forall|k: int|
                    0 <= k < w.guards.len() && affine_uses_buffer(#[trigger] w.guards[k], b)
                        ==> affine_good(*f, es@, lo as int, hi as int, w.guards[k]));
            }
        }
    }
    true
}

fn check_views_on_event_devices(
    f: &FrameData,
    es: &[EventData],
    lo: usize,
    hi: usize,
    vs: &[ViewData],
    steps: &mut u64,
    fail: &mut Fail,
) -> (ok: bool)
    requires
        frame_allocs_ok(*f),
        lo <= hi <= es@.len(),
    ensures
        ok ==> forall|k: int|
            0 <= k < vs@.len() ==> view_good(
                *f,
                es@,
                lo as int,
                hi as int,
                #[trigger] views_den(vs@)[k],
            ),
{
    let mut k: usize = 0;
    while k < vs.len()
        invariant
            frame_allocs_ok(*f),
            lo <= hi <= es@.len(),
            k <= vs@.len(),
            forall|x: int|
                0 <= x < k ==> view_good(
                    *f,
                    es@,
                    lo as int,
                    hi as int,
                    #[trigger] views_den(vs@)[x],
                ),
        decreases vs@.len() - k,
    {
        *steps = steps.saturating_add(1);
        assert(views_den(vs@)[k as int] == vs@[k as int].den());
        if !check_view_on_event_devices(f, es, lo, hi, &vs[k], steps, fail) {
            return false;
        }
        k += 1;
    }
    true
}

fn check_fact_on_event_devices(
    f: &FrameData,
    es: &[EventData],
    lo: usize,
    hi: usize,
    a: &AssertData,
    steps: &mut u64,
    fail: &mut Fail,
) -> (ok: bool)
    requires
        frame_allocs_ok(*f),
        lo <= hi <= es@.len(),
    ensures
        ok ==> fact_good(*f, es@, lo as int, hi as int, a.den()),
{
    proof {
        reveal(AssertData::den);
    }
    match a {
        AssertData::Stores { view, target } => check_view_on_event_devices(
            f,
            es,
            lo,
            hi,
            view,
            steps,
            fail,
        ) && check_affine_on_event_devices(f, es, lo, hi, &target.group, steps, fail)
            && check_affine_on_event_devices(f, es, lo, hi, &target.index, steps, fail)
            && check_affine_on_event_devices(f, es, lo, hi, &target.element, steps, fail),
        AssertData::AllHold { guards, conclusion, .. } => {
            let ok = check_affine_on_event_devices(f, es, lo, hi, conclusion, steps, fail)
                && check_affines_on_event_devices(f, es, lo, hi, guards, steps, fail);
            proof {
                if ok {
                    lemma_guarded_good(
                        *f,
                        es@,
                        lo as int,
                        hi as int,
                        affines_den(guards@),
                        conclusion.den(),
                    );
                }
            }
            ok
        },
        AssertData::Distinct { guards, value, .. } => {
            let ok = check_affine_on_event_devices(f, es, lo, hi, value, steps, fail)
                && check_affines_on_event_devices(f, es, lo, hi, guards, steps, fail);
            proof {
                if ok {
                    lemma_guarded_good(
                        *f,
                        es@,
                        lo as int,
                        hi as int,
                        affines_den(guards@),
                        value.den(),
                    );
                }
            }
            ok
        },
        AssertData::Apart { left, right } => {
            let ok = check_affine_on_event_devices(f, es, lo, hi, &left.value, steps, fail)
                && check_affines_on_event_devices(f, es, lo, hi, &left.guards, steps, fail)
                && check_affine_on_event_devices(f, es, lo, hi, &right.value, steps, fail)
                && check_affines_on_event_devices(f, es, lo, hi, &right.guards, steps, fail);
            proof {
                if ok {
                    lemma_guarded_good(
                        *f,
                        es@,
                        lo as int,
                        hi as int,
                        affines_den(left.guards@),
                        left.value.den(),
                    );
                    lemma_guarded_good(
                        *f,
                        es@,
                        lo as int,
                        hi as int,
                        affines_den(right.guards@),
                        right.value.den(),
                    );
                }
            }
            ok
        },
    }
}

proof fn lemma_guarded_good(
    f: FrameData,
    es: Seq<EventData>,
    lo: int,
    hi: int,
    gs: Seq<Affine>,
    c: Affine,
)
    requires
        affine_good(f, es, lo, hi, c),
        forall|k: int| 0 <= k < gs.len() ==> affine_good(f, es, lo, hi, #[trigger] gs[k]),
    ensures
        forall|b: BufferId|
            #![trigger affine_uses_buffer(c, b)]
            #![trigger good(f, es, lo, hi, b)]
            (affine_uses_buffer(c, b) || exists|k: int|
                0 <= k < gs.len() && affine_uses_buffer(#[trigger] gs[k], b)) ==> good(
                f,
                es,
                lo,
                hi,
                b,
            ),
{
    assert forall|b: BufferId|
        #![trigger affine_uses_buffer(c, b)]
        #![trigger good(f, es, lo, hi, b)]
        (affine_uses_buffer(c, b) || exists|k: int|
            0 <= k < gs.len() && affine_uses_buffer(#[trigger] gs[k], b)) implies good(
        f,
        es,
        lo,
        hi,
        b,
    ) by {
        if !affine_uses_buffer(c, b) {
            let k = choose|k: int| 0 <= k < gs.len() && affine_uses_buffer(#[trigger] gs[k], b);
            assert(affine_good(f, es, lo, hi, gs[k]));
        }
    }
}

fn check_facts_on_event_devices(
    f: &FrameData,
    es: &[EventData],
    lo: usize,
    hi: usize,
    fs: &[AssertData],
    steps: &mut u64,
    fail: &mut Fail,
) -> (ok: bool)
    requires
        frame_allocs_ok(*f),
        lo <= hi <= es@.len(),
    ensures
        ok ==> forall|k: int|
            0 <= k < fs@.len() ==> fact_good(
                *f,
                es@,
                lo as int,
                hi as int,
                #[trigger] asserts_den(fs@)[k],
            ),
{
    let mut k: usize = 0;
    while k < fs.len()
        invariant
            frame_allocs_ok(*f),
            lo <= hi <= es@.len(),
            k <= fs@.len(),
            forall|x: int|
                0 <= x < k ==> fact_good(
                    *f,
                    es@,
                    lo as int,
                    hi as int,
                    #[trigger] asserts_den(fs@)[x],
                ),
        decreases fs@.len() - k,
    {
        *steps = steps.saturating_add(1);
        assert(asserts_den(fs@)[k as int] == fs@[k as int].den());
        if !check_fact_on_event_devices(f, es, lo, hi, &fs[k], steps, fail) {
            return false;
        }
        k += 1;
    }
    true
}

// ---------------------------------------------------------------- Events
/// Event `j`, its views and its integer facts, against its own launches.
fn check_event_on_devices(
    f: &FrameData,
    es: &[EventData],
    j: usize,
    steps: &mut u64,
    fail: &mut Fail,
) -> (ok: bool)
    requires
        frame_allocs_ok(*f),
        j < es@.len(),
    ensures
        ok ==> event_on_devices(f.den(), es@[j as int].den()),
{
    let e = &es[j];
    let n = es.len();
    assert(j + 1 <= n);
    fail.event = Some(j as u64);
    if !check_views_on_event_devices(f, es, j, j + 1, &e.reads, steps, fail)
        || !check_views_on_event_devices(f, es, j, j + 1, &e.writes, steps, fail) {
        if !fail.missing {
            fail.cause = view_off_device();
        }
        return false;
    }
    if !check_facts_on_event_devices(f, es, j, j + 1, &e.int_pre, steps, fail)
        || !check_facts_on_event_devices(f, es, j, j + 1, &e.int_post, steps, fail) {
        if !fail.missing {
            fail.cause = fact_off_device();
        }
        return false;
    }
    proof {
        lemma_event_den(*e);
        let (d, lo, hi) = (e.den(), j as int, j + 1);
        assert(d.launches.len() == e.launches@.len());
        assert forall|b: BufferId| #[trigger]
            event_touches(d, b) implies f.den().buffers.contains_key(b) && may_touch(
            d,
            buffer_device(f.den(), b),
        ) by {
            assert(good(*f, es@, lo, hi, b)) by {
                if exists|k: int| 0 <= k < d.reads.len() && view_touches(#[trigger] d.reads[k], b) {
                    assert(forall|k: int|
                        0 <= k < d.reads.len() && view_touches(#[trigger] d.reads[k], b)
                            ==> view_good(*f, es@, lo, hi, views_den(e.reads@)[k]));
                } else {
                    assert(forall|k: int|
                        0 <= k < d.writes.len() && view_touches(#[trigger] d.writes[k], b)
                            ==> view_good(*f, es@, lo, hi, views_den(e.writes@)[k]));
                }
            }
        }
        assert forall|b: BufferId| #[trigger]
            event_states(d, b) implies f.den().buffers.contains_key(b) && may_touch(
            d,
            buffer_device(f.den(), b),
        ) by {
            assert(good(*f, es@, lo, hi, b)) by {
                if exists|k: int|
                    0 <= k < d.int_pre.len() && fact_loads(#[trigger] d.int_pre[k], b) {
                    assert(forall|k: int|
                        0 <= k < d.int_pre.len() && fact_loads(#[trigger] d.int_pre[k], b)
                            ==> fact_good(*f, es@, lo, hi, asserts_den(e.int_pre@)[k]));
                } else {
                    assert(forall|k: int|
                        0 <= k < d.int_post.len() && fact_loads(#[trigger] d.int_post[k], b)
                            ==> fact_good(*f, es@, lo, hi, asserts_den(e.int_post@)[k]));
                }
            }
        }
    }
    true
}

// ---------------------------------------------------------------- A contract cites only what its
// events touch
/// An affine term loads `b`, exactly.
fn check_affine_loads(a: &AffineData, b: u64, steps: &mut u64) -> (r: bool)
    ensures
        r ==> affine_uses_buffer(a.den(), BufferId(b as nat)),
{
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            k <= a.words@.len(),
        decreases a.words@.len() - k,
    {
        *steps = steps.saturating_add(1);
        if a.words[k].1.buffer.0 == b {
            assert(a.den().words[k as int] == (
                a.words@[k as int].0 as int,
                a.words@[k as int].1.den(),
            ));
            return true;
        }
        k += 1;
    }
    false
}

/// A cell of `cs` lies in `b` or loads it.
fn check_cells_touch(cs: &[CellData], b: u64, steps: &mut u64) -> (r: bool)
    ensures
        r ==> cells_touch(cells_den(cs@), BufferId(b as nat)),
{
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            k <= cs@.len(),
        decreases cs@.len() - k,
    {
        *steps = steps.saturating_add(1);
        assert(cells_den(cs@)[k as int] == cs@[k as int].den());
        if cs[k].buffer.0 == b || check_affine_loads(&cs[k].offset, b, steps) {
            return true;
        }
        k += 1;
    }
    false
}

/// A cell of `cs` lies in `b`.
fn check_cells_in_buffer(cs: &[CellData], b: u64, steps: &mut u64) -> (r: bool)
    ensures
        r ==> cells_in(cells_den(cs@), BufferId(b as nat)),
{
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            k <= cs@.len(),
        decreases cs@.len() - k,
    {
        *steps = steps.saturating_add(1);
        assert(cells_den(cs@)[k as int] == cs@[k as int].den());
        if cs[k].buffer.0 == b {
            return true;
        }
        k += 1;
    }
    false
}

/// View `v` touches `b`.
fn check_view_touches(v: &ViewData, b: u64, steps: &mut u64) -> (r: bool)
    ensures
        r ==> view_touches(v.den(), BufferId(b as nat)),
{
    proof {
        lemma_view_den(*v);
    }
    if check_cells_touch(&v.cells, b, steps) || check_cells_touch(&v.write_units, b, steps) {
        return true;
    }
    let mut k: usize = 0;
    while k < v.guards.len()
        invariant
            k <= v.guards@.len(),
        decreases v.guards@.len() - k,
    {
        proof {
            lemma_view_den(*v);
        }
        assert(v.den().guards[k as int] == v.guards@[k as int].den());
        if check_affine_loads(&v.guards[k], b, steps) {
            return true;
        }
        k += 1;
    }
    false
}

/// Number `i` of `n` places, counted from place `near` on and round again.
pub(crate) fn from_near(near: usize, i: usize, n: usize) -> (r: usize)
    requires
        i < n,
    ensures
        r < n,
{
    let from = if near < n {
        near
    } else {
        0
    };
    if i < n - from {
        from + i
    } else {
        i - (n - from)
    }
}

/// Some event of `k` reads `b`.
fn check_events_read(k: &ContractData, b: u64, steps: &mut u64) -> (r: bool)
    ensures
        r ==> events_read(k.den(), BufferId(b as nat)),
{
    let mut near: usize = 0;
    check_events_read_near(k, b, &mut near, steps)
}

/// The same, looked for from the read `near` on, which becomes the one that is found: who asks for
/// one buffer after the other in the order of the reads finds each at once. Nothing rests on
/// `near`.
fn check_events_read_near(k: &ContractData, b: u64, near: &mut usize, steps: &mut u64) -> (r: bool)
    ensures
        r ==> events_read(k.den(), BufferId(b as nat)),
{
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
        decreases k.events@.len() - j,
    {
        let rs = &k.events[j].reads;
        let mut i: usize = 0;
        while i < rs.len()
            invariant
                i <= rs@.len(),
                *rs == k.events@[j as int].reads,
                j < k.events@.len(),
            decreases rs@.len() - i,
        {
            let r = from_near(*near, i, rs.len());
            if check_view_touches(&rs[r], b, steps) {
                proof {
                    lemma_contract_den(*k);
                    lemma_event_den(k.events@[j as int]);
                }
                assert(k.den().events[j as int] == k.events@[j as int].den());
                assert(k.den().events[j as int].reads[r as int] == rs@[r as int].den());
                *near = r;
                return true;
            }
            i += 1;
        }
        j += 1;
    }
    false
}

/// Some event of `k` writes `b` through a write unit; looked for as `check_events_read_near` does.
fn check_events_write(k: &ContractData, b: u64, near: &mut usize, steps: &mut u64) -> (r: bool)
    ensures
        r ==> events_write(k.den(), BufferId(b as nat)),
{
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
        decreases k.events@.len() - j,
    {
        let ws = &k.events[j].writes;
        let mut i: usize = 0;
        while i < ws.len()
            invariant
                i <= ws@.len(),
                *ws == k.events@[j as int].writes,
                j < k.events@.len(),
            decreases ws@.len() - i,
        {
            let r = from_near(*near, i, ws.len());
            if check_cells_in_buffer(&ws[r].write_units, b, steps) {
                proof {
                    lemma_contract_den(*k);
                    lemma_event_den(k.events@[j as int]);
                    lemma_view_den(ws@[r as int]);
                }
                assert(k.den().events[j as int] == k.events@[j as int].den());
                assert(k.den().events[j as int].writes[r as int] == ws@[r as int].den());
                assert(k.den().events[j as int].writes[r as int].write_units == cells_den(
                    ws@[r as int].write_units@,
                ));
                assert(cells_in(
                    k.den().events[j as int].writes[r as int].write_units,
                    BufferId(b as nat),
                ));
                *near = r;
                return true;
            }
            i += 1;
        }
        j += 1;
    }
    false
}

/// The contract may cite an index word or a count of `b`: an event reads it, or a fact that ties it
/// to what one reads.
spec fn known(k: KernelContract, b: BufferId) -> bool {
    events_read(k, b) || events_ask(k, b)
}

/// A buffer that the term loads and an event of `k` reads.
fn find_loaded_buffer_that_is_read(k: &ContractData, a: &AffineData, steps: &mut u64) -> (r: Option<
    u64,
>)
    ensures
        r matches Some(b) ==> affine_uses_buffer(a.den(), BufferId(b as nat)) && events_read(
            k.den(),
            BufferId(b as nat),
        ),
{
    let mut x: usize = 0;
    while x < a.words.len()
        invariant
            x <= a.words@.len(),
        decreases a.words@.len() - x,
    {
        let b = a.words[x].1.buffer.0;
        if check_events_read(k, b, steps) {
            assert(a.den().words[x as int] == (
                a.words@[x as int].0 as int,
                a.words@[x as int].1.den(),
            ));
            return Some(b);
        }
        x += 1;
    }
    None
}

/// The same of a term and its guards.
fn find_guarded_buffer_that_is_read(
    k: &ContractData,
    gs: &[AffineData],
    a: &AffineData,
    steps: &mut u64,
) -> (r: Option<u64>)
    ensures
        r matches Some(b) ==> guarded_loads(gs@, *a, BufferId(b as nat)) && events_read(
            k.den(),
            BufferId(b as nat),
        ),
{
    if let Some(b) = find_loaded_buffer_that_is_read(k, a, steps) {
        return Some(b);
    }
    let mut g: usize = 0;
    while g < gs.len()
        invariant
            g <= gs@.len(),
        decreases gs@.len() - g,
    {
        assert(affines_den(gs@)[g as int] == gs@[g as int].den());
        if let Some(b) = find_loaded_buffer_that_is_read(k, &gs[g], steps) {
            return Some(b);
        }
        g += 1;
    }
    None
}

/// The term or one of its guards loads a word of `b`.
spec fn guarded_loads(gs: Seq<AffineData>, a: AffineData, b: BufferId) -> bool {
    affine_uses_buffer(a.den(), b) || exists|g: int|
        0 <= g < affines_den(gs).len() && affine_uses_buffer(#[trigger] affines_den(gs)[g], b)
}

/// `guarded_loads`, computed.
fn check_guarded_loads(gs: &[AffineData], a: &AffineData, b: u64, steps: &mut u64) -> (r: bool)
    ensures
        r ==> guarded_loads(gs@, *a, BufferId(b as nat)),
{
    if check_affine_loads(a, b, steps) {
        return true;
    }
    let mut g: usize = 0;
    while g < gs.len()
        invariant
            g <= gs@.len(),
        decreases gs@.len() - g,
    {
        assert(affines_den(gs@)[g as int] == gs@[g as int].den());
        if check_affine_loads(&gs[g], b, steps) {
            return true;
        }
        g += 1;
    }
    false
}

/// The term of fact `a`, of either side where it has two, or one of its guards loads a word of `b`;
/// a stored value does not count.
spec fn fact_has(a: AssertData, b: BufferId) -> bool {
    match a {
        AssertData::Stores { .. } => false,
        AssertData::AllHold { guards, conclusion, .. } => guarded_loads(guards@, conclusion, b),
        AssertData::Distinct { guards, value, .. } => guarded_loads(guards@, value, b),
        AssertData::Apart { left, right } => guarded_loads(left.guards@, left.value, b)
            || guarded_loads(right.guards@, right.value, b),
    }
}

/// Then the core's fact loads one.
proof fn lemma_fact_has(a: AssertData, b: BufferId)
    requires
        fact_has(a, b),
    ensures
        fact_loads(a.den(), b),
{
    reveal(AssertData::den);
    match a {
        AssertData::AllHold { guards, conclusion, .. } => {
            assert(a.den()->AllHold_guards == affines_den(guards@));
        },
        AssertData::Distinct { guards, value, .. } => {
            assert(a.den()->Distinct_guards == affines_den(guards@));
        },
        AssertData::Apart { left, right } => {
            assert(a.den()->Apart_left == left.den());
            assert(a.den()->Apart_right == right.den());
            assert(left.den().guards == affines_den(left.guards@) && left.den().value
                == left.value.den());
            assert(right.den().guards == affines_den(right.guards@) && right.den().value
                == right.value.den());
        },
        AssertData::Stores { .. } => {},
    }
}

/// Fact `a` is about words of `b` and of a buffer that an event of `k` reads. A stored value is no
/// such fact.
fn check_fact_ties_to_read(k: &ContractData, a: &AssertData, b: u64, steps: &mut u64) -> (r: bool)
    ensures
        r ==> fact_loads(a.den(), BufferId(b as nat)) && exists|read: BufferId| #[trigger]
            events_read(k.den(), read) && fact_loads(a.den(), read),
{
    let ties = match a {
        AssertData::Stores { .. } => false,
        AssertData::AllHold { guards, conclusion, .. } => check_guarded_loads(
            guards,
            conclusion,
            b,
            steps,
        ) && find_guarded_buffer_that_is_read(k, guards, conclusion, steps).is_some(),
        AssertData::Distinct { guards, value, .. } => check_guarded_loads(guards, value, b, steps)
            && find_guarded_buffer_that_is_read(k, guards, value, steps).is_some(),
        AssertData::Apart { left, right } => (check_guarded_loads(
            &left.guards,
            &left.value,
            b,
            steps,
        ) || check_guarded_loads(&right.guards, &right.value, b, steps)) && (
        find_guarded_buffer_that_is_read(k, &left.guards, &left.value, steps).is_some()
            || find_guarded_buffer_that_is_read(k, &right.guards, &right.value, steps).is_some()),
    };
    proof {
        assert forall|x: BufferId| fact_has(*a, x) implies #[trigger] fact_loads(a.den(), x) by {
            lemma_fact_has(*a, x);
        }
    }
    ties
}

/// A fact of event `j` that ties `b` to a buffer that is read is one that `events_ask` names.
proof fn lemma_asked(k: ContractData, j: int, f: int, b: BufferId)
    requires
        0 <= j < k.events@.len(),
        0 <= f < k.events@[j].int_pre@.len(),
        fact_loads(k.events@[j].int_pre@[f].den(), b),
        exists|read: BufferId| #[trigger]
            events_read(k.den(), read) && fact_loads(k.events@[j].int_pre@[f].den(), read),
    ensures
        events_ask(k.den(), b),
{
    reveal(events_ask);
    lemma_contract_den(k);
    lemma_event_den(k.events@[j]);
    let read = choose|read: BufferId| #[trigger]
        events_read(k.den(), read) && fact_loads(k.events@[j].int_pre@[f].den(), read);
    assert(k.den().events[j] == k.events@[j].den());
    assert(k.den().events[j].int_pre[f] == k.events@[j].int_pre@[f].den());
    assert(events_read(k.den(), read));
}

/// An event of `k` asks for such a fact (`events_ask`).
fn check_events_ask(k: &ContractData, b: u64, steps: &mut u64) -> (r: bool)
    ensures
        r ==> events_ask(k.den(), BufferId(b as nat)),
{
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
        decreases k.events@.len() - j,
    {
        let fs = &k.events[j].int_pre;
        let mut f: usize = 0;
        while f < fs.len()
            invariant
                f <= fs@.len(),
                *fs == k.events@[j as int].int_pre,
                j < k.events@.len(),
            decreases fs@.len() - f,
        {
            if check_fact_ties_to_read(k, &fs[f], b, steps) {
                proof {
                    lemma_asked(*k, j as int, f as int, BufferId(b as nat));
                }
                return true;
            }
            f += 1;
        }
        j += 1;
    }
    false
}

/// Exec-side summary of what `check_cites_own_events` checked, part by part (over the listed
/// contract, not its denotation).
pub closed spec fn inputs_cited(k: ContractData) -> bool {
    &&& forall|y: int, b: BufferId|
        0 <= y < k.inputs@.len() && #[trigger] cells_in(k.inputs@[y].view.den().cells, b)
            ==> events_read(k.den(), b)
    &&& forall|y: int, b: BufferId|
        0 <= y < k.inputs@.len() && #[trigger] view_touches(k.inputs@[y].view.den(), b) ==> known(
            k.den(),
            b,
        )
    &&& forall|y: int, b: BufferId|
        0 <= y < k.inputs@.len() && #[trigger] affine_uses_buffer(k.inputs@[y].members.den(), b)
            ==> known(k.den(), b)
    &&& forall|y: int, g: int, b: BufferId|
        0 <= y < k.inputs@.len() && 0 <= g < k.inputs@[y].zero@.len()
            && #[trigger] affine_uses_buffer(affines_den(k.inputs@[y].zero@)[g], b) ==> known(
            k.den(),
            b,
        )
}

pub closed spec fn body_cited(k: ContractData) -> bool {
    &&& forall|y: int, b: BufferId|
        0 <= y < k.body@.len() && #[trigger] affine_uses_buffer(k.body@[y].len.den(), b) ==> known(
            k.den(),
            b,
        )
    &&& forall|y: int| 0 <= y < k.body@.len() ==> args_cited(k, #[trigger] k.body@[y].args@)
}

spec fn args_cited(k: ContractData, args: Seq<OperandData>) -> bool {
    forall|a: int, b: BufferId|
        0 <= a < args.len() && #[trigger] operand_loads(args[a].den(), b) ==> known(k.den(), b)
}

pub closed spec fn outputs_cited(k: ContractData) -> bool {
    &&& forall|y: int, b: BufferId|
        0 <= y < k.outputs@.len() && #[trigger] output_loads(k.outputs@[y].den(), b) ==> known(
            k.den(),
            b,
        )
    &&& forall|y: int, b: BufferId|
        0 <= y < k.outputs@.len() && #[trigger] cells_in(k.outputs@[y].view.den().write_units, b)
            ==> events_write(k.den(), b)
}

// ---------------------------------------------------------------- Units and plans
pub closed spec fn unit_on_devices(f: ArgFrame, k: KernelContract) -> bool {
    cites_its_events(k) && peers_copy_only(k) && forall|j: int|
        0 <= j < k.events.len() ==> event_on_devices(f, #[trigger] k.events[j])
}

/// Only a contract with no body names a peer.
fn check_peers_only_copy(k: &ContractData, steps: &mut u64, fail: &mut Fail) -> (ok: bool)
    ensures
        ok ==> peers_copy_only(k.den()),
{
    proof {
        lemma_contract_den(*k);
    }
    if k.body.is_empty() {
        return true;
    }
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            k.body@.len() > 0,
            k.den().events.len() == k.events@.len(),
            forall|x: int|
                0 <= x < k.events@.len() ==> #[trigger] k.den().events[x] == k.events@[x].den(),
            forall|x: int, l: int|
                0 <= x < j && 0 <= l < k.den().events[x].launches.len() ==> (
                #[trigger] k.den().events[x].launches[l]).peer is None,
        decreases k.events@.len() - j,
    {
        let ls = &k.events[j].launches;
        proof {
            lemma_event_den(k.events@[j as int]);
        }
        let mut l: usize = 0;
        while l < ls.len()
            invariant
                j < k.events@.len(),
                *ls == k.events@[j as int].launches,
                l <= ls@.len(),
                k.den().events.len() == k.events@.len(),
                forall|x: int|
                    0 <= x < k.events@.len() ==> #[trigger] k.den().events[x] == k.events@[x].den(),
                k.events@[j as int].den().launches.len() == ls@.len(),
                forall|i: int|
                    0 <= i < ls@.len() ==> #[trigger] k.events@[j as int].den().launches[i]
                        == ls@[i].den(),
                forall|x: int, y: int|
                    0 <= x < j && 0 <= y < k.den().events[x].launches.len() ==> (
                    #[trigger] k.den().events[x].launches[y]).peer is None,
                forall|y: int|
                    0 <= y < l ==> (#[trigger] k.events@[j as int].den().launches[y]).peer is None,
            decreases ls@.len() - l,
        {
            *steps = steps.saturating_add(1);
            proof {
                lemma_launch_den(ls@[l as int]);
            }
            if ls[l].peer.is_some() {
                fail.cause = peer_in_kernel();
                fail.event = Some(j as u64);
                return false;
            }
            l += 1;
        }
        j += 1;
    }
    true
}

/// Every event of `k` touches only its launches' devices.
fn check_events_on_devices(
    f: &FrameData,
    k: &ContractData,
    steps: &mut u64,
    fail: &mut Fail,
) -> (ok: bool)
    requires
        frame_allocs_ok(*f),
    ensures
        ok ==> forall|x: int|
            0 <= x < k.den().events.len() ==> event_on_devices(
                f.den(),
                #[trigger] k.den().events[x],
            ),
{
    proof {
        lemma_contract_events_den(*k);
    }
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            frame_allocs_ok(*f),
            j <= k.events@.len(),
            k.den().events.len() == k.events@.len(),
            forall|x: int| 0 <= x < j ==> event_on_devices(f.den(), #[trigger] k.den().events[x]),
        decreases k.events@.len() - j,
    {
        *steps = steps.saturating_add(1);
        proof {
            lemma_contract_events_den(*k);
        }
        if !check_event_on_devices(f, &k.events, j, steps, fail) {
            return false;
        }
        j += 1;
    }
    true
}

fn check_unit_on_devices(f: &FrameData, k: &ContractData, steps: &mut u64, fail: &mut Fail) -> (ok:
    bool)
    requires
        frame_allocs_ok(*f),
    ensures
        ok ==> unit_on_devices(f.den(), k.den()),
{
    check_cites_own_events(k, steps, fail) && check_peers_only_copy(k, steps, fail)
        && check_events_on_devices(f, k, steps, fail)
}

/// Every unit of plan `p`, whose contracts are `cs`: on its devices (`unit_on_devices`), and its
/// launches well formed against the device table `ds` (`contract_args_ok`, the check of the core's
/// `event_launches_ok`).
pub closed spec fn plan_on_devices(
    ds: Seq<DeviceInfo>,
    p: PlanData,
    cs: Seq<ContractData>,
) -> bool {
    forall|u: int|
        0 <= u < p.units@.len() ==> (#[trigger] p.units@[u]).contract.0 < cs.len()
            && unit_on_devices(p.frame.den(), cs[p.units@[u].contract.0 as int].den())
            && contract_args_ok(ds, p.frame, cs[p.units@[u].contract.0 as int])
}

/// **The device check of plan `q`**, sound; the refusal names the plan, the unit and the clause.
pub fn check_plan_on_devices(
    devices: &Vec<DeviceData>,
    p: &PlanData,
    q: usize,
    cs: &[ContractData],
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        forall|x: int| 0 <= x < p.units@.len() ==> (#[trigger] p.units@[x]).contract.0 < cs@.len(),
        frame_allocs_ok(p.frame),
    ensures
        r is Ok ==> plan_on_devices(devices@.map_values(|x: DeviceData| x.den()), *p, cs@),
{
    let ghost ds = devices@.map_values(|x: DeviceData| x.den());
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            u <= p.units@.len(),
            ds == devices@.map_values(|x: DeviceData| x.den()),
            forall|x: int|
                0 <= x < u ==> (#[trigger] p.units@[x]).contract.0 < cs@.len() && unit_on_devices(
                    p.frame.den(),
                    cs@[p.units@[x].contract.0 as int].den(),
                ) && contract_args_ok(ds, p.frame, cs@[p.units@[x].contract.0 as int]),
            forall|x: int|
                0 <= x < p.units@.len() ==> (#[trigger] p.units@[x]).contract.0 < cs@.len(),
            frame_allocs_ok(p.frame),
        decreases p.units@.len() - u,
    {
        *steps = steps.saturating_add(1);
        let c = p.units[u].contract.0;
        let mut fail = Fail {
            cause: "",
            missing: false,
            unit: Some(UnitIx(u as u64)),
            event: None,
            buffer: None,
            near: (0, 0),
        };
        if !check_unit_on_devices(&p.frame, &cs[c as usize], steps, &mut fail) {
            let mut values = Vec::new();
            if let Some(e) = fail.event {
                values.push(e as i64);
            }
            return Err(
                Refusal::Failed {
                    rule: Rule::Devices,
                    cause: fail.cause,
                    site: Site {
                        plan: Some(q as u64),
                        unit: fail.unit,
                        buffer: fail.buffer,
                        ..Site::none()
                    },
                    values,
                },
            );
        }
        let at = Site { plan: Some(q as u64), unit: Some(UnitIx(u as u64)), ..Site::none() };
        check_args(devices, &p.frame, &cs[c as usize], at, steps)?;
        u += 1;
    }
    Ok(())
}

pub proof fn lemma_unit_contract(x: DeploymentData, q: int, u: int)
    requires
        0 <= q < x.plans@.len(),
        0 <= u < x.plans@[q].units@.len(),
        x.plans@[q].units@[u].contract.0 < x.contracts@.len(),
    ensures
        contract_of(x.den(), q as nat, u)
            == x.contracts@[x.plans@[q].units@[u].contract.0 as int].den(),
        x.den().plans[q].frame == x.plans@[q].frame.den(),
{
    let p = x.plans@[q];
    lemma_plan_den(p);
    assert(x.den().plans[q] == p.den());
    assert(p.den().units[u] == p.units@[u].den());
    assert(x.den().contracts.contains_key(ContractId(p.units@[u].contract.0 as nat)));
}

/// **Every plan passes, so the deployment keeps the rule.**
pub proof fn lemma_launches(x: DeploymentData)
    requires
        forall|q: int|
            0 <= q < x.plans@.len() ==> plan_on_devices(
                x.den().devices,
                #[trigger] x.plans@[q],
                x.contracts@,
            ),
    ensures
        events_touch_own_devices(x.den()),
{
    let d = x.den();
    assert forall|q: int, u: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() implies cites_its_events(
        #[trigger] contract_of(d, q as nat, u),
    ) && peers_copy_only(contract_of(d, q as nat, u)) by {
        lemma_unit_at(x, q, u);
    }
    assert forall|q: int, u: int, j: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() implies event_on_devices(
        d.plans[q].frame,
        #[trigger] contract_of(d, q as nat, u).events[j],
    ) && contract_of(d, q as nat, u).events[j].launches.len() > 0 && event_launches_ok(
        d.devices,
        d.plans[q].frame,
        contract_of(d, q as nat, u).events[j],
    ) by {
        lemma_unit_at(x, q, u);
        let k = x.contracts@[x.plans@[q].units@[u].contract.0 as int];
        lemma_contract_events_den(k);
        lemma_contract_args(d.devices, x.plans@[q].frame, k, j);
    }
}

/// Unit `u` of plan `q`: its contract is listed, on its devices, its launches well formed, and the
/// core's view of it is the data's.
proof fn lemma_unit_at(x: DeploymentData, q: int, u: int)
    requires
        forall|q: int|
            0 <= q < x.plans@.len() ==> plan_on_devices(
                x.den().devices,
                #[trigger] x.plans@[q],
                x.contracts@,
            ),
        0 <= q < x.den().plans.len(),
        0 <= u < x.den().plans[q].units.len(),
    ensures
        q < x.plans@.len() && u < x.plans@[q].units@.len() && x.plans@[q].units@[u].contract.0
            < x.contracts@.len(),
        unit_on_devices(
            x.plans@[q].frame.den(),
            x.contracts@[x.plans@[q].units@[u].contract.0 as int].den(),
        ),
        contract_args_ok(
            x.den().devices,
            x.plans@[q].frame,
            x.contracts@[x.plans@[q].units@[u].contract.0 as int],
        ),
        contract_of(x.den(), q as nat, u)
            == x.contracts@[x.plans@[q].units@[u].contract.0 as int].den(),
        x.den().plans[q].frame == x.plans@[q].frame.den(),
{
    lemma_plan_den(x.plans@[q]);
    assert(x.den().plans[q] == x.plans@[q].den());
    assert(plan_on_devices(x.den().devices, x.plans@[q], x.contracts@));
    lemma_unit_contract(x, q, u);
}

// ---------------------------------------------------------------- The deployment
/// **The device check** (`Rule::Devices`): `Ok` means every plan keeps `events_touch_own_devices`;
/// otherwise the first plan that fails.
pub fn check_devices(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
    ensures
        r is Ok ==> events_touch_own_devices(d.den()) && devices_ok(d.den()),
{
    check_device_table(d, steps)?;
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            input_bounds_ok(*d),
            forall|x: int|
                0 <= x < q ==> plan_on_devices(
                    d.den().devices,
                    #[trigger] d.plans@[x],
                    d.contracts@,
                ),
        decreases d.plans@.len() - q,
    {
        proof {
            assert forall|x: int| 0 <= x < d.plans@[q as int].units@.len() implies (
            #[trigger] d.plans@[q as int].units@[x]).contract.0 < d.contracts@.len() by {
                lemma_bounds_unit(*d, q as int, x);
            }
            assert forall|b: int| 0 <= b < d.plans@[q as int].frame.buffers@.len() implies (
            #[trigger] d.plans@[q as int].frame.buffers@[b]).alloc
                < d.plans@[q as int].frame.allocs@.len() by {
                lemma_bounds_buffer(*d, q as int, b);
            }
        }
        check_plan_on_devices(&d.devices, &d.plans[q], q, &d.contracts, steps)?;
        q += 1;
    }
    proof {
        lemma_launches(*d);
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests;
