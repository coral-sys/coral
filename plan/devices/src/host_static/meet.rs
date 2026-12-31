//! **Two copies on two devices never share a host allocation that one of them writes**
//! (`host_copies_meet`), decided plan by plan in two passes over the units.
//!
//! A copy here is an event of one launch that names a peer. The first pass keeps a row for each
//! allocation (`CopyWriters`): the device of every copy that writes a buffer of it while the
//! allocation is on the copy's peer, as none, one device, or several. The second pass looks up
//! every buffer each copy touches or states a fact about on its peer: the allocation's writers must
//! be none, or copies on the copy's own device alone. With it, two events where one writes an
//! allocation the other touches share a device (`share_card`), so a pair that no order joins
//! because it stands on two devices has no conflict.
#![allow(
    clippy::ptr_arg,
    reason = "the table is a Vec, and its view is what the statements read"
)]
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{buffer_in_alloc, input_bounds_ok, lemma_bounds_buffer, lemma_bounds_unit};
#[cfg(verus_keep_ghost)]
use crate::devices::{lemma_contract_den, lemma_unit_contract, lemma_view_den};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_launch_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_event_den;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // the core's view, not the trait behind `@`
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::event_writes_buffer;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::host_static::{copies_share_alloc, host_copies_meet};
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Two copies on two devices, one writing a host allocation the other touches or states a fact
/// about.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_HOST_COPIES_SHARE: &'static str =
    "two copies on two devices share a host allocation that one of them writes";

// ---------------------------------------------------------------- What the passes keep
/// The copies that write an allocation on its device: none, copies on one device, or copies on
/// several.
#[derive(Clone, Copy)]
pub enum CopyWriters {
    /// No copy writes it.
    Unwritten,
    /// Copies on this device alone write it.
    One(u64),
    /// Copies on two devices or more write it.
    Many,
}

/// The table allows that copies on device `dev` write allocation `a`.
spec fn covers(w: Seq<CopyWriters>, a: int, dev: u64) -> bool {
    0 <= a < w.len() && (w[a] is Many || w[a] == CopyWriters::One(dev))
}

/// The table says that no copy on a device other than `dev` writes allocation `a`.
spec fn only(w: Seq<CopyWriters>, a: int, dev: u64) -> bool {
    0 <= a < w.len() && (w[a] is Unwritten || w[a] == CopyWriters::One(dev))
}

/// Table `w1` allows all that table `w0` allows.
spec fn grows(w0: Seq<CopyWriters>, w1: Seq<CopyWriters>) -> bool {
    w0.len() == w1.len() && forall|a: int, dev: u64|
        covers(w0, a, dev) ==> #[trigger] covers(w1, a, dev)
}

/// The event's one launch names a peer: its device and the peer.
spec fn copy_of(e: EventData) -> Option<(u64, u64)> {
    if e.launches@.len() == 1 && e.launches@[0].peer is Some {
        Some((e.launches@[0].device, e.launches@[0].peer->0))
    } else {
        None
    }
}

/// Buffer `b` is listed, in a listed allocation on device `h`.
spec fn on_dev(f: FrameData, b: int, h: u64) -> bool {
    &&& 0 <= b < f.buffers@.len() && f.buffers@[b].alloc < f.allocs@.len()
    &&& f.allocs@[f.buffers@[b].alloc as int].device == h
}

/// Buffer `b`'s allocation.
spec fn alloc_of(f: FrameData, b: int) -> int {
    f.buffers@[b].alloc as int
}

/// Every write unit of copy `e` on its peer is allowed, with the copy's device.
#[verifier::opaque]
spec fn writes_noted(f: FrameData, w: Seq<CopyWriters>, e: EventData) -> bool {
    copy_of(e) matches Some(c) ==> forall|k: int, x: int|
        #![trigger e.writes@[k].write_units@[x]]
        0 <= k < e.writes@.len() && 0 <= x < e.writes@[k].write_units@.len() && on_dev(
            f,
            e.writes@[k].write_units@[x].buffer.0 as int,
            c.1,
        ) ==> covers(w, alloc_of(f, e.writes@[k].write_units@[x].buffer.0 as int), c.0)
}

/// Buffer `b` is not on peer `c.1`, or no copy on a device other than `c.0` writes its allocation.
spec fn fine(f: FrameData, w: Seq<CopyWriters>, c: (u64, u64), b: BufferId) -> bool {
    !on_dev(f, b.0 as int, c.1) || only(w, alloc_of(f, b.0 as int), c.0)
}

spec fn affine_fine(f: FrameData, w: Seq<CopyWriters>, c: (u64, u64), a: Affine) -> bool {
    forall|b: BufferId| #[trigger] affine_uses_buffer(a, b) ==> fine(f, w, c, b)
}

spec fn view_fine(f: FrameData, w: Seq<CopyWriters>, c: (u64, u64), v: View) -> bool {
    forall|b: BufferId| #[trigger] view_touches(v, b) ==> fine(f, w, c, b)
}

spec fn fact_fine(f: FrameData, w: Seq<CopyWriters>, c: (u64, u64), a: MemAssert) -> bool {
    forall|b: BufferId| #[trigger] fact_loads(a, b) ==> fine(f, w, c, b)
}

/// Every buffer copy `e` touches or states a fact about is fine for it.
#[verifier::opaque]
spec fn event_fine(f: FrameData, w: Seq<CopyWriters>, e: EventData) -> bool {
    copy_of(e) matches Some(c) ==> forall|b: BufferId|
        #![trigger event_touches(e.den(), b)]
        #![trigger event_states(e.den(), b)]
        event_touches(e.den(), b) || event_states(e.den(), b) ==> fine(f, w, c, b)
}

/// Event `j` of unit `u` of plan `p`.
spec fn event_at(d: DeploymentData, p: PlanData, u: int, j: int) -> EventData {
    d.contracts@[p.units@[u].contract.0 as int].events@[j]
}

/// Event `(u, j)` of plan `p` exists.
spec fn has_event(d: DeploymentData, p: PlanData, u: int, j: int) -> bool {
    0 <= u < p.units@.len() && 0 <= j < d.contracts@[p.units@[u].contract.0 as int].events@.len()
}

/// Table `w` notes every copy's writes in plan `p`, and every copy's buffers are fine against it.
spec fn table_ok(d: DeploymentData, p: PlanData, w: Seq<CopyWriters>) -> bool {
    forall|u: int, j: int|
        #![trigger event_at(d, p, u, j)]
        has_event(d, p, u, j) ==> writes_noted(p.frame, w, event_at(d, p, u, j)) && event_fine(
            p.frame,
            w,
            event_at(d, p, u, j),
        )
}

/// Plan `q` passes: some table is right for it.
#[verifier::opaque]
spec fn plan_meets(d: DeploymentData, q: int) -> bool {
    exists|w: Seq<CopyWriters>| #[trigger] table_ok(d, d.plans@[q], w)
}

// ---------------------------------------------------------------- First pass: the writers
proof fn lemma_noted_grows(f: FrameData, w0: Seq<CopyWriters>, w1: Seq<CopyWriters>, e: EventData)
    requires
        writes_noted(f, w0, e),
        grows(w0, w1),
    ensures
        writes_noted(f, w1, e),
{
    reveal(writes_noted);
}

/// Notes that a copy on device `dev` writes allocation `a`.
fn note(w: &mut Vec<CopyWriters>, a: usize, dev: u64)
    requires
        a < old(w)@.len(),
    ensures
        grows(old(w)@, final(w)@),
        covers(final(w)@, a as int, dev),
{
    let n = match w[a] {
        CopyWriters::Unwritten => CopyWriters::One(dev),
        CopyWriters::One(x) => if x == dev {
            CopyWriters::One(dev)
        } else {
            CopyWriters::Many
        },
        CopyWriters::Many => CopyWriters::Many,
    };
    w.set(a, n);
}

/// Notes every write unit of copy `e` (device and peer `c`) that lies on its peer.
fn note_writes(
    f: &FrameData,
    w: &mut Vec<CopyWriters>,
    e: &EventData,
    c: (u64, u64),
    steps: &mut u64,
)
    requires
        old(w)@.len() == f.allocs@.len(),
        copy_of(*e) == Some(c),
    ensures
        grows(old(w)@, final(w)@),
        writes_noted(*f, final(w)@, *e),
{
    let mut k: usize = 0;
    while k < e.writes.len()
        invariant
            w@.len() == f.allocs@.len(),
            copy_of(*e) == Some(c),
            grows(old(w)@, w@),
            k <= e.writes@.len(),
            forall|k2: int, x: int|
                #![trigger e.writes@[k2].write_units@[x]]
                0 <= k2 < k && 0 <= x < e.writes@[k2].write_units@.len() && on_dev(
                    *f,
                    e.writes@[k2].write_units@[x].buffer.0 as int,
                    c.1,
                ) ==> covers(w@, alloc_of(*f, e.writes@[k2].write_units@[x].buffer.0 as int), c.0),
        decreases e.writes@.len() - k,
    {
        let us = &e.writes[k].write_units;
        let mut x: usize = 0;
        while x < us.len()
            invariant
                w@.len() == f.allocs@.len(),
                copy_of(*e) == Some(c),
                grows(old(w)@, w@),
                k < e.writes@.len(),
                *us == e.writes@[k as int].write_units,
                x <= us@.len(),
                forall|k2: int, x2: int|
                    #![trigger e.writes@[k2].write_units@[x2]]
                    (0 <= k2 < k || (k2 == k && x2 < x)) && 0 <= x2
                        < e.writes@[k2].write_units@.len() && on_dev(
                        *f,
                        e.writes@[k2].write_units@[x2].buffer.0 as int,
                        c.1,
                    ) ==> covers(
                        w@,
                        alloc_of(*f, e.writes@[k2].write_units@[x2].buffer.0 as int),
                        c.0,
                    ),
            decreases us@.len() - x,
        {
            *steps = steps.saturating_add(1);
            let b = us[x].buffer.0;
            if b < f.buffers.len() as u64 {
                let al = f.buffers[b as usize].alloc;
                if al < f.allocs.len() as u64 && f.allocs[al as usize].device == c.1 {
                    let ghost w0 = w@;
                    note(w, al as usize, c.0);
                    assert forall|k2: int, x2: int|
                        #![trigger e.writes@[k2].write_units@[x2]]
                        (0 <= k2 < k || (k2 == k && x2 <= x)) && 0 <= x2
                            < e.writes@[k2].write_units@.len() && on_dev(
                            *f,
                            e.writes@[k2].write_units@[x2].buffer.0 as int,
                            c.1,
                        ) implies covers(
                        w@,
                        alloc_of(*f, e.writes@[k2].write_units@[x2].buffer.0 as int),
                        c.0,
                    ) by {
                        if !(k2 == k && x2 == x) {
                            assert(covers(
                                w0,
                                alloc_of(*f, e.writes@[k2].write_units@[x2].buffer.0 as int),
                                c.0,
                            ));
                        }
                    }
                }
            }
            x += 1;
        }
        k += 1;
    }
    proof {
        reveal(writes_noted);
    }
}

// ---------------------------------------------------------------- Second pass: the buffers each
// copy names
fn check_buffer_single_writer(f: &FrameData, w: &Vec<CopyWriters>, c: (u64, u64), b: u64) -> (ok:
    bool)
    requires
        w@.len() == f.allocs@.len(),
    ensures
        ok ==> fine(*f, w@, c, BufferId(b as nat)),
{
    if b >= f.buffers.len() as u64 {
        return true;
    }
    let al = f.buffers[b as usize].alloc;
    if al >= f.allocs.len() as u64 || f.allocs[al as usize].device != c.1 {
        return true;
    }
    match w[al as usize] {
        CopyWriters::Unwritten => true,
        CopyWriters::One(x) => x == c.0,
        CopyWriters::Many => false,
    }
}

fn check_affine_single_writer(
    f: &FrameData,
    w: &Vec<CopyWriters>,
    c: (u64, u64),
    a: &AffineData,
    steps: &mut u64,
) -> (ok: bool)
    requires
        w@.len() == f.allocs@.len(),
    ensures
        ok ==> affine_fine(*f, w@, c, a.den()),
{
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            w@.len() == f.allocs@.len(),
            k <= a.words@.len(),
            forall|x: int|
                0 <= x < k ==> fine(
                    *f,
                    w@,
                    c,
                    BufferId((#[trigger] a.words@[x]).1.buffer.0 as nat),
                ),
        decreases a.words@.len() - k,
    {
        *steps = steps.saturating_add(1);
        if !check_buffer_single_writer(f, w, c, a.words[k].1.buffer.0) {
            return false;
        }
        k += 1;
    }
    proof {
        assert forall|b: BufferId| #[trigger] affine_uses_buffer(a.den(), b) implies fine(
            *f,
            w@,
            c,
            b,
        ) by {
            assert(forall|x: int|
                0 <= x < a.den().words.len() && (#[trigger] a.den().words[x]).1.buffer == b ==> b
                    == BufferId(a.words@[x].1.buffer.0 as nat));
        }
    }
    true
}

fn check_affines_single_writer(
    f: &FrameData,
    w: &Vec<CopyWriters>,
    c: (u64, u64),
    gs: &[AffineData],
    steps: &mut u64,
) -> (ok: bool)
    requires
        w@.len() == f.allocs@.len(),
    ensures
        ok ==> forall|k: int|
            0 <= k < gs@.len() ==> affine_fine(*f, w@, c, #[trigger] affines_den(gs@)[k]),
{
    let mut k: usize = 0;
    while k < gs.len()
        invariant
            w@.len() == f.allocs@.len(),
            k <= gs@.len(),
            forall|x: int| 0 <= x < k ==> affine_fine(*f, w@, c, #[trigger] affines_den(gs@)[x]),
        decreases gs@.len() - k,
    {
        assert(affines_den(gs@)[k as int] == gs@[k as int].den());
        if !check_affine_single_writer(f, w, c, &gs[k], steps) {
            return false;
        }
        k += 1;
    }
    true
}

fn check_cells_single_writer(
    f: &FrameData,
    w: &Vec<CopyWriters>,
    c: (u64, u64),
    cs: &[CellData],
    steps: &mut u64,
) -> (ok: bool)
    requires
        w@.len() == f.allocs@.len(),
    ensures
        ok ==> forall|b: BufferId| #[trigger] cells_touch(cells_den(cs@), b) ==> fine(*f, w@, c, b),
{
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            w@.len() == f.allocs@.len(),
            k <= cs@.len(),
            forall|x: int|
                0 <= x < k ==> fine(*f, w@, c, (#[trigger] cells_den(cs@)[x]).buffer)
                    && affine_fine(*f, w@, c, cells_den(cs@)[x].offset),
        decreases cs@.len() - k,
    {
        assert(cells_den(cs@)[k as int] == cs@[k as int].den());
        if !check_buffer_single_writer(f, w, c, cs[k].buffer.0) || !check_affine_single_writer(
            f,
            w,
            c,
            &cs[k].offset,
            steps,
        ) {
            return false;
        }
        k += 1;
    }
    proof {
        let ds = cells_den(cs@);
        assert forall|b: BufferId| #[trigger] cells_touch(ds, b) implies fine(*f, w@, c, b) by {
            assert(forall|x: int|
                0 <= x < ds.len() && ((#[trigger] ds[x]).buffer == b || affine_uses_buffer(
                    ds[x].offset,
                    b,
                )) ==> affine_fine(*f, w@, c, ds[x].offset));
        }
    }
    true
}

fn check_view_single_writer(
    f: &FrameData,
    w: &Vec<CopyWriters>,
    c: (u64, u64),
    v: &ViewData,
    steps: &mut u64,
) -> (ok: bool)
    requires
        w@.len() == f.allocs@.len(),
    ensures
        ok ==> view_fine(*f, w@, c, v.den()),
{
    proof {
        lemma_view_den(*v);
    }
    if !check_cells_single_writer(f, w, c, &v.cells, steps) || !check_cells_single_writer(
        f,
        w,
        c,
        &v.write_units,
        steps,
    ) || !check_affines_single_writer(f, w, c, &v.guards, steps) {
        return false;
    }
    proof {
        let x = v.den();
        assert forall|b: BufferId| #[trigger] view_touches(x, b) implies fine(*f, w@, c, b) by {
            if !cells_touch(x.cells, b) && !cells_touch(x.write_units, b) {
                assert(forall|k: int|
                    0 <= k < x.guards.len() && affine_uses_buffer(#[trigger] x.guards[k], b)
                        ==> affine_fine(*f, w@, c, x.guards[k]));
            }
        }
    }
    true
}

fn check_views_single_writer(
    f: &FrameData,
    w: &Vec<CopyWriters>,
    c: (u64, u64),
    vs: &[ViewData],
    steps: &mut u64,
) -> (ok: bool)
    requires
        w@.len() == f.allocs@.len(),
    ensures
        ok ==> forall|k: int|
            0 <= k < vs@.len() ==> view_fine(*f, w@, c, #[trigger] views_den(vs@)[k]),
{
    let mut k: usize = 0;
    while k < vs.len()
        invariant
            w@.len() == f.allocs@.len(),
            k <= vs@.len(),
            forall|x: int| 0 <= x < k ==> view_fine(*f, w@, c, #[trigger] views_den(vs@)[x]),
        decreases vs@.len() - k,
    {
        *steps = steps.saturating_add(1);
        assert(views_den(vs@)[k as int] == vs@[k as int].den());
        if !check_view_single_writer(f, w, c, &vs[k], steps) {
            return false;
        }
        k += 1;
    }
    true
}

proof fn lemma_guarded_fine(
    f: FrameData,
    w: Seq<CopyWriters>,
    c: (u64, u64),
    gs: Seq<Affine>,
    v: Affine,
)
    requires
        affine_fine(f, w, c, v),
        forall|k: int| 0 <= k < gs.len() ==> affine_fine(f, w, c, #[trigger] gs[k]),
    ensures
        forall|b: BufferId|
            #![trigger affine_uses_buffer(v, b)]
            #![trigger fine(f, w, c, b)]
            (affine_uses_buffer(v, b) || exists|k: int|
                0 <= k < gs.len() && affine_uses_buffer(#[trigger] gs[k], b)) ==> fine(f, w, c, b),
{
    assert forall|b: BufferId|
        #![trigger affine_uses_buffer(v, b)]
        #![trigger fine(f, w, c, b)]
        (affine_uses_buffer(v, b) || exists|k: int|
            0 <= k < gs.len() && affine_uses_buffer(#[trigger] gs[k], b)) implies fine(
        f,
        w,
        c,
        b,
    ) by {
        if !affine_uses_buffer(v, b) {
            let k = choose|k: int| 0 <= k < gs.len() && affine_uses_buffer(#[trigger] gs[k], b);
            assert(affine_fine(f, w, c, gs[k]));
        }
    }
}

fn check_fact_single_writer(
    f: &FrameData,
    w: &Vec<CopyWriters>,
    c: (u64, u64),
    a: &AssertData,
    steps: &mut u64,
) -> (ok: bool)
    requires
        w@.len() == f.allocs@.len(),
    ensures
        ok ==> fact_fine(*f, w@, c, a.den()),
{
    proof {
        reveal(AssertData::den);
    }
    match a {
        AssertData::Stores { view, target } => check_view_single_writer(f, w, c, view, steps)
            && check_affine_single_writer(f, w, c, &target.group, steps)
            && check_affine_single_writer(f, w, c, &target.index, steps)
            && check_affine_single_writer(f, w, c, &target.element, steps),
        AssertData::AllHold { guards, conclusion, .. } => {
            let ok = check_affine_single_writer(f, w, c, conclusion, steps)
                && check_affines_single_writer(f, w, c, guards, steps);
            proof {
                if ok {
                    lemma_guarded_fine(*f, w@, c, affines_den(guards@), conclusion.den());
                }
            }
            ok
        },
        AssertData::Distinct { guards, value, .. } => {
            let ok = check_affine_single_writer(f, w, c, value, steps)
                && check_affines_single_writer(f, w, c, guards, steps);
            proof {
                if ok {
                    lemma_guarded_fine(*f, w@, c, affines_den(guards@), value.den());
                }
            }
            ok
        },
        AssertData::Apart { left, right } => {
            let ok = check_affine_single_writer(f, w, c, &left.value, steps)
                && check_affines_single_writer(f, w, c, &left.guards, steps)
                && check_affine_single_writer(f, w, c, &right.value, steps)
                && check_affines_single_writer(f, w, c, &right.guards, steps);
            proof {
                if ok {
                    lemma_guarded_fine(*f, w@, c, affines_den(left.guards@), left.value.den());
                    lemma_guarded_fine(*f, w@, c, affines_den(right.guards@), right.value.den());
                }
            }
            ok
        },
    }
}

fn check_facts_single_writer(
    f: &FrameData,
    w: &Vec<CopyWriters>,
    c: (u64, u64),
    fs: &[AssertData],
    steps: &mut u64,
) -> (ok: bool)
    requires
        w@.len() == f.allocs@.len(),
    ensures
        ok ==> forall|k: int|
            0 <= k < fs@.len() ==> fact_fine(*f, w@, c, #[trigger] asserts_den(fs@)[k]),
{
    let mut k: usize = 0;
    while k < fs.len()
        invariant
            w@.len() == f.allocs@.len(),
            k <= fs@.len(),
            forall|x: int| 0 <= x < k ==> fact_fine(*f, w@, c, #[trigger] asserts_den(fs@)[x]),
        decreases fs@.len() - k,
    {
        *steps = steps.saturating_add(1);
        assert(asserts_den(fs@)[k as int] == fs@[k as int].den());
        if !check_fact_single_writer(f, w, c, &fs[k], steps) {
            return false;
        }
        k += 1;
    }
    true
}

/// Every buffer copy `e` touches or states a fact about is fine for it.
fn check_event_single_writer(
    f: &FrameData,
    w: &Vec<CopyWriters>,
    e: &EventData,
    c: (u64, u64),
    steps: &mut u64,
) -> (ok: bool)
    requires
        w@.len() == f.allocs@.len(),
        copy_of(*e) == Some(c),
    ensures
        ok ==> event_fine(*f, w@, *e),
{
    if !check_views_single_writer(f, w, c, &e.reads, steps) || !check_views_single_writer(
        f,
        w,
        c,
        &e.writes,
        steps,
    ) || !check_facts_single_writer(f, w, c, &e.int_pre, steps) || !check_facts_single_writer(
        f,
        w,
        c,
        &e.int_post,
        steps,
    ) {
        return false;
    }
    proof {
        reveal(event_fine);
        lemma_event_den(*e);
        let x = e.den();
        assert forall|b: BufferId|
            #![trigger event_touches(x, b)]
            #![trigger event_states(x, b)]
            event_touches(x, b) || event_states(x, b) implies fine(*f, w@, c, b) by {
            if exists|k: int| 0 <= k < x.reads.len() && view_touches(#[trigger] x.reads[k], b) {
                assert(forall|k: int|
                    0 <= k < x.reads.len() && view_touches(#[trigger] x.reads[k], b) ==> view_fine(
                        *f,
                        w@,
                        c,
                        views_den(e.reads@)[k],
                    ));
            } else if exists|k: int|
                0 <= k < x.writes.len() && view_touches(#[trigger] x.writes[k], b) {
                assert(forall|k: int|
                    0 <= k < x.writes.len() && view_touches(#[trigger] x.writes[k], b)
                        ==> view_fine(*f, w@, c, views_den(e.writes@)[k]));
            } else if exists|k: int|
                0 <= k < x.int_pre.len() && fact_loads(#[trigger] x.int_pre[k], b) {
                assert(forall|k: int|
                    0 <= k < x.int_pre.len() && fact_loads(#[trigger] x.int_pre[k], b)
                        ==> fact_fine(*f, w@, c, asserts_den(e.int_pre@)[k]));
            } else {
                assert(forall|k: int|
                    0 <= k < x.int_post.len() && fact_loads(#[trigger] x.int_post[k], b)
                        ==> fact_fine(*f, w@, c, asserts_den(e.int_post@)[k]));
            }
        }
    }
    true
}

// ---------------------------------------------------------------- Plans
/// The event's copy device and peer, when it is one launch with a peer.
fn devices_of_copy(e: &EventData) -> (r: Option<(u64, u64)>)
    ensures
        r == copy_of(*e),
{
    if e.launches.len() == 1 {
        if let Some(h) = e.launches[0].peer {
            return Some((e.launches[0].device, h));
        }
    }
    None
}

/// Plan `q`: the first pass builds the table, the second looks up each copy's buffers. A refusal
/// names the unit and, as values, the event.
fn check_plan_copies_meet(d: &DeploymentData, q: usize, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
    ensures
        r is Ok ==> plan_meets(*d, q as int),
{
    let p = &d.plans[q];
    let f = &p.frame;
    let listed = d.contracts.len();
    let mut w: Vec<CopyWriters> = Vec::new();
    let mut a: usize = 0;
    while a < f.allocs.len()
        invariant
            a <= f.allocs@.len(),
            w@.len() == a,
        decreases f.allocs@.len() - a,
    {
        w.push(CopyWriters::Unwritten);
        a += 1;
    }
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            input_bounds_ok(*d),
            listed == d.contracts@.len(),
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            *f == p.frame,
            w@.len() == f.allocs@.len(),
            u <= p.units@.len(),
            forall|u2: int, j: int|
                #![trigger event_at(*d, *p, u2, j)]
                u2 < u && has_event(*d, *p, u2, j) ==> writes_noted(
                    *f,
                    w@,
                    event_at(*d, *p, u2, j),
                ),
        decreases p.units@.len() - u,
    {
        proof {
            lemma_bounds_unit(*d, q as int, u as int);
        }
        let k = &d.contracts[p.units[u].contract.0 as usize];
        let mut j: usize = 0;
        while j < k.events.len()
            invariant
                listed == d.contracts@.len(),
                *p == d.plans@[q as int],
                *f == p.frame,
                u < p.units@.len(),
                p.units@[u as int].contract.0 < listed,
                *k == d.contracts@[p.units@[u as int].contract.0 as int],
                w@.len() == f.allocs@.len(),
                j <= k.events@.len(),
                forall|u2: int, j2: int|
                    #![trigger event_at(*d, *p, u2, j2)]
                    (u2 < u || (u2 == u && j2 < j)) && has_event(*d, *p, u2, j2) ==> writes_noted(
                        *f,
                        w@,
                        event_at(*d, *p, u2, j2),
                    ),
            decreases k.events@.len() - j,
        {
            *steps = steps.saturating_add(1);
            let e = &k.events[j];
            if let Some(c) = devices_of_copy(e) {
                let ghost w0 = w@;
                note_writes(f, &mut w, e, c, steps);
                assert forall|u2: int, j2: int|
                    #![trigger event_at(*d, *p, u2, j2)]
                    (u2 < u || (u2 == u && j2 <= j)) && has_event(
                        *d,
                        *p,
                        u2,
                        j2,
                    ) implies writes_noted(*f, w@, event_at(*d, *p, u2, j2)) by {
                    if !(u2 == u && j2 == j) {
                        lemma_noted_grows(*f, w0, w@, event_at(*d, *p, u2, j2));
                    }
                }
            } else {
                proof {
                    reveal(writes_noted);
                }
                assert(writes_noted(*f, w@, event_at(*d, *p, u as int, j as int)));
            }
            j += 1;
        }
        u += 1;
    }
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            input_bounds_ok(*d),
            listed == d.contracts@.len(),
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            *f == p.frame,
            w@.len() == f.allocs@.len(),
            u <= p.units@.len(),
            forall|u2: int, j: int|
                #![trigger event_at(*d, *p, u2, j)]
                has_event(*d, *p, u2, j) ==> writes_noted(*f, w@, event_at(*d, *p, u2, j)),
            forall|u2: int, j: int|
                #![trigger event_at(*d, *p, u2, j)]
                u2 < u && has_event(*d, *p, u2, j) ==> event_fine(*f, w@, event_at(*d, *p, u2, j)),
        decreases p.units@.len() - u,
    {
        proof {
            lemma_bounds_unit(*d, q as int, u as int);
        }
        let k = &d.contracts[p.units[u].contract.0 as usize];
        let mut j: usize = 0;
        while j < k.events.len()
            invariant
                listed == d.contracts@.len(),
                *p == d.plans@[q as int],
                *f == p.frame,
                u < p.units@.len(),
                p.units@[u as int].contract.0 < listed,
                *k == d.contracts@[p.units@[u as int].contract.0 as int],
                w@.len() == f.allocs@.len(),
                j <= k.events@.len(),
                forall|u2: int, j2: int|
                    #![trigger event_at(*d, *p, u2, j2)]
                    (u2 < u || (u2 == u && j2 < j)) && has_event(*d, *p, u2, j2) ==> event_fine(
                        *f,
                        w@,
                        event_at(*d, *p, u2, j2),
                    ),
            decreases k.events@.len() - j,
        {
            *steps = steps.saturating_add(1);
            let e = &k.events[j];
            let c = devices_of_copy(e);
            proof {
                reveal(event_fine);
            }
            if let Some(c) = c {
                if !check_event_single_writer(f, &w, e, c, steps) {
                    let site = Site {
                        plan: Some(q as u64),
                        unit: Some(UnitIx(u as u64)),
                        ..Site::none()
                    };
                    return Err(
                        Refusal::Failed {
                            rule: Rule::Devices,
                            cause: CAUSE_HOST_COPIES_SHARE,
                            site,
                            values: vec![j as i64],
                        },
                    );
                }
            }
            assert(event_fine(*f, w@, event_at(*d, *p, u as int, j as int)));
            j += 1;
        }
        u += 1;
    }
    proof {
        reveal(plan_meets);
        assert(table_ok(*d, *p, w@));
    }
    Ok(())
}

// ---------------------------------------------------------------- The deployment
/// Frame `f`'s denoted buffer `b`, and its allocation's device.
proof fn lemma_frame_device(f: FrameData, b: BufferId)
    requires
        f.den().buffers.contains_key(b),
    ensures
        b.0 < f.buffers@.len(),
        f.den().buffers[b] == f.buffers@[b.0 as int].den(),
        f.buffers@[b.0 as int].alloc < f.allocs@.len() ==> buffer_device(f.den(), b) == DeviceId(
            f.allocs@[f.buffers@[b.0 as int].alloc as int].device as nat,
        ),
{
    reveal(FrameData::den);
}

/// Copy `e` writes buffer `b`: a write unit of its data lies in it.
proof fn lemma_writes_unit(e: EventData, b: BufferId) -> (r: (int, int))
    requires
        event_writes_buffer(e.den(), b),
    ensures
        0 <= r.0 < e.writes@.len() && 0 <= r.1 < e.writes@[r.0].write_units@.len(),
        b == BufferId(e.writes@[r.0].write_units@[r.1].buffer.0 as nat),
{
    reveal(event_writes_buffer);
    lemma_event_den(e);
    let x = e.den();
    let k = choose|k: int|
        0 <= k < x.writes.len() && cells_in(#[trigger] x.writes[k].write_units, b);
    assert(views_den(e.writes@)[k] == e.writes@[k].den());
    assert(x.writes[k] == e.writes@[k].den());
    lemma_view_den(e.writes@[k]);
    let us = x.writes[k].write_units;
    let c = choose|c: int| 0 <= c < us.len() && (#[trigger] us[c]).buffer == b;
    assert(cells_den(e.writes@[k].write_units@)[c] == e.writes@[k].write_units@[c].den());
    assert(us[c] == e.writes@[k].write_units@[c].den());
    (k, c)
}

/// The copy's denoted launch: one launch, its device and its peer.
proof fn lemma_copy_den(e: EventData)
    requires
        e.den().launches.len() == 1,
        e.den().launches[0].peer is Some,
    ensures
        copy_of(e) matches Some(c) && e.den().launches[0].device == DeviceId(c.0 as nat)
            && e.den().launches[0].peer == Some(DeviceId(c.1 as nat)),
{
    lemma_event_den(e);
    lemma_launch_den(e.launches@[0]);
}

/// Two events of one plan, one noted and one fine against the same table, are no pair of copies
/// sharing an allocation.
proof fn lemma_pair(
    f: FrameData,
    devices: Seq<DeviceInfo>,
    w: Seq<CopyWriters>,
    es: (EventData, EventData),
    bs: (BufferId, BufferId),
)
    requires
        writes_noted(f, w, es.0),
        event_fine(f, w, es.1),
        f.den().buffers.contains_key(bs.0) ==> buffer_in_alloc(f, bs.0.0 as int),
        f.den().buffers.contains_key(bs.1) ==> buffer_in_alloc(f, bs.1.0 as int),
    ensures
        !copies_share_alloc(f.den(), devices, es.0.den(), es.1.den(), bs.0, bs.1),
{
    let (e, e2) = es;
    let (b, b2) = bs;
    if copies_share_alloc(f.den(), devices, e.den(), e2.den(), b, b2) {
        reveal(copies_share_alloc);
        lemma_copy_den(e);
        lemma_copy_den(e2);
        let c = copy_of(e)->0;
        let c2 = copy_of(e2)->0;
        assert(c2.1 == c.1);
        assert(c2.0 != c.0);
        lemma_frame_device(f, b);
        lemma_frame_device(f, b2);
        assert(on_dev(f, b.0 as int, c.1));
        assert(alloc_of(f, b2.0 as int) == alloc_of(f, b.0 as int));
        assert(on_dev(f, b2.0 as int, c.1));
        let (k, x) = lemma_writes_unit(e, b);
        reveal(writes_noted);
        assert(e.writes@[k].write_units@[x].buffer.0 as int == b.0 as int);
        assert(covers(w, alloc_of(f, b.0 as int), c.0));
        reveal(event_fine);
        assert(event_touches(e2.den(), b2) || event_states(e2.den(), b2));
        assert(fine(f, w, c2, b2));
    }
}

/// **Two copies on two devices never share a host allocation that one of them writes**
/// (`host_copies_meet`). A refusal names the plan, the unit and, as its value, the event that
/// touches the allocation another device's copy writes.
pub fn check_host_copies_meet(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
    ensures
        r is Ok ==> host_copies_meet(d.den()),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            input_bounds_ok(*d),
            q <= d.plans@.len(),
            forall|i: int| 0 <= i < q ==> #[trigger] plan_meets(*d, i),
        decreases d.plans@.len() - q,
    {
        check_plan_copies_meet(d, q, steps)?;
        q += 1;
    }
    proof {
        lemma_meets(*d);
    }
    Ok(())
}

proof fn lemma_meets(d: DeploymentData)
    requires
        input_bounds_ok(d),
        forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] plan_meets(d, q),
    ensures
        host_copies_meet(d.den()),
{
    reveal(host_copies_meet);
    let dd = d.den();
    assert forall|q: int, u: int, j: int, u2: int, j2: int, b: BufferId, b2: BufferId|
        0 <= q < dd.plans.len() && plan_event(dd, q as nat, u, j) && plan_event(
            dd,
            q as nat,
            u2,
            j2,
        ) implies !#[trigger] copies_share_alloc(
        dd.plans[q].frame,
        dd.devices,
        contract_of(dd, q as nat, u).events[j],
        contract_of(dd, q as nat, u2).events[j2],
        b,
        b2,
    ) by {
        lemma_pair_at(d, q, (u, j), (u2, j2), (b, b2));
    }
}

/// One pair of events of plan `q`, from the plan's table.
proof fn lemma_pair_at(
    d: DeploymentData,
    q: int,
    at: (int, int),
    at2: (int, int),
    bs: (BufferId, BufferId),
)
    requires
        input_bounds_ok(d),
        forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] plan_meets(d, q),
        0 <= q < d.den().plans.len(),
        plan_event(d.den(), q as nat, at.0, at.1),
        plan_event(d.den(), q as nat, at2.0, at2.1),
    ensures
        !copies_share_alloc(
            d.den().plans[q].frame,
            d.den().devices,
            contract_of(d.den(), q as nat, at.0).events[at.1],
            contract_of(d.den(), q as nat, at2.0).events[at2.1],
            bs.0,
            bs.1,
        ),
{
    let dd = d.den();
    let p = d.plans@[q];
    assert(q < d.plans@.len());
    let e = lemma_event_at(d, q, at.0, at.1);
    let e2 = lemma_event_at(d, q, at2.0, at2.1);
    assert(plan_meets(d, q));
    reveal(plan_meets);
    let w = choose|w: Seq<CopyWriters>| #[trigger] table_ok(d, p, w);
    assert(writes_noted(p.frame, w, event_at(d, p, at.0, at.1)));
    assert(event_fine(p.frame, w, event_at(d, p, at2.0, at2.1)));
    let (b, b2) = bs;
    if p.frame.den().buffers.contains_key(b) {
        lemma_frame_device(p.frame, b);
        lemma_bounds_buffer(d, q, b.0 as int);
    }
    if p.frame.den().buffers.contains_key(b2) {
        lemma_frame_device(p.frame, b2);
        lemma_bounds_buffer(d, q, b2.0 as int);
    }
    lemma_pair(p.frame, dd.devices, w, (e, e2), bs);
}

/// Event `(u, j)` of plan `q`, as data: what `contract_of` denotes, and the frame's.
proof fn lemma_event_at(d: DeploymentData, q: int, u: int, j: int) -> (e: EventData)
    requires
        input_bounds_ok(d),
        0 <= q < d.plans@.len(),
        plan_event(d.den(), q as nat, u, j),
    ensures
        e == event_at(d, d.plans@[q], u, j),
        has_event(d, d.plans@[q], u, j),
        contract_of(d.den(), q as nat, u).events[j] == e.den(),
        d.den().plans[q].frame == d.plans@[q].frame.den(),
{
    crate::devices::lemma_plan_den(d.plans@[q]);
    lemma_bounds_unit(d, q, u);
    lemma_unit_contract(d, q, u);
    let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    lemma_contract_den(k);
    k.events@[j]
}

} // verus!
