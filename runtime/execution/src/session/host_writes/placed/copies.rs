//! **A buffer that a driver copy names has its home in memory made at startup**
//! (`check_copies_placed`): the home is marked neither an inbox nor a weight. Homes with one of
//! these two marks are called sources.
//!
//! A driver copy reads what host code of its plan staged, or a slot that an earlier copy filled
//! (`kept_source`). It never reads an inbox. Verified startup checks the marks of all buffers that
//! a copy names (`copied_homed`), so such a slot keeps the memory it was given, and no record gives
//! its home a new name.
//!
//! Conversely, a host buffer that its plan never writes may have a home outside the sources if a
//! copy reads it (`check_read_by_copy`). If no copy reads it, `check_sources_placed` refuses it.
use crate::session::homes::{kind_is_source, AllocationRange};
#[cfg(verus_keep_ghost)]
use crate::session::host_writes::range_is_no_source;
use coral_collections::ragged::Ragged;
use coral_plan_ir::data::{
    AffineData, CellData, ContractData, DeploymentData, DeviceKindData, EventData, FrameData,
    ViewData,
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_plan_ir::data::{affines_den, cells_den, views_den},
    coral_plan_ir::facts::{lemma_event_den, lemma_launch_den},
    coral_plan_devices::devices::{
        lemma_contract_den, lemma_plan_den, lemma_unit_contract, lemma_view_den,
    },
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::memory::{BufferId, DeviceId},
    coral_spec::execution::run::host_static::driver_copy,
};

verus! {

/// Some driver copy of plan `q` touches buffer `b`.
#[verifier::opaque]
pub open spec fn copy_touches(d: Deployment, q: nat, b: BufferId) -> bool {
    exists|u: int, j: int|
        plan_event(d, q, u, j) && #[trigger] event_touches(contract_of(d, q, u).events[j], b)
            && driver_copy(d, contract_of(d, q, u).events[j])
}

/// **Every buffer that a driver copy touches has its home outside the sources**: `ats[q]` gives the
/// home in `hs` of each allocation of plan `q`.
#[verifier::opaque]
pub open spec fn copied_homed(
    x: DeploymentData,
    ats: Ragged<usize>,
    hs: Seq<AllocationRange>,
) -> bool {
    forall|q: int, b: int|
        0 <= q < x.plans@.len() && 0 <= b < x.plans@[q].frame.buffers@.len()
            && #[trigger] copy_touches(x.den(), q as nat, BufferId(b as nat)) ==> q < ats@.len()
            && range_is_no_source(x.plans@[q].frame, ats@[q], hs, b)
}

// ---------------------------------------------------------------- What a copy names, in the data
/// The frame of a plan and the homes of its allocations.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
ghost struct Homed {
    f: FrameData,
    at: Seq<usize>,
    hs: Seq<AllocationRange>,
}

/// If the frame has buffer `b`, its home is outside the sources.
spec fn off(w: Homed, b: u64) -> bool {
    b < w.f.buffers@.len() ==> range_is_no_source(w.f, w.at, w.hs, b as int)
}

/// Every buffer from which the term loads a word is outside the sources.
#[verifier::opaque]
spec fn words_off(w: Homed, a: AffineData) -> bool {
    forall|k: int| 0 <= k < a.words@.len() ==> off(w, (#[trigger] a.words@[k]).1.buffer.0)
}

/// So are the buffers of the cells, and those from which their offsets load words.
#[verifier::opaque]
spec fn cells_off(w: Homed, cs: Seq<CellData>) -> bool {
    forall|k: int|
        0 <= k < cs.len() ==> off(w, (#[trigger] cs[k]).buffer.0) && words_off(w, cs[k].offset)
}

/// So is every buffer that the view touches.
#[verifier::opaque]
spec fn view_off(w: Homed, v: ViewData) -> bool {
    &&& cells_off(w, v.cells@) && cells_off(w, v.write_units@)
    &&& forall|k: int| 0 <= k < v.guards@.len() ==> words_off(w, #[trigger] v.guards@[k])
}

/// So is every buffer that a view of `vs` touches.
#[verifier::opaque]
spec fn views_off(w: Homed, vs: Seq<ViewData>) -> bool {
    forall|k: int| 0 <= k < vs.len() ==> view_off(w, #[trigger] vs[k])
}

/// The event has one launch, and that launch has a peer. Every driver copy is of this form.
spec fn peered(e: EventData) -> bool {
    e.launches@.len() == 1 && e.launches@[0].peer is Some
}

/// Every event of the contract that has the form of a copy touches only buffers outside the
/// sources.
#[verifier::opaque]
spec fn contract_off(w: Homed, c: ContractData) -> bool {
    forall|j: int|
        0 <= j < c.events@.len() && peered(#[trigger] c.events@[j]) ==> views_off(
            w,
            c.events@[j].reads@,
        ) && views_off(w, c.events@[j].writes@)
}

/// Plan `q` has a list of homes, and each of its units has a contract for which `contract_off`
/// holds.
#[verifier::opaque]
spec fn plan_off(x: DeploymentData, ats: Ragged<usize>, hs: Seq<AllocationRange>, q: int) -> bool {
    let p = x.plans@[q];
    &&& q < ats@.len()
    &&& forall|u: int|
        0 <= u < p.units@.len() ==> (#[trigger] p.units@[u]).contract.0 < x.contracts@.len()
            && contract_off(
            Homed { f: p.frame, at: ats@[q], hs },
            x.contracts@[p.units@[u].contract.0 as int],
        )
}

// ---------------------------------------------------------------- What the data says of the plan
/// A driver copy has one launch with a peer.
proof fn lemma_copy_peered(d: Deployment, e: EventData)
    requires
        driver_copy(d, e.den()),
    ensures
        peered(e),
{
    lemma_event_den(e);
    lemma_launch_den(e.launches@[0]);
    assert(e.den().launches[0] == e.launches@[0].den());
}

proof fn lemma_words(w: Homed, a: AffineData, b: BufferId)
    requires
        words_off(w, a),
        affine_uses_buffer(a.den(), b),
        b.0 < w.f.buffers@.len() <= u64::MAX,
    ensures
        off(w, b.0 as u64),
{
    let k = choose|k: int|
        0 <= k < a.den().words.len() && (#[trigger] a.den().words[k]).1.buffer == b;
    assert(a.den().words[k].1 == a.words@[k].1.den());
    reveal(words_off);
    assert(off(w, a.words@[k].1.buffer.0));
}

proof fn lemma_cells(w: Homed, cs: Seq<CellData>, b: BufferId)
    requires
        cells_off(w, cs),
        cells_touch(cells_den(cs), b),
        b.0 < w.f.buffers@.len() <= u64::MAX,
    ensures
        off(w, b.0 as u64),
{
    let k = choose|k: int|
        0 <= k < cells_den(cs).len() && ((#[trigger] cells_den(cs)[k]).buffer == b
            || affine_uses_buffer(cells_den(cs)[k].offset, b));
    assert(cells_den(cs)[k] == cs[k].den());
    reveal(cells_off);
    assert(off(w, cs[k].buffer.0) && words_off(w, cs[k].offset));
    if affine_uses_buffer(cs[k].offset.den(), b) {
        lemma_words(w, cs[k].offset, b);
    }
}

proof fn lemma_view(w: Homed, v: ViewData, b: BufferId)
    requires
        view_off(w, v),
        view_touches(v.den(), b),
        b.0 < w.f.buffers@.len() <= u64::MAX,
    ensures
        off(w, b.0 as u64),
{
    lemma_view_den(v);
    reveal(view_off);
    if cells_touch(v.den().cells, b) {
        lemma_cells(w, v.cells@, b);
    } else if cells_touch(v.den().write_units, b) {
        lemma_cells(w, v.write_units@, b);
    } else {
        let k = choose|k: int|
            0 <= k < v.den().guards.len() && affine_uses_buffer(#[trigger] v.den().guards[k], b);
        assert(affines_den(v.guards@)[k] == v.guards@[k].den());
        lemma_words(w, v.guards@[k], b);
    }
}

/// If all views of the event are outside the sources, so is every buffer that the event touches.
proof fn lemma_event(w: Homed, e: EventData, b: BufferId)
    requires
        views_off(w, e.reads@) && views_off(w, e.writes@),
        event_touches(e.den(), b),
        b.0 < w.f.buffers@.len() <= u64::MAX,
    ensures
        off(w, b.0 as u64),
{
    lemma_event_den(e);
    reveal(views_off);
    if exists|k: int| 0 <= k < e.den().reads.len() && view_touches(#[trigger] e.den().reads[k], b) {
        let k = choose|k: int|
            0 <= k < e.den().reads.len() && view_touches(#[trigger] e.den().reads[k], b);
        assert(views_den(e.reads@)[k] == e.reads@[k].den());
        lemma_view(w, e.reads@[k], b);
    } else {
        let k = choose|k: int|
            0 <= k < e.den().writes.len() && view_touches(#[trigger] e.den().writes[k], b);
        assert(views_den(e.writes@)[k] == e.writes@[k].den());
        lemma_view(w, e.writes@[k], b);
    }
}

/// `copied_homed` follows if `plan_off` holds for every plan.
proof fn lemma_copied_homed(x: DeploymentData, ats: Ragged<usize>, hs: Seq<AllocationRange>)
    requires
        forall|q: int| 0 <= q < x.plans@.len() ==> plan_off(x, ats, hs, q),
        forall|q: int|
            0 <= q < x.plans@.len() ==> (#[trigger] x.plans@[q]).frame.buffers@.len() <= u64::MAX,
    ensures
        copied_homed(x, ats, hs),
{
    let d = x.den();
    reveal(copied_homed);
    assert forall|q: int, b: int|
        0 <= q < x.plans@.len() && 0 <= b < x.plans@[q].frame.buffers@.len()
            && #[trigger] copy_touches(d, q as nat, BufferId(b as nat)) implies q < ats@.len()
        && range_is_no_source(x.plans@[q].frame, ats@[q], hs, b) by {
        let (p, bb) = (x.plans@[q], BufferId(b as nat));
        reveal(copy_touches);
        let (u, j) = choose|u: int, j: int|
            plan_event(d, q as nat, u, j) && #[trigger] event_touches(
                contract_of(d, q as nat, u).events[j],
                bb,
            ) && driver_copy(d, contract_of(d, q as nat, u).events[j]);
        assert(d.plans[q] == p.den());
        lemma_plan_den(p);
        assert(plan_off(x, ats, hs, q));
        reveal(plan_off);
        let c = x.contracts@[p.units@[u].contract.0 as int];
        let w = Homed { f: p.frame, at: ats@[q], hs };
        assert(contract_off(w, c));
        lemma_unit_contract(x, q, u);
        lemma_contract_den(c);
        let e = c.events@[j];
        assert(contract_of(d, q as nat, u).events[j] == e.den());
        lemma_copy_peered(d, e);
        reveal(contract_off);
        lemma_event(w, e, bb);
        assert(off(w, b as u64));
    }
}

// ---------------------------------------------------------------- The check
/// The frame and the homes, as the check reads them.
#[derive(Clone, Copy)]
struct Over<'a> {
    f: &'a FrameData,
    at: &'a [usize],
    hs: &'a [AllocationRange],
}

impl View for Over<'_> {
    type V = Homed;

    closed spec fn view(&self) -> Homed {
        Homed { f: *self.f, at: self.at@, hs: self.hs@ }
    }
}

fn check_off_sources(w: Over<'_>, b: u64) -> (r: bool)
    ensures
        r ==> off(w@, b),
{
    if b >= w.f.buffers.len() as u64 {
        return true;
    }
    let a = w.f.buffers[b as usize].alloc;
    if a >= w.at.len() as u64 {
        return false;
    }
    let h = w.at[a as usize];
    h < w.hs.len() && !kind_is_source(w.hs[h].kind)
}

/// Decides `words_off`. `Err` names the first buffer in a source from which the term loads a word.
fn check_words_off(w: Over<'_>, a: &AffineData) -> (r: Result<(), u64>)
    ensures
        r is Ok ==> words_off(w@, *a),
{
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            k <= a.words@.len(),
            forall|i: int| 0 <= i < k ==> off(w@, (#[trigger] a.words@[i]).1.buffer.0),
        decreases a.words@.len() - k,
    {
        let b = a.words[k].1.buffer.0;
        if !check_off_sources(w, b) {
            return Err(b);
        }
        k += 1;
    }
    proof {
        reveal(words_off);
    }
    Ok(())
}

fn check_cells_off(w: Over<'_>, cs: &[CellData]) -> (r: Result<(), u64>)
    ensures
        r is Ok ==> cells_off(w@, cs@),
{
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            k <= cs@.len(),
            forall|i: int|
                0 <= i < k ==> off(w@, (#[trigger] cs@[i]).buffer.0) && words_off(
                    w@,
                    cs@[i].offset,
                ),
        decreases cs@.len() - k,
    {
        if !check_off_sources(w, cs[k].buffer.0) {
            return Err(cs[k].buffer.0);
        }
        check_words_off(w, &cs[k].offset)?;
        k += 1;
    }
    proof {
        reveal(cells_off);
    }
    Ok(())
}

fn check_view_off(w: Over<'_>, v: &ViewData) -> (r: Result<(), u64>)
    ensures
        r is Ok ==> view_off(w@, *v),
{
    check_cells_off(w, v.cells.as_slice())?;
    check_cells_off(w, v.write_units.as_slice())?;
    let mut k: usize = 0;
    while k < v.guards.len()
        invariant
            k <= v.guards@.len(),
            forall|i: int| 0 <= i < k ==> words_off(w@, #[trigger] v.guards@[i]),
        decreases v.guards@.len() - k,
    {
        check_words_off(w, &v.guards[k])?;
        k += 1;
    }
    proof {
        reveal(view_off);
    }
    Ok(())
}

fn check_views_off(w: Over<'_>, vs: &[ViewData]) -> (r: Result<(), u64>)
    ensures
        r is Ok ==> views_off(w@, vs@),
{
    let mut k: usize = 0;
    while k < vs.len()
        invariant
            k <= vs@.len(),
            forall|i: int| 0 <= i < k ==> view_off(w@, #[trigger] vs@[i]),
        decreases vs@.len() - k,
    {
        check_view_off(w, &vs[k])?;
        k += 1;
    }
    proof {
        reveal(views_off);
    }
    Ok(())
}

fn check_contract_off(w: Over<'_>, c: &ContractData) -> (r: Result<(), u64>)
    ensures
        r is Ok ==> contract_off(w@, *c),
{
    let mut j: usize = 0;
    while j < c.events.len()
        invariant
            j <= c.events@.len(),
            forall|i: int|
                0 <= i < j && peered(#[trigger] c.events@[i]) ==> views_off(w@, c.events@[i].reads@)
                    && views_off(w@, c.events@[i].writes@),
        decreases c.events@.len() - j,
    {
        let e = &c.events[j];
        if e.launches.len() == 1 && e.launches[0].peer.is_some() {
            check_views_off(w, e.reads.as_slice())?;
            check_views_off(w, e.writes.as_slice())?;
        }
        j += 1;
    }
    proof {
        reveal(contract_off);
    }
    Ok(())
}

/// **The startup check that no driver copy touches a buffer whose home is an inbox or a weight**
/// (`copied_homed`), in one pass over the views of the copies. A refusal names the plan and the
/// buffer, or `usize::MAX` if a unit has no contract or the plan has no homes.
pub(super) fn check_copies_placed(
    d: &DeploymentData,
    ats: &Ragged<usize>,
    hs: &[AllocationRange],
) -> (r: Result<(), (usize, usize)>)
    ensures
        r is Ok ==> copied_homed(*d, *ats, hs@),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|q2: int| 0 <= q2 < q ==> plan_off(*d, *ats, hs@, q2),
            forall|q2: int|
                0 <= q2 < q ==> (#[trigger] d.plans@[q2]).frame.buffers@.len() <= u64::MAX,
        decreases d.plans@.len() - q,
    {
        let p = &d.plans[q];
        if q >= ats.rows() {
            return Err((q, usize::MAX));
        }
        let w = Over { f: &p.frame, at: ats.row(q), hs };
        let buffers = p.frame.buffers.len();
        let mut u: usize = 0;
        while u < p.units.len()
            invariant
                q < d.plans@.len(),
                *p == d.plans@[q as int],
                u <= p.units@.len(),
                w@ == (Homed { f: p.frame, at: ats@[q as int], hs: hs@ }),
                forall|i: int|
                    0 <= i < u ==> (#[trigger] p.units@[i]).contract.0 < d.contracts@.len()
                        && contract_off(w@, d.contracts@[p.units@[i].contract.0 as int]),
            decreases p.units@.len() - u,
        {
            let c = p.units[u].contract.0;
            if c >= d.contracts.len() as u64 {
                return Err((q, usize::MAX));
            }
            if let Err(b) = check_contract_off(w, &d.contracts[c as usize]) {
                return Err((q, b as usize));
            }
            u += 1;
        }
        assert(plan_off(*d, *ats, hs@, q as int)) by {
            reveal(plan_off);
        }
        assert(p.frame.buffers@.len() == buffers);
        q += 1;
    }
    proof {
        lemma_copied_homed(*d, *ats, hs@);
    }
    Ok(())
}

// ---------------------------------------------------------------- Who reads a buffer that its plan
// never writes
fn on_host(d: &DeploymentData, x: u64) -> (r: bool)
    ensures
        r == is_host(d.den().devices, DeviceId(x as nat)),
{
    if x >= d.devices.len() as u64 {
        return false;
    }
    assert(d.den().devices[x as int] == d.devices@[x as int].den());
    matches!(d.devices[x as usize].kind, DeviceKindData::Host)
}

/// Whether the event is a driver copy. `false` is also the answer if the check cannot tell.
fn check_driver_copy(d: &DeploymentData, e: &EventData) -> (r: bool)
    ensures
        r ==> driver_copy(d.den(), e.den()),
{
    if e.launches.len() != 1 {
        return false;
    }
    let l = &e.launches[0];
    proof {
        lemma_event_den(*e);
        lemma_launch_den(*l);
        assert(e.den().launches[0] == l.den());
    }
    match l.peer {
        Some(p) => !on_host(d, l.device) && on_host(d, p),
        None => false,
    }
}

/// Whether a view that the event reads has a cell in buffer `b`.
fn check_event_reads_buffer(e: &EventData, b: u64) -> (r: bool)
    ensures
        r ==> event_touches(e.den(), BufferId(b as nat)),
{
    let mut i: usize = 0;
    while i < e.reads.len()
        decreases e.reads@.len() - i,
    {
        let v = &e.reads[i];
        let mut k: usize = 0;
        while k < v.cells.len()
            invariant
                i < e.reads@.len(),
                *v == e.reads@[i as int],
            decreases v.cells@.len() - k,
        {
            if v.cells[k].buffer.0 == b {
                proof {
                    lemma_event_den(*e);
                    lemma_view_den(*v);
                    assert(e.den().reads[i as int] == v.den());
                    assert(cells_den(v.cells@)[k as int] == v.cells@[k as int].den());
                    assert(cells_touch(v.den().cells, BufferId(b as nat)));
                    assert(view_touches(e.den().reads[i as int], BufferId(b as nat)));
                }
                return true;
            }
            k += 1;
        }
        i += 1;
    }
    false
}

/// **Whether a driver copy of plan `q` reads buffer `b`.**
pub(super) fn check_read_by_copy(d: &DeploymentData, q: usize, b: u64) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> copy_touches(d.den(), q as nat, BufferId(b as nat)),
{
    let p = &d.plans[q];
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            q < d.plans@.len(),
            *p == d.plans@[q as int],
        decreases p.units@.len() - u,
    {
        let c = p.units[u].contract.0;
        if c < d.contracts.len() as u64 {
            let k = &d.contracts[c as usize];
            let mut j: usize = 0;
            while j < k.events.len()
                invariant
                    q < d.plans@.len(),
                    *p == d.plans@[q as int],
                    u < p.units@.len(),
                    c == p.units@[u as int].contract.0 && c < d.contracts@.len(),
                    *k == d.contracts@[c as int],
                decreases k.events@.len() - j,
            {
                if check_driver_copy(d, &k.events[j]) && check_event_reads_buffer(&k.events[j], b) {
                    proof {
                        lemma_unit_contract(*d, q as int, u as int);
                        lemma_contract_den(*k);
                        lemma_plan_den(*p);
                        assert(d.den().plans[q as int] == p.den());
                        reveal(copy_touches);
                        assert(plan_event(d.den(), q as nat, u as int, j as int) && event_touches(
                            contract_of(d.den(), q as nat, u as int).events[j as int],
                            BufferId(b as nat),
                        ));
                    }
                    return true;
                }
                j += 1;
            }
        }
        u += 1;
    }
    false
}

} // verus!
