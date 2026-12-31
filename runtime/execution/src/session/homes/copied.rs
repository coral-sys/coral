//! **No upload of a step writes where a copy between a page and the host's memory writes**, checked
//! once when the session opens (`check_copied_allocation_ranges`).
//!
//! A plan that copies writes pages and states on a GPU. Its copies may run on the copy stream, so
//! nothing in a GPU's log says when such a write happens. What was uploaded for a step (a table,
//! its block, a weight of the load) must therefore be elsewhere. Verified startup can decide this:
//! each allocation of each plan has one home, and no two homes share a byte. So the check marks the
//! homes that the copies of such plans write on a GPU, and refuses an upload of any other plan, the
//! load plan included, into a marked one.
//!
//! It also requires that each write of a copy between host and GPU stays in its buffer whatever
//! memory holds (`view_fits`). A copy's addresses are given by numbers and not by loaded words, so
//! this refuses no copy that the planners write, and the buffer of a written byte is known without
//! a memory.
//!
//! Over placed arguments it gives `lemma_copied_byte`: the home of a byte that a copy writes.
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
#[cfg(verus_keep_ghost)]
use {
    super::{
        buffer_placed, allocation_bytes, allocation_fits_range, allocation_ranges_ok,
        lemma_in_home, opened::host_row, placed, AllocationRange,
    },
    crate::session::names::plan_takes::copies_plan,
    coral_runtime_table_checks::frame_names::kind::names_batched_requests,
    coral_plan_devices::copy::{copies_ok, peer_writes::lemma_peer_ends},
    coral_plan_devices::devices::{
        lemma_contract_den, lemma_plan_den, lemma_unit_contract, lemma_view_den,
    },
    coral_plan_ir::{
        data::{FrameData, ViewData},
        facts::{lemma_event_den, lemma_launch_den},
    },
    coral_plan_analysis::bytes_apart::in_place,
    coral_plan_analysis::inside::view_fits,
    coral_plan_dataflow::{
        kept_stated::{is_write, on_host, written_buffer},
        proposals::proposes,
        request_plans::{by_request, computes},
        values_disjoint::lemma_write_in,
    },
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::memory::{
        byte_range, cell_bytes, cells_bytes, point_ok, view_write_bytes, Addr, Args, BufferId,
        DeviceId, Mem, Point,
    },
    coral_spec::execution::kernel_contract::views_write_bytes,
};
use super::FrameFault;
use coral_collections::ragged::Ragged;
use coral_runtime_table_checks::frame_names::kind::{does_compute, names_batched_requests_x};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::EventData;
use coral_plan_ir::data::{DeploymentData, DeviceKindData};
use coral_plan_analysis::inside::check_view_fits;
use coral_plan_dataflow::{proposals::proposes_x, request_plans::runs_last_step};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Statements
/// Event `at.1` of unit `at.0` of plan `p`.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn event_at(d: DeploymentData, p: int, at: (int, int, int, int)) -> EventData {
    d.contracts@[d.plans@[p].units@[at.0].contract.0 as int].events@[at.1]
}

/// `at` names a cell that a copy with another device writes: an upload, a read-back, or a copy
/// between a page and the host's memory.
// verus-lint: allow(no-new-open-spec): a cell's range and one field of its launch
pub open spec fn copy_write(d: DeploymentData, p: int, at: (int, int, int, int)) -> bool {
    is_write(d, p, at) && event_at(d, p, at).launches@.len() > 0 && event_at(
        d,
        p,
        at,
    ).launches@[0].peer is Some
}

/// The written buffer is not on a host.
// verus-lint: allow(no-new-open-spec): the two facts by which the check chooses
pub open spec fn to_gpu(d: DeploymentData, p: int, at: (int, int, int, int)) -> bool {
    copy_write(d, p, at) && !on_host(d, p, written_buffer(d, p, at))
}

/// The home of the written buffer's allocation.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn home_of(
    d: DeploymentData,
    ats: Ragged<usize>,
    p: int,
    at: (int, int, int, int),
) -> usize {
    ats@[p][d.plans@[p].frame.buffers@[written_buffer(d, p, at) as int].alloc as int]
}

/// The write stays in its buffer, and that buffer's allocation has a home.
// verus-lint: allow(no-new-open-spec): two bounds and one opaque fact
pub open spec fn write_placed(
    d: DeploymentData,
    ats: Ragged<usize>,
    p: int,
    at: (int, int, int, int),
) -> bool {
    &&& view_fits(d.plans@[p].frame, event_at(d, p, at).writes@[at.2])
    &&& written_buffer(d, p, at) < d.plans@[p].frame.buffers@.len()
        && d.plans@[p].frame.buffers@[written_buffer(d, p, at) as int].alloc < ats@[p].len()
}

/// **No upload of another plan writes to a home that a plan that copies writes on a GPU**, and each
/// copy between host and GPU stays in its buffer.
#[verifier::opaque]
pub open spec fn copied_allocation_ranges_ok(d: DeploymentData, ats: Ragged<usize>) -> bool {
    &&& forall|p: int, at: (int, int, int, int)|
        0 <= p < d.plans@.len() && #[trigger] copy_write(d, p, at) ==> write_placed(d, ats, p, at)
    &&& forall|p: int, at: (int, int, int, int), q: int, at2: (int, int, int, int)|
        0 <= p < d.plans@.len() && 0 <= q < d.plans@.len() && copies_plan(d, p) && !copies_plan(
            d,
            q,
        ) && #[trigger] to_gpu(d, p, at) && #[trigger] to_gpu(d, q, at2) ==> home_of(d, ats, p, at)
            != home_of(d, ats, q, at2)
}

// ---------------------------------------------------------------- What it gives
/// A device of the plan data is a host exactly if it is one in the core's terms.
proof fn lemma_host_kind(d: DeploymentData, x: u64)
    ensures
        is_host(d.den().devices, DeviceId(x as nat)) == host_row(d, x),
{
    reveal(DeploymentData::den);
}

/// A byte that a write view stores comes from one of its write units, so the view has one.
proof fn lemma_some_unit(m: Mem, args: Args, v: ViewData, x: Addr)
    requires
        view_write_bytes(m, args, v.den()).contains(x),
    ensures
        v.write_units@.len() > 0,
{
    lemma_view_den(v);
    let pt = choose|pt: Point| #[trigger]
        point_ok(m, args, v.den(), pt) && cells_bytes(m, args, pt, v.den().write_units).contains(x);
    let k = choose|k: int|
        0 <= k < v.den().write_units.len() && #[trigger] cell_bytes(
            m,
            args,
            pt,
            v.den().write_units[k],
        ).contains(x);
}

/// The premises of the two lemmas below about byte `mx.1`, which event `at` of a record of plan `p`
/// writes at memory `mx.0`: the event is a copy between host and GPU, and the record's arguments
/// `args` are placed over the homes `hs`.
#[verifier::opaque]
pub open spec fn copy_stores(
    d: DeploymentData,
    ats: Ragged<usize>,
    hs: Seq<AllocationRange>,
    p: int,
    args: Args,
    at: (int, int),
    mx: (Mem, Addr),
) -> bool {
    &&& copied_allocation_ranges_ok(d, ats) && 0 <= p < d.plans@.len() && plan_event(
        d.den(),
        p as nat,
        at.0,
        at.1,
    )
    &&& d.plans@[p].units@[at.0].contract.0 < d.contracts@.len() && args_ok(d.den(), p as nat, args)
    &&& placed(d.plans@[p].frame, hs, ats@[p], args) && allocation_ranges_ok(
        d.plans@[p].frame,
        hs,
        ats@[p],
    )
    &&& {
        let e = contract_of(d.den(), p as nat, at.0).events[at.1];
        e.launches.len() > 0 && e.launches[0].peer is Some && views_write_bytes(
            mx.0,
            args,
            e.writes,
        ).contains(mx.1)
    }
}

/// **A byte that a copy between host and GPU writes is in the home of a buffer that the copy
/// names**, and on a host exactly if that buffer is.
pub proof fn lemma_copied_byte(
    d: DeploymentData,
    ats: Ragged<usize>,
    hs: Seq<AllocationRange>,
    p: int,
    args: Args,
    at: (int, int),
    mx: (Mem, Addr),
) -> (w: (int, int, int, int))
    requires
        copy_stores(d, ats, hs, p, args, at, mx),
    ensures
        copy_write(d, p, w) && w.0 == at.0 && w.1 == at.1,
        home_of(d, ats, p, w) < hs.len() && allocation_bytes(
            hs[home_of(d, ats, p, w) as int],
        ).contains(mx.1),
        on_host(d, p, written_buffer(d, p, w)) == is_host(d.den().devices, mx.1.device),
        host_row(d, hs[home_of(d, ats, p, w) as int].device) == is_host(
            d.den().devices,
            mx.1.device,
        ),
{
    reveal(copy_stores);
    let ((u, j), (m, x)) = (at, mx);
    let (pl, f) = (d.plans@[p], d.plans@[p].frame);
    let kd = d.contracts@[pl.units@[u].contract.0 as int];
    lemma_plan_den(pl);
    assert(d.den().plans[p] == pl.den()) by {
        reveal(DeploymentData::den);
    }
    lemma_unit_contract(d, p, u);
    lemma_contract_den(kd);
    let ed = kd.events@[j];
    lemma_event_den(ed);
    lemma_launch_den(ed.launches@[0]);
    let e = contract_of(d.den(), p as nat, u).events[j];
    assert(e == ed.den());
    let i = choose|i: int|
        0 <= i < e.writes.len() && #[trigger] view_write_bytes(m, args, e.writes[i]).contains(x);
    let v = ed.writes@[i];
    assert(e.writes[i] == v.den());
    lemma_some_unit(m, args, v, x);
    assert(is_write(d, p, (u, j, i, 0)) && copy_write(d, p, (u, j, i, 0)));
    assert(view_fits(f, v)) by {
        reveal(copied_allocation_ranges_ok);
        assert(write_placed(d, ats, p, (u, j, i, 0)));
    }
    let c = lemma_write_in(d.den(), p as nat, args, m, f, v, x);
    let w = (u, j, i, c);
    let b = written_buffer(d, p, w);
    assert(is_write(d, p, w) && copy_write(d, p, w) && b == v.write_units@[c].buffer.0);
    assert(write_placed(d, ats, p, w)) by {
        reveal(copied_allocation_ranges_ok);
    }
    assert(buffer_bytes(args, f.den(), BufferId(b as nat)).contains(x)) by {
        reveal(in_place);
    }
    lemma_in_home(f, hs, ats@[p], args, b as int);
    let (a, h) = (f.buffers@[b as int].alloc as int, home_of(d, ats, p, w) as int);
    assert(allocation_fits_range(f, hs, ats@[p], a) && f.allocs@.len() == ats@[p].len()) by {
        reveal(allocation_ranges_ok);
    }
    assert(allocation_bytes(hs[h]).contains(x));
    assert(x.device == DeviceId(hs[h].device as nat));
    lemma_host_kind(d, hs[h].device);
    w
}

/// A buffer that is on a host in the plan data is on one in the core's terms.
proof fn lemma_host_buffer(d: DeploymentData, p: int, b: u64)
    requires
        on_host(d, p, b),
    ensures
        is_host(d.den().devices, buffer_device(d.plans@[p].frame.den(), BufferId(b as nat))),
{
    let f = d.plans@[p].frame;
    reveal(FrameData::den);
    lemma_host_kind(d, f.allocs@[f.buffers@[b as int].alloc as int].device);
    assert(f.den().buffers[BufferId(b as nat)] == f.buffers@[b as int].den());
}

/// **A copy with a peer writes one buffer**: the buffer of cell `w` is the buffer of every cell
/// that its event writes.
proof fn lemma_one_written(d: DeploymentData, p: int, w: (int, int, int, int), i: int, b: BufferId)
    requires
        copies_ok(d) && 0 <= p < d.plans@.len() && copy_write(d, p, w),
        ({
            let e = d.contracts@[d.plans@[p].units@[w.0].contract.0 as int].den().events[w.1];
            0 <= i < e.writes.len() && cells_in(e.writes[i].write_units, b)
        }),
    ensures
        b == BufferId(written_buffer(d, p, w) as nat),
{
    let kd = d.contracts@[d.plans@[p].units@[w.0].contract.0 as int];
    let e = kd.den().events[w.1];
    lemma_contract_den(kd);
    lemma_event_den(kd.events@[w.1]);
    let v = kd.events@[w.1].writes@[w.2];
    lemma_view_den(v);
    let c = BufferId(written_buffer(d, p, w) as nat);
    assert(e.writes[w.2] == v.den() && v.den().write_units[w.3].buffer == c);
    assert(cells_in(e.writes[w.2].write_units, c));
    let ends = lemma_peer_ends(d, p, w.0, w.1, 0);
    assert(view_touches(e.writes[0], b) && view_touches(e.writes[0], c));
}

/// **What an upload writes is not on a host**: its event writes one buffer, and a buffer that it
/// writes is on a GPU. `w` is any cell that it writes.
proof fn lemma_upload_end(d: DeploymentData, p: int, w: (int, int, int, int), i: int, b: BufferId)
    requires
        copies_ok(d) && 0 <= p < d.plans@.len() && copy_write(d, p, w),
        ({
            let e = d.contracts@[d.plans@[p].units@[w.0].contract.0 as int].den().events[w.1];
            0 <= i < e.writes.len() && cells_in(e.writes[i].write_units, b)
        }),
        !is_host(d.den().devices, buffer_device(d.plans@[p].frame.den(), b)),
    ensures
        !on_host(d, p, written_buffer(d, p, w)),
{
    lemma_one_written(d, p, w, i, b);
    if on_host(d, p, written_buffer(d, p, w)) {
        lemma_host_buffer(d, p, written_buffer(d, p, w));
    }
}

/// **A byte that an upload writes is not on a host**: a copy writes one buffer, and an upload's is
/// on a GPU.
pub proof fn lemma_upload_byte(
    d: DeploymentData,
    ats: Ragged<usize>,
    hs: Seq<AllocationRange>,
    p: int,
    args: Args,
    at: (int, int),
    mx: (Mem, Addr),
)
    requires
        copies_ok(d) && copy_stores(d, ats, hs, p, args, at, mx),
        exists|i: int, b: BufferId|
            0 <= i < contract_of(d.den(), p as nat, at.0).events[at.1].writes.len()
                && #[trigger] cells_in(
                contract_of(d.den(), p as nat, at.0).events[at.1].writes[i].write_units,
                b,
            ) && !is_host(d.den().devices, buffer_device(d.den().plans[p].frame, b)),
    ensures
        !is_host(d.den().devices, mx.1.device),
{
    let w = lemma_copied_byte(d, ats, hs, p, args, at, mx);
    reveal(copy_stores);
    let pl = d.plans@[p];
    lemma_unit_contract(d, p, at.0);
    let e = contract_of(d.den(), p as nat, at.0).events[at.1];
    assert(e == d.contracts@[pl.units@[at.0].contract.0 as int].den().events[at.1]);
    let (i, b) = choose|i: int, b: BufferId|
        0 <= i < e.writes.len() && #[trigger] cells_in(e.writes[i].write_units, b) && !is_host(
            d.den().devices,
            buffer_device(d.den().plans[p].frame, b),
        );
    lemma_upload_end(d, p, w, i, b);
}

// ---------------------------------------------------------------- The check
/// `copies_plan`, decided.
fn check_copies_plan(d: &DeploymentData, q: usize) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r == copies_plan(*d, q as int),
{
    let p = &d.plans[q];
    if does_compute(p) || !names_batched_requests_x(p) {
        return false;
    }
    #[allow(clippy::manual_unwrap_or, reason = "the match is the form Verus reads")]
    let one = match runs_last_step(p) {
        Some(b) => b,
        None => true,
    };
    !one && !proposes_x(d, q, &mut 0)
}

/// Decides whether the buffer is not on a host (`on_host`).
fn check_off_host(d: &DeploymentData, q: usize, b: u64) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r == !on_host(*d, q as int, b),
{
    let f = &d.plans[q].frame;
    if b >= f.buffers.len() as u64 || f.buffers[b as usize].alloc >= f.allocs.len() as u64 {
        return true;
    }
    let dev = f.allocs[f.buffers[b as usize].alloc as usize].device;
    !(dev < d.devices.len() as u64 && matches!(d.devices[dev as usize].kind, DeviceKindData::Host))
}

/// The home of `at` is one of `seen`.
spec fn seen_at(
    d: DeploymentData,
    ats: Ragged<usize>,
    p: int,
    seen: Seq<bool>,
    at: (int, int, int, int),
) -> bool {
    home_of(d, ats, p, at) < seen.len() && seen[home_of(d, ats, p, at) as int]
}

/// What a scan establishes for `at`: the write is placed, and the home of a write to a GPU is
/// marked with `mark`, and not marked without it.
spec fn scanned(
    d: DeploymentData,
    ats: Ragged<usize>,
    p: int,
    seen: Seq<bool>,
    mark: bool,
    at: (int, int, int, int),
) -> bool {
    copy_write(d, p, at) ==> write_placed(d, ats, p, at) && (!on_host(
        d,
        p,
        written_buffer(d, p, at),
    ) ==> seen_at(d, ats, p, seen, at) == mark)
}

/// No mark is removed, and without `mark` none is added.
spec fn grown(old: Seq<bool>, new: Seq<bool>, mark: bool) -> bool {
    new.len() == old.len() && (forall|h: int| 0 <= h < old.len() && old[h] ==> #[trigger] new[h])
        && (!mark ==> new == old)
}

/// `scanned` still holds after more marks are added.
proof fn lemma_scanned_on(
    d: DeploymentData,
    ats: Ragged<usize>,
    p: int,
    x: (Seq<bool>, Seq<bool>),
    mark: bool,
    at: (int, int, int, int),
)
    requires
        scanned(d, ats, p, x.0, mark, at) && grown(x.0, x.1, mark),
    ensures
        scanned(d, ats, p, x.1, mark, at),
{
    if copy_write(d, p, at) && !on_host(d, p, written_buffer(d, p, at)) && mark {
        assert(x.0[home_of(d, ats, p, at) as int]);
    }
}

/// One cell of a copy's write: with `mark` its home is marked, and without it a marked home is
/// refused.
fn scan_cell(
    d: &DeploymentData,
    ats: &Ragged<usize>,
    p: usize,
    b: u64,
    seen: &mut Vec<bool>,
    mark: bool,
) -> (r: Result<(), FrameFault>)
    requires
        p < d.plans@.len() == ats@.len(),
    ensures
        grown(old(seen)@, final(seen)@, mark),
        r is Ok ==> {
            let f = d.plans@[p as int].frame;
            &&& b < f.buffers@.len() && f.buffers@[b as int].alloc < ats@[p as int].len()
            &&& !on_host(*d, p as int, b) ==> {
                let h = ats@[p as int][f.buffers@[b as int].alloc as int];
                (h < final(seen)@.len() && final(seen)@[h as int]) == mark
            }
        },
{
    let f = &d.plans[p].frame;
    if b >= f.buffers.len() as u64 {
        return Err(FrameFault::CopyPast(p, b));
    }
    let a = f.buffers[b as usize].alloc;
    let at = ats.row(p);
    if a >= at.len() as u64 {
        return Err(FrameFault::CopyPast(p, b));
    }
    if !check_off_host(d, p, b) {
        return Ok(());
    }
    let h = at[a as usize];
    if h >= seen.len() {
        return Err(FrameFault::CopyPast(p, b));
    }
    if mark {
        seen.set(h, true);
        Ok(())
    } else if seen[h] {
        Err(FrameFault::CopiedRange(p, b))
    } else {
        Ok(())
    }
}

/// Scans the writes of event `at.1` of unit `at.0` of plan `p`.
fn scan_event(
    d: &DeploymentData,
    ats: &Ragged<usize>,
    p: usize,
    at: (usize, usize),
    seen: &mut Vec<bool>,
    mark: bool,
    steps: &mut u64,
) -> (r: Result<(), FrameFault>)
    requires
        p < d.plans@.len() == ats@.len() && at.0 < d.plans@[p as int].units@.len()
            && d.plans@[p as int].units@[at.0 as int].contract.0 < d.contracts@.len(),
        at.1 < d.contracts@[d.plans@[p as int].units@[at.0 as int].contract.0 as int].events@.len(),
    ensures
        grown(old(seen)@, final(seen)@, mark),
        r is Ok ==> forall|x: (int, int, int, int)|
            x.0 == at.0 && x.1 == at.1 ==> #[trigger] scanned(
                *d,
                *ats,
                p as int,
                final(seen)@,
                mark,
                x,
            ),
{
    let (u, j) = at;
    let n = d.contracts.len();
    assert(d.plans@[p as int].units@[u as int].contract.0 < n);
    let e = &d.contracts[d.plans[p].units[u].contract.0 as usize].events[j];
    if e.launches.len() == 0 || e.launches[0].peer.is_none() {
        return Ok(());
    }
    let mut w: usize = 0;
    while w < e.writes.len()
        invariant
            p < d.plans@.len() == ats@.len() && u < d.plans@[p as int].units@.len()
                && d.plans@[p as int].units@[u as int].contract.0 < d.contracts@.len(),
            j < d.contracts@[d.plans@[p as int].units@[u as int].contract.0 as int].events@.len(),
            *e
                == d.contracts@[d.plans@[p as int].units@[u as int].contract.0 as int].events@[j as int],
            w <= e.writes@.len() && grown(old(seen)@, seen@, mark),
            forall|x: (int, int, int, int)|
                x.0 == u && x.1 == j && x.2 < w ==> #[trigger] scanned(
                    *d,
                    *ats,
                    p as int,
                    seen@,
                    mark,
                    x,
                ),
        decreases e.writes@.len() - w,
    {
        let v = &e.writes[w];
        if v.write_units.len() > 0 && !check_view_fits(&d.plans[p].frame, v, steps) {
            return Err(FrameFault::CopyPast(p, v.write_units[0].buffer.0));
        }
        let mut c: usize = 0;
        while c < v.write_units.len()
            invariant
                p < d.plans@.len() == ats@.len() && u < d.plans@[p as int].units@.len()
                    && d.plans@[p as int].units@[u as int].contract.0 < d.contracts@.len(),
                j
                    < d.contracts@[d.plans@[p as int].units@[u as int].contract.0 as int].events@.len(),
                *e
                    == d.contracts@[d.plans@[p as int].units@[u as int].contract.0 as int].events@[j as int],
                w < e.writes@.len() && *v == e.writes@[w as int] && c <= v.write_units@.len()
                    && grown(old(seen)@, seen@, mark),
                v.write_units@.len() > 0 ==> view_fits(d.plans@[p as int].frame, *v),
                forall|x: (int, int, int, int)|
                    x.0 == u && x.1 == j && (x.2 < w || x.2 == w && x.3 < c) ==> #[trigger] scanned(
                        *d,
                        *ats,
                        p as int,
                        seen@,
                        mark,
                        x,
                    ),
            decreases v.write_units@.len() - c,
        {
            let ghost s0 = seen@;
            scan_cell(d, ats, p, v.write_units[c].buffer.0, seen, mark)?;
            proof {
                assert forall|x: (int, int, int, int)|
                    x.0 == u && x.1 == j && (x.2 < w || x.2 == w && x.3 < c
                        + 1) implies #[trigger] scanned(*d, *ats, p as int, seen@, mark, x) by {
                    if x.2 < w || x.3 < c {
                        lemma_scanned_on(*d, *ats, p as int, (s0, seen@), mark, x);
                    } else {
                        assert(written_buffer(*d, p as int, x)
                            == v.write_units@[c as int].buffer.0);
                    }
                }
            }
            c += 1;
        }
        w += 1;
    }
    Ok(())
}

/// Scans every copy between host and GPU of plan `p`. With `mark`, the homes that they write on a
/// GPU are marked; without it, a marked one is refused.
fn scan_plan(
    d: &DeploymentData,
    ats: &Ragged<usize>,
    p: usize,
    seen: &mut Vec<bool>,
    mark: bool,
    steps: &mut u64,
) -> (r: Result<(), FrameFault>)
    requires
        p < d.plans@.len() == ats@.len(),
    ensures
        grown(old(seen)@, final(seen)@, mark),
        r is Ok ==> forall|at: (int, int, int, int)| #[trigger]
            scanned(*d, *ats, p as int, final(seen)@, mark, at),
{
    let us = &d.plans[p].units;
    let mut u: usize = 0;
    while u < us.len()
        invariant
            p < d.plans@.len() == ats@.len() && *us == d.plans@[p as int].units && u <= us@.len()
                && grown(old(seen)@, seen@, mark),
            forall|at: (int, int, int, int)|
                at.0 < u ==> #[trigger] scanned(*d, *ats, p as int, seen@, mark, at),
        decreases us@.len() - u,
    {
        let k = us[u].contract.0;
        if k < d.contracts.len() as u64 {
            let es = &d.contracts[k as usize].events;
            let mut j: usize = 0;
            while j < es.len()
                invariant
                    p < d.plans@.len() == ats@.len() && *us == d.plans@[p as int].units && u
                        < us@.len() && k == us@[u as int].contract.0 && k < d.contracts@.len(),
                    *es == d.contracts@[k as int].events && j <= es@.len() && grown(
                        old(seen)@,
                        seen@,
                        mark,
                    ),
                    forall|at: (int, int, int, int)|
                        at.0 < u || at.0 == u && at.1 < j ==> #[trigger] scanned(
                            *d,
                            *ats,
                            p as int,
                            seen@,
                            mark,
                            at,
                        ),
                decreases es@.len() - j,
            {
                let ghost s0 = seen@;
                scan_event(d, ats, p, (u, j), seen, mark, steps)?;
                proof {
                    assert forall|at: (int, int, int, int)|
                        at.0 < u || at.0 == u && at.1 < j + 1 implies #[trigger] scanned(
                        *d,
                        *ats,
                        p as int,
                        seen@,
                        mark,
                        at,
                    ) by {
                        if at.0 < u || at.1 < j {
                            lemma_scanned_on(*d, *ats, p as int, (s0, seen@), mark, at);
                        } else {
                            assert(at.0 == u && at.1 == j);
                        }
                    }
                }
                j += 1;
            }
        }
        u += 1;
    }
    Ok(())
}

/// Of the plans below `n`, those that copy (`mark`), or those that do not, were scanned.
spec fn plans_scanned(
    d: DeploymentData,
    ats: Ragged<usize>,
    n: int,
    seen: Seq<bool>,
    mark: bool,
) -> bool {
    forall|p: int, at: (int, int, int, int)|
        0 <= p < n && copies_plan(d, p) == mark ==> #[trigger] scanned(d, ats, p, seen, mark, at)
}

/// One pass over the plans that copy, or over all others.
fn scan_plans(
    d: &DeploymentData,
    ats: &Ragged<usize>,
    copying: &[bool],
    seen: &mut Vec<bool>,
    mark: bool,
) -> (r: Result<(), FrameFault>)
    requires
        d.plans@.len() == ats@.len() == copying@.len(),
        forall|p: int| 0 <= p < copying@.len() ==> #[trigger] copying@[p] == copies_plan(*d, p),
    ensures
        grown(old(seen)@, final(seen)@, mark),
        r is Ok ==> plans_scanned(*d, *ats, d.plans@.len() as int, final(seen)@, mark),
{
    let mut steps: u64 = 0;
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            d.plans@.len() == ats@.len() == copying@.len() && p <= d.plans@.len() && grown(
                old(seen)@,
                seen@,
                mark,
            ),
            forall|p: int| 0 <= p < copying@.len() ==> #[trigger] copying@[p] == copies_plan(*d, p),
            plans_scanned(*d, *ats, p as int, seen@, mark),
        decreases d.plans@.len() - p,
    {
        if copying[p] == mark {
            let ghost s0 = seen@;
            scan_plan(d, ats, p, seen, mark, &mut steps)?;
            proof {
                assert forall|q: int, at: (int, int, int, int)|
                    0 <= q < p + 1 && copies_plan(*d, q) == mark implies #[trigger] scanned(
                    *d,
                    *ats,
                    q,
                    seen@,
                    mark,
                    at,
                ) by {
                    if q < p {
                        lemma_scanned_on(*d, *ats, q, (s0, seen@), mark, at);
                    }
                }
            }
        }
        p += 1;
    }
    Ok(())
}

/// **Decides `copied_allocation_ranges_ok`, or refuses by name.** `homes`: the number of homes that
/// the session has.
pub fn check_copied_allocation_ranges(d: &DeploymentData, ats: &Ragged<usize>, homes: usize) -> (r:
    Result<(), FrameFault>)
    requires
        ats@.len() == d.plans@.len(),
    ensures
        r is Ok ==> copied_allocation_ranges_ok(*d, *ats),
{
    let mut copying: Vec<bool> = Vec::with_capacity(d.plans.len());
    while copying.len() < d.plans.len()
        invariant
            copying@.len() <= d.plans@.len(),
            forall|p: int| 0 <= p < copying@.len() ==> #[trigger] copying@[p] == copies_plan(*d, p),
        decreases d.plans@.len() - copying@.len(),
    {
        let c = check_copies_plan(d, copying.len());
        copying.push(c);
    }
    let mut seen: Vec<bool> = vec![false; homes];
    scan_plans(d, ats, copying.as_slice(), &mut seen, true)?;
    let ghost marks = seen@;
    scan_plans(d, ats, copying.as_slice(), &mut seen, false)?;
    proof {
        reveal(copied_allocation_ranges_ok);
        assert(seen@ == marks);
        assert forall|p: int, at: (int, int, int, int)|
            0 <= p < d.plans@.len() && #[trigger] copy_write(*d, p, at) implies write_placed(
            *d,
            *ats,
            p,
            at,
        ) by {
            assert(scanned(*d, *ats, p, marks, copies_plan(*d, p), at));
        }
        assert forall|p: int, at: (int, int, int, int), q: int, at2: (int, int, int, int)|
            0 <= p < d.plans@.len() && 0 <= q < d.plans@.len() && copies_plan(*d, p)
                && !copies_plan(*d, q) && #[trigger] to_gpu(*d, p, at) && #[trigger] to_gpu(
                *d,
                q,
                at2,
            ) implies home_of(*d, *ats, p, at) != home_of(*d, *ats, q, at2) by {
            assert(scanned(*d, *ats, p, marks, true, at));
            assert(scanned(*d, *ats, q, marks, false, at2));
        }
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests;
