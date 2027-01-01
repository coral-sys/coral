//! **Places the memory of the plans on the GPUs** ([`place_allocation_ranges`]): how many homes a
//! path asks for on each GPU, how large each one is, and which one each allocation of each plan
//! has. This code decides and is not trusted: `SessionAllocations::open` checks the result.
//!
//! The plans themselves say which memory must last. A later record reads what an earlier one left
//! only through an entry fact of its plan. So an allocation on a GPU is of one of two kinds.
//!
//! **Kept**: an entry fact of some plan names a buffer in it, such as a weight, a request's pages
//! or a table. It has one home, shared by every plan that has the same buffer (`same_buffer`, the
//! relation that the check of the homes at startup uses). Some places outlive a record and no fact
//! speaks of them: a plan that only proposes tokens states no value, so it does not say what it
//! reads from an earlier record, such as the model's output or its own cache; and the arrays beside
//! the last picks on the other chips of a mesh are handed from step to step, though nothing is made
//! of them. So a buffer is kept too if every plan has the same buffer under its number, since the
//! builder numbers what outlives a record that way (`in_every_plan`). One buffer too many costs
//! memory. One too few can make proposed tokens worse, or a launch refused for an array that is not
//! there; it can make no stated value wrong, since no fact is about it.
//!
//! **A record's own**: any other allocation, for what the units compute and what the uploads bring.
//! The plans share the homes of these. The largest such allocation of each plan on a GPU has that
//! GPU's first shared home, the next largest has the second, and so on. Each home is as large as
//! its largest allocation, and no other way to share homes takes fewer bytes.
//!
//! **Two allocations of one plan never share a home**, since they have different positions in that
//! order. So only allocations of two different records can share one. Values of one record that
//! overlap do so inside one allocation, where the plan verifier checked them.
//!
//! Sharing the second kind is safe because everything that uses it runs on one stream of the GPU,
//! the steps' stream (`parts_ordered` of the core). Copies between a GPU and host memory may run on
//! a stream of their own, but they use none of this memory: every byte of a GPU that a copy names
//! lies in a page or a state that its record names (`concurrent_copies::copy_in_pages`, proved for
//! the session's runs), and those are kept.
//!
//! A home has at least one byte: a plan may have an empty allocation, and a GPU cannot allocate
//! zero bytes.
//!
//! Host memory is not placed here. The path makes its slots and its inboxes itself.
use crate::session::homes::kept::Ragged;
use crate::session::homes::opened::AllocationRangesRefusal;
use crate::session::homes::FrameFault;
use coral_plan_analysis::args::linear_ints;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
use coral_plan_ir::data::{
    AffineData, AssertData, DeploymentData, DeviceKindData, FrameData, TargetData, ViewData,
};
use coral_plan_dataflow::kept_stated::same_buffer_x;
use coral_runtime_table_checks::frame_names::kind::{does_compute, names_batched_requests_x};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::Args;
#[cfg(verus_keep_ghost)]
use crate::session::homes::opened::host_row;
use vstd::prelude::*;

verus! {

/// A piece of GPU memory that the plans share, without an address.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct AllocationRangeRequest {
    /// The GPU, as an index in the device table.
    pub device: u64,
    /// Its size in bytes.
    pub size: u64,
    /// Whether a plan that only copies names it: it holds pages or states that go to the host's
    /// memory and come back.
    pub copied: bool,
}

/// How many homes of `homes` from home `i` on are alike: of its GPU and its size, and copied as it
/// is. 0 where no plan copies it. It decides where the homes lie and nothing that is proved.
pub(super) fn alike(homes: &[AllocationRangeRequest], i: usize) -> (n: u64) {
    let mut n: u64 = 0;
    let mut k: usize = i;
    while i < homes.len() && homes[i].copied && k < homes.len()
        invariant
            n <= k - i && i <= k,
        decreases homes@.len() - k,
    {
        if homes[k].copied && homes[k].device == homes[i].device && homes[k].size == homes[i].size {
            n += 1;
        }
        k += 1;
    }
    n
}

/// Whether entry `x` of the device table is a host.
pub(super) fn is_host_row(d: &DeploymentData, x: u64) -> (r: bool)
    ensures
        r == host_row(*d, x),
{
    x < d.devices.len() as u64 && matches!(d.devices[x as usize].kind, DeviceKindData::Host)
}

/// The entry of an allocation that has no home, or none yet. An allocation on a host never
/// gets one here.
const NO_RANGE: usize = usize::MAX;

/// A kept allocation: buffer `buffer` of plan `plan` lies in allocation `alloc`, whose home is
/// `home`. An entry fact of the plan names the buffer, or every plan has it.
struct Kept {
    plan: usize,
    buffer: u64,
    alloc: usize,
    home: usize,
}

/// Appends to `out` the buffers from which `a` reads a word.
fn affine_buffers(a: &AffineData, out: &mut Vec<u64>) {
    let mut w: usize = 0;
    while w < a.words.len()
        decreases a.words@.len() - w,
    {
        out.push(a.words[w].1.buffer.0);
        w += 1;
    }
}

/// `affine_buffers` of each term of `terms`.
fn affines_buffers(terms: &[AffineData], out: &mut Vec<u64>) {
    let mut i: usize = 0;
    while i < terms.len()
        decreases terms@.len() - i,
    {
        affine_buffers(&terms[i], out);
        i += 1;
    }
}

/// Appends the buffers in which `view` has a cell or from which it reads a word.
fn view_buffers(view: &ViewData, out: &mut Vec<u64>) {
    affines_buffers(view.guards.as_slice(), out);
    let mut c: usize = 0;
    while c < view.cells.len()
        decreases view.cells@.len() - c,
    {
        out.push(view.cells[c].buffer.0);
        affine_buffers(&view.cells[c].offset, out);
        c += 1;
    }
}

/// Appends the buffers from which the name `target` reads a word.
fn target_buffers(target: &TargetData, out: &mut Vec<u64>) {
    affine_buffers(&target.group, out);
    affine_buffers(&target.index, out);
    affine_buffers(&target.element, out);
    if let Some(pin) = &target.pin {
        affines_buffers(pin.guards.as_slice(), out);
    }
}

/// **Every buffer that fact `a` names**: those of a value's cells, and those of every word that it
/// reads.
fn fact_buffers(a: &AssertData) -> (r: Vec<u64>) {
    let mut out: Vec<u64> = Vec::new();
    match a {
        AssertData::Stores { view, target } => {
            view_buffers(view, &mut out);
            target_buffers(target, &mut out);
        },
        AssertData::AllHold { guards, conclusion, .. } => {
            affines_buffers(guards.as_slice(), &mut out);
            affine_buffers(conclusion, &mut out);
        },
        AssertData::Distinct { guards, value, .. } => {
            affines_buffers(guards.as_slice(), &mut out);
            affine_buffers(value, &mut out);
        },
        AssertData::Apart { left, right } => {
            affines_buffers(left.guards.as_slice(), &mut out);
            affine_buffers(&left.value, &mut out);
            affines_buffers(right.guards.as_slice(), &mut out);
            affine_buffers(&right.value, &mut out);
        },
    }
    out
}

/// The allocation of `f` in which buffer `b` lies, if it is on a GPU.
fn gpu_alloc(d: &DeploymentData, f: &FrameData, b: u64) -> (r: Option<usize>)
    ensures
        r matches Some(a) ==> a < f.allocs@.len(),
{
    if b >= f.buffers.len() as u64 || f.buffers[b as usize].alloc >= f.allocs.len() as u64 {
        return None;
    }
    let a = f.buffers[b as usize].alloc as usize;
    if is_host_row(d, f.allocs[a].device) {
        None
    } else {
        Some(a)
    }
}

/// The home of each allocation of plan `q` that is kept according to `kept`, and `NO_RANGE` for
/// every other.
fn kept_row(d: &DeploymentData, q: usize, kept: &[Kept]) -> (r: Vec<usize>)
    requires
        q < d.plans@.len(),
        forall|k: int| 0 <= k < kept@.len() ==> (#[trigger] kept@[k]).plan < d.plans@.len(),
    ensures
        r@.len() == d.plans@[q as int].frame.allocs@.len(),
{
    let n = d.plans[q].frame.allocs.len();
    let mut row: Vec<usize> = Vec::with_capacity(n);
    while row.len() < n
        invariant
            row@.len() <= n,
        decreases n - row@.len(),
    {
        row.push(NO_RANGE);
    }
    let mut k: usize = 0;
    while k < kept.len()
        invariant
            q < d.plans@.len(),
            row@.len() == n,
            forall|j: int| 0 <= j < kept@.len() ==> (#[trigger] kept@[j]).plan < d.plans@.len(),
        decreases kept@.len() - k,
    {
        let x = &kept[k];
        if x.alloc < n && same_buffer_x(d, x.plan, q, x.buffer) {
            row.set(x.alloc, x.home);
        }
        k += 1;
    }
    row
}

/// Whether every plan has the same buffer `b` as plan `q`.
fn in_every_plan(d: &DeploymentData, q: usize, b: u64) -> (r: bool)
    requires
        q < d.plans@.len(),
{
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            q < d.plans@.len(),
        decreases d.plans@.len() - p,
    {
        if !same_buffer_x(d, q, p, b) {
            return false;
        }
        p += 1;
    }
    true
}

/// **Every kept allocation of the plans**, each once, and a home for each. A home has one byte
/// until `grow` enlarges it.
fn kept_allocs(d: &DeploymentData, homes: &mut Vec<AllocationRangeRequest>) -> (r: Vec<Kept>)
    ensures
        forall|k: int| 0 <= k < r@.len() ==> (#[trigger] r@[k]).plan < d.plans@.len(),
{
    let mut kept: Vec<Kept> = Vec::new();
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            forall|k: int| 0 <= k < kept@.len() ==> (#[trigger] kept@[k]).plan < d.plans@.len(),
        decreases d.plans@.len() - q,
    {
        let f = &d.plans[q].frame;
        let mut row = kept_row(d, q, kept.as_slice());
        let entry = &d.plans[q].entry;
        let mut x: usize = 0;
        while x < entry.len()
            invariant
                q < d.plans@.len(),
                *f == d.plans@[q as int].frame,
                row@.len() == f.allocs@.len(),
                forall|k: int| 0 <= k < kept@.len() ==> (#[trigger] kept@[k]).plan < d.plans@.len(),
            decreases entry@.len() - x,
        {
            let named = fact_buffers(&entry[x]);
            let mut i: usize = 0;
            while i < named.len()
                invariant
                    q < d.plans@.len(),
                    *f == d.plans@[q as int].frame,
                    row@.len() == f.allocs@.len(),
                    forall|k: int|
                        0 <= k < kept@.len() ==> (#[trigger] kept@[k]).plan < d.plans@.len(),
                decreases named@.len() - i,
            {
                if let Some(a) = gpu_alloc(d, f, named[i]) {
                    if row[a] == NO_RANGE {
                        let home = homes.len();
                        homes.push(
                            AllocationRangeRequest {
                                device: f.allocs[a].device,
                                size: 1,
                                copied: false,
                            },
                        );
                        kept.push(Kept { plan: q, buffer: named[i], alloc: a, home });
                        row.set(a, home);
                    }
                }
                i += 1;
            }
            x += 1;
        }
        // What every plan has under one number outlives a record, also where no fact speaks of it:
        // the draft tokens' places, and those beside the last picks on the other chips of a mesh.
        let mut b: usize = 0;
        while b < f.buffers.len()
            invariant
                q < d.plans@.len(),
                *f == d.plans@[q as int].frame,
                row@.len() == f.allocs@.len(),
                forall|k: int| 0 <= k < kept@.len() ==> (#[trigger] kept@[k]).plan < d.plans@.len(),
            decreases f.buffers@.len() - b,
        {
            if let Some(a) = gpu_alloc(d, f, b as u64) {
                if row[a] == NO_RANGE && in_every_plan(d, q, b as u64) {
                    let home = homes.len();
                    homes.push(
                        AllocationRangeRequest {
                            device: f.allocs[a].device,
                            size: 1,
                            copied: false,
                        },
                    );
                    kept.push(Kept { plan: q, buffer: b as u64, alloc: a, home });
                    row.set(a, home);
                }
            }
            b += 1;
        }
        q += 1;
    }
    kept
}

/// The size in bytes of each allocation of `f`, with every parameter at the top of its range.
/// `Err`: the first allocation whose size has no value, is negative or is past the last address. An
/// allocation whose size depends on the record has no single home, and the check at startup refuses
/// it.
fn bytes_of(f: &FrameData) -> (r: Result<Vec<u64>, FrameFault>)
    ensures
        r matches Ok(v) ==> v@.len() == f.allocs@.len(),
{
    let mut ints: Vec<i64> = Vec::with_capacity(f.params.len());
    let mut p: usize = 0;
    while p < f.params.len()
        decreases f.params@.len() - p,
    {
        ints.push(f.params[p].1);
        p += 1;
    }
    let ghost args = Args { ints: ints_den(ints@), base: IMap::empty() };
    let none: Vec<i64> = Vec::new();  // a tile's size reads no coordinate
    let mut out: Vec<u64> = Vec::with_capacity(f.allocs.len());
    let mut a: usize = 0;
    while a < f.allocs.len()
        invariant
            args.ints == ints_den(ints@),
            a <= f.allocs@.len(),
            out@.len() == a,
        decreases f.allocs@.len() - a,
    {
        let tiles = &f.allocs[a].tiles;
        let mut sum: u64 = 0;
        let mut t: usize = 0;
        while t < tiles.len()
            invariant
                args.ints == ints_den(ints@),
            decreases tiles@.len() - t,
        {
            let n = match linear_ints(Ghost(args), ints.as_slice(), none.as_slice(), &tiles[t]) {
                Some(n) if n >= 0 => n as u64,
                _ => return Err(FrameFault::Tile(a)),
            };
            sum =
            match sum.checked_add(n) {
                Some(s) => s,
                None => return Err(FrameFault::Outgrown(a)),
            };
            t += 1;
        }
        out.push(sum);
        a += 1;
    }
    Ok(out)
}

/// Makes home `h` at least `size` bytes large.
fn grow(homes: &mut Vec<AllocationRangeRequest>, h: usize, size: u64) {
    if h < homes.len() && homes[h].size < size {
        let home = homes[h];
        homes.set(h, AllocationRangeRequest { size, ..home });
    }
}

/// Marks each home that `row` names as one that a plan copies.
fn mark_copied(homes: &mut Vec<AllocationRangeRequest>, row: &[usize]) {
    let mut a: usize = 0;
    while a < row.len()
        decreases row@.len() - a,
    {
        if row[a] < homes.len() {
            let home = homes[row[a]];
            homes.set(row[a], AllocationRangeRequest { copied: true, ..home });
        }
        a += 1;
    }
}

/// The allocations of `f` on a GPU that have no home in `row`, the largest first. Of two equally
/// large ones, the one with the lower index comes first.
fn unplaced_allocs(d: &DeploymentData, f: &FrameData, row: &[usize], bytes: &[u64]) -> (r: Vec<
    usize,
>)
    requires
        row@.len() == f.allocs@.len(),
        bytes@.len() == f.allocs@.len(),
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] r@[i] < f.allocs@.len(),
{
    let mut out: Vec<usize> = Vec::new();
    let mut a: usize = 0;
    while a < f.allocs.len()
        invariant
            row@.len() == f.allocs@.len(),
            bytes@.len() == f.allocs@.len(),
            forall|i: int| 0 <= i < out@.len() ==> #[trigger] out@[i] < f.allocs@.len(),
        decreases f.allocs@.len() - a,
    {
        if row[a] == NO_RANGE && !is_host_row(d, f.allocs[a].device) {
            let mut n = out.len();
            while n > 0 && bytes[out[n - 1]] < bytes[a]
                invariant
                    n <= out@.len(),
                    a < bytes@.len() == f.allocs@.len(),
                    forall|i: int| 0 <= i < out@.len() ==> #[trigger] out@[i] < f.allocs@.len(),
                decreases n,
            {
                n -= 1;
            }
            let ghost before = out@;
            out.insert(n, a);
            assert forall|i: int| 0 <= i < out@.len() implies #[trigger] out@[i]
                < f.allocs@.len() by {
                if i < n {
                    assert(out@[i] == before[i]);
                } else if i > n {
                    assert(out@[i] == before[i - 1]);
                }
            }
        }
        a += 1;
    }
    out
}

/// The first home of `shared` on `device` that no earlier allocation of the plan has, which is then
/// marked in `taken`. `None`: there is none.
fn next_shared(shared: &[(u64, usize)], taken: &mut Vec<bool>, device: u64) -> (r: Option<usize>)
    requires
        old(taken)@.len() == shared@.len(),
    ensures
        final(taken)@.len() == shared@.len(),
{
    let mut i: usize = 0;
    while i < shared.len()
        invariant
            taken@.len() == shared@.len(),
        decreases shared@.len() - i,
    {
        if shared[i].0 == device && !taken[i] {
            taken.set(i, true);
            return Some(shared[i].1);
        }
        i += 1;
    }
    None
}

/// Gives each of `own`, the allocations of plan `q` that belong to one record, a home of `shared`,
/// and adds a new home when none is left.
fn share(
    d: &DeploymentData,
    q: usize,
    own: &[usize],
    bytes: &[u64],
    row: &mut Vec<usize>,
    shared: &mut Vec<(u64, usize)>,
    homes: &mut Vec<AllocationRangeRequest>,
)
    requires
        q < d.plans@.len(),
        old(row)@.len() == d.plans@[q as int].frame.allocs@.len(),
        bytes@.len() == old(row)@.len(),
        forall|i: int| 0 <= i < own@.len() ==> #[trigger] own@[i] < old(row)@.len(),
    ensures
        final(row)@.len() == old(row)@.len(),
{
    let f = &d.plans[q].frame;
    let mut taken: Vec<bool> = Vec::with_capacity(shared.len());
    while taken.len() < shared.len()
        invariant
            taken@.len() <= shared@.len(),
        decreases shared@.len() - taken@.len(),
    {
        taken.push(false);
    }
    let mut i: usize = 0;
    while i < own.len()
        invariant
            taken@.len() == shared@.len(),
            *f == d.plans@[q as int].frame,
            row@.len() == f.allocs@.len(),
            bytes@.len() == f.allocs@.len(),
            forall|j: int| 0 <= j < own@.len() ==> #[trigger] own@[j] < f.allocs@.len(),
        decreases own@.len() - i,
    {
        let a = own[i];
        let device = f.allocs[a].device;
        let h = match next_shared(shared.as_slice(), &mut taken, device) {
            Some(h) => h,
            None => {
                let h = homes.len();
                homes.push(AllocationRangeRequest { device, size: 1, copied: false });
                shared.push((device, h));
                taken.push(true);
                h
            },
        };
        grow(homes, h, bytes[a]);
        row.set(a, h);
        i += 1;
    }
}

/// **The homes that the plans of `d` need on the GPUs, and the home of each allocation of each
/// plan.** The entry of an allocation on a host is an index past the last home. An
/// allocation whose size has no value, is negative or is past the last address is refused by name.
pub fn place_allocation_ranges(d: &DeploymentData) -> (r: Result<
    (Vec<AllocationRangeRequest>, Ragged<usize>),
    AllocationRangesRefusal,
>) {
    let mut homes: Vec<AllocationRangeRequest> = Vec::new();
    let kept = kept_allocs(d, &mut homes);
    let mut shared: Vec<(u64, usize)> = Vec::new();
    let mut of: Ragged<usize> = Ragged::with_capacity(d.plans.len(), 0);
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            forall|k: int| 0 <= k < kept@.len() ==> (#[trigger] kept@[k]).plan < d.plans@.len(),
        decreases d.plans@.len() - q,
    {
        let bytes = match bytes_of(&d.plans[q].frame) {
            Ok(b) => b,
            Err(why) => return Err(AllocationRangesRefusal::Plan { plan: q, why }),
        };
        let mut row = kept_row(d, q, kept.as_slice());
        if !does_compute(&d.plans[q]) && names_batched_requests_x(&d.plans[q]) {
            mark_copied(&mut homes, row.as_slice());
        }
        let mut a: usize = 0;
        while a < row.len()
            invariant
                bytes@.len() == row@.len(),
            decreases row@.len() - a,
        {
            // `NO_RANGE` is past the last home, so `grow` ignores it.
            grow(&mut homes, row[a], bytes[a]);
            a += 1;
        }
        let own = unplaced_allocs(d, &d.plans[q].frame, row.as_slice(), bytes.as_slice());
        share(d, q, own.as_slice(), bytes.as_slice(), &mut row, &mut shared, &mut homes);
        of.push_row(row.as_slice());
        q += 1;
    }
    Ok((homes, of))
}

} // verus!
#[cfg(test)]
pub(in crate::session::path) mod tests;
