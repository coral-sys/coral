//! **How much host memory a plan's frame takes**, computed when the plan is opened and compared
//! with what the host has. The load plan is the one that matters: it holds every weight's host
//! buffer and a staging slot for everything a GPU reads, all at once. Without this check a server
//! would fail only at one of the last weights, after minutes; with it, the server is refused before
//! the first weight is read.
//!
//! `host_memory` adds up the frame's allocations on hosts, from the same tile sizes that lay out
//! the frame (`frame_sizes`). `fits_host` compares the sum with a number that the caller gives. A
//! refusal has both numbers and the largest pieces.
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
use coral_plan_ir::data::{AssertData, CellData, DeploymentData, DeviceKindData, EventData, FrameData};
use coral_plan_analysis::frame_sizes::frame_sizes;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::frame_sizes::{sizes_of, FrameSizes};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::is_host;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, DeviceId};
use vstd::prelude::*;

verus! {

/// One allocation of the frame on a host.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FrameHostAllocation {
    /// The allocation, by its place in the frame.
    pub alloc: usize,
    /// Its bytes.
    pub bytes: u64,
}

/// The host memory of a plan's frame.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct HostMemory {
    /// All its bytes.
    pub total: u64,
    /// Its allocations, in the frame's order.
    pub pieces: Vec<FrameHostAllocation>,
}

/// The bytes of the first `n` allocations that lie on a host, for allocation sizes `sizes`.
#[verifier::opaque]
pub open spec fn host_bytes(d: DeploymentData, q: int, sizes: Seq<i64>, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        host_bytes(d, q, sizes, (n - 1) as nat) + if is_host(
            d.den().devices,
            DeviceId(d.plans@[q].frame.allocs@[n - 1].device as nat),
        ) {
            sizes[n - 1] as int
        } else {
            0
        }
    }
}

/// The plan's frame, at the integer arguments `ints`, takes `total` bytes of host memory.
#[verifier::opaque]
pub open spec fn takes_host_bytes(d: DeploymentData, q: int, ints: Seq<i64>, total: int) -> bool {
    let f = d.plans@[q].frame;
    exists|s: FrameSizes| #[trigger]
        s.alloc_bytes@.len() == f.allocs@.len() && total == host_bytes(
            d,
            q,
            s.alloc_bytes@,
            f.allocs@.len(),
        ) && forall|args: Args| args.ints == ints_den(ints) ==> #[trigger] sizes_of(f, args, s)
}

/// Why the host memory of a plan could not be added up.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HostMemoryError {
    /// The frame has no sizes at these arguments, or a negative one.
    Frame,
    /// An allocation names a device that the deployment does not list, or the sum does not fit in
    /// 64 bits.
    UnlistedDeviceOrOverflow,
}

/// **The host memory of plan `q`'s frame** at its integer arguments `ints`. For a load plan it is
/// an upper bound on what a session allocates for the frame: it counts the weights' own bytes,
/// which lie in the checkpoint's files, as well as the slots. It is not the number of bytes that
/// are pinned at open: that is a sum over the staging slots alone.
pub fn host_memory(d: &DeploymentData, q: usize, ints: &[i64]) -> (r: Result<
    HostMemory,
    HostMemoryError,
>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Ok(m) ==> takes_host_bytes(*d, q as int, ints@, m.total as int),
{
    let f = &d.plans[q].frame;
    let s = match frame_sizes(f, ints) {
        Ok(s) => s,
        Err(_) => return Err(HostMemoryError::Frame),
    };
    if s.alloc_bytes.len() != f.allocs.len() {
        return Err(HostMemoryError::Frame);
    }
    let mut total: u64 = 0;
    let mut pieces: Vec<FrameHostAllocation> = Vec::new();
    let mut a: usize = 0;
    proof {
        reveal_with_fuel(host_bytes, 1);
    }
    while a < f.allocs.len()
        invariant
            q < d.plans@.len(),
            *f == d.plans@[q as int].frame,
            s.alloc_bytes@.len() == f.allocs@.len(),
            a <= f.allocs@.len(),
            total == host_bytes(*d, q as int, s.alloc_bytes@, a as nat),
        decreases f.allocs@.len() - a,
    {
        let row = f.allocs[a].device;
        let bytes = s.alloc_bytes[a];
        if row >= d.devices.len() as u64 {
            return Err(HostMemoryError::UnlistedDeviceOrOverflow);
        }
        if bytes < 0 {
            return Err(HostMemoryError::Frame);
        }
        proof {
            reveal_with_fuel(host_bytes, 2);
            assert(d.den().devices[row as int] == d.devices@[row as int].den());
        }
        if let DeviceKindData::Host = &d.devices[row as usize].kind {
            total =
            match total.checked_add(bytes as u64) {
                Some(t) => t,
                None => return Err(HostMemoryError::UnlistedDeviceOrOverflow),
            };
            pieces.push(FrameHostAllocation { alloc: a, bytes: bytes as u64 });
        }
        a += 1;
    }
    proof {
        reveal(takes_host_bytes);
        assert(s.alloc_bytes@.len() == f.allocs@.len());
    }
    Ok(HostMemory { total, pieces })
}

/// Why a plan's frame does not fit the host.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct HostFull {
    /// The bytes the frame takes.
    pub needs: u64,
    /// The bytes the host has.
    pub has: u64,
    /// The largest pieces, largest first, at most `LISTED`.
    pub largest: Vec<FrameHostAllocation>,
}

/// How many pieces a refusal lists.
pub const LISTED: usize = 5;

/// The largest of `pieces`, largest first and at most `LISTED`. Of two pieces of one size, the
/// earlier one comes first.
fn largest(pieces: &[FrameHostAllocation]) -> (r: Vec<FrameHostAllocation>) {
    let mut out: Vec<FrameHostAllocation> = Vec::new();
    let mut i: usize = 0;
    while i < pieces.len()
        invariant
            i <= pieces@.len(),
            out@.len() <= LISTED,
        decreases pieces@.len() - i,
    {
        let p = pieces[i];
        let mut at: usize = 0;
        while at < out.len() && out[at].bytes >= p.bytes
            invariant
                at <= out@.len(),
            decreases out@.len() - at,
        {
            at += 1;
        }
        if at < LISTED {
            if out.len() == LISTED {
                let _ = out.pop();
            }
            out.insert(at, p);
        }
        i += 1;
    }
    out
}

/// **Whether the frame fits the host**, which has `has` bytes to give. A refusal has both numbers
/// and the largest pieces.
pub fn fits_host(m: &HostMemory, has: u64) -> (r: Result<(), HostFull>)
    ensures
        r is Ok <==> m.total <= has,
{
    if m.total <= has {
        return Ok(());
    }
    Err(HostFull { needs: m.total, has, largest: largest(m.pieces.as_slice()) })
}

/// One of `cells` lies in allocation `alloc`.
fn some_cell_in(f: &FrameData, cells: &[CellData], alloc: usize) -> bool {
    let mut i: usize = 0;
    while i < cells.len()
        invariant
            i <= cells@.len(),
        decreases cells@.len() - i,
    {
        let b = cells[i].buffer.0;
        if b < f.buffers.len() as u64 && f.buffers[b as usize].alloc == alloc as u64 {
            return true;
        }
        i += 1;
    }
    false
}

/// One of `events` writes in allocation `alloc`.
fn some_event_writes(f: &FrameData, events: &[EventData], alloc: usize) -> bool {
    let mut e: usize = 0;
    while e < events.len()
        invariant
            e <= events@.len(),
        decreases events@.len() - e,
    {
        let writes = &events[e].writes;
        let mut i: usize = 0;
        while i < writes.len()
            invariant
                i <= writes@.len(),
            decreases writes@.len() - i,
        {
            if some_cell_in(f, writes[i].write_units.as_slice(), alloc) {
                return true;
            }
            i += 1;
        }
        e += 1;
    }
    false
}

/// What allocation `alloc` of plan `q` holds, for a refusal or a print, and a number that
/// identifies it: the graph node of the weight that an entry fact states there, or the first unit
/// that writes it (a slot or an outbox).
pub fn piece_name(d: &DeploymentData, q: usize, alloc: usize) -> (&'static str, Option<u64>)
    requires
        q < d.plans@.len(),
{
    let p = &d.plans[q];
    let mut i: usize = 0;
    while i < p.entry.len()
        invariant
            i <= p.entry@.len(),
        decreases p.entry@.len() - i,
    {
        if let AssertData::Stores { view, target } = &p.entry[i] {
            if some_cell_in(&p.frame, view.cells.as_slice(), alloc) {
                return ("the image of a weight: the graph node", Some(target.node.base.0));
            }
        }
        i += 1;
    }
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            u <= p.units@.len(),
        decreases p.units@.len() - u,
    {
        let c = p.units[u].contract.0;
        if c < d.contracts.len() as u64 && some_event_writes(
            &p.frame,
            d.contracts[c as usize].events.as_slice(),
            alloc,
        ) {
            return ("the memory that a unit fills: the unit", Some(u as u64));
        }
        u += 1;
    }
    ("memory that no unit writes and no entry fact names", None)
}

} // verus!
