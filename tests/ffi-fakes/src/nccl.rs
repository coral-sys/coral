//! **The fake RCCL under NCCL's rules** (outside the trusted base; never in a served build): NCCL's
//! entry points have RCCL's signatures, so the communicators, the checks of a call, the pairing of
//! the ranks' halves, the joins and the aborts are [`crate::rccl`]'s. What differs on two H100s is
//! here, as it was seen there with NCCL 2.30.7 (19 runs of a first use inside a capture):
//!
//! - **A first call inside a capture voids it.** The call returns 3 (`ncclInternalError`), the
//!   capture's end [`CAPTURE_INVALIDATED`], and there is no graph. A plain call before it on the
//!   same communicator opens the way for others of its kind: any of all-reduce, all-gather,
//!   broadcast and reduce-scatter for the four of them, whatever their sizes; no such call for a
//!   send or a receive, and no send or receive for such a call; and none on another communicator.
//! - **A captured call is one kernel here, and that is made up**: so are its grid and that it reads
//!   back without its arguments. Seen were 3 nodes a call, with NCCL's own events in the capture.
//!   Nobody has listed yet what a call leaves under the served setting
//!   (`NCCL_GRAPH_MIXING_SUPPORT=0`).
//!
//! Not here: transports. NCCL's rule is about which connections a call needs, and a tree or a
//! multicast needs others than a ring; the served band table for two GPUs names the ring alone.
use std::collections::BTreeSet;
use std::ffi::{c_int, c_void};
use std::sync::Mutex;

use coral_driver_ffi::Handle;

use crate::rccl;

type P = *mut c_void;

/// `ncclInternalError`: what a first call inside a capture returned.
pub const INTERNAL_ERROR: c_int = 3;
/// `cudaErrorStreamCaptureInvalidated`: what the end of a capture returns that such a call was in.
pub const CAPTURE_INVALIDATED: c_int = 901;

/// The groups that were joined through this library.
static GROUPS: Mutex<BTreeSet<u64>> = Mutex::new(BTreeSet::new());
/// What was called outside a capture: the communicator, and whether it was a send or a receive.
static CALLED: Mutex<BTreeSet<(u64, bool)>> = Mutex::new(BTreeSet::new());

/// Whether `group` was joined here, so that its captured calls read back as NCCL's.
pub(crate) fn has(group: u64) -> bool {
    GROUPS.lock().is_ok_and(|g| g.contains(&group))
}

/// Runs `call` on communicator `comm` and stream `stream`, unless it is the first of its kind there
/// and the stream captures.
fn first_outside(comm: P, stream: P, pair: bool, call: impl FnOnce() -> c_int) -> c_int {
    let captures = crate::graph::captures(stream as Handle);
    let Ok(mut called) = CALLED.lock() else {
        return INTERNAL_ERROR;
    };
    if captures && !called.contains(&(comm as u64, pair)) {
        eprintln!(
            "fake NCCL: a first call on this communicator inside a capture: the capture is void"
        );
        crate::graph::void(stream as Handle);
        return INTERNAL_ERROR;
    }
    let status = call();
    if status == 0 && !captures {
        called.insert((comm as u64, pair));
    }
    status
}

/// `ncclCommInitRank`, the id by pointer.
///
/// # Safety
/// As [`rccl::comm_init_rank`].
pub unsafe extern "C" fn comm_init_rank(
    comm: *mut P,
    nranks: c_int,
    id: *const u8,
    rank: c_int,
) -> c_int {
    let mut group = [0u8; 8];
    // SAFETY: the caller's contract: 128 readable bytes.
    unsafe { std::ptr::copy_nonoverlapping(id, group.as_mut_ptr(), group.len()) };
    if let Ok(mut g) = GROUPS.lock() {
        g.insert(u64::from_le_bytes(group));
    }
    // SAFETY: the caller's contract is that function's.
    unsafe { rccl::comm_init_rank(comm, nranks, id, rank) }
}

/// `ncclAllReduce(send, recv, count, type, op, comm, stream)`.
///
/// # Safety
/// As [`rccl::all_reduce`].
pub unsafe extern "C" fn all_reduce(
    s: *const c_void,
    r: P,
    n: usize,
    t: c_int,
    op: c_int,
    comm: P,
    st: P,
) -> c_int {
    // SAFETY: the caller's contract is that function's.
    first_outside(comm, st, false, || unsafe {
        rccl::all_reduce(s, r, n, t, op, comm, st)
    })
}

/// `ncclAllGather(send, recv, sendcount, type, comm, stream)`.
///
/// # Safety
/// As [`rccl::all_gather`].
pub unsafe extern "C" fn all_gather(
    s: *const c_void,
    r: P,
    n: usize,
    t: c_int,
    comm: P,
    st: P,
) -> c_int {
    // SAFETY: the caller's contract is that function's.
    first_outside(comm, st, false, || unsafe {
        rccl::all_gather(s, r, n, t, comm, st)
    })
}

/// `ncclBroadcast(send, recv, count, type, root, comm, stream)`.
///
/// # Safety
/// As [`rccl::broadcast`].
pub unsafe extern "C" fn broadcast(
    s: *const c_void,
    r: P,
    n: usize,
    t: c_int,
    root: c_int,
    comm: P,
    st: P,
) -> c_int {
    // SAFETY: the caller's contract is that function's.
    first_outside(comm, st, false, || unsafe {
        rccl::broadcast(s, r, n, t, root, comm, st)
    })
}

/// `ncclReduceScatter(send, recv, recvcount, type, op, comm, stream)`.
///
/// # Safety
/// As [`rccl::reduce_scatter`].
pub unsafe extern "C" fn reduce_scatter(
    s: *const c_void,
    r: P,
    n: usize,
    t: c_int,
    op: c_int,
    comm: P,
    st: P,
) -> c_int {
    // SAFETY: the caller's contract is that function's.
    first_outside(comm, st, false, || unsafe {
        rccl::reduce_scatter(s, r, n, t, op, comm, st)
    })
}

/// `ncclSend(send, count, type, peer, comm, stream)`.
///
/// # Safety
/// As [`rccl::send`].
pub unsafe extern "C" fn send(
    s: *const c_void,
    n: usize,
    t: c_int,
    peer: c_int,
    comm: P,
    st: P,
) -> c_int {
    // SAFETY: the caller's contract is that function's.
    first_outside(comm, st, true, || unsafe {
        rccl::send(s, n, t, peer, comm, st)
    })
}

/// `ncclRecv(recv, count, type, peer, comm, stream)`.
///
/// # Safety
/// As [`rccl::recv`].
pub unsafe extern "C" fn recv(r: P, n: usize, t: c_int, peer: c_int, comm: P, st: P) -> c_int {
    // SAFETY: the caller's contract is that function's.
    first_outside(comm, st, true, || unsafe {
        rccl::recv(r, n, t, peer, comm, st)
    })
}
