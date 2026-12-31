//! **A collective by raw device address, for RCCL and NCCL alike**: RCCL exports NCCL's own C
//! calls, so one function ([`CollEntries::enqueue`]) makes them for both. What a call touches, and
//! whether the libraries define it, is decided by the verified [`crate::checks::coll`]; here live
//! memory is asked for at those bytes, and the call is made.
use std::ffi::{c_int, c_void};

use crate::checks::coll::coll_spans;

use crate::gpu::{CollCall, CollOp, RankOf};
use crate::{CommCell, DriverRuntime, VendorError};

type P = *mut c_void;

/// `ncclAllReduce(sendbuff, recvbuff, count, datatype, op, comm, stream)`.
pub type AllReduce = unsafe extern "C" fn(*const c_void, P, usize, c_int, c_int, P, P) -> c_int;
/// `ncclAllGather(sendbuff, recvbuff, sendcount, datatype, comm, stream)`.
pub type AllGather = unsafe extern "C" fn(*const c_void, P, usize, c_int, P, P) -> c_int;
/// `ncclBroadcast(sendbuff, recvbuff, count, datatype, root, comm, stream)`.
pub type Broadcast = unsafe extern "C" fn(*const c_void, P, usize, c_int, c_int, P, P) -> c_int;
/// `ncclReduceScatter(sendbuff, recvbuff, recvcount, datatype, op, comm, stream)`.
pub type ReduceScatter = unsafe extern "C" fn(*const c_void, P, usize, c_int, c_int, P, P) -> c_int;
/// `ncclSend(sendbuff, count, datatype, peer, comm, stream)`.
pub type SendFn = unsafe extern "C" fn(*const c_void, usize, c_int, c_int, P, P) -> c_int;
/// `ncclRecv(recvbuff, count, datatype, peer, comm, stream)`.
pub type RecvFn = unsafe extern "C" fn(P, usize, c_int, c_int, P, P) -> c_int;
/// `ncclGroupStart()` and `ncclGroupEnd()`.
pub type GroupFn = unsafe extern "C" fn() -> c_int;

/// `ncclSum`.
const SUM: c_int = 0;

/// **The entry points of an open collective library** that enqueue.
#[derive(Clone, Copy)]
pub struct CollEntries {
    /// `ncclAllReduce`.
    pub all_reduce: AllReduce,
    /// `ncclAllGather`.
    pub all_gather: AllGather,
    /// `ncclBroadcast`.
    pub broadcast: Broadcast,
    /// `ncclReduceScatter`.
    pub reduce_scatter: ReduceScatter,
    /// `ncclSend`.
    pub send: SendFn,
    /// `ncclRecv`.
    pub recv: RecvFn,
    /// `ncclGroupStart`.
    pub group_start: GroupFn,
    /// `ncclGroupEnd`.
    pub group_end: GroupFn,
}

/// **The count that the library is given for `a`**, by rank `at` of a communicator of `device`, on
/// `stream`. Refused: a stream of another device; what the libraries do not define (`coll_spans`);
/// and bytes that the call touches on this rank and that are not inside live memory of `stream`'s
/// runtime.
pub(crate) fn admitted(
    device: i32,
    at: RankOf,
    a: &CollCall,
    stream: &DriverRuntime,
) -> Result<usize, VendorError> {
    let refused = VendorError::INVALID_VALUE;
    if stream.device() != device {
        return Err(refused);
    }
    let spans = coll_spans(a.op, at, a.send, a.recv, a.count as u64, a.dtype);
    let spans = spans.map_err(|_| refused)?;
    if !stream.covers_device(a.send, spans.send) || !stream.covers_device(a.recv, spans.recv) {
        return Err(refused);
    }
    usize::try_from(spans.elems).map_err(|_| refused)
}

impl CollEntries {
    /// **Enqueues collective `a`** by rank `at` on the communicator in `cell`, on `stream`, its
    /// device current. With `record`, inside an open capture, the captured nodes are attested as
    /// one library call; without it, a call inside a capture is refused. Everything that `admitted`
    /// refuses is refused before any vendor call, and so is a communicator that an abort was asked
    /// for.
    ///
    /// So no caller can name memory that the runtime does not hold. That it names the right
    /// allocation, and that no other stream uses those bytes, is the caller's duty.
    ///
    /// # Safety
    /// Each entry point is the function that its field names, of the library that made `cell`'s
    /// communicator, or one of the library's pinned plug-in that stands in its place, and `cell`
    /// keeps both loaded. `at` is the rank and the group that the communicator was joined with, the
    /// group's size in range of `int`.
    pub unsafe fn enqueue(
        &self,
        cell: &CommCell,
        at: RankOf,
        record: bool,
        a: &CollCall,
        stream: &DriverRuntime,
    ) -> Result<(), VendorError> {
        let count = admitted(cell.device(), at, a, stream)?;
        stream.bind_device()?;
        // The whole call runs under the cell's lock, on the live handle, the grouped pair too.
        cell.with_live(|comm| {
            // SAFETY: the caller's contract; a live communicator on the stream's device; a call that the libraries
            // define, whose bytes lie inside live memory of the stream's runtime (`admitted`); a live stream. Memory
            // that is dropped while the call runs is freed only once the stream has been waited for.
            let call = || {
                VendorError::check(unsafe {
                    self.library_call(comm, at.rank, a, count, stream.raw_stream())
                })
            };
            if record {
                // SAFETY: `call` runs only the library, or its pinned plug-in, on `stream`'s own stream.
                unsafe { stream.run_lib_call(call) }
            } else {
                // SAFETY: as above.
                unsafe { stream.run_unrecorded_lib_call(call) }
            }
        })
    }

    /// The vendor's call for `a`, of `count` elements as the library counts them. A pair's one call
    /// stands in a group, which is ended even when the call failed; the first failure is returned.
    ///
    /// # Safety
    /// As [`CollEntries::enqueue`], once `admitted` gave `count`; `comm` is the live handle and
    /// `on` the live stream.
    unsafe fn library_call(&self, comm: P, rank: u32, a: &CollCall, count: usize, on: P) -> c_int {
        let (from, to, ty) = (a.send as *const c_void, a.recv as P, a.dtype);
        // SAFETY: the caller's contract. A root and a peer are ranks of the group, so in range of `int`.
        unsafe {
            match a.op {
                CollOp::AllReduceSum => (self.all_reduce)(from, to, count, ty, SUM, comm, on),
                CollOp::AllGather => (self.all_gather)(from, to, count, ty, comm, on),
                CollOp::Broadcast { root } => {
                    (self.broadcast)(from, to, count, ty, root.cast_signed(), comm, on)
                }
                CollOp::ReduceScatterSum => {
                    (self.reduce_scatter)(from, to, count, ty, SUM, comm, on)
                }
                CollOp::SendRecv { src, dst } => {
                    let started = (self.group_start)();
                    if started != 0 {
                        return started;
                    }
                    let called = if rank == src {
                        (self.send)(from, count, ty, dst.cast_signed(), comm, on)
                    } else {
                        (self.recv)(to, count, ty, src.cast_signed(), comm, on)
                    };
                    let ended = (self.group_end)();
                    if called != 0 {
                        called
                    } else {
                        ended
                    }
                }
            }
        }
    }
}
