//! **Which bytes one rank touches in a collective, and whether the call is one that the libraries
//! define** ([`coll_spans`]): the same for every collective library that Coral calls, since RCCL
//! exports NCCL's own calls.
//!
//! A library defines a call only where each operand ends inside the address space, and where the
//! two are apart or the call is exactly in place (`legal`); any other overlap is undefined, and so
//! is a root or a peer outside of the group. Whether live memory stands at the bytes is the
//! driver's to ask, of each span that this gives.
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_div_nonincreasing;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_inequality;
use vstd::prelude::*;

use crate::gpu::{CollOp, RankOf};

verus! {

/// Why a call is none that the libraries define.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CollRefusal {
    /// It has no element. Such a call may return on one rank without waiting for the others, so
    /// nothing of it would hold back another rank's end.
    Empty,
    /// Its element type is none that the kernels' collectives take.
    Type,
    /// This rank is not of the group.
    Rank,
    /// A broadcast's root is not of the group.
    Root,
    /// A pair is not two ranks of the group, or this rank is neither.
    Peer,
    /// A reduce-scatter's elements are not one equal block a rank.
    Split,
    /// An operand ends past the address space.
    Wraps,
    /// An operand that the call touches is null.
    Null,
    /// The operands overlap, and not exactly in place.
    Overlap,
}

/// What a legal call touches on this rank, and what the library is told.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CollSpans {
    /// The bytes read at the send operand.
    pub send: u64,
    /// The bytes written at the receive operand.
    pub recv: u64,
    /// The count that the library's call takes: a reduce-scatter's is of one block.
    pub elems: u64,
}

/// The bytes of an element of the library's type `dtype`: `ncclInt32`, `ncclFloat32` and
/// `ncclBfloat16`; 0 for any other.
pub closed spec fn width_of(dtype: i32) -> int {
    if dtype == 2 || dtype == 7 {
        4
    } else if dtype == 9 {
        2
    } else {
        0
    }
}

/// The count that the library's call takes for a call of `count` elements.
pub closed spec fn told(op: CollOp, at: RankOf, count: int) -> int {
    if op is ReduceScatterSum {
        count / at.nranks as int
    } else {
        count
    }
}

/// The bytes that the rank reads at `send`, for `count` elements of `width` bytes: of a pair the
/// sender alone reads.
pub closed spec fn reads(op: CollOp, at: RankOf, count: int, width: int) -> int {
    match op {
        CollOp::SendRecv { src, .. } if at.rank != src => 0,
        _ => count * width,
    }
}

/// The bytes that the rank writes at `recv`: a gather's result has every rank's elements, a
/// reduce-scatter's one block of them, and of a pair the receiver alone writes.
pub closed spec fn writes(op: CollOp, at: RankOf, count: int, width: int) -> int {
    match op {
        CollOp::AllReduceSum | CollOp::Broadcast { .. } => count * width,
        CollOp::AllGather => count * width * at.nranks,
        CollOp::ReduceScatterSum => told(op, at, count) * width,
        CollOp::SendRecv { src, .. } => if at.rank == src {
            0
        } else {
            count * width
        },
    }
}

/// The call has an element, this rank and the ranks that it names are the group's, and a
/// reduce-scatter's elements are one equal block a rank. A call without an element may return on
/// one rank without waiting for the others, so nothing of it would hold back another rank's end.
pub closed spec fn well_asked(op: CollOp, at: RankOf, count: int) -> bool {
    &&& count > 0 && at.rank < at.nranks
    &&& match op {
        CollOp::AllReduceSum | CollOp::AllGather => true,
        CollOp::Broadcast { root } => root < at.nranks,
        CollOp::ReduceScatterSum => count % at.nranks as int == 0,
        CollOp::SendRecv { src, dst } => {
            &&& src < at.nranks && dst < at.nranks && src != dst
            &&& at.rank == src || at.rank == dst
        },
    }
}

/// The call is exactly in place, the one overlap that the libraries define: the same operand twice,
/// or this rank's own block of the longer one. A pair touches one operand here, so nothing of it
/// overlaps.
pub closed spec fn in_place(
    op: CollOp,
    at: RankOf,
    send: int,
    recv: int,
    count: int,
    width: int,
) -> bool {
    match op {
        CollOp::AllReduceSum | CollOp::Broadcast { .. } => send == recv,
        CollOp::AllGather => send == recv + count * width * at.rank,
        CollOp::ReduceScatterSum => recv == send + told(op, at, count) * width * at.rank,
        CollOp::SendRecv { .. } => true,
    }
}

/// The `n` bytes at `a` end inside the address space, and do not start at null unless there are
/// none.
pub closed spec fn inside(a: int, n: int) -> bool {
    a + n <= u64::MAX && (n > 0 ==> a != 0)
}

/// Both operands lie inside the address space, and are apart or exactly in place.
pub closed spec fn well_placed(
    op: CollOp,
    at: RankOf,
    send: int,
    recv: int,
    count: int,
    width: int,
) -> bool {
    let (s, r) = (reads(op, at, count, width), writes(op, at, count, width));
    &&& inside(send, s) && inside(recv, r)
    &&& in_place(op, at, send, recv, count, width) || send + s <= recv || recv + r <= send
}

/// **A call that the libraries define**: `count` elements of the type `dtype`, from `send` to
/// `recv`.
pub closed spec fn legal(
    op: CollOp,
    at: RankOf,
    send: int,
    recv: int,
    count: int,
    dtype: i32,
) -> bool {
    &&& width_of(dtype) > 0
    &&& well_asked(op, at, count)
    &&& well_placed(op, at, send, recv, count, width_of(dtype))
}

/// **The bytes of an element of the library's type `dtype`**; `None` for a type that no kernel's
/// collective takes.
#[must_use]
pub fn elem_width(dtype: i32) -> (r: Option<u64>)
    ensures
        r matches Some(w) ==> w == width_of(dtype) && w > 0,
        r is None ==> width_of(dtype) == 0,
{
    if dtype == 2 || dtype == 7 {
        Some(4)
    } else if dtype == 9 {
        Some(2)
    } else {
        None
    }
}

/// Whether `x` stands `k` steps of `step` bytes behind `base`.
fn stands_at(x: u64, base: u64, step: u64, k: u32) -> (r: bool)
    ensures
        r == (x == base + step * k),
{
    match step.checked_mul(k as u64) {
        Some(off) => match base.checked_add(off) {
            Some(at) => x == at,
            None => false,
        },
        None => false,
    }
}

/// The refusal of `n` bytes at `a` that are not `inside`.
fn refuse_outside(a: u64, n: u64) -> (r: Result<(), CollRefusal>)
    ensures
        r is Ok <==> inside(a as int, n as int),
{
    if a > u64::MAX - n {
        Err(CollRefusal::Wraps)
    } else if n > 0 && a == 0 {
        Err(CollRefusal::Null)
    } else {
        Ok(())
    }
}

/// The refusal of a call that is not `well_asked`.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
fn refuse_ranks(op: CollOp, at: RankOf, count: u64) -> (r: Result<(), CollRefusal>)
    ensures
        r is Ok <==> well_asked(op, at, count as int),
{
    if count == 0 {
        return Err(CollRefusal::Empty);
    }
    let n = at.nranks;
    if at.rank >= n {
        return Err(CollRefusal::Rank);
    }
    match op {
        CollOp::AllReduceSum | CollOp::AllGather => Ok(()),
        CollOp::Broadcast { root } => if root < n {
            Ok(())
        } else {
            Err(CollRefusal::Root)
        },
        CollOp::ReduceScatterSum => if count % n as u64 == 0 {
            Ok(())
        } else {
            Err(CollRefusal::Split)
        },
        CollOp::SendRecv { src, dst } => if src < n && dst < n && src != dst && (at.rank == src
            || at.rank == dst) {
            Ok(())
        } else {
            Err(CollRefusal::Peer)
        },
    }
}

/// **What the call touches on this rank and what the library is told, exactly where the call is
/// `legal`.** The caller asks for live memory at each span that has a byte, and passes `elems` as
/// the count.
///
/// # Errors
/// The first rule that the call breaks.
pub fn coll_spans(op: CollOp, at: RankOf, send: u64, recv: u64, count: u64, dtype: i32) -> (r:
    Result<CollSpans, CollRefusal>)
    ensures
        r is Ok <==> legal(op, at, send as int, recv as int, count as int, dtype),
        r matches Ok(s) ==> {
            &&& s.send == reads(op, at, count as int, width_of(dtype))
            &&& s.recv == writes(op, at, count as int, width_of(dtype))
            &&& s.elems == told(op, at, count as int)
        },
{
    let Some(w) = elem_width(dtype) else {
        return Err(CollRefusal::Type);
    };
    refuse_ranks(op, at, count)?;
    let Some(bytes) = count.checked_mul(w) else {
        return Err(CollRefusal::Wraps);
    };
    let elems = match op {
        CollOp::ReduceScatterSum => count / at.nranks as u64,
        CollOp::AllReduceSum
        | CollOp::AllGather
        | CollOp::Broadcast { .. }
        | CollOp::SendRecv { .. } => count,
    };
    proof {
        // One block is no longer than all of them.
        lemma_div_nonincreasing(count as int, at.nranks as int);
        lemma_mul_inequality(elems as int, count as int, w as int);
    }
    let (s, r) = match op {
        CollOp::AllReduceSum | CollOp::Broadcast { .. } => (bytes, bytes),
        CollOp::AllGather => match bytes.checked_mul(at.nranks as u64) {
            Some(all) => (bytes, all),
            None => return Err(CollRefusal::Wraps),
        },
        CollOp::ReduceScatterSum => (bytes, elems * w),
        CollOp::SendRecv { src, .. } => if at.rank == src {
            (bytes, 0)
        } else {
            (0, bytes)
        },
    };
    refuse_outside(send, s)?;
    refuse_outside(recv, r)?;
    let in_place = match op {
        CollOp::AllReduceSum | CollOp::Broadcast { .. } => send == recv,
        CollOp::AllGather => stands_at(send, recv, bytes, at.rank),
        CollOp::ReduceScatterSum => stands_at(recv, send, r, at.rank),
        CollOp::SendRecv { .. } => true,
    };
    if in_place || send + s <= recv || recv + r <= send {
        Ok(CollSpans { send: s, recv: r, elems })
    } else {
        Err(CollRefusal::Overlap)
    }
}

} // verus!
