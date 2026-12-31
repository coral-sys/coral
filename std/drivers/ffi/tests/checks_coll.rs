//! What the libraries define passes, with the bytes and the count of today's bindings; each wrong
//! call is refused by the rule that it breaks.
use coral_driver_ffi::checks::coll::CollRefusal::{
    Empty, Null, Overlap, Peer, Rank, Root, Split, Type, Wraps,
};
use coral_driver_ffi::checks::coll::{coll_spans, elem_width, CollRefusal, CollSpans};
use coral_driver_ffi::gpu::{CollOp, RankOf};
use CollOp::{AllGather, AllReduceSum, Broadcast, ReduceScatterSum, SendRecv};

const I32: i32 = 2;
const BF16: i32 = 9;
/// Two addresses that are far apart.
const A: u64 = 0x10_0000;
const B: u64 = 0x20_0000;

type Said = Result<(u64, u64, u64), CollRefusal>;

/// Eight elements of bf16 by rank `rank` of `nranks`: 16 bytes.
fn eight(op: CollOp, rank: u32, nranks: u32, send: u64, recv: u64) -> Said {
    ask(op, rank, nranks, send, recv, 8, BF16)
}

fn ask(op: CollOp, rank: u32, nranks: u32, send: u64, recv: u64, count: u64, dtype: i32) -> Said {
    coll_spans(op, RankOf { rank, nranks }, send, recv, count, dtype)
        .map(|CollSpans { send, recv, elems }| (send, recv, elems))
}

#[test]
fn a_type_has_the_librarys_width() {
    let widths = [2, 7, 9, 6, 0, -1].map(elem_width);
    assert_eq!(widths, [Some(4), Some(4), Some(2), None, None, None]);
}

#[test]
fn operands_that_are_apart_pass_with_their_bytes() {
    let pair = SendRecv { src: 0, dst: 1 };
    for (op, rank, want) in [
        (AllReduceSum, 1, (16, 16, 8)),
        (Broadcast { root: 1 }, 0, (16, 16, 8)),
        (AllGather, 1, (16, 32, 8)),
        (ReduceScatterSum, 1, (16, 8, 4)),
        (pair, 0, (16, 0, 8)),
        (pair, 1, (0, 16, 8)),
    ] {
        assert_eq!(eight(op, rank, 2, A, B), Ok(want), "{op:?}, rank {rank}");
        assert_eq!(eight(op, rank, 2, B, A), Ok(want), "{op:?}, turned");
    }
    assert_eq!(
        ask(Broadcast { root: 0 }, 1, 2, A, B, 1, I32),
        Ok((4, 4, 1))
    );
}

/// In place, end to end, a group of one, one element a rank, and the operand of a pair that this
/// rank does not touch.
#[test]
fn what_is_rare_and_right_passes() {
    assert_eq!(eight(AllReduceSum, 1, 2, A, A), Ok((16, 16, 8)));
    assert_eq!(eight(Broadcast { root: 0 }, 1, 2, A, A), Ok((16, 16, 8)));
    for rank in 0..4 {
        let at = u64::from(rank);
        assert_eq!(eight(AllGather, rank, 4, A + 16 * at, A), Ok((16, 64, 8)));
        assert_eq!(
            eight(ReduceScatterSum, rank, 4, A, A + 4 * at),
            Ok((16, 4, 2))
        );
    }
    assert_eq!(eight(AllReduceSum, 0, 2, A, A + 16), Ok((16, 16, 8)));
    assert_eq!(eight(AllReduceSum, 0, 2, A + 16, A), Ok((16, 16, 8)));
    assert_eq!(eight(AllGather, 0, 2, A + 32, A), Ok((16, 32, 8)));
    assert_eq!(eight(ReduceScatterSum, 0, 1, A, B), Ok((16, 16, 8)));
    assert_eq!(eight(ReduceScatterSum, 7, 8, A, B), Ok((16, 2, 1)));
    let pair = SendRecv { src: 0, dst: 1 };
    assert_eq!(eight(pair, 0, 2, A, 0), Ok((16, 0, 8)));
    assert_eq!(eight(pair, 1, 2, 0, A), Ok((0, 16, 8)));
    assert_eq!(eight(pair, 1, 2, A, A), Ok((0, 16, 8)));
}

#[test]
fn a_call_that_is_none_is_refused() {
    for op in [
        AllReduceSum,
        AllGather,
        Broadcast { root: 0 },
        ReduceScatterSum,
        SendRecv { src: 0, dst: 1 },
    ] {
        assert_eq!(ask(op, 0, 2, A, B, 0, BF16), Err(Empty), "{op:?}");
        assert_eq!(ask(op, 0, 2, A, B, 8, 6), Err(Type), "{op:?}: ncclFloat16");
        assert_eq!(ask(op, 0, 2, A, B, 1 << 63, BF16), Err(Wraps), "{op:?}");
        assert_eq!(eight(op, 2, 2, A, B), Err(Rank), "{op:?}");
        assert_eq!(eight(op, 0, 0, A, B), Err(Rank), "{op:?}: an empty group");
    }
    // One rank's bytes fit, those of all ranks do not.
    assert_eq!(ask(AllGather, 0, 2, A, B, 1 << 62, BF16), Err(Wraps));
}

#[test]
fn ranks_outside_the_group_and_uneven_blocks_are_refused() {
    assert_eq!(eight(Broadcast { root: 2 }, 0, 2, A, B), Err(Root));
    assert_eq!(eight(ReduceScatterSum, 0, 3, A, B), Err(Split));
    assert_eq!(ask(ReduceScatterSum, 0, 2, A, B, 1, BF16), Err(Split));
    for (src, dst, rank) in [(0, 0, 0), (0, 4, 0), (4, 0, 0), (1, 2, 0)] {
        assert_eq!(
            eight(SendRecv { src, dst }, rank, 4, A, B),
            Err(Peer),
            "{src} to {dst}, rank {rank}"
        );
    }
}

/// Null, and the last byte of the address space: also where the call is in place, or a pair.
#[test]
fn an_operand_outside_the_address_space_is_refused() {
    let last = u64::MAX - 16;
    assert_eq!(
        eight(AllReduceSum, 0, 2, last, last),
        Ok((16, 16, 8)),
        "control"
    );
    for (op, rank) in [
        (AllReduceSum, 0),
        (AllGather, 0),
        (Broadcast { root: 0 }, 0),
        (ReduceScatterSum, 0),
    ] {
        assert_eq!(eight(op, rank, 2, 0, 0), Err(Null), "{op:?}");
        assert_eq!(eight(op, rank, 2, 0, B), Err(Null), "{op:?}: the source");
        assert_eq!(
            eight(op, rank, 2, A, 0),
            Err(Null),
            "{op:?}: the destination"
        );
        assert_eq!(eight(op, rank, 2, last + 1, last + 1), Err(Wraps), "{op:?}");
    }
    let pair = SendRecv { src: 0, dst: 1 };
    assert_eq!(
        (eight(pair, 0, 2, 0, B), eight(pair, 1, 2, A, 0)),
        (Err(Null), Err(Null))
    );
    assert_eq!(
        (
            eight(pair, 0, 2, last + 1, B),
            eight(pair, 1, 2, A, last + 1)
        ),
        (Err(Wraps), Err(Wraps))
    );
}

/// One element of overlap, each way round, and in place at another rank's block.
#[test]
fn a_partial_overlap_is_refused() {
    for op in [AllReduceSum, Broadcast { root: 0 }] {
        for (send, recv) in [(A, A + 2), (A + 2, A), (A, A + 14), (A + 14, A)] {
            assert_eq!(eight(op, 0, 2, send, recv), Err(Overlap), "{op:?}");
        }
    }
    for (send, recv) in [(A, A + 14), (A + 30, A), (A + 2, A), (A + 16, A)] {
        assert_eq!(
            eight(AllGather, 0, 2, send, recv),
            Err(Overlap),
            "rank 0 at rank 1's part, or beside"
        );
    }
    for (send, recv) in [(A, A + 8), (A, A + 2), (A, A + 14), (A + 6, A)] {
        assert_eq!(
            eight(ReduceScatterSum, 0, 2, send, recv),
            Err(Overlap),
            "rank 0 at rank 1's block, or beside"
        );
    }
}
