//! A collective by raw device address, on a fake library that writes down its calls: what reaches
//! it, and what is refused before it. Which calls the libraries define is asked in
//! `std/drivers/ffi/src/checks`; here one of each kind stands for them.
use std::cell::RefCell;
use std::sync::Arc;

use super::*;
use crate::coll::{admitted, CollEntries};
use crate::gpu::{CollCall, CollOp, RankOf};
use crate::{AbortFlag, CommCell, LoadLatch};
use CollOp::{AllGather, AllReduceSum, Broadcast, ReduceScatterSum, SendRecv};

const BF16: c_int = 9;
const COMM: usize = 0x77;
static LATCH: LoadLatch = LoadLatch::new();

/// A call: its name, the addresses, the count, and its last number (the sum's code, the root or the
/// peer).
type Seen = (&'static str, usize, usize, usize, c_int);
thread_local! {
    static SEEN: RefCell<Vec<Seen>> = const { RefCell::new(Vec::new()) };
}

/// The status of a call that has `at` for an operand.
const FAILS: usize = 0x2004;
const FAILED: u32 = 6;

fn see(name: &'static str, from: usize, to: usize, n: usize, last: c_int) -> c_int {
    SEEN.with_borrow_mut(|s| s.push((name, from, to, n, last)));
    if from == FAILS || to == FAILS {
        FAILED.cast_signed()
    } else {
        0
    }
}

unsafe extern "C" fn reduce(
    s: *const c_void,
    r: Handle,
    n: usize,
    t: c_int,
    op: c_int,
    c: Handle,
    _: Handle,
) -> c_int {
    assert_eq!((t, c as usize), (BF16, COMM));
    see("reduce", s as usize, r as usize, n, op)
}
unsafe extern "C" fn gather(
    s: *const c_void,
    r: Handle,
    n: usize,
    t: c_int,
    c: Handle,
    _: Handle,
) -> c_int {
    assert_eq!((t, c as usize), (BF16, COMM));
    see("gather", s as usize, r as usize, n, 0)
}
unsafe extern "C" fn cast(
    s: *const c_void,
    r: Handle,
    n: usize,
    _: c_int,
    root: c_int,
    _: Handle,
    _: Handle,
) -> c_int {
    see("cast", s as usize, r as usize, n, root)
}
unsafe extern "C" fn scatter(
    s: *const c_void,
    r: Handle,
    n: usize,
    _: c_int,
    op: c_int,
    _: Handle,
    _: Handle,
) -> c_int {
    see("scatter", s as usize, r as usize, n, op)
}
unsafe extern "C" fn send(
    s: *const c_void,
    n: usize,
    _: c_int,
    peer: c_int,
    _: Handle,
    _: Handle,
) -> c_int {
    see("send", s as usize, 0, n, peer)
}
unsafe extern "C" fn recv(
    r: Handle,
    n: usize,
    _: c_int,
    peer: c_int,
    _: Handle,
    _: Handle,
) -> c_int {
    see("recv", 0, r as usize, n, peer)
}
unsafe extern "C" fn begin() -> c_int {
    see("begin", 0, 0, 0, 0)
}
unsafe extern "C" fn end() -> c_int {
    see("end", 0, 0, 0, 0)
}
unsafe extern "C" fn abort(_: Handle) -> c_int {
    0
}

const FAKE: CollEntries = CollEntries {
    all_reduce: reduce,
    all_gather: gather,
    broadcast: cast,
    reduce_scatter: scatter,
    send,
    recv,
    group_start: begin,
    group_end: end,
};

/// A runtime with 32 live bytes at each of 0x2000 and 0x3000, and the communicator of one of its
/// ranks.
struct Rank {
    rt: DriverRuntime,
    cell: Arc<CommCell>,
    _held: [DeviceBuffer; 2],
}

/// A communicator of a group of its own on `rt`'s device: a communicator's drop aborts it, and that
/// ends every one of its group.
fn joined(rt: &DriverRuntime) -> Arc<CommCell> {
    static GROUP: AtomicUsize = AtomicUsize::new(0);
    let handle = std::ptr::without_provenance_mut(COMM);
    let group = AbortFlag::of_group(format!("coll test {}", GROUP.fetch_add(1, SeqCst)).as_bytes());
    // SAFETY: the handle is a number that the fakes above get, which read nothing at it.
    unsafe {
        CommCell::new(
            handle,
            abort,
            rt.device_bind(),
            "FAKE",
            &LATCH,
            group,
            Arc::new(()),
        )
    }
}

fn rank() -> Rank {
    SEEN.take();
    // SAFETY: the fake vendor's entry points touch nothing.
    let rt = unsafe { DriverRuntime::new(fake(), vec![], 0) }.expect("a fake runtime");
    // SAFETY: the fake vendor's memory is never touched, and its `free` only returns 0.
    let held = [0x2000, 0x3000].map(|at| unsafe {
        DeviceBuffer::from_raw(&rt, std::ptr::with_exposed_provenance_mut(at), 32)
    });
    let cell = joined(&rt);
    Rank {
        rt,
        cell,
        _held: held,
    }
}

impl Rank {
    /// `op` over eight elements, 16 bytes, by rank `at` of two: its status, and the calls that
    /// reached the library.
    fn run(&self, op: CollOp, at: u32, send: u64, recv: u64) -> (u32, Vec<Seen>) {
        let a = CollCall {
            op,
            send,
            recv,
            count: 8,
            dtype: BF16,
        };
        // SAFETY: the fakes have the C signatures and touch nothing.
        let r = unsafe {
            FAKE.enqueue(
                &self.cell,
                RankOf {
                    rank: at,
                    nranks: 2,
                },
                false,
                &a,
                &self.rt,
            )
        };
        (status_of(r), SEEN.take())
    }
}

/// Each collective reaches its one entry point, with the count that the library counts by: a
/// scatter's is one block's. A pair is one call inside a group, to the other rank.
#[test]
fn a_collective_reaches_its_entry_point_once() {
    let r = rank();
    let pair = SendRecv { src: 0, dst: 1 };
    let (a, b) = (0x2000, 0x3000);
    for (op, at, want) in [
        (AllReduceSum, 0, vec![("reduce", a, b, 8, 0)]),
        (AllGather, 0, vec![("gather", a, b, 8, 0)]),
        (Broadcast { root: 1 }, 0, vec![("cast", a, b, 8, 1)]),
        (ReduceScatterSum, 0, vec![("scatter", a, b, 4, 0)]),
        (
            pair,
            0,
            vec![
                ("begin", 0, 0, 0, 0),
                ("send", a, 0, 8, 1),
                ("end", 0, 0, 0, 0),
            ],
        ),
        (
            pair,
            1,
            vec![
                ("begin", 0, 0, 0, 0),
                ("recv", 0, b, 8, 0),
                ("end", 0, 0, 0, 0),
            ],
        ),
    ] {
        assert_eq!(
            r.run(op, at, a as u64, b as u64),
            (0, want),
            "{op:?}, rank {at}"
        );
    }
}

/// A pair whose call fails still ends its group, and says the call's own failure.
#[test]
fn a_pair_that_fails_ends_its_group() {
    let r = rank();
    let (said, seen) = r.run(SendRecv { src: 0, dst: 1 }, 0, FAILS as u64, 0);
    assert_eq!(said, FAILED);
    assert_eq!(
        seen.iter().map(|s| s.0).collect::<Vec<_>>(),
        ["begin", "send", "end"]
    );
}

/// Refused before any vendor call: what the libraries do not define, bytes past live memory at
/// either operand, another runtime's memory, a stream of another device, and a communicator that
/// was aborted.
#[test]
fn what_is_refused_reaches_no_entry_point() {
    let r = rank();
    // SAFETY: as in `rank`.
    let twin = unsafe { DriverRuntime::new(fake(), vec![], 0) }.expect("a fake runtime");
    // SAFETY: as in `rank`.
    let _theirs =
        unsafe { DeviceBuffer::from_raw(&twin, std::ptr::with_exposed_provenance_mut(0x5000), 32) };
    let refused = (ERR_INVALID_VALUE, vec![]);
    for (op, send, recv, why) in [
        (AllReduceSum, 0x2000, 0x2002, "a partial overlap"),
        (Broadcast { root: 2 }, 0x2000, 0x3000, "a root outside"),
        (
            AllReduceSum,
            0x2012,
            0x3000,
            "the source ends past its memory",
        ),
        (AllReduceSum, 0x2000, 0x3012, "the destination does"),
        (
            AllGather,
            0x2000,
            0x3002,
            "a gather writes both ranks' parts",
        ),
        (AllReduceSum, 0x5000, 0x3000, "another runtime's source"),
        (
            AllReduceSum,
            0x2000,
            0x5000,
            "another runtime's destination",
        ),
    ] {
        assert_eq!(r.run(op, 0, send, recv), refused, "{why}");
    }
    let last = r.run(AllReduceSum, 0, 0x2010, 0x3010);
    assert_eq!(
        (last.0, last.1.len()),
        (0, 1),
        "control: up to the last byte"
    );
    let a = CollCall {
        op: AllReduceSum,
        send: 0x2000,
        recv: 0x3000,
        count: 8,
        dtype: BF16,
    };
    let at = RankOf { rank: 0, nranks: 2 };
    assert_eq!(admitted(0, at, &a, &r.rt), Ok(8), "control: its own device");
    assert_eq!(status_of(admitted(1, at, &a, &r.rt)), ERR_INVALID_VALUE);
    assert!(r.cell.abort().is_ok());
    let (said, seen) = r.run(AllReduceSum, 0, 0x2000, 0x3000);
    assert!(
        said != 0 && seen.is_empty(),
        "an aborted communicator: {said}, {seen:?}"
    );
}

/// A collective runs on the GPU of its communicator alone: a stream of another GPU is refused,
/// though all the memory that the call touches is that stream's own. Control: the same call on a
/// communicator of that GPU.
#[test]
fn a_stream_of_another_gpu_than_its_communicators_is_refused() {
    let r = rank();
    // SAFETY: as in `rank`.
    let other = unsafe { DriverRuntime::new(fake(), vec![], 1) }.expect("a fake runtime");
    // SAFETY: as in `rank`.
    let _held = [0x6000, 0x7000].map(|at| unsafe {
        DeviceBuffer::from_raw(&other, std::ptr::with_exposed_provenance_mut(at), 32)
    });
    let a = CollCall {
        op: AllReduceSum,
        send: 0x6000,
        recv: 0x7000,
        count: 8,
        dtype: BF16,
    };
    let on = |cell: &CommCell| {
        let at = RankOf { rank: 0, nranks: 2 };
        // SAFETY: the fakes have the C signatures and touch nothing.
        let said = unsafe { FAKE.enqueue(cell, at, false, &a, &other) };
        (status_of(said), SEEN.take().len())
    };
    assert_eq!(on(&joined(&other)), (0, 1), "control: its own GPU's");
    assert_eq!(on(&r.cell), (ERR_INVALID_VALUE, 0));
}
