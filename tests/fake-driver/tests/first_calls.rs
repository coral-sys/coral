//! **A join makes the library's first calls, and a capture names only what they opened**
//! (`device/comm/warm.rs`; compiled only with `--cfg coral_fake_driver`, on two recording fake GPUs
//! of one session and the fake RCCL, which stands for a library that needs them: the table is made
//! up). NCCL needs them; RCCL has none.
//!
//! - Both ranks make each line's call once, in the table's order, on a buffer of their own, after
//!   both have their communicator; each waits for its streams before the join returns. Then a
//!   capture takes a collective that a line covers, and refuses one that none covers before any
//!   vendor call.
//! - A rank without memory for them: refused before the library is called. A rank refused after the
//!   library gave its communicator, and one that fails or panics in its first calls: no join is
//!   good, no rank stands still, and both communicators end.
//! - Control: with no table the join makes no call, as on the MI210.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::ffi::{c_int, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{mpsc, Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use coral_backend_hip::{HipCollectives, HipComm, HipGpu};
use coral_backend_gpu::backend::vendor::one_session;
use coral_backend_gpu::backend::{
    REFUSED_ABORTED, REFUSED_COLD_COMM, REFUSED_OTHER_RANKS_JOIN, REFUSED_UNTUNED,
};
use coral_backend_gpu::device::comm::{CollCall, FirstCalls, FirstCallBand, RankOf};
use coral_backend_gpu::device::{CaptureCall, CaptureRefusal};
use coral_fake_driver::{fake_collectives, fake_device_beside};
use coral_driver_ffi::gpu::CollOp;
use coral_driver_ffi::{CoreSyms, VendorError};
use coral_ffi_fakes::rccl::{set_grace, set_joins, Join};
use coral_ffi_fakes::recorder::{take_calls, Call};

const LIMIT: Duration = Duration::from_secs(20);
const BF16: i32 = 9;
const I32: i32 = 2;
/// The code of a GPU without memory (`hipErrorOutOfMemory`).
const NO_MEMORY: c_int = 2;
/// What [`joins`] gives for a rank whose join panicked.
const PANICKED: i32 = i32::MIN;

/// One test at a time: the recorder and the joins are the process's.
fn alone() -> MutexGuard<'static, ()> {
    static ALONE: Mutex<()> = Mutex::new(());
    let one = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    set_joins(&[Join::Waits; 2]);
    // A wait for a missing half does not end by itself, as on a GPU.
    set_grace(Duration::from_secs(3600));
    take_calls();
    one
}

/// Two lines of an all-reduce, one of an all-gather and one of a broadcast.
fn table() -> FirstCalls {
    let line = |op, dtype, from, to| FirstCallBand {
        op,
        dtype,
        from,
        to,
    };
    FirstCalls {
        lines: vec![
            line(CollOp::AllReduceSum, BF16, 0, Some(1000)),
            line(CollOp::AllReduceSum, BF16, 1001, None),
            line(CollOp::AllGather, BF16, 0, None),
            line(CollOp::Broadcast { root: 0 }, I32, 0, None),
        ],
        widths: vec![(BF16, 2), (I32, 4)],
        own: vec![],
    }
}

type Joined = Result<HipComm, i32>;

/// Two GPUs of one session join a group at the same time, GPU 1 with its entry points as `edit`
/// leaves them, and the library as `set` leaves it. Given [`LIMIT`].
fn joins(
    edit: fn(&mut CoreSyms),
    set: impl FnOnce(&mut HipCollectives),
) -> (Arc<HipCollectives>, Vec<HipGpu>, Vec<Joined>) {
    let mut c = fake_collectives().expect("the fake RCCL");
    set(&mut c);
    let id = c.unique_id().expect("an id").to_vec();
    let c = Arc::new(c);
    let devs = [fake_device_beside(0, |_| {}), fake_device_beside(1, edit)]
        .map(|d| d.expect("a fake device"));
    let (devs, watched) = one_session(devs.into(), 60);
    watched.expect("the session's watch");
    let (tx, rx) = mpsc::channel();
    for (rank, mut dev) in (0..).zip(devs) {
        let (tx, c, id) = (tx.clone(), Arc::clone(&c), id.clone());
        std::thread::spawn(move || {
            // The GPU outlives a panic, so that its close is not what ends the peer's wait.
            let join = AssertUnwindSafe(|| dev.join_group(&c, &id, RankOf { rank, nranks: 2 }));
            let got =
                catch_unwind(join).map_or(Err(PANICKED), |r| r.map_err(|e| e.code().cast_signed()));
            tx.send((rank, dev, got)).is_ok()
        });
    }
    let mut out: Vec<_> = (0..2)
        .map(|_| rx.recv_timeout(LIMIT).expect("a join that does not return"))
        .collect();
    out.sort_by_key(|(rank, ..)| *rank);
    let (devs, got) = out.into_iter().map(|(_, dev, got)| (dev, got)).unzip();
    (c, devs, got)
}

/// The collectives that rank `rank` enqueued: count, element type and where it sent from, from its
/// buffer's start.
fn made(calls: &[Call], rank: u32) -> Vec<(usize, i32, u64)> {
    let of = |c: &Call| match c {
        Call::Coll(x) if x.comm.rank == rank => Some((x.count, x.dtype, x.send - x.recv)),
        _ => None,
    };
    calls.iter().filter_map(of).collect()
}

fn ends(calls: &[Call]) -> usize {
    calls
        .iter()
        .filter(|c| matches!(c, Call::CommEnd(_)))
        .count()
}

#[test]
fn a_join_makes_each_first_call_and_a_capture_names_only_what_they_opened() {
    let _alone = alone();
    let (c, mut devs, got) = joins(|_| {}, |c| c.set_first_calls(table()));
    let mut comms: Vec<_> = got.into_iter().map(|g| g.expect("joined")).collect();
    let calls = take_calls();
    // 1,001 bytes are 501 whole elements; rank 1's part of the all-gather lies one part into the
    // buffer.
    for (rank, part) in [(0, 0), (1, 2)] {
        assert_eq!(
            made(&calls, rank),
            [(1, BF16, 0), (501, BF16, 0), (1, BF16, part), (1, I32, 0)],
            "rank {rank}"
        );
    }
    let at = |f: &dyn Fn(&Call) -> bool| calls.iter().position(f).expect("such a call");
    let last_join = calls
        .iter()
        .rposition(|c| matches!(c, Call::CommInit(_)))
        .expect("a join");
    assert!(
        last_join < at(&|c| matches!(c, Call::Coll(_))),
        "no first call before both have their communicator"
    );
    for device in 0..2 {
        let last = calls
            .iter()
            .rposition(|c| matches!(c, Call::Coll(x) if x.comm.device == device))
            .expect("a call");
        let waited = calls[last..]
            .iter()
            .any(|c| matches!(c, Call::StreamSync { device: d, .. } if *d == device));
        assert!(
            waited,
            "GPU {device} waits for its first calls before the join returns"
        );
    }

    let buf = devs[0].alloc(4096).expect("a buffer");
    let named = |op, count| CollCall {
        op,
        send: buf,
        recv: buf,
        count,
        dtype: BF16,
    };
    let (exec, _) = devs[0]
        .capture(&[CaptureCall::Coll(
            &c,
            &comms[0],
            named(CollOp::AllReduceSum, 512),
        )])
        .expect("covered");
    devs[0].destroy_graph(exec).expect("destroyed");
    take_calls();
    let cold = named(CollOp::ReduceScatterSum, 512);
    match devs[0].capture(&[
        CaptureCall::Coll(&c, &comms[0], named(CollOp::AllReduceSum, 512)),
        CaptureCall::Coll(&c, &comms[0], cold),
    ]) {
        Err(CaptureRefusal::Vendor(e)) => {
            assert_eq!(
                e.code().cast_signed(),
                REFUSED_COLD_COMM * 1000 - 1,
                "call 1 of the capture"
            )
        }
        other => panic!("a collective that no first call opened: {other:?}"),
    }
    assert_eq!(take_calls().len(), 0, "refused before any vendor call");
    for (dev, comm) in devs.iter_mut().zip(comms.drain(..)) {
        assert!(dev.end_comm(comm).is_ok(), "no graph holds it, so it ends");
    }
}

/// The tuner counts one communicator, so the rank that joined second is refused and the first waits
/// at the second gate.
#[test]
fn a_rank_refused_with_its_communicator_in_hand_leaves_nobody_in_a_first_call() {
    let _alone = alone();
    let (_c, _gpus, got) = joins(
        |_| {},
        |c| {
            c.set_first_calls(table());
            c.set_tuner_counts(1);
        },
    );
    let mut codes: Vec<_> = got.into_iter().map(|g| g.err().expect("refused")).collect();
    // The other rank is refused at the gate, or as its communicator meets the abort that the first
    // one began.
    codes.sort_unstable_by_key(|c| *c != REFUSED_UNTUNED);
    assert_eq!(codes[0], REFUSED_UNTUNED, "{codes:?}");
    assert!(
        [REFUSED_OTHER_RANKS_JOIN, REFUSED_ABORTED].contains(&codes[1]),
        "{codes:?}"
    );
    let calls = take_calls();
    assert_eq!(
        (made(&calls, 0), made(&calls, 1), ends(&calls)),
        (vec![], vec![], 2),
        "no first call, both communicators ended"
    );
}

extern "C" fn no_memory(_: *mut *mut c_void, _: usize) -> c_int {
    NO_MEMORY
}

/// GPU 1 has no memory for the first calls: its group is refused before the library is called on
/// either GPU.
#[test]
fn a_rank_without_memory_for_the_first_calls_refuses_its_group_before_the_library_is_called() {
    let _alone = alone();
    let (_c, _gpus, got) = joins(|s| s.malloc = no_memory, |c| c.set_first_calls(table()));
    let codes: Vec<_> = got.into_iter().map(|g| g.err()).collect();
    assert_eq!(codes, [Some(REFUSED_OTHER_RANKS_JOIN), Some(NO_MEMORY)]);
    assert!(
        !take_calls().iter().any(|c| matches!(c, Call::CommInit(_))),
        "no rank called the library"
    );
}

/// The calls that [`once_rank_0_waits`] took from the recorder.
static SEEN: Mutex<Vec<Call>> = Mutex::new(Vec::new());

/// All calls since the last [`take_calls`] of the test, with those that rank 1 took.
fn seen() -> MutexGuard<'static, Vec<Call>> {
    let mut seen = SEEN.lock().unwrap_or_else(PoisonError::into_inner);
    seen.extend(take_calls());
    seen
}

/// Rank 1 goes on once all of rank 0's first calls are on their way, so that rank 0 has nothing
/// left but to wait for them. A rank that went before that would find rank 0 at the gate, which
/// refuses it there, or between two calls, of which the next finds its communicator ended.
fn once_rank_0_waits() {
    let until = Instant::now() + LIMIT;
    while made(&seen(), 0).len() < table().lines.len() && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn fails() -> Result<(), VendorError> {
    once_rank_0_waits();
    Err(VendorError::INVALID_VALUE)
}

fn panics() -> Result<(), VendorError> {
    once_rank_0_waits();
    std::panic::resume_unwind(Box::new("planted"))
}

/// Rank 1 fails, or panics, after the gate and before its first call. Rank 0 has made its calls and
/// waits for halves that never come, until rank 1's going begins the session's aborts.
#[test]
fn a_rank_that_fails_or_panics_in_its_first_calls_ends_the_other_ranks_wait() {
    let failed = VendorError::INVALID_VALUE.code().cast_signed();
    let cases: [(fn() -> Result<(), VendorError>, i32); 2] = [(fails, failed), (panics, PANICKED)];
    for (what, code) in cases {
        let _alone = alone();
        seen().clear();
        let (_c, _gpus, got) = joins(
            |_| {},
            |c| {
                c.set_first_calls(table());
                c.set_stumble(RankOf { rank: 1, nranks: 2 }, what);
            },
        );
        let codes: Vec<_> = got.into_iter().map(|g| g.err()).collect();
        assert_eq!(codes, [Some(REFUSED_ABORTED), Some(code)]);
        // An abort ends its communicator on a thread of its own, and nobody waited for that of a
        // rank that panicked. The GPUs are kept to here, since one that closes ends its
        // communicator too.
        let until = Instant::now() + LIMIT;
        while ends(&seen()) < 2 && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(1));
        }
        let calls = seen();
        assert_eq!(
            made(&calls, 0).len(),
            table().lines.len(),
            "code {code}: rank 0 waited for its calls"
        );
        assert_eq!(
            (made(&calls, 1), ends(&calls)),
            (vec![], 2),
            "code {code}: every abort began"
        );
    }
}

/// Without that wait each order is right: rank 0 is refused at the gate, before a call or after the
/// last, or by a call whose communicator has just ended. It never stands still, and no join is
/// good.
#[test]
fn a_rank_that_fails_at_once_leaves_the_other_no_good_join() {
    let _alone = alone();
    let (_c, _gpus, got) = joins(
        |_| {},
        |c| {
            c.set_first_calls(table());
            c.set_stumble(RankOf { rank: 1, nranks: 2 }, || {
                Err(VendorError::INVALID_VALUE)
            });
        },
    );
    let codes: Vec<_> = got
        .into_iter()
        .map(|g| g.err().expect("no good join"))
        .collect();
    let ended = VendorError::NOT_FOUND.code().cast_signed();
    assert!(
        [REFUSED_ABORTED, REFUSED_OTHER_RANKS_JOIN, ended].contains(&codes[0]),
        "{codes:?}"
    );
    assert_eq!(codes[1], VendorError::INVALID_VALUE.code().cast_signed());
}

#[test]
fn a_library_without_first_calls_gets_none() {
    let _alone = alone();
    let (_, mut devs, got) = joins(|_| {}, |_| {});
    let calls = take_calls();
    assert_eq!((made(&calls, 0), made(&calls, 1)), (vec![], vec![]));
    assert!(
        !calls.iter().any(|c| matches!(c, Call::Malloc(..))),
        "and no memory"
    );
    for (dev, comm) in devs.iter_mut().zip(got) {
        assert!(dev.end_comm(comm.expect("joined")).is_ok(), "ended");
    }
}
