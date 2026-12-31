//! **Two fake H100s in one group over the fake NCCL**, through the backend that serves (compiled
//! only with `--cfg coral_fake_driver`): the join, a captured collective after the communicator's
//! first plain call and not before it, a tuner that NCCL did not take, and a GPU that is lost in
//! the middle of a captured collective. Nothing here says anything of NCCL or of a GPU.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_backend_cuda::{CudaCollectives, CudaComm, CudaGpu};
use coral_backend_gpu::backend::vendor::one_session;
use coral_backend_gpu::backend::{REFUSED_ABORTED, REFUSED_UNTUNED};
use coral_backend_gpu::device::comm::{CollCall, RankOf};
use coral_backend_gpu::device::{CaptureCall, Ticket};
use coral_fake_driver::{fake_cuda_device, fake_nccl_collectives};
use coral_driver_ffi::gpu::CollOp;
use coral_driver_ffi::VendorError;
use coral_ffi_fakes::faults;
use coral_ffi_fakes::rccl::hang::hang_next;
use coral_ffi_fakes::rccl::{aborts, mismatches, Op};
use coral_ffi_fakes::recorder::{take_calls, Call};
use coral_runtime_plugin::plugin::backend::Drained;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

/// The fake's records and its GPUs are the process's: the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

/// The GPUs `first` and `first + 1`. Each group has a pair of its own: these tests drop their
/// communicators without ending them, so they live on and their GPUs stay claimed until the process
/// ends.
fn gpus(first: i32) -> [CudaGpu; 2] {
    [first, first + 1].map(|d| fake_cuda_device(d, None).expect("a fake H100"))
}

fn joined(gpus: &mut [CudaGpu; 2], c: &CudaCollectives) -> [Result<CudaComm, VendorError>; 2] {
    let id = c.unique_id().expect("an id");
    let [a, b] = gpus;
    [
        a.join_comm(c, &id, RankOf { rank: 0, nranks: 2 }),
        b.join_comm(c, &id, RankOf { rank: 1, nranks: 2 }),
    ]
}

/// The served capture of an all-reduce is refused on a communicator that ran nothing yet; after one
/// plain call on both ranks it is taken, and its replays run the collective on both.
#[test]
fn a_captured_all_reduce_needs_a_plain_call_before_it() {
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let c = fake_nccl_collectives([7; 32], None).expect("the fake NCCL");
    let mut gpus = gpus(0);
    let comms = joined(&mut gpus, &c).map(|r| r.expect("a join"));
    let calls: Vec<CollCall> = gpus
        .iter_mut()
        .map(|g| g.alloc(1024).expect("memory"))
        .map(|b| CollCall {
            op: CollOp::AllReduceSum,
            send: b,
            recv: b,
            count: 256,
            dtype: 9,
        })
        .collect();
    for r in 0..2 {
        let first = gpus[r].capture(&[CaptureCall::Coll(&c, &comms[r], calls[r])]);
        assert!(
            first.is_err(),
            "rank {r}: a first call inside a capture was taken"
        );
    }
    // A void capture may leave its communicator counted, so a group of its own goes on.
    let comms = joined(&mut gpus, &c).map(|r| r.expect("a second group"));
    for r in 0..2 {
        gpus[r]
            .collective(0, &c, &comms[r], calls[r], false)
            .expect("a plain call");
    }
    for g in &mut gpus {
        g.drain().expect("both halves were issued");
    }
    let graphs = [0, 1].map(|r| {
        let taken = gpus[r].capture(&[CaptureCall::Coll(&c, &comms[r], calls[r])]);
        taken
            .unwrap_or_else(|e| panic!("rank {r}, after a plain call: {e:?}"))
            .0
    });
    take_calls();
    for (g, graph) in gpus.iter_mut().zip(graphs) {
        g.replay(graph, false).expect("replayed");
    }
    for g in &mut gpus {
        g.drain().expect("both ranks replayed");
    }
    let calls = take_calls();
    let ran = calls
        .iter()
        .filter(|c| matches!(c, Call::Coll(x) if x.op == Op::AllReduce))
        .count();
    assert_eq!((ran, mismatches(&calls)), (2, vec![]));
    for (r, (g, graph)) in gpus.iter_mut().zip(graphs).enumerate() {
        g.destroy_graph(graph)
            .unwrap_or_else(|e| panic!("rank {r}'s graph: {e:?}"));
    }
}

/// **A tuner that counts fewer communicators than were joined was not taken by NCCL**: the join is
/// refused, and the communicator that NCCL gave is ended. One that counts both serves both.
#[test]
fn a_join_whose_tuner_counts_nothing_is_refused() {
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    for (first, counts, good) in [
        (2, Some(0), [false, false]),
        (4, Some(1), [true, false]),
        (6, Some(2), [true, true]),
    ] {
        let c = fake_nccl_collectives([7; 32], counts).expect("the fake NCCL");
        let mut gpus = gpus(first);
        let before = aborts();
        let got = joined(&mut gpus, &c);
        assert_eq!(
            got.each_ref().map(Result::is_ok),
            good,
            "a tuner that counts {counts:?}"
        );
        for e in got.iter().filter_map(|r| r.as_ref().err()) {
            assert_eq!(e.code().cast_signed(), REFUSED_UNTUNED);
        }
        let refused = good.iter().filter(|g| !**g).count();
        assert_eq!(
            aborts() - before,
            refused,
            "a communicator that was refused lives on"
        );
    }
}

/// How a GPU is lost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lost {
    /// The driver says so, at the wait for its half.
    Faults,
    /// It stands still and says nothing.
    Hangs,
}

/// How an answer of the driver, or of our own checks, is told.
fn code<T>(r: Result<T, VendorError>) -> Result<T, i32> {
    r.map_err(|e| e.code().cast_signed())
}

/// GPUs `first` and `first + 1` in one session and one group, each with its half of a captured
/// all-reduce sent. GPU `first + lost` is lost in it. Neither GPU's half then counts as done.
fn a_loss(first: i32, lost: usize, how: Lost) {
    let what = format!("GPU {lost} {how:?}");
    let c = fake_nccl_collectives([7; 32], None).expect("the fake NCCL");
    let limited = gpus(first).into_iter().map(|mut g| {
        g.set_step_limit(Duration::from_millis(100));
        g
    });
    let (devs, watched) = one_session(limited.collect(), 60);
    watched.expect("the session's watch");
    let mut gpus: [CudaGpu; 2] = devs.try_into().unwrap_or_else(|_| panic!("two GPUs"));
    let mut comms = joined(&mut gpus, &c).map(|r| r.expect("a join"));
    let send = |g: &mut CudaGpu, comm: &CudaComm| {
        let at = g.alloc(1024).expect("memory");
        let call = CollCall {
            op: CollOp::AllReduceSum,
            send: at,
            recv: at,
            count: 256,
            dtype: 9,
        };
        g.collective(0, &c, comm, call, false)
            .expect("a plain call");
        call
    };
    let calls = [0, 1].map(|r| send(&mut gpus[r], &comms[r]));
    let graphs = [0, 1].map(|r| {
        gpus[r]
            .capture(&[CaptureCall::Coll(&c, &comms[r], calls[r])])
            .expect("captured")
            .0
    });

    // Control: a step in which nobody is lost.
    let step = |gpus: &mut [CudaGpu; 2]| -> [Ticket; 2] {
        [0, 1].map(|r| {
            gpus[r]
                .replay(graphs[r], true)
                .expect("replayed")
                .expect("a ticket")
        })
    };
    let good = step(&mut gpus);
    for r in 0..2 {
        assert_eq!(
            code(gpus[r].wait(&good[r])),
            Ok(()),
            "control: {what}, rank {r}"
        );
    }

    if how == Lost::Hangs {
        hang_next(u32::try_from(lost).expect("a rank"));
    }
    let halves = step(&mut gpus);
    match how {
        Lost::Faults => {
            faults::fail(
                first + i32::try_from(lost).expect("a GPU"),
                faults::Call::EventWait,
                0,
            );
            assert_eq!(
                code(gpus[lost].wait(&halves[lost])),
                Err(faults::FAILED),
                "{what}"
            );
            // What every close begins with, on every GPU before it waits for one.
            for (g, comm) in gpus.iter_mut().zip(&mut comms) {
                g.abort_comm(comm).expect("asked to abort");
            }
        }
        Lost::Hangs => {
            assert_eq!(
                code(gpus[1 - lost].wait(&halves[1 - lost])),
                Err(REFUSED_ABORTED),
                "{what}: the watch began the aborts"
            );
        }
    }
    for r in 0..2 {
        // Also the step before: its event is done, and after an abort nobody can tell one from the
        // other.
        for t in [&halves[r], &good[r]] {
            let got = (code(gpus[r].wait(t)), code(gpus[r].query(t)));
            assert_eq!(
                got,
                (Err(REFUSED_ABORTED), Err(REFUSED_ABORTED)),
                "{what}: rank {r} gave evidence"
            );
        }
    }
    // The fault was one call's, so both come to rest: every GPU first, then the graphs, then the
    // communicators.
    for (r, g) in gpus.iter_mut().enumerate() {
        assert!(
            matches!(g.drain(), Ok(Drained::Aborted)),
            "{what}: rank {r} did not come to rest as an aborted one"
        );
    }
    for (r, (g, graph)) in gpus.iter_mut().zip(graphs).enumerate() {
        g.destroy_graph(graph)
            .unwrap_or_else(|e| panic!("{what}: rank {r}'s graph: {e:?}"));
    }
    for (r, (g, comm)) in gpus.iter_mut().zip(comms).enumerate() {
        assert!(g.end_comm(comm).is_ok(), "{what}: rank {r}'s communicator");
    }
    assert_eq!(faults::left(), [], "{what}: the fault was met");
}

/// **A GPU that is lost in a captured collective gives no evidence, and neither does its peer**,
/// whichever it is and however it is lost; and what still answers comes to rest and ends in order.
#[test]
fn a_lost_h100_leaves_no_evidence_on_either() {
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let cases = [
        (0, Lost::Faults),
        (1, Lost::Faults),
        (0, Lost::Hangs),
        (1, Lost::Hangs),
    ];
    for (first, (lost, how)) in (8..).step_by(2).zip(cases) {
        a_loss(first, lost, how);
    }
}
