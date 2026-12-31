//! **A captured collective runs at each replay, and the host-wait rule holds for replays**
//! (compiled only with `--cfg coral_fake_driver`, on the recording fake vendor and the fake RCCL).
//! Two fake GPUs join one communicator; each captures a graph holding one all-reduce. The captures
//! run nothing (no collective is recorded or counted). Both replays, then both drains: they end,
//! and each replay recorded one all-reduce per rank, the ranks agreeing in order. The planted
//! fault, as one thread driving both ranks could make it: rank 0 replays and drains before rank 1
//! replays. On a GPU that drain hangs; the fake fails it by name. Once rank 1 replays, its drain
//! ends.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::time::Duration;

use coral_backend_hip::{HipComm, HipGpu};
use coral_driver_ffi::gpu::CollOp;
use coral_backend_gpu::device::comm::{CollCall, RankOf};
use coral_backend_gpu::device::{CaptureCall, GraphHandle};
use coral_fake_driver::{fake_collectives, fake_device_with};
use coral_ffi_fakes::rccl::{mismatches, set_grace, unpaired_waits};
use coral_ffi_fakes::recorder::{calls_so_far, Call};

/// The number of collectives recorded so far.
fn colls() -> usize {
    calls_so_far()
        .iter()
        .filter(|c| matches!(c, Call::Coll(_)))
        .count()
}

#[test]
fn a_captured_collective_runs_at_each_replay_and_a_wait_before_the_peers_replay_is_named() {
    set_grace(Duration::from_millis(300));
    let c = fake_collectives().expect("the fake RCCL");
    let id = c.unique_id().expect("an id");
    let mut ranks: Vec<(HipGpu, HipComm, u64)> = (0u32..2)
        .map(|rank| {
            let mut dev = fake_device_with(i32::try_from(rank).expect("a rank"), |_| {})
                .expect("a fake device");
            let comm = dev
                .join_comm(&c, &id, RankOf { rank, nranks: 2 })
                .expect("joined");
            let buf = dev.alloc(1024).expect("a buffer");
            (dev, comm, buf)
        })
        .collect();
    let before = colls();
    let execs: Vec<GraphHandle> = ranks
        .iter_mut()
        .map(|(dev, comm, buf)| {
            let call = CollCall {
                op: CollOp::AllReduceSum,
                send: *buf,
                recv: *buf,
                count: 256,
                dtype: 9,
            };
            dev.capture(&[CaptureCall::Coll(&c, comm, call)])
                .expect("captured")
                .0
        })
        .collect();
    assert_eq!(colls(), before, "a capture runs no collective");

    // Both replays from one thread, then both drains.
    for ((dev, _, _), exec) in ranks.iter_mut().zip(&execs) {
        dev.replay(*exec, false).expect("replayed");
    }
    for (dev, _, _) in &mut ranks {
        dev.drain()
            .expect("both ranks replayed before any wait: the drain ends");
    }
    assert_eq!(
        colls(),
        before + 2,
        "one all-reduce per rank, at the replay"
    );
    assert_eq!(
        mismatches(&calls_so_far()),
        Vec::<String>::new(),
        "the ranks agree, in order"
    );

    // Planted: rank 0 replays and drains before rank 1 replays.
    let n = unpaired_waits().len();
    ranks[0].0.replay(execs[0], false).expect("rank 0 replays");
    assert!(
        ranks[0].0.drain().is_err(),
        "a drain before rank 1's replay: refused, not passed"
    );
    let named = unpaired_waits();
    assert!(
        named.len() > n && named[n..].iter().any(|l| l.contains("no rank 1 half")),
        "{named:?}"
    );
    ranks[1].0.replay(execs[1], false).expect("rank 1 replays");
    assert!(
        ranks[1].0.drain().is_ok(),
        "control: rank 1 replayed, its drain ends"
    );
}
