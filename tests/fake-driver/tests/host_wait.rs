//! **Two fake GPUs, joined from two threads, and a host wait before every rank's half is named**
//! (compiled only with `--cfg coral_fake_driver`, on the recording fake vendor and the fake RCCL).
//! Two SIMT handles on fake devices 0 and 1 join one communicator from two threads, each packs and
//! submits the same all-reduce, and both drain: the drains end and the fake's record pairs the two
//! ranks' calls in order. The planted fault: rank 0 drains (a host wait) before rank 1 issued its
//! half, as one thread driving both ranks would if it waited between them. On a GPU that drain
//! hangs; the fake fails it by name (`unpaired_waits`) and the backend reports a device fault. Once
//! rank 1 issues its half, rank 1's drain ends.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::sync::Arc;
use std::time::Duration;

use coral_backend_gpu::backend::comms::JOINED_COMM;
use coral_backend_hip::{HipBackend, HipCollectives};
use coral_driver_ffi::gpu::CollOp;
use coral_backend_hip::rccl::{library_set_digest, TUNER_SHA256};
use coral_backend_gpu::table::coll_digest;
use coral_fake_driver::{fake_collectives, fake_collectives_as, fake_device_beside};
use coral_ffi_fakes::rccl::{mismatches, set_grace, unpaired_waits};
use coral_ffi_fakes::recorder::calls_so_far;
use coral_plan_ir::data::{AffineData, ArgData, LaunchData, LinearData};
use coral_plan_ir::ids::BufferIx;
use coral_runtime_plugin::plugin::backend::{DeviceStream, FaultKind, PackIn, InvocationFrame, Waits};
use vstd::prelude::{Ghost, Tracked};
use support::device_table::{all, given};
use support::opened_pair;

mod support;

/// RCCL's code for a bf16.
const BF16: i32 = 9;

fn constant(n: i64) -> AffineData {
    AffineData {
        linear: LinearData {
            constant: n,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

/// Two handles, each joined from a thread of its own to one communicator of 2 ranks, with the
/// all-reduce loaded and a buffer of 512 bytes; a handle's row is its rank and its fake device.
fn joined(c: &Arc<HipCollectives>) -> [(HipBackend, u64); 2] {
    let id = c.unique_id().expect("an id");
    let devs = [0, 1].map(|d| fake_device_beside(d, |_| {}).expect("a fake device"));
    let p = opened_pair(devs, (c, &id), &[(0, BF16)], 9).expect("opened");
    let g = given(
        p.session,
        (p.devs, p.comms, p.hosts),
        &[(0, 512), (1, 512)],
        &[],
    )
    .expect("given");
    let ([b0, b1], [x0, x1]) = (all(g.devs), all(g.buffers).map(|x| x.base_addr()));
    [(b0, x0), (b1, x1)]
}

/// Rank `rank` packs and submits one all-reduce of 256 bf16 on its buffer at `base`.
fn all_reduce(b: &mut HipBackend, digest: &[u8; 32], rank: u64, base: u64) {
    // The event has one half for each rank; this device packs its own.
    let halves = [0, 1].map(|r| LaunchData {
        kernel: 0,
        rank: r,
        device: r,
        digest: digest.to_vec(),
        grid: vec![constant(1); 3],
        block: vec![constant(1); 3],
        peer: None,
        args: vec![
            ArgData::Ptr {
                buffer: BufferIx(0),
                offset: constant(0),
            },
            ArgData::Scalar {
                value: constant(256),
                width: 8,
            },
        ],
        comm: Some(JOINED_COMM),
    });
    // Buffer 0 on this rank's device.
    let frame = InvocationFrame {
        bases: vec![(0, rank, base)],
        params: vec![],
    };
    let p = b
        .pack(&PackIn {
            launches: &halves,
            frame: &frame,
        })
        .expect("packed");
    let none = Waits {
        device: &[],
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    };
    b.launch(0, Ghost::assume_new(), &p, &none, false)
        .expect("submitted");
}

#[test]
fn two_fake_gpus_joined_from_two_threads_and_a_host_wait_before_every_half_is_named() {
    // Two threads: a drain may start before the other thread issued its half, and waits for it.
    set_grace(Duration::from_secs(5));
    let c = Arc::new(fake_collectives().expect("the fake RCCL"));
    let digest = coll_digest(
        c.library_set_digest(),
        CollOp::AllReduceSum,
        BF16,
        c.settings(),
    )
    .expect("a digest");

    // Both ranks from two threads: submit, drain.
    // The server's fake claims the pinned RCCL's digest, so its collectives' launch digests are the
    // plans'.
    let pin = [7u8; 32];
    let claimed = fake_collectives_as(pin)
        .expect("the fake RCCL under a pin")
        .library_set_digest();
    assert_eq!(claimed, library_set_digest(pin, TUNER_SHA256));
    let ranks = std::thread::scope(|s| {
        let run = |rank: u32, (mut b, base): (HipBackend, u64)| {
            s.spawn(move || {
                all_reduce(&mut b, &digest, u64::from(rank), base);
                b.drain()
                    .map(|_| b)
                    .map_err(|f| format!("rank {rank}: {f:?}"))
            })
        };
        let [b0, b1] = joined(&c);
        let (zero, one) = (run(0, b0), run(1, b1));
        [
            zero.join().expect("rank 0's thread"),
            one.join().expect("rank 1's thread"),
        ]
    });
    for r in &ranks {
        assert!(
            r.is_ok(),
            "both drains end once both halves are issued: {:?}",
            r.as_ref().err()
        );
    }
    assert_eq!(
        mismatches(&calls_so_far()),
        Vec::<String>::new(),
        "the two ranks' calls agree, in order"
    );

    // Planted: one thread, rank 0 drains before rank 1 issued its half.
    set_grace(Duration::from_millis(300));
    let before = unpaired_waits().len();
    let [(mut b0, x0), (mut b1, x1)] = joined(&c);
    all_reduce(&mut b0, &digest, 0, x0);
    let f = b0
        .drain()
        .expect_err("a host wait before rank 1's half: refused, not passed");
    assert!(matches!(f.kind, FaultKind::Device), "{f:?}");
    let named = unpaired_waits();
    assert!(
        named.len() > before && named[before..].iter().any(|l| l.contains("no rank 1 half")),
        "{named:?}"
    );
    all_reduce(&mut b1, &digest, 1, x1);
    assert!(
        b1.drain().is_ok(),
        "control: rank 1's half issued, its drain ends"
    );
}
