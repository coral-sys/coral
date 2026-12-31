//! **A collective packed while its handle held the communicator, launched after `end_comms`, is
//! refused by name** (compiled only with `--cfg coral_fake_driver`, on two recording fake devices
//! and the fake RCCL). Both devices join communicator 0 and load the all-reduce, and each packs its
//! half of one all-reduce. Device 0 then ends its communicator and launches its packed half: the
//! launch is refused before the vendor as `REFUSED_COMM_NOT_JOINED`, not in flight, with no RCCL
//! call. Device 1, still joined, is refused too, as `REFUSED_ABORTED`: its half would wait for one
//! that cannot come. So is its wait on the half that had finished, since the end counts as an
//! abort. Control: before the end both launch their halves, and the fake records two RCCL calls.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::sync::Arc;

use coral_backend_gpu::backend::comms::{JOINED_COMM, REFUSED_COMM_NOT_JOINED};
use coral_backend_hip::HipBackend;
use coral_driver_ffi::gpu::CollOp;
use coral_backend_gpu::backend::REFUSED_ABORTED;
use coral_backend_gpu::table::coll_digest;
use coral_fake_driver::{fake_collectives, fake_device_with, says, told};
use coral_ffi_fakes::recorder::{take_calls, Call};
use coral_plan_ir::data::{AffineData, ArgData, LaunchData, LinearData};
use coral_plan_ir::ids::BufferIx;
use coral_runtime_plugin::plugin::backend::{
    DeviceStream, DeviceCollective, FaultKind, PackIn, InvocationFrame, Waits,
};
use vstd::prelude::{Ghost, Tracked};
use support::device_table::{all, given, unsealed};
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

#[test]
fn a_collective_launched_after_its_communicator_ended_is_refused_by_name() {
    let c = Arc::new(fake_collectives().expect("the fake RCCL"));
    let digest = coll_digest(
        c.library_set_digest(),
        CollOp::AllReduceSum,
        BF16,
        c.settings(),
    )
    .expect("a digest");
    let id = c.unique_id().expect("an id");
    let devs = [0, 1].map(|d| fake_device_with(d, |_| {}).expect("a fake device"));
    let p = opened_pair(devs, (&c, &id), &[(0, BF16)], 2).expect("opened");
    let g = given(
        p.session,
        (p.devs, p.comms, p.hosts),
        &[(0, 512), (1, 512)],
        &[],
    )
    .expect("given");
    let t0 = unsealed(g.comms).remove(0);
    let ([mut b0, mut b1], [x0, x1]) = (all(g.devs), all(g.buffers).map(|x| x.base_addr()));
    let halves: Vec<LaunchData> = (0..2)
        .map(|d| LaunchData {
            kernel: 0,
            rank: d,
            device: d,
            digest: digest.to_vec(),
            grid: vec![constant(1); 3],
            block: vec![constant(1); 3],
            peer: None,
            args: vec![
                ArgData::Ptr {
                    buffer: BufferIx(d),
                    offset: constant(0),
                },
                ArgData::Scalar {
                    value: constant(256),
                    width: 8,
                },
            ],
            comm: Some(JOINED_COMM),
        })
        .collect();
    let frame = InvocationFrame {
        bases: vec![(0, 0, x0), (1, 1, x1)],
        params: vec![],
    };
    let x = PackIn {
        launches: &halves,
        frame: &frame,
    };
    let (p0, p1) = (
        b0.pack(&x).expect("device 0's half"),
        b1.pack(&x).expect("device 1's half"),
    );
    let none = || Waits::<HipBackend> {
        device: &[],
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    };

    take_calls();
    assert!(
        b0.launch(0, Ghost::assume_new(), &p0, &none(), false)
            .is_ok(),
        "control: device 0 is joined"
    );
    let t = b1
        .launch(0, Ghost::assume_new(), &p1, &none(), true)
        .expect("control: device 1 is joined")
        .expect("a ticket");
    let made = take_calls();
    assert_eq!(
        made.iter().filter(|c| matches!(c, Call::Coll(_))).count(),
        2,
        "control: two RCCL calls"
    );
    assert!(
        b1.drain().is_ok(),
        "device 1 drains before any communicator ends"
    );

    assert!(b0.end_comms(t0).is_ok(), "device 0 ends its communicator");
    take_calls();
    let f = b0
        .launch(0, Ghost::assume_new(), &p0, &none(), false)
        .err()
        .expect("a collective after end_comms");
    assert!(
        matches!(f.kind, FaultKind::NotEnqueued) && told(&f) == says(REFUSED_COMM_NOT_JOINED),
        "{f:?}"
    );
    // The wrong order: device 1 did not take its evidence before device 0's communicator ended.
    let f = b1.host_wait(&t).expect_err("a wait after the peer's end");
    assert_eq!(told(&f), says(REFUSED_ABORTED), "{f:?}");
    let f = b1
        .launch(0, Ghost::assume_new(), &p1, &none(), false)
        .err()
        .expect("a half whose peer has ended");
    assert!(
        matches!(f.kind, FaultKind::NotEnqueued) && told(&f) == says(REFUSED_ABORTED),
        "{f:?}"
    );
    assert!(
        !take_calls().iter().any(|c| matches!(c, Call::Coll(_))),
        "refused before the vendor"
    );
}
