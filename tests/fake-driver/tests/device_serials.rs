//! **Two device handles of one device index are two owners** (compiled only with
//! `--cfg coral_fake_driver`, on the recording fake vendor and the fake RCCL): below the backend, a
//! communicator and a host slot name the runtime that made them, not the device. Handle B, of the
//! same device index as handle A (over another fake GPU: one GPU has one runtime), is given A's
//! communicator to run a collective on, to capture and to end, and A's host slot to write and read.
//! Each is refused before any vendor call, and a refused end hands the communicator back with no
//! graph counted on it. (A kernel and a graph: `typed_ids.rs`.) A collective's table entry for
//! another group size than the library's own is refused by its own name. Controls: A does each with
//! its own.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_backend_gpu::backend::comms::REFUSED_OTHER_WORLD;
use coral_backend_gpu::backend::{vendor, REFUSED_COMM, REFUSED_OTHER_DEVICE};
use coral_driver_ffi::gpu::CollOp;
use coral_backend_gpu::device::comm::{CollCall, CommunicatorEndRefusal, RankOf};
use coral_backend_gpu::device::{CaptureCall, CaptureRefusal};
use coral_fake_driver::{fake_collectives, fake_device_beside};
use coral_ffi_fakes::recorder::{calls_so_far, take_calls};
use coral_device_mi210::pins::TUNED_WORLDS;

/// RCCL's code for a bf16.
const BF16: i32 = 9;

/// The tests share the recorder's call list, so they run as one.
#[test]
fn one_handles_communicator_and_slot_are_not_anothers_of_the_same_index() {
    let open = || fake_device_beside(0, |_| {}).expect("a fake device");
    let (mut a, mut b) = (open(), open());
    assert_eq!(a.ordinal(), b.ordinal(), "one device index");
    assert_ne!(a.serial(), b.serial(), "two runtimes");

    let c = fake_collectives().expect("the fake RCCL");
    let id = c.unique_id().expect("an id");
    let comm = a
        .join_comm(
            &c,
            &id,
            RankOf {
                rank: 0,
                nranks: TUNED_WORLDS[0],
            },
        )
        .expect("a joined");
    let buffer = a.alloc(512).expect("a's buffer");
    let sum = CollCall {
        op: CollOp::AllReduceSum,
        send: buffer,
        recv: buffer,
        count: 256,
        dtype: BF16,
    };
    let code = |e: coral_driver_ffi::VendorError| e.code().cast_signed();

    take_calls();
    let f = b
        .collective(0, &c, &comm, sum, false)
        .expect_err("b ran a collective on a's communicator");
    assert_eq!((code(f.err), f.in_flight), (REFUSED_COMM, false));
    match b.capture(&[CaptureCall::Coll(&c, &comm, sum)]) {
        Err(CaptureRefusal::Vendor(e)) => {
            assert_eq!(code(e), REFUSED_COMM * 1000, "call 0 of the capture")
        }
        r => panic!("b captured a's communicator: {r:?}"),
    }
    let (why, comm) = b.end_comm(comm).expect_err("b ended a's communicator");
    assert!(
        matches!(why, CommunicatorEndRefusal::OtherDevice),
        "{why:?}"
    );
    assert_eq!(calls_so_far().len(), 0, "nothing reached the vendor");
    assert!(
        a.collective(0, &c, &comm, sum, false).is_ok(),
        "control: a's own collective"
    );
    assert!(
        a.end_comm(comm).is_ok(),
        "a ends its own communicator: the refused capture holds it by no graph"
    );

    // Both handles have a slot of the same index and length.
    let (on_a, on_b) = (
        a.alloc_host(4).expect("a's slot"),
        b.alloc_host(4).expect("b's slot"),
    );
    b.write_host(&on_b, 0, &[1; 4])
        .expect("control: b's own slot");
    assert_eq!(
        code(
            b.write_host(&on_a, 0, &[2; 4])
                .expect_err("b wrote through a's slot")
        ),
        REFUSED_OTHER_DEVICE
    );
    let mut read = [0; 4];
    assert_eq!(
        code(
            b.read_host(&on_a, 0, &mut read)
                .expect_err("b read through a's slot")
        ),
        REFUSED_OTHER_DEVICE
    );
    b.read_host(&on_b, 0, &mut read)
        .expect("control: b reads its own slot");
    assert_eq!(read, [1; 4], "the refused write changed nothing of b's");

    let entry = |world| vendor::coll_entry(&c, 0, BF16, world).map(|_| ());
    assert_eq!(
        entry(TUNED_WORLDS[0] + 2),
        Err(REFUSED_OTHER_WORLD),
        "a launch digest for four ranks"
    );
    assert_eq!(
        entry(TUNED_WORLDS[0]),
        Ok(()),
        "control: the library's own size"
    );
}
