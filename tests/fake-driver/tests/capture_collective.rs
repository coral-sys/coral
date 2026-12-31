//! **A capture that holds a collective counts against its communicator until its graph is freed,
//! and a refused one is freed at once** (compiled only with `--cfg coral_fake_driver`, on the
//! recording fake vendor and the fake RCCL, whose collectives inside a capture add library nodes).
//! Control: a capture of an all-reduce that passes its read-back check keeps the communicator's end
//! refused (`LiveGraphs`) until the graph is destroyed. The planted fault: the same capture with a
//! bad edge in its read-back (one from its last node back to its first) is refused, its graph
//! destroyed and its count released, so the communicator still ends. Two more: when that destroy
//! fails, or when the capture's own end fails and nobody can say whether a graph lives, the
//! communicator stays held.
#![cfg(coral_fake_driver)]

use std::ffi::c_int;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use coral_backend_hip::{HipCollectives, HipComm, HipGpu};
use coral_driver_ffi::gpu::CollOp;
use coral_driver_ffi::Handle;
use coral_backend_gpu::device::comm::{CollCall, CommunicatorEndRefusal, RankOf};
use coral_backend_gpu::device::{CaptureCall, CaptureRefusal};
use coral_fake_driver::{fake_collectives, fake_device_beside, fake_device_with};
use coral_ffi_fakes::graph::plant_backward_edge;

/// One test at a time: they share the planted edge.
static ALONE: Mutex<()> = Mutex::new(());

#[test]
fn a_refused_capture_of_a_collective_frees_its_graph_and_the_communicator_still_ends() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let c = fake_collectives().expect("the fake RCCL");
    let id = c.unique_id().expect("an id");
    let mut dev = fake_device_with(0, |_| {}).expect("a fake device");
    let comm = dev
        .join_comm(&c, &id, RankOf { rank: 0, nranks: 2 })
        .expect("joined");
    let buf = dev.alloc(1024).expect("a buffer");
    let call = CollCall {
        op: CollOp::AllReduceSum,
        send: buf,
        recv: buf,
        count: 256,
        dtype: 9,
    };

    // Control: a capture that passes holds the communicator until its graph is destroyed.
    let (exec, _) = dev
        .capture(&[CaptureCall::Coll(&c, &comm, call)])
        .expect("the capture passes");
    let comm = match dev.end_comm(comm) {
        Err((CommunicatorEndRefusal::LiveGraphs { live: 1 }, comm)) => comm,
        Err((e, _)) => panic!("control: refused for another reason: {e:?}"),
        Ok(()) => panic!("control: ended under a live graph that captured it"),
    };
    dev.destroy_graph(exec).expect("destroyed");

    // Planted: a bad edge in the read-back. Refused, its graph destroyed, the count released.
    plant_backward_edge();
    match dev.capture(&[CaptureCall::Coll(&c, &comm, call)]) {
        Err(CaptureRefusal::ReadBack(why)) => assert!(!why.is_empty()),
        other => panic!("a read-back with a bad edge was not refused by its check: {other:?}"),
    }
    if let Err((e, _)) = dev.end_comm(comm) {
        panic!("the refused capture's graph still counts against the communicator: {e:?}");
    }
}

/// The first communicator of `dev`, and an all-reduce on a buffer of it.
fn joined(dev: &mut HipGpu, c: &HipCollectives) -> (HipComm, CollCall) {
    let id = c.unique_id().expect("an id");
    let comm = dev
        .join_comm(c, &id, RankOf { rank: 0, nranks: 2 })
        .expect("joined");
    let buf = dev.alloc(1024).expect("a buffer");
    let call = CollCall {
        op: CollOp::AllReduceSum,
        send: buf,
        recv: buf,
        count: 256,
        dtype: 9,
    };
    (comm, call)
}

/// Planted: `dev` is refused the end of `comm`, and no graph handle is left that could let it go.
fn is_held(dev: &mut HipGpu, comm: HipComm, what: &str) {
    match dev.end_comm(comm) {
        Err((CommunicatorEndRefusal::LiveGraphs { live: 1 }, _)) => {}
        Err((why, _)) => panic!("{what}: refused for another reason: {why:?}"),
        Ok(()) => panic!("{what}: ended though a graph may hold it"),
    }
}

/// How many destroys of an executable were asked for, each of which fails.
static DESTROYS: AtomicUsize = AtomicUsize::new(0);
unsafe extern "C" fn destroy_fails(_: Handle) -> c_int {
    DESTROYS.fetch_add(1, Ordering::SeqCst);
    700
}

#[test]
fn a_refused_capture_whose_graph_is_not_destroyed_holds_its_communicator() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let c = fake_collectives().expect("the fake RCCL");
    let mut dev = fake_device_beside(0, |syms| syms.graph_exec_destroy = destroy_fails)
        .expect("a fake device");
    let (comm, call) = joined(&mut dev, &c);
    plant_backward_edge();
    match dev.capture(&[CaptureCall::Coll(&c, &comm, call)]) {
        Err(CaptureRefusal::ReadBack(why)) => assert!(!why.is_empty()),
        other => panic!("not refused by its check: {other:?}"),
    }
    assert_eq!(DESTROYS.load(Ordering::SeqCst), 1, "it was tried once");
    is_held(&mut dev, comm, "a failed destroy");
}

unsafe extern "C" fn end_fails(_: Handle, _: *mut Handle) -> c_int {
    700
}

#[test]
fn a_capture_whose_end_fails_holds_its_communicator_for_good() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let c = fake_collectives().expect("the fake RCCL");
    let mut dev =
        fake_device_beside(0, |syms| syms.stream_end_capture = end_fails).expect("a fake device");
    let (comm, call) = joined(&mut dev, &c);
    match dev.capture(&[CaptureCall::Coll(&c, &comm, call)]) {
        Err(CaptureRefusal::Vendor(e)) => assert_eq!(e.code().cast_signed(), 700),
        other => panic!("not refused by the vendor's end: {other:?}"),
    }
    is_held(&mut dev, comm, "a failed end");
}
