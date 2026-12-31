//! **A kernel and a graph name the runtime that made them, and a graph holds every communicator it
//! captured** (compiled only with `--cfg coral_fake_driver`, on the recording fake vendor and the
//! fake RCCL). Two handles of one device index (each over a fake GPU of its own: one GPU has one
//! runtime) load the same code and capture one launch of it, so each holds its own at the same
//! place. Handle B, given A's kernel to launch and to capture, or A's graph to replay and to
//! destroy, refuses it by name and nothing reaches the vendor; so does A with its own graph once it
//! is destroyed. A graph that captured collectives on two communicators keeps both from ending
//! until it is destroyed. Controls: each handle does the same with its own; a graph of one
//! communicator leaves the other free to end. A destroy that the vendor fails leaves the graph live
//! and counted, and a second one takes it off once. Copies that an abort overtakes hold no
//! communicator back. A GPU that was given up waits for nothing and frees nothing. (A communicator
//! of another runtime: `device_serials.rs`.)
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::ffi::c_int;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Mutex, PoisonError};

use coral_backend_gpu::backend::{REFUSED_GIVEN_UP, REFUSED_GRAPH, REFUSED_KERNEL};
use coral_backend_hip::{HipCollectives, HipComm, HipGpu};
use coral_driver_ffi::gpu::CollOp;
use coral_backend_gpu::device::comm::{CollCall, CommunicatorEndRefusal, RankOf};
use coral_backend_gpu::device::{CaptureCall, CaptureRefusal, GraphHandle, KernelHandle};
use coral_backend_gpu::pack::{kernel_args, PackedArgs, Slot};
use coral_fake_driver::{fake_collectives, fake_device_beside};
use coral_driver_ffi::{Handle, HostPages, RawAddr, VendorError};
use coral_ffi_fakes::graph::register_params;
use coral_ffi_fakes::rccl::set_failing_aborts;
use coral_ffi_fakes::recorder::{take_calls, Call};

/// One test at a time: they share the recorder's call list.
static ALONE: Mutex<()> = Mutex::new(());
const GRID: [u32; 3] = [1, 1, 1];

/// A kernel of one 8-byte parameter (HIP gives no parameter info; the fake runtime takes it from
/// here).
unsafe extern "C" fn one_word(_: Handle, i: usize, off: *mut usize, size: *mut usize) -> c_int {
    if i > 0 {
        return 1;
    }
    // SAFETY: the runtime passes two writable sizes.
    unsafe { (*off, *size) = (0, 8) };
    0
}

/// A handle on device index 0 with the kernel loaded.
fn handle() -> (HipGpu, KernelHandle) {
    register_params("k_typed", &[8]);
    let mut dev = fake_device_beside(0, |syms| syms.func_get_param_info = Some(one_word))
        .expect("a fake device");
    let code = b"ptx\0";
    let k = dev
        .load(code, &coral_tcb::digest::sha256(code), c"k_typed", GRID, 0)
        .expect("the fake kernel");
    (dev, k)
}

fn word() -> PackedArgs {
    kernel_args(&[Slot::Scalar { value: 7, width: 8 }], &[8]).expect("one word")
}

fn captured(dev: &mut HipGpu, id: KernelHandle, args: &PackedArgs) -> GraphHandle {
    dev.capture(&[CaptureCall::Kernel {
        id,
        args,
        grid: GRID,
    }])
    .expect("the capture passes")
    .0
}

fn code(e: VendorError) -> i32 {
    e.code().cast_signed()
}

#[test]
fn another_handles_kernel_and_graph_are_refused_by_name() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let ((mut a, ka), (mut b, kb)) = (handle(), handle());
    assert_eq!(a.ordinal(), b.ordinal(), "one device index");
    let args = word();
    let (ga, gb) = (captured(&mut a, ka, &args), captured(&mut b, kb, &args));

    take_calls();
    let f = b
        .launch(0, ka, &args, GRID)
        .expect_err("b launched a's kernel");
    assert_eq!((code(f.err), f.in_flight), (REFUSED_KERNEL, false));
    let f = b
        .launch_op(0, &[(kb, &args, GRID), (ka, &args, GRID)], false)
        .expect_err("b launched a's kernel in an op");
    assert_eq!(
        (code(f.err), f.in_flight),
        (REFUSED_KERNEL * 1000 - 1, false),
        "call 1, nothing launched"
    );
    match b.capture(&[CaptureCall::Kernel {
        id: ka,
        args: &args,
        grid: GRID,
    }]) {
        Err(CaptureRefusal::Vendor(e)) => {
            assert_eq!(code(e), REFUSED_KERNEL * 1000, "call 0 of the capture")
        }
        r => panic!("b captured a's kernel: {r:?}"),
    }
    assert_eq!(b.kernel_sizes(ka), None);
    let f = b.replay(ga, false).expect_err("b replayed a's graph");
    assert_eq!((code(f.err), f.in_flight), (REFUSED_GRAPH, false));
    assert_eq!(
        code(b.destroy_graph(ga).expect_err("b destroyed a's graph")),
        REFUSED_GRAPH
    );
    assert_eq!(take_calls().len(), 0, "nothing reached the vendor");

    // Controls: b with its own, and a's graph is as it was.
    assert!(
        b.launch(0, kb, &args, GRID).is_ok() && b.launch_op(0, &[(kb, &args, GRID)], false).is_ok()
    );
    assert!(b.replay(gb, false).is_ok() && b.destroy_graph(gb).is_ok());
    assert!(a.replay(ga, false).is_ok() && a.destroy_graph(ga).is_ok());
}

#[test]
fn a_graph_is_refused_once_it_is_destroyed() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let (mut dev, k) = handle();
    let args = word();
    let (g, other) = (captured(&mut dev, k, &args), captured(&mut dev, k, &args));
    assert!(dev.replay(g, false).is_ok(), "control: it is live");
    dev.destroy_graph(g).expect("destroyed");

    take_calls();
    let f = dev
        .replay(g, false)
        .expect_err("a destroyed graph was replayed");
    assert_eq!((code(f.err), f.in_flight), (REFUSED_GRAPH, false));
    assert_eq!(
        code(
            dev.destroy_graph(g)
                .expect_err("a graph was destroyed twice")
        ),
        REFUSED_GRAPH
    );
    assert_eq!(take_calls().len(), 0, "nothing reached the vendor");
    assert!(
        dev.replay(other, false).is_ok(),
        "control: the other graph still runs"
    );
}

/// `comm` handed to `end_comm`, which must refuse it for `n` live graphs; the communicator back.
fn still_counted(dev: &mut HipGpu, comm: HipComm, n: usize, what: &str) -> HipComm {
    match dev.end_comm(comm) {
        Err((CommunicatorEndRefusal::LiveGraphs { live }, comm)) if live == n => comm,
        Err((why, _)) => panic!("{what}: refused for another reason: {why:?}"),
        Ok(()) => panic!("{what}: ended under a live graph that captured it"),
    }
}

/// Device index 0 joined as rank 0 of two groups, and an all-reduce on a buffer of it.
fn in_two_groups(c: &HipCollectives) -> (HipGpu, [HipComm; 2], CollCall) {
    let mut dev = fake_device_beside(0, |_| {}).expect("a fake device");
    let comms = [(); 2].map(|()| {
        let id = c.unique_id().expect("an id");
        dev.join_comm(c, &id, RankOf { rank: 0, nranks: 2 })
            .expect("joined")
    });
    let buf = dev.alloc(1024).expect("a buffer");
    (
        dev,
        comms,
        CollCall {
            op: CollOp::AllReduceSum,
            send: buf,
            recv: buf,
            count: 256,
            dtype: 9,
        },
    )
}

#[test]
fn a_graph_of_two_communicators_keeps_both_until_it_is_destroyed() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let c = fake_collectives().expect("the fake RCCL");
    let (mut dev, [one, two], call) = in_two_groups(&c);
    // Two collectives on the first, one on the second: each communicator counts the graph once.
    let calls = [&one, &two, &one].map(|comm| CaptureCall::Coll(&c, comm, call));
    let (g, _) = dev.capture(&calls).expect("the capture passes");
    let one = still_counted(&mut dev, one, 1, "the first communicator");
    let two = still_counted(&mut dev, two, 1, "the second communicator");
    dev.destroy_graph(g).expect("destroyed");
    assert!(
        dev.end_comm(one).is_ok() && dev.end_comm(two).is_ok(),
        "the destroy took it off both"
    );

    // Control: a graph of the first alone leaves the second free to end.
    let (mut dev, [one, two], call) = in_two_groups(&c);
    dev.capture(&[CaptureCall::Coll(&c, &one, call)])
        .expect("the capture passes");
    assert!(dev.end_comm(two).is_ok(), "no graph captured it");
    drop(still_counted(&mut dev, one, 1, "the first communicator"));
}

/// What the next destroy of an executable gives, once; then 0.
static DESTROY: AtomicI32 = AtomicI32::new(0);
unsafe extern "C" fn destroy_once_failing(_: Handle) -> c_int {
    DESTROY.swap(0, Ordering::SeqCst)
}

#[test]
fn a_failed_destroy_keeps_the_graph_counted_and_a_second_takes_it_off() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let c = fake_collectives().expect("the fake RCCL");
    let id = c.unique_id().expect("an id");
    let mut dev = fake_device_beside(0, |syms| syms.graph_exec_destroy = destroy_once_failing)
        .expect("a fake device");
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
    let (g, _) = dev
        .capture(&[CaptureCall::Coll(&c, &comm, call)])
        .expect("the capture passes");

    DESTROY.store(700, Ordering::SeqCst);
    assert_eq!(
        code(dev.destroy_graph(g).expect_err("the vendor's error")),
        700
    );
    let comm = still_counted(&mut dev, comm, 1, "after a failed destroy");
    dev.destroy_graph(g).expect("the second destroy");
    assert_eq!(
        code(dev.destroy_graph(g).expect_err("a third")),
        REFUSED_GRAPH
    );
    assert!(dev.end_comm(comm).is_ok(), "taken off once it is gone");
}

/// **Copies that still wait as an abort begins hold no communicator back**: they are dropped before
/// the wait that the destroy of a graph rests on. If they stayed, that wait would be no rest, the
/// graph would stay counted, and its communicator could never end.
#[test]
fn copies_that_an_abort_overtakes_hold_no_communicator() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let c = fake_collectives().expect("the fake RCCL");
    let (mut dev, [mut one, two], call) = in_two_groups(&c);
    let (g, _) = dev
        .capture(&[CaptureCall::Coll(&c, &one, call)])
        .expect("the capture passes");
    let host = dev.alloc_host(1024).expect("a host slot");
    take_calls();
    let upload = (
        RawAddr::Device(call.send),
        RawAddr::MappedHost(host.addr()),
        1024,
    );
    let t = dev
        .copy(0, &[upload], true)
        .expect("an upload that waits")
        .expect("its ticket");
    let went = |c: &Call| matches!(c, Call::Copy { .. } | Call::CopyBatch(..));
    assert!(!take_calls().iter().any(went), "control: it waits");
    dev.abort_comm(&mut one).expect("the abort begins");
    dev.destroy_graph(g).expect("destroyed");
    assert!(!take_calls().iter().any(went), "it went after the abort");
    assert_eq!(
        dev.query(&t).map_err(code),
        Err(REFUSED_GIVEN_UP),
        "a GPU whose copy was dropped answers nothing more"
    );
    assert!(
        dev.end_comm(one).is_ok() && dev.end_comm(two).is_ok(),
        "both communicators end"
    );
}

/// **A GPU that was given up waits for nothing and frees nothing**, whatever it is asked: a join
/// whose communicator could not be ended gives it up, and its work may still run.
#[test]
fn a_gpu_that_was_given_up_waits_for_nothing_and_frees_nothing() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let mut c = fake_collectives().expect("the fake RCCL");
    c.set_tuner_counts(0);
    for given_up in [false, true] {
        let mut dev = fake_device_beside(0, |_| {}).expect("a fake device");
        let slot = dev.alloc_host_mem(4096).expect("a pinned slot");
        let to = RawAddr::Device(dev.alloc(4096).expect("memory"));
        let mut from = HostPages::new(4096).expect("addresses");
        let at = RawAddr::MappedHost(from.addr());
        dev.copy_once(0, &[(to, at, 4096)], &mut from, true)
            .expect("the ring is made");
        if given_up {
            set_failing_aborts(&[0]);
            let id = c.unique_id().expect("an id");
            let joined = dev.join_comm(&c, &id, RankOf { rank: 0, nranks: 2 });
            set_failing_aborts(&[]);
            assert!(joined.is_err(), "the tuner does not count it");
        }
        take_calls();
        let waits = || {
            let wait = |c: &Call| {
                matches!(
                    c,
                    Call::StreamSync { .. } | Call::EventRecord(..) | Call::EventQuery { .. }
                )
            };
            take_calls().iter().any(wait)
        };
        dev.end_ring();
        assert_eq!(waits(), !given_up, "the ring's end");
        dev.free_host_mem(slot);
        assert_eq!(waits(), !given_up, "a slot's end");
        let drained = dev.drain().map(drop).map_err(code);
        assert_eq!(waits(), !given_up, "a drain");
        assert_eq!(
            drained,
            if given_up {
                Err(REFUSED_GIVEN_UP)
            } else {
                Ok(())
            }
        );
    }
}
