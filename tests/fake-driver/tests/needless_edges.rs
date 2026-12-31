//! **RCCL's needless edges leave a captured graph before it is made executable** (compiled only
//! with `--cfg coral_fake_driver`, on the recording fake vendor and the fake RCCL, which lets each
//! collective wait for the one before it as RCCL does). A kernel between two all-reduces: the
//! read-back is one chain, the vendor was asked once to take out one edge, and the check accepts
//! the graph. A graph without a second order (kernels alone, one collective, two in a row) makes no
//! such call.
//!
//! The planted faults, each at the call that takes the edge out: it stops half way or fails at its
//! end; it says that all went well and does nothing, takes one of two edges out, takes a needed
//! edge in place of the one named, or takes a needed edge too. Each time no executable is made, and
//! the captured graph is destroyed. When the captured graph lacks a needed edge once the executable
//! was made, and had it at the second read, the backend's check of the read-back refuses it. What
//! edges the executable itself has nobody can read: that is for a comparison on a card.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::sync::{Mutex, PoisonError};

use coral_backend_hip::HipGpu;
use coral_backend_gpu::device::comm::{CollCall, CommunicatorEndRefusal, RankOf};
use coral_backend_gpu::device::{CaptureCall, CaptureRefusal};
use coral_backend_gpu::pack::{kernel_args, Slot};
use coral_fake_driver::{fake_collectives, fake_device_with};
use coral_driver_ffi::gpu::CollOp;
use coral_driver_ffi::{Handle, VendorError};
use coral_ffi_fakes::faults::FAILED;
use coral_ffi_fakes::graph::{
    live_graphs, live_templates, plant_removal, register_params, removals, BadRemoval,
};
use coral_ffi_fakes::recorder::take_calls;

/// One test at a time: the planted fault is the process's.
static ALONE: Mutex<()> = Mutex::new(());

/// A kernel of one 8-byte parameter.
unsafe extern "C" fn one_word(
    _: Handle,
    i: usize,
    off: *mut usize,
    size: *mut usize,
) -> std::ffi::c_int {
    if i > 0 {
        return 1;
    }
    // SAFETY: the runtime passes two writable sizes.
    unsafe { (*off, *size) = (0, 8) };
    0
}

/// What a capture of `shape` (`k` a kernel, `c` an all-reduce) gives on GPU `gpu`: the read-back's
/// edges as pairs of nodes, or why it was refused; the edges that the vendor was asked to take out,
/// a number a call; and whether the communicator could be ended afterwards. Each capture here takes
/// a GPU of its own, for a communicator that does not end keeps its GPU.
fn captured(
    gpu: i32,
    shape: &str,
) -> (
    Result<Vec<(usize, usize)>, CaptureRefusal>,
    Vec<usize>,
    bool,
) {
    let c = fake_collectives().expect("the fake RCCL");
    let id = c.unique_id().expect("an id");
    let mut dev: HipGpu =
        fake_device_with(gpu, |s| s.func_get_param_info = Some(one_word)).expect("a fake device");
    let comm = dev
        .join_comm(&c, &id, RankOf { rank: 0, nranks: 2 })
        .expect("joined");
    let buf = dev.alloc(1024).expect("a buffer");
    register_params("k_between", &[8]);
    let code = b"ptx\0";
    let k = dev
        .load(
            code,
            &coral_tcb::digest::sha256(code),
            c"k_between",
            [1, 1, 1],
            0,
        )
        .expect("the fake kernel");
    let args = kernel_args(&[Slot::Scalar { value: 7, width: 8 }], &[8]).expect("one word");
    let call = CollCall {
        op: CollOp::AllReduceSum,
        send: buf,
        recv: buf,
        count: 256,
        dtype: 9,
    };
    let calls: Vec<_> = shape
        .chars()
        .map(|x| match x {
            'k' => CaptureCall::Kernel {
                id: k,
                args: &args,
                grid: [1, 1, 1],
            },
            _ => CaptureCall::Coll(&c, &comm, call),
        })
        .collect();
    let before = removals(gpu).len();
    let made = dev.capture(&calls);
    drop(calls);
    let edges = made.map(|(exec, _)| {
        let read = dev
            .last_read_back()
            .expect("a read-back")
            .edges
            .iter()
            .map(|e| (e.from, e.to))
            .collect();
        dev.destroy_graph(exec).expect("destroyed");
        read
    });
    let ended = match dev.end_comm(comm) {
        Ok(()) => true,
        Err((CommunicatorEndRefusal::LiveGraphs { .. }, _)) => false,
        Err((e, _)) => panic!("the communicator: {e:?}"),
    };
    (edges, removals(gpu)[before..].to_vec(), ended)
}

/// Edges `0 -> 1 -> ... -> n - 1`.
fn chain(n: usize) -> Vec<(usize, usize)> {
    (1..n).map(|i| (i - 1, i)).collect()
}

#[test]
fn the_edge_between_two_collectives_goes_when_a_kernel_stands_between_them() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    // An all-reduce is two nodes here.
    let shapes = [
        ("ckc", 5, &[1][..]),
        ("kckkckc", 10, &[2]),
        ("kkk", 3, &[]),
        ("kck", 4, &[]),
        ("cc", 4, &[]),
        ("c", 2, &[]),
    ];
    for (gpu, (shape, nodes, out)) in (0..).zip(shapes) {
        let (edges, asked, ended) = captured(gpu, shape);
        assert_eq!(
            edges.unwrap_or_else(|e| panic!("{shape}: {e:?}")),
            chain(nodes),
            "{shape}: one chain"
        );
        assert_eq!(
            asked, out,
            "{shape}: the edges that the vendor was asked to take out, a number a call"
        );
        assert!(ended, "{shape}: the communicator ends");
    }
}

#[test]
fn a_taking_out_that_goes_wrong_leaves_no_graph() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let (live, templates) = (live_graphs(), live_templates());
    // Which check refuses: the vendor's own status, also when all that was asked is out; else the
    // second read of the edges.
    let second_read = VendorError::INVALID_VALUE.code();
    let cases = [
        (BadRemoval::Stops, "kckkckc", 2, FAILED.cast_unsigned()),
        (BadRemoval::Stops, "ckc", 1, FAILED.cast_unsigned()),
        (BadRemoval::Nothing, "ckc", 1, second_read),
        (BadRemoval::TooLittle, "kckkckc", 2, second_read),
        (BadRemoval::Another, "kckkckc", 2, second_read),
        (BadRemoval::OneMore, "ckc", 1, second_read),
    ];
    for (gpu, (bad, shape, named, code)) in (10..).zip(cases) {
        plant_removal(bad);
        take_calls();
        let (edges, asked, ended) = captured(gpu, shape);
        let refused = matches!(&edges, Err(CaptureRefusal::Vendor(e)) if e.code() == code);
        assert!(
            refused,
            "{bad:?} in {shape}: refused at the capture's end with {code}: {edges:?}"
        );
        assert_eq!(asked, [named], "{bad:?}: the fault was met");
        // Nobody can say whether half a graph holds the communicator, as after every capture whose
        // end failed.
        assert!(!ended, "{bad:?}");
        assert_eq!(live_graphs(), live, "{bad:?}: no executable was made");
        assert_eq!(
            live_templates(),
            templates,
            "{bad:?}: the captured graph was destroyed"
        );
        let made = take_calls()
            .iter()
            .any(|c| matches!(c, coral_ffi_fakes::recorder::Call::GraphDestroy { .. }));
        assert!(!made, "{bad:?}: none was destroyed either");
    }
}

#[test]
fn a_finished_graph_that_lacks_a_needed_edge_is_refused_by_the_check() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let live = live_graphs();
    plant_removal(BadRemoval::Later);
    let (edges, asked, ended) = captured(20, "ckc");
    match edges {
        Err(CaptureRefusal::ReadBack(why)) => {
            assert!(why.len() == 1 && why[0].contains("NotJoined"), "{why:?}");
        }
        other => panic!("not refused by the check of the finished graph: {other:?}"),
    }
    assert_eq!(asked, [1]);
    assert!(ended, "the refused graph is destroyed and counts no more");
    assert_eq!(live_graphs(), live);
}
