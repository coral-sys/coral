//! **A capture on the recording fake reads back as its calls, and its replay runs them** (compiled
//! only with `--cfg coral_fake_driver`): two launches of one kernel captured through
//! `HipGpu::capture`, whose read-back (nodes, kinds, function, grid, block, shared bytes, parameter
//! bytes, edges) simt checks against the calls; then one replay records both launches again. The
//! fake keeps each captured launch's arguments at the sizes
//! `coral_ffi_fakes::graph::register_params` gave for the kernel's symbol; without them the
//! read-back is refused (the control).
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::ffi::c_int;
use std::sync::{Mutex, MutexGuard, PoisonError};

use coral_driver_hip::LiveHipFfi;
use coral_backend_hip::HipGpu;
use coral_backend_gpu::backend::{REFUSED_KERNEL_SIZES, REFUSED_LANES};
use coral_backend_gpu::device::{CaptureCall, CaptureRefusal, GraphHandle, KernelHandle};
use coral_backend_gpu::pack::{kernel_args, Slot};
use coral_driver_ffi::{Handle, LoadedLibrary};
use coral_ffi_fakes::graph::register_params;
use coral_ffi_fakes::recorder::{calls_so_far, instantiate, recording_syms, remove_edges, Call};
use coral_runtime_plugin::device_order::{LaneCall, LaneOrder};

/// One test at a time: the fake keeps one list of calls for the process, and a test counts the
/// launches in it.
static ALONE: Mutex<()> = Mutex::new(());

fn alone() -> MutexGuard<'static, ()> {
    ALONE.lock().unwrap_or_else(PoisonError::into_inner)
}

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

fn device() -> HipGpu {
    let lib = LoadedLibrary::open("libm.so.6").expect("a system library to hold");
    let mut syms = recording_syms();
    syms.func_get_param_info = Some(one_word);
    // SAFETY: the recorder's entry points have the HIP signatures and write only their out-pointers.
    let rt = unsafe { LiveHipFfi::with_syms(lib, syms, instantiate, remove_edges, 0) }
        .expect("the fake runtime");
    HipGpu::open_fake(0, rt, None)
}

/// A capture's result: the executable and the edges between calls, or why it was refused.
type Captured = Result<(GraphHandle, Vec<(u64, u64)>), CaptureRefusal>;

/// Two launches of kernel `name` (one 8-byte word each), captured.
fn capture_two(name: &std::ffi::CStr) -> (HipGpu, Captured, KernelHandle) {
    let mut dev = device();
    let code = b"ptx\0";
    let id = dev
        .load(code, &coral_tcb::digest::sha256(code), name, [1, 1, 1], 0)
        .expect("the fake kernel");
    let a = kernel_args(
        &[Slot::Scalar {
            value: 0x1234_5678,
            width: 8,
        }],
        &[8],
    )
    .expect("one word");
    let b = kernel_args(
        &[Slot::Scalar {
            value: 0x9abc,
            width: 8,
        }],
        &[8],
    )
    .expect("one word");
    let calls = [
        CaptureCall::Kernel {
            id,
            args: &a,
            grid: [1, 1, 1],
        },
        CaptureCall::Kernel {
            id,
            args: &b,
            grid: [2, 1, 1],
        },
    ];
    let r = dev.capture(&calls);
    (dev, r, id)
}

fn launches() -> usize {
    calls_so_far()
        .iter()
        .filter(|c| matches!(c, Call::Launch { .. }))
        .count()
}

#[test]
fn a_capture_reads_back_as_its_calls_and_its_replay_runs_them() {
    let _alone = alone();
    register_params("k_two_words", &[8]);
    let (mut dev, r, _) = capture_two(c"k_two_words");
    let (exec, edges) = match r {
        Ok(x) => x,
        Err(e) => panic!(
            "the capture was refused: {e:?}; read-back {:?}",
            dev.last_read_back()
        ),
    };
    let rb = dev.last_read_back().expect("a read-back");
    assert_eq!(rb.nodes.len(), 2, "{rb:?}");
    let between: Vec<(usize, usize, bool)> =
        rb.edges.iter().map(|e| (e.from, e.to, e.typed)).collect();
    assert_eq!(between, [(0, 1, false)], "one stream orders the two nodes");
    assert!(edges.iter().all(|&(a, b)| a < b), "{edges:?}");
    let before = launches();
    dev.replay(exec, false).expect("a replay");
    assert_eq!(launches(), before + 2, "the replay records both launches");
}

#[test]
fn planted_without_the_kernels_sizes_the_read_back_is_refused() {
    let _alone = alone();
    let (dev, r, _) = capture_two(c"k_unregistered");
    // Only the refusal this control means: node 0 is not right for its call, as it has no parameter
    // bytes. Any other error (two captures colliding, a vendor refusal before the read-back) would
    // pass a looser control for the wrong reason.
    match r {
        Err(CaptureRefusal::ReadBack(m)) => {
            assert!(
                m.len() == 1 && m[0].contains("Node(0)") && m[0].contains("params: None"),
                "another read-back problem: {m:?}"
            );
        }
        other => panic!(
            "not the read-back refusal: {:?}; read-back {:?}",
            other.err(),
            dev.last_read_back()
        ),
    }
}

/// A launch whose arguments were packed for other sizes than its kernel has is refused before the
/// capture opens, by its place among the calls.
#[test]
fn a_capture_refuses_arguments_that_were_packed_for_other_sizes() {
    let _alone = alone();
    register_params("k_one_word", &[8]);
    let mut dev = device();
    let code = b"ptx\0";
    let id = dev
        .load(
            code,
            &coral_tcb::digest::sha256(code),
            c"k_one_word",
            [1, 1, 1],
            0,
        )
        .expect("the fake kernel");
    let of = |width| {
        kernel_args(&[Slot::Scalar { value: 7, width }], &[width as usize]).expect("one word")
    };
    let (right, narrow) = (of(8), of(4));
    let calls = [&right, &narrow].map(|args| CaptureCall::Kernel {
        id,
        args,
        grid: [1, 1, 1],
    });
    let before = launches();
    match dev.capture(&calls) {
        Err(CaptureRefusal::Vendor(e)) => {
            assert_eq!(e.code().cast_signed(), REFUSED_KERNEL_SIZES * 1000 - 1);
        }
        other => panic!("not refused by its sizes: {:?}", other.err()),
    }
    assert_eq!(launches(), before, "nothing of it was launched");
}

/// **An AMD card records one lane**, and an order of two is refused by name.
#[test]
fn a_second_lane_is_refused_before_the_capture_opens() {
    let _alone = alone();
    let mut dev = device();
    assert_eq!(dev.capture_lanes(), 1);
    let code = b"ptx\0";
    let id = dev
        .load(
            code,
            &coral_tcb::digest::sha256(code),
            c"two_lanes",
            [1, 1, 1],
            0,
        )
        .expect("the fake kernel");
    let a = kernel_args(&[Slot::Scalar { value: 7, width: 8 }], &[8]).expect("one word");
    let call = || CaptureCall::Kernel {
        id,
        args: &a,
        grid: [1, 1, 1],
    };
    let mut two = LaneOrder::new(2);
    for e in [(0, vec![]), (1, vec![0])].map(|(lane, after)| LaneCall { lane, after }) {
        let clock = two.clock_for(&e);
        two.add(e, clock);
    }
    match dev.capture_in(&[call(), call()], &two) {
        Err(CaptureRefusal::Vendor(e)) => {
            assert_eq!(e.code().cast_signed(), REFUSED_LANES * 1000);
        }
        other => panic!("not refused by name: {other:?}"),
    }
}
