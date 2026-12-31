//! **A capture in an order of two lanes, on one fake H100** (compiled only with
//! `--cfg coral_fake_driver`): the second lane is forked off and joined by events, the graph reads
//! back with the edges of the order and none between two calls that it leaves unordered, and a
//! replay runs every launch with its bytes.
//!
//! Planted, each refused: a wait that the driver takes and does nothing for, a launch that lands on
//! the other stream, a second lane that is not joined before the graph's end, a library call on the
//! second lane, and an order of three lanes.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::ffi::{c_int, c_uint, c_void, CStr};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use coral_backend_cuda::CudaGpu;
use coral_driver_cuda::LiveCudaFfi;
use coral_backend_gpu::backend::{REFUSED_LANES, REFUSED_LIB_STREAM};
use coral_backend_gpu::device::{CaptureCall, CaptureRefusal, GraphHandle, KernelHandle};
use coral_backend_gpu::pack::{kernel_args, PackedArgs, Slot};
use coral_fake_driver::fake_cuda_device_edited;
use coral_driver_ffi::{CoreSyms, Handle, LibRun};
use coral_ffi_fakes::graph::register_params;
use coral_ffi_fakes::recorder::{take_calls, Call};
use coral_runtime_plugin::device_order::{LaneCall, LaneOrder};

/// The fakes' records and the plants are the process's: one test at a time, and no plant left from
/// the one before.
fn alone() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    let one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    for (n, at) in [(&WAITS, &NO_WAIT), (&LAUNCHES, &MOVED)] {
        n.store(0, Ordering::SeqCst);
        at.store(usize::MAX, Ordering::SeqCst);
    }
    take_calls();
    one
}

type Wait = unsafe extern "C" fn(Handle, Handle, c_uint) -> c_int;
type Launch = unsafe extern "C" fn(
    Handle,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    Handle,
    *mut Handle,
    *mut Handle,
) -> c_int;
/// The fake's own entry points, under the planted ones.
static WAIT: OnceLock<Wait> = OnceLock::new();
static LAUNCH: OnceLock<Launch> = OnceLock::new();
/// How many waits and launches there were, and the one that goes wrong.
static WAITS: AtomicUsize = AtomicUsize::new(0);
static NO_WAIT: AtomicUsize = AtomicUsize::new(usize::MAX);
static LAUNCHES: AtomicUsize = AtomicUsize::new(0);
static MOVED: AtomicUsize = AtomicUsize::new(usize::MAX);
/// The stream of the first launch.
static FIRST: AtomicU64 = AtomicU64::new(0);

/// A wait; number [`NO_WAIT`] is said to be made and is not.
unsafe extern "C" fn wait(s: Handle, e: Handle, flags: c_uint) -> c_int {
    if WAITS.fetch_add(1, Ordering::SeqCst) == NO_WAIT.load(Ordering::SeqCst) {
        return 0;
    }
    // SAFETY: the caller's own arguments.
    WAIT.get().map_or(3, |f| unsafe { f(s, e, flags) })
}

/// A launch; number [`MOVED`] lands on the stream of the first.
#[allow(clippy::too_many_arguments, reason = "cuLaunchKernel's")]
unsafe extern "C" fn launch(
    f: Handle,
    x: c_uint,
    y: c_uint,
    z: c_uint,
    bx: c_uint,
    by: c_uint,
    bz: c_uint,
    shared: c_uint,
    s: Handle,
    params: *mut Handle,
    extra: *mut Handle,
) -> c_int {
    let n = LAUNCHES.fetch_add(1, Ordering::SeqCst);
    if n == 0 {
        FIRST.store(s as u64, Ordering::SeqCst);
    }
    let s = if n == MOVED.load(Ordering::SeqCst) {
        FIRST.load(Ordering::SeqCst) as *mut c_void
    } else {
        s
    };
    // SAFETY: the caller's own arguments, on one of the two streams that it gave.
    LAUNCH.get().map_or(3, |l| unsafe {
        l(f, x, y, z, bx, by, bz, shared, s, params, extra)
    })
}

fn planted(syms: &mut CoreSyms) {
    WAIT.get_or_init(|| syms.stream_wait_event);
    LAUNCH.get_or_init(|| syms.launch_kernel);
    syms.stream_wait_event = wait;
    syms.launch_kernel = launch;
}

/// The device, a kernel of one pointer and one number, and its memory.
fn gpu(name: &CStr) -> (CudaGpu, KernelHandle, u64) {
    let mut dev = fake_cuda_device_edited(0, None, planted).expect("the fake H100");
    register_params(name.to_str().expect("a symbol"), &[8, 4]);
    let code = name.to_bytes_with_nul();
    let id = dev
        .load(code, &coral_tcb::digest::sha256(code), name, [32, 1, 1], 0)
        .expect("the kernel");
    let at = dev.alloc(4096).expect("memory");
    (dev, id, at)
}

/// An order: the lane of each call, and the calls it waits for.
fn order(lanes: usize, calls: &[(usize, &[usize])]) -> LaneOrder {
    let mut all = LaneOrder::new(lanes);
    for (lane, after) in calls {
        let e = LaneCall {
            lane: *lane,
            after: after.to_vec(),
        };
        let c = all.clock_for(&e);
        all.add(e, c);
    }
    all
}

/// Six launches: 0, 2, 4 and 5 on the first lane, 1 and 3 on the second. Call 1 waits for 0, and
/// call 5 for 3.
fn two_lanes() -> LaneOrder {
    order(
        2,
        &[(0, &[]), (1, &[0]), (0, &[]), (1, &[]), (0, &[]), (0, &[3])],
    )
}
const EDGES: [(u64, u64); 6] = [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 5)];

/// The arguments of launch `i`, and its bytes.
fn args(at: u64, i: u32) -> (PackedArgs, Vec<Box<[u8]>>) {
    let p = at + 64 * u64::from(i);
    let packed = kernel_args(
        &[
            Slot::Ptr(p),
            Slot::Scalar {
                value: u64::from(i),
                width: 4,
            },
        ],
        &[8, 4],
    );
    (
        packed.expect("two arguments"),
        vec![Box::from(p.to_le_bytes()), Box::from(i.to_le_bytes())],
    )
}

type Captured = Result<(GraphHandle, Vec<(u64, u64)>), CaptureRefusal>;

/// Captures as many launches as `o` has.
fn capture(dev: &mut CudaGpu, id: KernelHandle, at: u64, o: &LaneOrder) -> Captured {
    let all: Vec<_> = (0..).zip(o.calls()).map(|(i, _)| args(at, i).0).collect();
    let calls: Vec<CaptureCall<'_, LiveCudaFfi>> = all
        .iter()
        .map(|a| CaptureCall::Kernel {
            id,
            args: a,
            grid: [1, 1, 1],
        })
        .collect();
    dev.capture_in(&calls, o)
}

/// The words of a read-back that was refused.
fn refused(r: Captured) -> String {
    match r {
        Err(CaptureRefusal::ReadBack(why)) => why.concat(),
        other => panic!("not a refused read-back: {other:?}"),
    }
}

/// **The graph has the order's edges and no other, and its replay runs the six launches with their
/// bytes.**
#[test]
fn two_lanes_are_forked_and_joined_and_replayed() {
    let _alone = alone();
    let (mut dev, id, at) = gpu(c"lanes_whole");
    let (graph, edges) = capture(&mut dev, id, at, &two_lanes()).expect("the capture");
    assert_eq!(edges, EDGES);
    let made = take_calls();
    assert!(
        !made.iter().any(|c| matches!(c, Call::Launch { .. })),
        "a capture runs nothing"
    );
    let ticket = dev
        .replay(graph, true)
        .expect("the replay")
        .expect("its ticket");
    dev.wait(&ticket).expect("its end");
    let mut ran: Vec<_> = take_calls()
        .into_iter()
        .filter_map(|c| {
            if let Call::Launch { args, .. } = c {
                Some(args)
            } else {
                None
            }
        })
        .collect();
    ran.sort_by_key(|a| a[1].clone());
    assert_eq!(ran, (0..6).map(|i| args(at, i).1).collect::<Vec<_>>());
    dev.drain().expect("the drain");
    dev.destroy_graph(graph).expect("the graph's end");
}

/// The second lane may begin with no wait of its own, and it may end the graph.
#[test]
fn a_second_lane_may_begin_and_end_the_graph() {
    let _alone = alone();
    let (mut dev, id, at) = gpu(c"lanes_ends");
    assert_eq!(dev.capture_lanes(), 2);
    let o = order(2, &[(1, &[]), (0, &[]), (1, &[]), (0, &[]), (1, &[1])]);
    assert_eq!(
        capture(&mut dev, id, at, &o).expect("the capture").1,
        [(0, 2), (1, 3), (1, 4), (2, 4)]
    );
}

/// **Planted: a wait that the driver took and did nothing for.** Call 5 then does not wait for call
/// 3, and the graph is refused by these two.
#[test]
fn a_wait_that_made_no_edge_is_refused() {
    let _alone = alone();
    let (mut dev, id, at) = gpu(c"lanes_lost_wait");
    NO_WAIT.store(1, Ordering::SeqCst);
    let why = refused(capture(&mut dev, id, at, &two_lanes()));
    assert!(why.contains("NotJoined { from: 3, to: 5 }"), "{why}");
}

/// **Planted: a launch that lands on the other stream.** Call 3 is then behind call 2, which the
/// order leaves beside it.
#[test]
fn a_launch_on_the_wrong_lane_is_refused() {
    let _alone = alone();
    let (mut dev, id, at) = gpu(c"lanes_moved");
    MOVED.store(3, Ordering::SeqCst);
    let why = refused(capture(&mut dev, id, at, &two_lanes()));
    assert!(why.contains("NotImplied"), "{why}");
}

/// **Planted: the second lane is not joined before the graph's end.** The driver ends no such
/// capture, so there is no graph.
#[test]
fn a_second_lane_that_is_not_joined_is_refused() {
    let _alone = alone();
    let (mut dev, id, at) = gpu(c"lanes_open");
    let o = order(2, &[(0, &[]), (1, &[0])]);
    NO_WAIT.store(1, Ordering::SeqCst);
    let got = capture(&mut dev, id, at, &o);
    assert!(matches!(got, Err(CaptureRefusal::Vendor(_))), "{got:?}");
    // The same graph with its join is whole.
    drop(dev);
    let (mut dev, id, at) = gpu(c"lanes_open");
    NO_WAIT.store(usize::MAX, Ordering::SeqCst);
    assert_eq!(
        capture(&mut dev, id, at, &o).expect("the capture").1,
        [(0, 1)]
    );
}

/// **A library call on the second lane, an order of three lanes and one of another number of calls
/// are refused before the capture opens**, by their own names.
#[test]
fn what_no_lane_takes_is_refused_before_the_capture() {
    let _alone = alone();
    let (mut dev, id, at) = gpu(c"lanes_refused");
    let said = |r: Captured| match r {
        Err(CaptureRefusal::Vendor(e)) => e.code().cast_signed(),
        other => panic!("not refused: {other:?}"),
    };
    let (a, _) = args(at, 0);
    let run = LibRun {
        pick: 0,
        m: 1,
        addrs: [at; 4],
        workspace: at,
        workspace_len: 0,
    };
    let calls = [
        CaptureCall::Kernel {
            id,
            args: &a,
            grid: [1, 1, 1],
        },
        CaptureCall::Pick(run),
    ];
    let side = order(2, &[(0, &[]), (1, &[0])]);
    assert_eq!(
        said(dev.capture_in(&calls, &side)),
        REFUSED_LIB_STREAM * 1000 - 1
    );
    let three = order(3, &[(0, &[]), (1, &[0]), (2, &[0])]);
    assert_eq!(
        said(capture(&mut dev, id, at, &three)),
        REFUSED_LANES * 1000
    );
    assert_eq!(
        said(dev.capture_in(&calls[..1], &side)),
        REFUSED_LANES * 1000
    );
    assert_eq!(WAITS.load(Ordering::SeqCst), 0, "nothing was recorded");
}
