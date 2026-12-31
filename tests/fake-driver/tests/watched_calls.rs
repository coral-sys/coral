//! **Every call that may stand still behind a hung GPU has the watch's limit** (`device/watch.rs`;
//! compiled only with `--cfg coral_fake_driver`, on the recording fake vendor). One case a call:
//! this test runs itself once more in a process of its own, where the vendor's side of that call
//! never returns, and asks that the process ends with exit code 4 after one line that says so. A
//! method that does not go in through its GPU's seat (`Gpu::seated`) stands for ever, and its case
//! fails at the limit here.
//!
//! A pinned tree is refused under the loader variables that `cargo test` sets, so each case runs
//! without them. The step's calls all record their event last and from inside their GPU's seat, so
//! one planted event record stands for each of them.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::ffi::{c_int, c_uint, c_void};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use coral_backend_hip::HipGpu;
use coral_backend_gpu::backend::REFUSED_ABORTED;
use coral_backend_gpu::device::comm::{CollCall, RankOf};
use coral_backend_gpu::pack::{kernel_args, Slot};
use coral_fake_driver::{
    fake_collectives, fake_collectives_edited, fake_device_beside, fake_device_edited,
    without_loader_variables,
};
use coral_driver_ffi::gpu::CollOp;
use coral_driver_ffi::process_end::NOT_AT_REST;
use coral_driver_ffi::{
    CoreSyms, Handle, HostPages, LibBatch, LibRun, LtRowAxis, LtTemplate, LtTemplateMat, RawAddr,
};
use coral_backend_gpu::device::{a_step_is_late, CaptureCall, CaptureRefusal};
use coral_ffi_fakes::rccl;
use coral_ffi_fakes::recorder::{take_calls, Call};

/// A call's limit here, and how long the watch then waits.
const SHORT: Duration = Duration::from_millis(200);
/// How long a case may take: far more than both.
const LIMIT: Duration = Duration::from_secs(20);
/// Set in the process that the test starts for itself: the case.
const CASE: &str = "CORAL_TEST_WATCHED_CALL";
/// The case's last word before the call.
const IN: &str = "now in the call";
/// The fake kernel's code.
const CODE: &[u8] = b"ptx\0";
/// RCCL's code for a bf16.
const BF16: i32 = 9;

fn never() -> c_int {
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}
extern "C" fn record(_: Handle, _: Handle) -> c_int {
    never()
}
extern "C" fn stream_wait(_: Handle, _: Handle, _: c_uint) -> c_int {
    never()
}
extern "C" fn begin_capture(_: Handle, _: c_int) -> c_int {
    never()
}
extern "C" fn end_capture(_: Handle, _: *mut Handle) -> c_int {
    never()
}
extern "C" fn synchronize(_: Handle) -> c_int {
    never()
}
extern "C" fn launch(
    _: Handle,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: Handle,
    _: *mut Handle,
    _: *mut Handle,
) -> c_int {
    never()
}
/// The runtime asks this of the driver as the first thing that a library's call does inside a
/// capture.
extern "C" fn capture_info(
    _: Handle,
    _: *mut c_int,
    _: *mut u64,
    _: *mut Handle,
    _: *mut *const Handle,
    _: *mut usize,
) -> c_int {
    never()
}
extern "C" fn all_reduce(
    _: *const c_void,
    _: Handle,
    _: usize,
    _: c_int,
    _: c_int,
    _: Handle,
    _: Handle,
) -> c_int {
    never()
}
/// A kernel of one parameter of 8 bytes.
unsafe extern "C" fn one_word(_: Handle, i: usize, off: *mut usize, size: *mut usize) -> c_int {
    if i > 0 {
        return 1;
    }
    // SAFETY: the runtime passes two writable sizes.
    unsafe { (*off, *size) = (0, 8) };
    0
}

/// Kernels of [`one_word`], and an event record that never returns.
fn kernel_then_stuck(s: &mut CoreSyms) {
    s.event_record = record;
    s.func_get_param_info = Some(one_word);
}

/// GPU 3, so that the watch's line has to name the GPU and not its place, with `edit` planted.
fn gpu(edit: fn(&mut CoreSyms)) -> HipGpu {
    short(fake_device_beside(3, edit).expect("a fake device"))
}

/// `dev` with short limits.
fn short(mut dev: HipGpu) -> HipGpu {
    dev.set_step_limit(SHORT);
    dev.set_abort_limit(SHORT);
    dev.set_drain_limit(SHORT);
    dev
}

/// Two buffers of `dev`, as a copy's operands.
fn pair(dev: &mut HipGpu) -> (RawAddr, RawAddr, usize) {
    let [to, from] = [0, 1].map(|_| RawAddr::Device(dev.alloc(256).expect("memory")));
    (to, from, 256)
}

/// GPU 3 with a matrix library and one product, `edit` planted.
fn product(edit: fn(&mut CoreSyms)) -> (HipGpu, LibRun) {
    let tree = [(
        "libhipblaslt.so.1".to_string(),
        CODE.to_vec(),
        coral_tcb::digest::sha256(CODE),
    )];
    let mut dev = short(fake_device_edited(3, &tree, edit).expect("a fake device with hipBLASLt"));
    let fixed = LtTemplateMat {
        dtype: 14,
        rows: 16,
        cols: 16,
        ld: 16,
        m_axis: LtRowAxis::Fixed,
    };
    let cols = LtTemplateMat {
        m_axis: LtRowAxis::Cols,
        ..fixed
    };
    let mats = [fixed, cols, cols, cols];
    let template = LtTemplate {
        compute: 2,
        scale: 0,
        trans: [111, 111],
        beta: 0,
        mats,
        batch: LibBatch::ONE,
    };
    let pick = dev
        .admit_blaslt(&template, (0, 1), &[7, 0, 0, 0, 0, 0, 0, 0], 0)
        .expect("the pick");
    let at = dev.alloc(8192).expect("memory");
    (
        dev,
        LibRun {
            pick,
            m: 1,
            addrs: [at, at + 0x400, at + 0x800, at + 0x800],
            workspace: 0,
            workspace_len: 0,
        },
    )
}

/// The calls, each run in a process of its own up to where it never returns.
const CASES: [(&str, fn()); 16] = [
    ("copy", || {
        let mut dev = gpu(|s| s.event_record = record);
        let p = pair(&mut dev);
        eprintln!("{IN}");
        let _never = dev.copy(0, &[p], true);
    }),
    // A piece's event, behind the host's copying of the first group of pieces.
    ("copy_once", || {
        let mut dev = gpu(|s| s.event_record = record);
        let (to, mut from) = (
            dev.alloc(256).expect("memory"),
            HostPages::new(256).expect("addresses"),
        );
        let p = (RawAddr::Device(to), RawAddr::MappedHost(from.addr()), 256);
        eprintln!("{IN}");
        let _never = dev.copy_once(0, &[p], &mut from, true);
    }),
    ("launch", || {
        let mut dev = gpu(kernel_then_stuck);
        let k = dev
            .load(CODE, &coral_tcb::digest::sha256(CODE), c"k", [1; 3], 0)
            .expect("the fake kernel");
        let args = kernel_args(&[Slot::Null], &[8]).expect("one null word");
        eprintln!("{IN}");
        let _never = dev.launch(0, k, &args, [1; 3]);
    }),
    ("launch_op", || {
        let mut dev = gpu(kernel_then_stuck);
        let k = dev
            .load(CODE, &coral_tcb::digest::sha256(CODE), c"k", [1; 3], 0)
            .expect("the fake kernel");
        let args = kernel_args(&[Slot::Null], &[8]).expect("one null word");
        eprintln!("{IN}");
        let _never = dev.launch_op(0, &[(k, &args, [1; 3])], true);
    }),
    ("wait_device", || {
        let mut dev = gpu(|s| s.stream_wait_event = stream_wait);
        let p = pair(&mut dev);
        let t = dev.copy(0, &[p], true).expect("a copy").expect("a ticket");
        eprintln!("{IN}");
        let _never = dev.wait_device(1, &t);
    }),
    ("collective", || {
        let mut dev = gpu(|s| s.event_record = record);
        let c = fake_collectives().expect("the fake RCCL");
        let id = c.unique_id().expect("an id");
        let comm = dev
            .join_comm(&c, &id, RankOf { rank: 0, nranks: 2 })
            .expect("joined");
        let x = dev.alloc(512).expect("memory");
        let call = CollCall {
            op: CollOp::AllReduceSum,
            send: x,
            recv: x,
            count: 256,
            dtype: BF16,
        };
        eprintln!("{IN}");
        let _never = dev.collective(0, &c, &comm, call, true);
    }),
    ("capture", || {
        let mut dev = gpu(|s| s.stream_begin_capture = begin_capture);
        eprintln!("{IN}");
        let _never = dev.capture(&[]);
    }),
    ("capture_end", || {
        let mut dev = gpu(|s| s.stream_end_capture = end_capture);
        eprintln!("{IN}");
        let _never = dev.capture(&[]);
    }),
    // The calls between a capture's two ends.
    ("kernel_in_capture", || {
        let mut dev = gpu(|s| {
            s.launch_kernel = launch;
            s.func_get_param_info = Some(one_word);
        });
        let k = dev
            .load(CODE, &coral_tcb::digest::sha256(CODE), c"k", [1; 3], 0)
            .expect("the fake kernel");
        let args = kernel_args(&[Slot::Null], &[8]).expect("one null word");
        eprintln!("{IN}");
        let _never = dev.capture(&[CaptureCall::Kernel {
            id: k,
            args: &args,
            grid: [1; 3],
        }]);
    }),
    ("collective_in_capture", || {
        let mut dev = gpu(|_| {});
        let c = fake_collectives_edited([0; 32], |e| e.calls.all_reduce = all_reduce)
            .expect("the fake RCCL");
        let id = c.unique_id().expect("an id");
        let comm = dev
            .join_comm(&c, &id, RankOf { rank: 0, nranks: 2 })
            .expect("joined");
        let x = dev.alloc(512).expect("memory");
        let call = CollCall {
            op: CollOp::AllReduceSum,
            send: x,
            recv: x,
            count: 256,
            dtype: BF16,
        };
        eprintln!("{IN}");
        let _never = dev.capture(&[CaptureCall::Coll(&c, &comm, call)]);
    }),
    ("product_in_capture", || {
        let (mut dev, run) = product(|s| s.stream_get_capture_info = capture_info);
        eprintln!("{IN}");
        let _never = dev.capture(&[CaptureCall::Pick(run)]);
    }),
    ("launch_blaslt", || {
        let (mut dev, run) = product(|s| s.event_record = record);
        eprintln!("{IN}");
        let _never = dev.launch_blaslt(0, &run, true);
    }),
    // The drain records its two events before it polls.
    ("drain_poll", || {
        let mut dev = gpu(|s| s.event_record = record);
        eprintln!("{IN}");
        let _never = dev.drain();
    }),
    ("drain_wait", || {
        let mut dev = gpu(|s| s.stream_synchronize = synchronize);
        eprintln!("{IN}");
        let _never = dev.drain();
    }),
    ("destroy_graph", || {
        let mut dev = gpu(|s| s.graph_exec_destroy = synchronize);
        let c = fake_collectives().expect("the fake RCCL");
        let id = c.unique_id().expect("an id");
        let comm = dev
            .join_comm(&c, &id, RankOf { rank: 0, nranks: 2 })
            .expect("joined");
        let x = dev.alloc(512).expect("memory");
        let call = CollCall {
            op: CollOp::AllReduceSum,
            send: x,
            recv: x,
            count: 256,
            dtype: BF16,
        };
        let (graph, _) = dev
            .capture(&[CaptureCall::Coll(&c, &comm, call)])
            .expect("captured");
        eprintln!("{IN}");
        let _never = dev.destroy_graph(graph);
    }),
    ("close", || {
        let dev = gpu(|s| s.stream_synchronize = synchronize);
        eprintln!("{IN}");
        drop(dev);
    }),
];

#[test]
fn a_call_that_never_comes_back_ends_the_process_whichever_it_is() {
    if let Some(case) = std::env::var_os(CASE) {
        let (_, run) = CASES
            .iter()
            .find(|(name, _)| case == *name)
            .expect("a case");
        run();
        println!("the call came back");
        std::process::exit(0);
    }
    let program = std::env::current_exe().expect("this program");
    let mut run: Vec<_> = Vec::new();
    for (name, _) in CASES {
        let test = "a_call_that_never_comes_back_ends_the_process_whichever_it_is";
        let mut child = Command::new(&program);
        child
            .args(["--exact", test, "--nocapture"])
            .env(CASE, name)
            .env_remove("LD_LIBRARY_PATH")
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        run.push((name, child.spawn().expect("a process")));
    }
    let start = Instant::now();
    let mut wrong = Vec::new();
    for (name, mut child) in run {
        let ended = loop {
            if child.try_wait().expect("its state").is_some() {
                break true;
            }
            if start.elapsed() > LIMIT {
                child.kill().expect("ended");
                break false;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let out = child.wait_with_output().expect("its output");
        let said = String::from_utf8_lossy(&out.stderr);
        let after = said.split_once(IN).map_or("", |(_, after)| after);
        if !ended
            || out.status.code() != Some(NOT_AT_REST)
            || !after.contains("GPU 3")
            || !after.contains("no answer")
        {
            wrong.push(format!(
                "{name}: ended by itself {ended}, {:?}: {said}",
                out.status
            ));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// An all-reduce that comes back by itself, with success, after the watch found it late and began
/// the session's aborts. The abort's own call into the library waits until then: it needs the
/// communicator's lock.
unsafe extern "C" fn late(
    s: *const c_void,
    r: Handle,
    n: usize,
    t: c_int,
    op: c_int,
    comm: Handle,
    stream: Handle,
) -> c_int {
    while !a_step_is_late() {
        std::thread::sleep(Duration::from_millis(1));
    }
    // The watch counts the call first and raises the session's flag right after.
    std::thread::sleep(SHORT);
    // SAFETY: the runtime's own arguments, handed on.
    unsafe { rccl::all_reduce(s, r, n, t, op, comm, stream) }
}

/// **A collective inside a capture that comes back after the aborts began makes no graph**, though
/// the library gives success.
#[test]
fn a_collective_that_comes_back_too_late_ends_its_capture() {
    if !without_loader_variables("a_collective_that_comes_back_too_late_ends_its_capture")
        .expect("its own process")
    {
        return;
    }
    let mut dev = fake_device_beside(4, |_| {}).expect("a fake device");
    dev.set_step_limit(SHORT);
    let c = fake_collectives_edited([0; 32], |e| e.calls.all_reduce = late).expect("the fake RCCL");
    let id = c.unique_id().expect("an id");
    let comm = dev
        .join_comm(&c, &id, RankOf { rank: 0, nranks: 2 })
        .expect("joined");
    let x = dev.alloc(512).expect("memory");
    let call = CollCall {
        op: CollOp::AllReduceSum,
        send: x,
        recv: x,
        count: 256,
        dtype: BF16,
    };
    match dev.capture(&[CaptureCall::Coll(&c, &comm, call)]) {
        Err(CaptureRefusal::Vendor(e)) => assert_eq!(e.code().cast_signed(), REFUSED_ABORTED),
        other => panic!("{other:?}"),
    }
}

/// An event's record that comes back by itself, with success, after the watch found it late and
/// began the session's aborts.
extern "C" fn late_record(_: Handle, _: Handle) -> c_int {
    while !a_step_is_late() {
        std::thread::sleep(Duration::from_millis(1));
    }
    // The watch counts the call first and raises the session's flag right after.
    std::thread::sleep(SHORT);
    0
}

/// **An upload through the ring sends nothing behind the session's aborts**, though each of its
/// calls to the driver gives success: the calls of the group in which the aborts began end, the
/// next group of pieces is refused, and so is every later upload. Planted: calls that do not ask
/// whether the session ended (`WatchedCalls::call` without its first line).
#[test]
fn an_upload_through_the_ring_ends_with_its_session() {
    const PIECE: usize = 16 << 20;
    // One piece more than go together, as many as the ring has threads.
    const TOGETHER: usize = 8;
    const LEN: usize = (TOGETHER + 1) * PIECE;
    if !without_loader_variables("an_upload_through_the_ring_ends_with_its_session")
        .expect("its own process")
    {
        return;
    }
    let mut dev = fake_device_beside(4, |s| s.event_record = late_record).expect("a fake device");
    dev.set_step_limit(SHORT);
    let c = fake_collectives().expect("the fake RCCL");
    let id = c.unique_id().expect("an id");
    let _comm = dev
        .join_comm(&c, &id, RankOf { rank: 0, nranks: 2 })
        .expect("joined");
    let to = RawAddr::Device(dev.alloc(LEN).expect("memory"));
    let mut from = HostPages::new(LEN).expect("addresses");
    from.bytes_mut().fill(1);
    let pair = (to, RawAddr::MappedHost(from.addr()), LEN);
    let sent = |calls: Vec<Call>| {
        calls
            .iter()
            .filter(|c| matches!(c, Call::Copy { .. }))
            .count()
    };
    let _so_far = take_calls();
    let why = dev
        .copy_once(0, &[pair], &mut from, true)
        .expect_err("the session ended in it");
    assert_eq!(
        (why.err.code().cast_signed(), why.enqueued),
        (REFUSED_ABORTED, 1)
    );
    assert_eq!(
        sent(take_calls()),
        TOGETHER,
        "the pieces that went together as the aborts began, and not the one behind them"
    );
    assert!(dev.copy_once(0, &[pair], &mut from, true).is_err());
    assert_eq!(sent(take_calls()), 0, "nothing of a later one");
}
