//! **Two streams per runtime**: the open creates both (a failed second create destroys the first),
//! the stream-indexed calls hand the vendor the named stream, stream 1 is refused during a capture
//! that it has not joined and any other index always, both before a vendor call, a stream sync and
//! the teardown cover both, an event query reads not-ready as `false`, and a query or stream wait
//! on an event without a successful last record is refused. On CUDA a capture may fork onto stream
//! 1 and join back, through events recorded in it.
use coral_tcb::digest::sha256;
use super::*;
use std::sync::atomic::AtomicI32;
use std::sync::Mutex as StdMutex;

/// Each create hands out the next handle from 0x100; each call's stream argument is logged.
static NEXT: AtomicUsize = AtomicUsize::new(0x100);
static LOG: StdMutex<Vec<(&'static str, usize)>> = StdMutex::new(Vec::new());
/// The tests share the log, so they run one at a time.
static SERIAL: StdMutex<()> = StdMutex::new(());

fn note(what: &'static str, h: Handle) {
    LOG.lock().unwrap().push((what, h as usize));
}
fn take() -> Vec<(&'static str, usize)> {
    std::mem::take(&mut *LOG.lock().unwrap())
}
unsafe extern "C" fn create(p: *mut Handle, _: c_uint) -> c_int {
    // SAFETY: the runtime passes one writable handle.
    unsafe { *p = NEXT.fetch_add(1, SeqCst) as Handle };
    0
}
unsafe extern "C" fn create_once(p: *mut Handle, f: c_uint) -> c_int {
    if NEXT.load(SeqCst) % 2 == 1 {
        return 2;
    }
    // SAFETY: as for `create`.
    unsafe { create(p, f) }
}
unsafe extern "C" fn destroy(s: Handle) -> c_int {
    note("destroy", s);
    0
}
unsafe extern "C" fn sync(s: Handle) -> c_int {
    note("sync", s);
    0
}
static RECORD_FAILS: AtomicBool = AtomicBool::new(false);
unsafe extern "C" fn record(_: Handle, s: Handle) -> c_int {
    note("record", s);
    i32::from(RECORD_FAILS.load(SeqCst))
}
unsafe extern "C" fn wait(s: Handle, _: Handle, flags: c_uint) -> c_int {
    assert_eq!(flags, 0);
    note("wait", s);
    0
}
static QUERY: AtomicI32 = AtomicI32::new(0);
unsafe extern "C" fn query(_: Handle) -> c_int {
    QUERY.load(SeqCst)
}
#[allow(clippy::too_many_arguments, reason = "the vendor's launch signature")]
unsafe extern "C" fn launch(
    _: Handle,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    s: Handle,
    _: *mut *mut c_void,
    _: *mut *mut c_void,
) -> c_int {
    note("launch", s);
    LAUNCHES.fetch_add(1, SeqCst);
    0
}

/// Launches the fake vendor took, ever: each adds one node to the capture graph ([`nodes`]), so a
/// captured launch is a recording call that adds its node.
static LAUNCHES: AtomicUsize = AtomicUsize::new(0);
unsafe extern "C" fn nodes(_: Handle, out: *mut Handle, n: *mut usize) -> c_int {
    let k = LAUNCHES.load(SeqCst);
    // SAFETY: a count query passes a null `out`; otherwise `out` has `*n` writable slots, at least `k` here.
    unsafe {
        if !out.is_null() {
            for i in 0..k.min(*n) {
                *out.add(i) = (0x1000 + i) as Handle;
            }
        }
        *n = k;
    }
    0
}

fn syms() -> CoreSyms {
    CoreSyms {
        stream_create_with_flags: create,
        event_create_with_flags: create,
        stream_destroy: destroy,
        stream_synchronize: sync,
        event_record: record,
        stream_wait_event: wait,
        event_query: query,
        launch_kernel: launch,
        graph_get_nodes: nodes,
        ..fake()
    }
}

/// One registered kernel.
fn kernel(rt: &mut DriverRuntime) -> KernelHandle {
    let code = PinnedBytes::check(b"ptx\0", &sha256(b"ptx\0")).unwrap();
    rt.register_pinned(&code, c"k", [1; 3], [1; 3], 0, false)
        .unwrap()
}

/// A runtime over [`syms`], its two stream handles and an event.
fn open() -> (DriverRuntime, usize, usize, EventHandle) {
    let n = NEXT.fetch_add(2, SeqCst) & !1;
    NEXT.store(n, SeqCst);
    let mut rt = unsafe { DriverRuntime::new(syms(), vec![], 0) }.unwrap();
    let e = rt.event_create(0).unwrap();
    take();
    (rt, n, n + 1, e)
}

#[test]
fn stream_indexed_calls_reach_the_named_stream() {
    let _g = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut rt, s0, s1, e) = open();
    let k = kernel(&mut rt);
    let a = KernelArgs::new();
    assert_eq!(status_of(rt.launch_with_args_on(1, k, &a, None)), 0);
    assert_eq!(status_of(rt.launch_with_args_on(0, k, &a, None)), 0);
    assert_eq!(status_of(rt.event_record_on(1, e)), 0);
    assert_eq!(status_of(rt.stream_wait_event(0, e)), 0);
    assert_eq!(status_of(rt.event_record(e)), 0);
    assert_eq!(
        take(),
        vec![
            ("launch", s1),
            ("launch", s0),
            ("record", s1),
            ("wait", s0),
            ("record", s0)
        ]
    );
    assert_eq!(status_of(rt.stream_sync()), 0);
    assert_eq!(
        take(),
        vec![("sync", s1), ("sync", s0)],
        "a stream sync covers both streams"
    );
    drop(rt);
    let l = take();
    assert!(l.ends_with(&[("destroy", s1), ("destroy", s0)]), "{l:?}");
    assert!(l.starts_with(&[("sync", s1), ("sync", s0)]), "{l:?}");
}

#[test]
fn other_streams_and_stream_one_under_capture_are_refused_before_the_vendor() {
    let _g = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut rt, _, _, e) = open();
    let k = kernel(&mut rt);
    let a = KernelArgs::new();
    assert_eq!(
        status_of(rt.launch_with_args_on(STREAMS, k, &a, None)),
        ERR_INVALID_VALUE
    );
    assert_eq!(status_of(rt.event_record_on(STREAMS, e)), ERR_INVALID_VALUE);
    assert_eq!(
        status_of(rt.stream_wait_event(STREAMS, e)),
        ERR_INVALID_VALUE
    );
    assert_eq!(status_of(rt.begin_capture()), 0);
    assert_eq!(
        status_of(rt.launch_with_args_on(1, k, &a, None)),
        ERR_INVALID_VALUE
    );
    assert_eq!(status_of(rt.event_record_on(1, e)), ERR_INVALID_VALUE);
    assert_eq!(status_of(rt.stream_wait_event(1, e)), ERR_INVALID_VALUE);
    assert!(take().is_empty(), "no vendor call");
    let mut blob = KernelArgs::new();
    blob.push_blob(&[0u8; 16]);
    assert_eq!(
        status_of(rt.launch_with_args_on(0, k, &blob, None)),
        ERR_INVALID_VALUE,
        "a blob launch"
    );
}

#[test]
fn event_query_reads_not_ready_as_false() {
    let _g = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut rt, _, _, e) = open();
    assert_eq!(status_of(rt.event_record(e)), 0);
    QUERY.store(0, SeqCst);
    assert_eq!(rt.event_query(e), Ok(true));
    QUERY.store(ERR_NOT_READY.cast_signed(), SeqCst);
    assert_eq!(rt.event_query(e), Ok(false));
    QUERY.store(700, SeqCst);
    assert_eq!(rt.event_query(e).map_err(VendorError::code), Err(700));
    assert_eq!(
        rt.event_query(EventHandle(99)).map_err(VendorError::code),
        Err(ERR_INVALID_VALUE),
        "an unknown event"
    );
    QUERY.store(0, SeqCst);
}

#[test]
fn a_failed_second_stream_destroys_the_first() {
    let _g = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let n = NEXT.fetch_add(2, SeqCst) & !1;
    NEXT.store(n, SeqCst);
    take();
    let r = unsafe {
        DriverRuntime::new(
            CoreSyms {
                stream_create_with_flags: create_once,
                ..syms()
            },
            vec![],
            0,
        )
    };
    let Err(FfiErr::AfterOpen { why, rest }) = r else {
        panic!("the second stream failed after the first was open")
    };
    assert!(
        matches!(*why, FfiErr::StreamCreateFailed(2)) && rest.is_ok(),
        "{why}, {rest:?}"
    );
    assert_eq!(take(), vec![("destroy", n)]);
}

/// A failed device query at open (whether the device reaches the host's pages, or its target
/// version) creates no stream, so none leaks: the facts are read before the streams are made.
/// Negative control: with the streams made first, both creates would run and neither stream would
/// be destroyed.
#[test]
fn a_failed_device_query_creates_no_stream() {
    let _g = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    take();
    let before = NEXT.load(SeqCst);
    let attr_failing = CoreSyms {
        device_get_attribute: attr_fails,
        pageable_attr: Some(88),
        ..syms()
    };
    let r = unsafe { DriverRuntime::new(attr_failing, vec![], 0) };
    assert!(
        matches!(r, Err(FfiErr::DeviceAttributeFailed(1))),
        "the failed query is the error"
    );
    assert_eq!(NEXT.load(SeqCst), before, "no stream was created");
    assert_eq!(take(), vec![], "nothing was left to destroy");
    // The target read alone fails (the attribute read 0): still no stream.
    unsafe extern "C" fn target_fails(v: *mut c_int, code: c_int, _: c_int) -> c_int {
        // SAFETY: the runtime passes one writable int.
        unsafe { *v = 0 };
        c_int::from(code == 75 || code == 76)
    }
    let target_failing = CoreSyms {
        device_get_attribute: target_fails,
        pageable_attr: Some(88),
        ..syms()
    };
    assert!(
        unsafe { DriverRuntime::new(target_failing, vec![], 0) }.is_err(),
        "the failed target read is an error"
    );
    assert_eq!(NEXT.load(SeqCst), before, "no stream was created");
    assert_eq!(take(), vec![], "nothing was left to destroy");
}

/// A vendor reads an event never recorded as complete, so a query or a stream wait on an event
/// without a successful last record is refused before the vendor: never recorded, or its last
/// record failed.
#[test]
fn query_and_wait_refuse_an_event_without_a_successful_record() {
    let _g = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut rt, _, _, e) = open();
    QUERY.store(0, SeqCst);
    assert_eq!(
        rt.event_query(e).map_err(VendorError::code),
        Err(ERR_INVALID_VALUE),
        "never recorded"
    );
    assert_eq!(
        status_of(rt.stream_wait_event(1, e)),
        ERR_INVALID_VALUE,
        "never recorded"
    );
    assert!(take().is_empty(), "no vendor call");
    assert_eq!(status_of(rt.event_record_on(1, e)), 0);
    assert_eq!(rt.event_query(e), Ok(true));
    assert_eq!(status_of(rt.stream_wait_event(0, e)), 0);
    RECORD_FAILS.store(true, SeqCst);
    assert_ne!(status_of(rt.event_record(e)), 0);
    RECORD_FAILS.store(false, SeqCst);
    take();
    assert_eq!(
        rt.event_query(e).map_err(VendorError::code),
        Err(ERR_INVALID_VALUE),
        "last record failed"
    );
    assert_eq!(
        status_of(rt.stream_wait_event(0, e)),
        ERR_INVALID_VALUE,
        "last record failed"
    );
    assert!(take().is_empty(), "no vendor call");
}

/// Negative control: a wait on stream 0 while a capture is open is refused before the vendor, even
/// for an event recorded before the capture (it would tie the capture to work outside it); after
/// the capture ends it reaches the vendor. The runtime checks its state here, since the loader does
/// not refuse the `*StreamWaitEvent` symbols by name.
#[test]
fn a_wait_under_capture_is_refused_on_every_stream() {
    let _g = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut rt, s0, _, e) = open();
    assert_eq!(status_of(rt.event_record(e)), 0);
    take();
    assert_eq!(status_of(rt.begin_capture()), 0);
    assert_eq!(status_of(rt.stream_wait_event(0, e)), ERR_INVALID_VALUE);
    assert!(
        !take().iter().any(|(what, _)| *what == "wait"),
        "no vendor wait under capture"
    );
    assert_eq!(end_ok(&mut rt), 0);
    take();
    assert_eq!(status_of(rt.stream_wait_event(0, e)), 0);
    assert_eq!(take(), vec![("wait", s0)]);
}

/// Positive control: the cross-stream wait symbols the CUDA and HIP bindings resolve pass the
/// loader's capture filter. If the filter named them, no runtime would open on real hardware.
#[test]
fn the_bound_wait_symbols_pass_the_capture_filter() {
    for name in ["cudaStreamWaitEvent", "hipStreamWaitEvent"] {
        assert!(
            !crate::CAPTURE_BRANCHING.iter().any(|b| name.contains(b)),
            "{name}"
        );
    }
}

/// The streams the fake vendor reports capturing, each with its capture id
/// (`cudaStreamGetCaptureInfo`'s view).
static CAPTURING: StdMutex<Vec<(usize, u64)>> = StdMutex::new(Vec::new());
unsafe extern "C" fn begin_branch(s: Handle, _: c_int) -> c_int {
    CAPTURING.lock().unwrap().push((s as usize, 7));
    0
}
unsafe extern "C" fn end_branch(_: Handle, g: *mut Handle) -> c_int {
    CAPTURING.lock().unwrap().clear();
    // SAFETY: the runtime passes one writable graph output.
    unsafe { *g = 1 as Handle };
    0
}
/// The capture queries and device binds of the runtimes [`open_branching`] makes.
static ASKED: AtomicUsize = AtomicUsize::new(0);
unsafe extern "C" fn set_counted(_: c_int) -> c_int {
    ASKED.fetch_add(1, SeqCst);
    0
}
unsafe extern "C" fn info_branch(
    s: Handle,
    st: *mut c_int,
    id: *mut u64,
    g: *mut Handle,
    _: *mut *const Handle,
    _: *mut usize,
) -> c_int {
    ASKED.fetch_add(1, SeqCst);
    let found = CAPTURING
        .lock()
        .unwrap()
        .iter()
        .find(|(h, _)| *h == s as usize)
        .map(|&(_, i)| i);
    // SAFETY: the runtime passes three writable outputs.
    unsafe {
        *st = c_int::from(found.is_some());
        *id = found.unwrap_or(0);
        *g = if found.is_some() {
            1 as Handle
        } else {
            std::ptr::null_mut()
        };
    }
    0
}
/// The vendor rule: a stream that waits on an event recorded in an open capture joins that capture.
unsafe extern "C" fn wait_branch(s: Handle, e: Handle, flags: c_uint) -> c_int {
    let mut c = CAPTURING.lock().unwrap();
    if let Some(&(_, id)) = c.first() {
        c.push((s as usize, id));
    }
    drop(c);
    // SAFETY: as for `wait`.
    unsafe { wait(s, e, flags) }
}
unsafe extern "C" fn typed_edges(
    _: Handle,
    _: *mut Handle,
    _: *mut Handle,
    _: *mut c_void,
    n: *mut usize,
) -> c_int {
    // SAFETY: the count output is writable.
    unsafe { *n = 0 };
    0
}

/// A runtime whose fake vendor models capture membership; `typed`: CUDA's typed edge read-back,
/// else HIP's plain one.
fn open_branching(typed: bool) -> (DriverRuntime, usize, usize, EventHandle, EventHandle) {
    CAPTURING.lock().unwrap().clear();
    let n = NEXT.fetch_add(2, SeqCst) & !1;
    NEXT.store(n, SeqCst);
    let edges = if typed {
        GetEdges::WithData(typed_edges)
    } else {
        fake().graph_get_edges
    };
    let sym = CoreSyms {
        set_device: set_counted,
        stream_begin_capture: begin_branch,
        stream_end_capture: end_branch,
        stream_get_capture_info: info_branch,
        stream_wait_event: wait_branch,
        graph_get_edges: edges,
        ..syms()
    };
    let mut rt = unsafe { DriverRuntime::new(sym, vec![], 0) }.unwrap();
    let (fork, join) = (rt.event_create(0).unwrap(), rt.event_create(0).unwrap());
    take();
    (rt, n, n + 1, fork, join)
}

/// **Each event goes back to the driver once**: one that its caller ended is not ended again when
/// its runtime ends, and one that nobody ended is.
#[test]
fn an_event_is_destroyed_once_whoever_ends_it() {
    static ENDED: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    unsafe extern "C" fn end(e: Handle) -> c_int {
        ENDED.lock().unwrap().push(e as usize);
        0
    }
    let _g = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let sym = CoreSyms {
        event_destroy: end,
        ..syms()
    };
    // SAFETY: the fake vendor's table; device 0.
    let mut rt = unsafe { DriverRuntime::new(sym, vec![], 0) }.unwrap();
    let (first, _second) = (rt.event_create(0).unwrap(), rt.event_create(0).unwrap());
    assert_eq!(status_of(rt.event_destroy(first)), 0);
    assert_eq!(ENDED.lock().unwrap().len(), 1);
    drop(rt);
    let ended = ENDED.lock().unwrap();
    assert!(ended.len() == 2 && ended[0] != ended[1], "{ended:?}");
    take();
}

/// **Another runtime's kernel on stream 1 of an open capture is refused before any vendor call**,
/// whether stream 1 joined the capture or not: the capture query that stream needs comes after the
/// kernel's check. Control: the runtime's own kernel is asked about, and launches once the stream
/// joined.
#[test]
fn a_foreign_kernel_on_a_capturing_side_stream_asks_the_vendor_nothing() {
    let _g = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut other, ..) = open_branching(true);
    let foreign = kernel(&mut other);
    let (mut rt, _, _, fork, _) = open_branching(true);
    let own = kernel(&mut rt);
    let a = KernelArgs::new();
    assert_eq!(status_of(rt.begin_capture()), 0);
    for joined in [false, true] {
        if joined {
            assert_eq!(
                (
                    status_of(rt.event_record(fork)),
                    status_of(rt.stream_wait_event(1, fork))
                ),
                (0, 0)
            );
        }
        let before = ASKED.load(SeqCst);
        assert_eq!(
            rt.launch_with_args_on(1, foreign, &a, None).err(),
            Some(VendorError::NOT_FOUND),
            "{joined}"
        );
        assert_eq!(
            ASKED.load(SeqCst),
            before,
            "joined {joined}: nothing asked of the vendor"
        );
        assert_eq!(
            rt.launch_with_args_on(1, own, &a, None).is_ok(),
            joined,
            "control: its own kernel"
        );
        assert!(ASKED.load(SeqCst) > before, "control: its own asks");
    }
    // Stream 1's launch is not joined back, so the end of the capture is refused and makes no
    // graph.
    assert_ne!(end_ok(&mut rt), 0);
}

/// **A fork and join inside a capture reach the vendor in order** (positive control): a record on
/// stream 0, a wait on stream 1 (which joins it to the capture), a launch on stream 1, a record on
/// stream 1, a wait on stream 0. After the capture the events recorded in it hold no record: a wait
/// on one is refused until it is recorded again.
#[test]
fn a_fork_and_join_inside_a_capture_reach_the_vendor() {
    let _g = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut rt, s0, s1, fork, join) = open_branching(true);
    let k = kernel(&mut rt);
    let a = KernelArgs::new();
    assert_eq!(status_of(rt.begin_capture()), 0);
    assert_eq!(
        status_of(rt.launch_with_args_on(1, k, &a, None)),
        ERR_INVALID_VALUE,
        "not joined"
    );
    assert_eq!(status_of(rt.event_record(fork)), 0);
    assert_eq!(status_of(rt.stream_wait_event(1, fork)), 0);
    assert_eq!(status_of(rt.launch_with_args_on(1, k, &a, None)), 0);
    assert_eq!(status_of(rt.event_record_on(1, join)), 0);
    assert_eq!(status_of(rt.stream_wait_event(0, join)), 0);
    let want = vec![
        ("record", s0),
        ("wait", s1),
        ("launch", s1),
        ("record", s1),
        ("wait", s0),
    ];
    assert_eq!(take(), want);
    assert_eq!(end_ok(&mut rt), 0);
    take();
    assert_eq!(
        status_of(rt.stream_wait_event(0, join)),
        ERR_INVALID_VALUE,
        "a captured record is no record"
    );
    assert_eq!(
        status_of(rt.launch_with_args_on(1, k, &a, None)),
        0,
        "eager stream 1"
    );
    assert!(take().iter().all(|(what, _)| *what != "wait"));
}

/// **Negative controls: a capture branches only on CUDA, only from an event recorded in it.** A
/// wait inside a capture on an event recorded before it is refused (it would tie the graph to
/// outside work); on HIP's untyped edge read-back even an event recorded in the capture is refused,
/// and stream 1 stays refused. No vendor wait or launch is made.
#[test]
fn a_capture_branches_only_from_its_own_events_and_never_on_hip() {
    let _g = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut rt, _, _, before, _) = open_branching(true);
    assert_eq!(status_of(rt.event_record(before)), 0);
    assert_eq!(status_of(rt.begin_capture()), 0);
    take();
    assert_eq!(
        status_of(rt.stream_wait_event(1, before)),
        ERR_INVALID_VALUE,
        "recorded before the capture"
    );
    assert_eq!(
        status_of(rt.stream_wait_event(STREAMS, before)),
        ERR_INVALID_VALUE,
        "no such stream"
    );
    assert!(take().is_empty(), "no vendor call");

    let (mut hip, _, _, fork, _) = open_branching(false);
    let k = kernel(&mut hip);
    assert_eq!(status_of(hip.begin_capture()), 0);
    assert_eq!(status_of(hip.event_record(fork)), 0);
    take();
    assert_eq!(
        status_of(hip.stream_wait_event(1, fork)),
        ERR_INVALID_VALUE,
        "HIP: no branch"
    );
    let a = KernelArgs::new();
    assert_eq!(
        status_of(hip.launch_with_args_on(1, k, &a, None)),
        ERR_INVALID_VALUE
    );
    assert_eq!(status_of(hip.event_record_on(1, fork)), ERR_INVALID_VALUE);
    assert!(take().is_empty(), "no vendor call");
}

/// **An unjoined stream 1 fails the end, and the capture is still ended** (negative control): after
/// a fork and a stream-1 launch with no join, and again after a wait on a record made before that
/// launch, `end_capture_with` is refused and the runtime is no longer capturing (both streams
/// idle), so a new capture can begin. A launch that fails is not counted: a capture in which a
/// stream-1 launch fails after the join still ends successfully.
#[test]
fn an_unjoined_end_is_refused_and_ends_the_capture() {
    let _g = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut rt, _, _, fork, join) = open_branching(true);
    let k = kernel(&mut rt);
    let a = KernelArgs::new();
    assert_eq!(status_of(rt.begin_capture()), 0);
    assert_eq!(status_of(rt.event_record(fork)), 0);
    assert_eq!(status_of(rt.stream_wait_event(1, fork)), 0);
    assert_eq!(status_of(rt.launch_with_args_on(1, k, &a, None)), 0);
    assert_eq!(
        end_ok(&mut rt),
        ERR_INVALID_VALUE,
        "stream 1's launch is not joined"
    );
    assert!(!rt.capturing(), "the refused end still ended the capture");

    assert_eq!(status_of(rt.begin_capture()), 0);
    assert_eq!(status_of(rt.event_record(fork)), 0);
    assert_eq!(status_of(rt.stream_wait_event(1, fork)), 0);
    assert_eq!(status_of(rt.event_record_on(1, join)), 0);
    assert_eq!(status_of(rt.launch_with_args_on(1, k, &a, None)), 0);
    assert_eq!(status_of(rt.stream_wait_event(0, join)), 0);
    assert_eq!(
        end_ok(&mut rt),
        ERR_INVALID_VALUE,
        "a wait on a record made before the launch joins nothing"
    );
    assert!(!rt.capturing());

    assert_eq!(status_of(rt.begin_capture()), 0);
    assert_eq!(status_of(rt.event_record(fork)), 0);
    assert_eq!(status_of(rt.stream_wait_event(1, fork)), 0);
    assert_eq!(status_of(rt.event_record_on(1, join)), 0);
    assert_eq!(status_of(rt.stream_wait_event(0, join)), 0);
    let none = rt.ids_at(99).0;
    assert_ne!(
        status_of(rt.launch_with_args_on(1, none, &a, None)),
        0,
        "no such kernel"
    );
    assert_eq!(
        end_ok(&mut rt),
        0,
        "a failed stream-1 launch is no captured operation"
    );
}

/// **A runtime dropped with stream 1 unjoined tears down cleanly**: the drop ends the capture, then
/// syncs and destroys both streams.
#[test]
fn a_drop_with_stream_one_unjoined_ends_the_capture_and_frees_both_streams() {
    let _g = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut rt, s0, s1, fork, _) = open_branching(true);
    let k = kernel(&mut rt);
    assert_eq!(status_of(rt.begin_capture()), 0);
    assert_eq!(status_of(rt.event_record(fork)), 0);
    assert_eq!(status_of(rt.stream_wait_event(1, fork)), 0);
    assert_eq!(
        status_of(rt.launch_with_args_on(1, k, &KernelArgs::new(), None)),
        0
    );
    take();
    drop(rt);
    assert!(
        CAPTURING.lock().unwrap().is_empty(),
        "the capture was ended"
    );
    let l = take();
    assert!(l.starts_with(&[("sync", s1), ("sync", s0)]), "{l:?}");
    assert!(l.ends_with(&[("destroy", s1), ("destroy", s0)]), "{l:?}");
}
