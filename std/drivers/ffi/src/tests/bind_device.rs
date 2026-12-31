//! Two runtimes driven from one host thread (`DriverRuntime::bind_device`), and the refusals of
//! another device's memory and of a null or empty allocation.
use coral_tcb::digest::sha256;
use super::*;
use std::cell::Cell;

thread_local! {
    /// The fake vendor's current device on this thread: `set_device` writes it (device 0 until
    /// then, as with the vendors).
    static CURRENT: Cell<c_int> = const { Cell::new(0) };
    /// Calls the fake refused because a handle they were given belongs to another device than the
    /// current one.
    static WRONG: Cell<usize> = const { Cell::new(0) };
    /// The next handle serial.
    static NEXT: Cell<usize> = const { Cell::new(1) };
    /// `set_device` calls that reached the fake vendor.
    static SETS: Cell<usize> = const { Cell::new(0) };
    /// Whether a capture is open.
    static OPEN: Cell<bool> = const { Cell::new(false) };
}

/// `hipErrorInvalidHandle`: what HIP returned on MI210 for a launch of another device's function.
const ERR_INVALID_HANDLE: c_int = 400;

/// A fresh handle owned by the current device: the device plus one in bits 16 and up, a serial
/// below.
fn mint() -> Handle {
    let n = NEXT.with(|c| c.replace(c.get() + 1));
    let dev = usize::try_from(CURRENT.with(Cell::get) + 1).unwrap_or(0);
    ((dev << 16) | n) as Handle
}
/// 0 when every handle belongs to the current device; otherwise the call is counted and refused
/// with 400.
fn on_current(hs: &[Handle]) -> c_int {
    let cur = usize::try_from(CURRENT.with(Cell::get) + 1).unwrap_or(0);
    if hs.iter().all(|&h| (h as usize) >> 16 == cur) {
        return 0;
    }
    WRONG.with(|w| w.set(w.get() + 1));
    ERR_INVALID_HANDLE
}

unsafe extern "C" fn set(d: c_int) -> c_int {
    SETS.with(|c| c.set(c.get() + 1));
    CURRENT.with(|c| c.set(d));
    0
}
unsafe extern "C" fn get_cur(d: *mut c_int) -> c_int {
    unsafe { *d = CURRENT.with(Cell::get) };
    0
}
unsafe extern "C" fn create(p: *mut Handle, _: c_uint) -> c_int {
    unsafe { *p = mint() };
    0
}
unsafe extern "C" fn load(p: *mut Handle, _: *const c_void) -> c_int {
    unsafe { *p = mint() };
    0
}
unsafe extern "C" fn malloc(p: *mut Handle, _: usize) -> c_int {
    unsafe { *p = mint() };
    0
}
unsafe extern "C" fn memset(p: Handle, _: c_int, _: usize, stream: Handle) -> c_int {
    on_current(&[p, stream])
}
unsafe extern "C" fn get(f: *mut Handle, m: Handle, _: *const c_char) -> c_int {
    let s = on_current(&[m]);
    if s == 0 {
        unsafe { *f = mint() };
    }
    s
}
unsafe extern "C" fn one(h: Handle) -> c_int {
    on_current(&[h])
}
unsafe extern "C" fn two(a: Handle, b: Handle) -> c_int {
    on_current(&[a, b])
}
unsafe extern "C" fn begin(s: Handle, _: c_int) -> c_int {
    OPEN.with(|o| o.set(true));
    on_current(&[s])
}
unsafe extern "C" fn end(s: Handle, g: *mut Handle) -> c_int {
    OPEN.with(|o| o.set(false));
    unsafe { *g = 0x6700 as Handle };
    on_current(&[s])
}
/// The capture status of stream `s` (refused for another device's stream); the open capture's graph
/// is 0x6700.
unsafe extern "C" fn info(
    s: Handle,
    st: *mut c_int,
    _: *mut u64,
    g: *mut Handle,
    _: *mut *const Handle,
    _: *mut usize,
) -> c_int {
    unsafe { (*st, *g) = (c_int::from(OPEN.with(Cell::get)), 0x6700 as Handle) };
    on_current(&[s])
}
/// The capture graph's nodes: one kernel node (0x300), which the capture's one launch attests,
/// since no stream names a last node.
unsafe extern "C" fn nodes(_: Handle, out: *mut Handle, n: *mut usize) -> c_int {
    unsafe {
        if !out.is_null() {
            *out = 0x300 as Handle;
        }
        *n = 1;
    }
    0
}
unsafe extern "C" fn launch(
    f: Handle,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    stream: Handle,
    _: *mut Handle,
    _: *mut Handle,
) -> c_int {
    on_current(&[f, stream])
}
unsafe extern "C" fn copy(
    _: Handle,
    _: *const c_void,
    _: usize,
    _: c_int,
    stream: Handle,
) -> c_int {
    on_current(&[stream])
}
unsafe extern "C" fn elapsed(_: *mut f32, a: Handle, b: Handle) -> c_int {
    on_current(&[a, b])
}

/// A fake vendor that, like HIP, refuses a call given a handle (stream, function, module, event,
/// graph executable, allocation) of a device other than the thread's current one with
/// `hipErrorInvalidHandle` (400), the error MI210 returned for rank 0's launch after a rank-1 call
/// on the same thread.
fn per_device_fake() -> CoreSyms {
    CoreSyms {
        set_device: set,
        get_device: get_cur,
        stream_create_with_flags: create,
        event_create_with_flags: create,
        module_load_data: load,
        module_get_function: get,
        malloc,
        memset_async: memset,
        launch_kernel: launch,
        stream_synchronize: one,
        stream_begin_capture: begin,
        stream_end_capture: end,
        stream_get_capture_info: info,
        graph_get_nodes: nodes,
        graph_launch: two,
        memcpy: copy,
        memcpy_batch: None,
        memcpy_3d: None,
        event_record: two,
        event_synchronize: one,
        event_elapsed_time: elapsed,
        event_destroy: one,
        free: one,
        module_unload: one,
        stream_destroy: one,
        graph_exec_destroy: one,
        func_get_param_info: Some(words_1),
        ..fake()
    }
}

/// Two runtimes (devices 0 and 1) used from one thread, each call made right after a call of the
/// other runtime: every launch path, stream sync, capture and graph launch, graph read-back, copy,
/// event record, wait and timing, buffer free and teardown reaches the vendor with its own device
/// current. Without a bind before each, the call runs on the device the other runtime left current
/// and the vendor refuses the handle (400), as on MI210.
#[test]
fn two_runtimes_on_one_thread_bind_before_every_call() {
    let code = PinnedBytes::check(b"ptx\0", &sha256(b"ptx\0")).unwrap();
    let mut rts =
        [0, 1].map(|d| unsafe { DriverRuntime::new(per_device_fake(), vec![], d) }.unwrap());
    let k: Vec<KernelHandle> = rts
        .iter()
        .map(|r| {
            r.register_pinned(&code, c"k", [1; 3], [1; 3], 0, false)
                .unwrap()
        })
        .collect();
    let bufs: Vec<DeviceBuffer> = rts.iter().map(|r| r.malloc(64).unwrap()).collect();
    let evs: Vec<EventHandle> = rts.iter_mut().map(|r| r.event_create(0).unwrap()).collect();
    let stop: Vec<EventHandle> = rts.iter_mut().map(|r| r.event_create(0).unwrap()).collect();
    let args = |i: usize| {
        let mut a = KernelArgs::new();
        a.push_device_ptr(&bufs[i]);
        a
    };
    type Op<'a> = (&'a str, &'a dyn Fn(&mut DriverRuntime, usize) -> u32);
    let ops: [Op<'_>; 9] = [
        ("launch_with_args", &|r, i| {
            status_of(r.launch_with_args(k[i], &args(i), None))
        }),
        ("launch_with_args_on", &|r, i| {
            status_of(r.launch_with_args_on(0, k[i], &args(i), None))
        }),
        ("stream_sync", &|r, _| status_of(r.stream_sync())),
        ("copy_raw", &|r, i| {
            let a = bufs[i].addr();
            status_of(r.copy_raw(0, RawAddr::Device(a), RawAddr::Device(a + 16), 8))
        }),
        ("event_record", &|r, i| status_of(r.event_record(evs[i]))),
        ("event_sync", &|r, i| status_of(r.event_sync(evs[i]))),
        ("event_elapsed", &|r, i| {
            status_of(
                r.event_record(stop[i])
                    .and_then(|()| r.event_elapsed(evs[i], stop[i])),
            )
        }),
        ("capture", &|r, i| {
            // Two captures: the first stays unlaunched (graph 0, read back below: a graph's first
            // launch releases its template), the second is launched.
            let mut s = 0;
            let mut last = Err(VendorError::INVALID_VALUE);
            for _ in 0..2 {
                s = s
                    .max(status_of(r.begin_capture()))
                    .max(status_of(r.launch_with_args(k[i], &args(i), None)));
                last = unsafe {
                    r.end_capture_with(|e, _| {
                        *e = mint();
                        0
                    })
                };
            }
            s.max(status_of(last.and_then(|x| r.graph_launch(x))))
        }),
        ("graph_edges", &|r, _| {
            status_of(r.graph_edges(r.ids_at(0).1))
        }),
    ];
    // Each call follows a call of the other runtime: 0, 1, 0, 1, then the next op starts on 0 right
    // after 1's last. Every refused call is collected, so a failure names each unbound entry point,
    // not only the first.
    let mut refused = Vec::new();
    for (name, op) in ops {
        for i in [0, 1, 0, 1] {
            let s = op(&mut rts[i], i);
            if s != 0 && !refused.contains(&(name, s)) {
                refused.push((name, s));
            }
        }
    }
    assert_eq!(
        refused,
        vec![],
        "(entry point, vendor status) refused for another device's handle"
    );
    let [rt0, rt1] = rts;
    let mut bufs = bufs;
    let (b1, b0) = (bufs.pop().unwrap(), bufs.pop().unwrap());
    // Frees and teardowns alternate devices too.
    drop((b0, rt1, b1, rt0));
    assert_eq!(
        WRONG.with(Cell::get),
        0,
        "every free and teardown call ran with its own device current"
    );
}

/// A bind reads the thread's current device first: calls of one runtime after its first bind reach
/// the vendor's `set_device` no more, and each switch to the other runtime's device reaches it
/// exactly once. Negative control: with a bind that always calls `set_device`, the count would grow
/// with the calls.
#[test]
fn set_device_reaches_the_vendor_only_when_the_current_device_changes() {
    let mut rts =
        [0, 1].map(|d| unsafe { DriverRuntime::new(per_device_fake(), vec![], d) }.unwrap());
    let evs: Vec<EventHandle> = rts.iter_mut().map(|r| r.event_create(0).unwrap()).collect();
    assert_eq!(status_of(rts[0].event_record(evs[0])), 0);
    let before = SETS.with(Cell::get);
    for _ in 0..10 {
        assert_eq!(status_of(rts[0].event_record(evs[0])), 0);
        assert_eq!(status_of(rts[0].stream_sync()), 0);
    }
    assert_eq!(
        SETS.with(Cell::get),
        before,
        "repeated calls of one runtime re-set its device"
    );
    for (n, i) in [1usize, 0, 1, 0].into_iter().enumerate() {
        assert_eq!(status_of(rts[i].event_record(evs[i])), 0);
        assert_eq!(status_of(rts[i].event_record(evs[i])), 0);
        assert_eq!(
            SETS.with(Cell::get),
            before + n + 1,
            "switch {n} to device {i}"
        );
    }
    assert_eq!(WRONG.with(Cell::get), 0);
}

/// A device made current by someone else (not through the runtime) is seen: the next call binds the
/// runtime's device again, so its handles never reach the vendor with another device current.
#[test]
fn a_device_made_current_elsewhere_is_rebound() {
    let mut rt = unsafe { DriverRuntime::new(per_device_fake(), vec![], 0) }.unwrap();
    let ev = rt.event_create(0).unwrap();
    assert_eq!(status_of(rt.event_record(ev)), 0);
    let before = SETS.with(Cell::get);
    CURRENT.with(|c| c.set(1));
    assert_eq!(
        status_of(rt.event_record(ev)),
        0,
        "the call ran with device 0 current"
    );
    assert_eq!(SETS.with(Cell::get), before + 1);
    assert_eq!(WRONG.with(Cell::get), 0);
}

/// **A driver call that comes first on a new thread finds the GPU's context, on device 0 too.** The
/// server opens a GPU on one thread and runs its session on another. There the vendor answers
/// "device 0" at once though no context is current, and refuses a driver call with 201
/// (`CUDA_ERROR_INVALID_CONTEXT`) until the thread has called `set_device`. Device 1 is the
/// positive control: that answer alone already makes its bind call `set_device`.
#[test]
fn a_driver_call_first_on_a_new_thread_finds_a_context() {
    /// A kernel launch as the driver takes it: refused on a thread that never called `set_device`.
    unsafe extern "C" fn in_context(
        f: Handle,
        gx: c_uint,
        gy: c_uint,
        gz: c_uint,
        bx: c_uint,
        by: c_uint,
        bz: c_uint,
        shared: c_uint,
        stream: Handle,
        params: *mut Handle,
        extra: *mut Handle,
    ) -> c_int {
        if SETS.with(Cell::get) == 0 {
            return 201;
        }
        unsafe { launch(f, gx, gy, gz, bx, by, bz, shared, stream, params, extra) }
    }
    let code = PinnedBytes::check(b"ptx\0", &sha256(b"ptx\0")).unwrap();
    for device in [0, 1] {
        let syms = CoreSyms {
            launch_kernel: in_context,
            ..per_device_fake()
        };
        let mut rt = unsafe { DriverRuntime::new(syms, vec![], device) }.unwrap();
        let k = rt
            .register_pinned(&code, c"k", [1; 3], [1; 3], 0, false)
            .unwrap();
        let buf = rt.malloc(64).unwrap();
        let session = std::thread::spawn(move || {
            let mut args = KernelArgs::new();
            args.push_device_ptr(&buf);
            let two = [(); 2].map(|()| status_of(rt.launch_with_args(k, &args, None)));
            (two, SETS.with(Cell::get))
        });
        assert_eq!(
            session.join().unwrap(),
            ([0, 0], 1),
            "device {device}: both launches taken after one `set_device`"
        );
    }
}

/// Negative controls: a device allocation of zero bytes is refused before the vendor call, and one
/// the vendor reports as a success without writing a pointer is refused (no null buffer is kept, so
/// none is freed). Positive control: a written pointer comes back as the buffer.
#[test]
fn malloc_refuses_zero_bytes_and_a_null_pointer() {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn none(_: *mut Handle, _: usize) -> c_int {
        CALLS.fetch_add(1, SeqCst);
        0
    }
    unsafe extern "C" fn some(p: *mut Handle, _: usize) -> c_int {
        CALLS.fetch_add(1, SeqCst);
        unsafe { *p = 0x4000 as Handle };
        0
    }
    let rt = unsafe {
        DriverRuntime::new(
            CoreSyms {
                malloc: some,
                ..fake()
            },
            vec![],
            0,
        )
    }
    .unwrap();
    assert_eq!(status_of(rt.malloc(0)), ERR_INVALID_VALUE, "zero bytes");
    assert_eq!(
        CALLS.load(SeqCst),
        0,
        "a zero-byte allocation never reaches the vendor"
    );
    assert_eq!(rt.malloc(64).map(|b| b.addr()), Ok(0x4000));
    let rt = unsafe {
        DriverRuntime::new(
            CoreSyms {
                malloc: none,
                ..fake()
            },
            vec![],
            0,
        )
    }
    .unwrap();
    assert_eq!(
        status_of(rt.malloc(64)),
        ERR_INVALID_VALUE,
        "success with no pointer"
    );
    assert_eq!(CALLS.load(SeqCst), 2);
}
