use super::*;
use coral_tcb::digest::sha256;
use std::ffi::c_uint;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::Mutex;
pub(crate) use self::pushes::Pushes;

/// Fakes, local to the calling test, of a capture whose graph has one kernel node (0x300) and whose
/// streams name no last node: the capture's first launch finds a node in the graph that no call
/// before it added, and attests it.
macro_rules! capture_one_node {
    ($syms:ident) => {{
        static OPEN: AtomicBool = AtomicBool::new(false);
        unsafe extern "C" fn begin(_: Handle, _: c_int) -> c_int {
            OPEN.store(true, SeqCst);
            0
        }
        unsafe extern "C" fn end(_: Handle, g: *mut Handle) -> c_int {
            OPEN.store(false, SeqCst);
            unsafe { *g = 0x77 as Handle };
            0
        }
        unsafe extern "C" fn info(
            _: Handle,
            st: *mut c_int,
            _: *mut u64,
            g: *mut Handle,
            _: *mut *const Handle,
            _: *mut usize,
        ) -> c_int {
            unsafe { (*st, *g) = (c_int::from(OPEN.load(SeqCst)), 0x77 as Handle) };
            0
        }
        unsafe extern "C" fn nodes(_: Handle, out: *mut Handle, n: *mut usize) -> c_int {
            unsafe {
                if !out.is_null() {
                    *out = 0x300 as Handle;
                }
                *n = 1;
            }
            0
        }
        (
            $syms.stream_begin_capture,
            $syms.stream_end_capture,
            $syms.stream_get_capture_info,
            $syms.graph_get_nodes,
        ) = (begin, end, info, nodes);
    }};
}

#[test]
fn kernel_args_pack_values_in_low_bytes() {
    let mut a = KernelArgs::new();
    a.push_u64(7)
        .push_i32(-1)
        .push_f32(1.5)
        .push_i64(-2)
        .push_null();
    assert_eq!((a.len(), a.masks().0), (5, 0));
    assert_eq!(
        a.sizes(),
        &[8, 4, 4, 8, 8],
        "8 bytes for u64, i64 and the null, 4 for the i32 and the f32"
    );
    let mut want = vec![7, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff];
    want.extend_from_slice(&1.5f32.to_le_bytes());
    want.extend_from_slice(&(-2i64).to_le_bytes());
    want.extend_from_slice(&[0; 8]);
    assert_eq!(a.param_bytes(), want, "each slot's low bytes at its size");
    let f = u64::from(1.5f32.to_bits());
    assert_eq!(a.words(), [7, 0xffff_ffff, f, u64::MAX - 1, 0]);
    let t = a.pointer_table();
    assert!(t[..5].iter().all(|p| !p.is_null()) && t[5..].iter().all(|p| p.is_null()));
    assert_eq!(unsafe { *(t[0] as *const u64) }, 7);
}

/// A pointer and an 8-byte number take 8 bytes, and a pointer's place is noted.
#[test]
fn pointers_and_wide_numbers_take_8_bytes() {
    let mut m = KernelArgs::new();
    m.push_device_addr(8).push_i32(3).push_u64(9);
    assert_eq!(
        (m.masks().0, m.sizes()),
        (1, &[8, 4, 8][..]),
        "pointers and 8-byte scalars are 8 bytes"
    );
}

/// A 39-argument launch (vLLM's Mamba-2 `_selective_scan_update_kernel`: 37 arguments plus Triton's
/// two scratch pointers) fits, with pointer slots past 32 recorded and in its table.
#[test]
fn kernel_args_hold_a_39_argument_launch() {
    let mut a = KernelArgs::new();
    for i in 0..37 {
        if i == 36 {
            a.push_device_addr(0x2000);
        } else {
            a.push_i32(i);
        }
    }
    a.push_null().push_null();
    assert_eq!(a.len(), 39);
    let (ptrs, wide) = a.masks();
    assert_eq!(ptrs, 1 << 36);
    assert_eq!(wide, (1 << 36) | (1 << 37) | (1 << 38));
    assert_eq!(unsafe { *a.pointer_table()[36].cast::<u64>() }, 0x2000);
}

static FREED: Mutex<Vec<usize>> = Mutex::new(Vec::new());
unsafe extern "C" fn rec_free(p: Handle) -> c_int {
    FREED.lock().unwrap().push(p as usize);
    0
}
fn freed(p: usize) -> usize {
    FREED.lock().unwrap().iter().filter(|&&f| f == p).count()
}
fn buf(p: usize, rt: &DriverRuntime) -> DeviceBuffer {
    unsafe { DeviceBuffer::from_raw(rt, p as Handle, 8) }
}
/// Copies the second half of the [`buf`] at `p` over its first.
fn half_onto_itself(rt: &mut DriverRuntime, p: u64) -> Result<(), VendorError> {
    rt.copy_raw(0, RawAddr::Device(p), RawAddr::Device(p + 4), 4)
}
/// What the read-back of graph `exec` says of its first node, whose parameters `read` gives.
fn first_node(
    rt: &mut DriverRuntime,
    exec: GraphHandle,
    read: impl Fn(&()) -> (*mut Handle, Handle, [u32; 3], [u32; 3], u32),
) -> Result<NodeInfo, VendorError> {
    let nodes = unsafe { rt.graph_nodes(exec, (), read) }?;
    nodes.first().copied().ok_or(VendorError::NOT_FOUND)
}
fn end_ok(rt: &mut DriverRuntime) -> u32 {
    status_of(unsafe {
        rt.end_capture_with(|e, _| {
            *e = 1 as Handle;
            0
        })
    })
}
/// A call's result as a status code: 0 for `Ok`, the vendor code otherwise.
fn status_of<T>(r: Result<T, VendorError>) -> u32 {
    r.map_or_else(VendorError::code, |_| 0)
}

/// **A dropped device buffer is freed once, and never while its runtime is open**: before any
/// capture, inside one, made before, in or after one, and after a capture that failed to begin.
/// Teardown frees the queue; a buffer that outlives its runtime is freed at once. Negative control:
/// freed at the drop (mutant `M-ffi-common-free-while-open`), as HIP's free waits for the device, a
/// drop behind half a collective would never return.
#[test]
fn device_buffers_are_freed_once_at_teardown_or_after_it() {
    static BEGINS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn second_fails(_: Handle, _: c_int) -> c_int {
        c_int::from(BEGINS.fetch_add(1, SeqCst) == 1) * 900
    }
    let mut syms = fake();
    (syms.free, syms.stream_begin_capture) = (rec_free, second_fails);
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    drop(buf(0x7000, &rt));
    let (early, kept) = (buf(0x7100, &rt), buf(0x7200, &rt));
    assert_eq!(status_of(rt.begin_capture()), 0);
    let inside = buf(0x7400, &rt);
    drop(buf(0x7500, &rt));
    assert_eq!(end_ok(&mut rt), 0);
    drop((early, inside, buf(0x7300, &rt)));
    let after = buf(0x7600, &rt);
    assert_eq!(status_of(rt.begin_capture()), 900);
    drop(after);
    let dropped = [0x7000, 0x7100, 0x7300, 0x7400, 0x7500, 0x7600];
    assert_eq!(
        dropped.map(freed),
        [0; 6],
        "a drop freed while the runtime was open"
    );
    drop(rt);
    assert_eq!((dropped.map(freed), freed(0x7200)), ([1; 6], 0));
    drop(kept);
    assert_eq!(freed(0x7200), 1);
}

/// Negative control: a nested `begin_capture` is refused before any vendor call and leaves the open
/// capture as it was: copies stay refused, and a buffer allocated inside it is still queued after
/// it ends.
#[test]
fn nested_begin_capture_fails_closed() {
    static BEGINS: Mutex<u32> = Mutex::new(0);
    unsafe extern "C" fn counted(_: Handle, _: c_int) -> c_int {
        *BEGINS.lock().unwrap() += 1;
        0
    }
    let mut syms = fake();
    (syms.free, syms.stream_begin_capture) = (rec_free, counted);
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    assert_eq!(status_of(rt.begin_capture()), 0);
    assert_eq!(
        (status_of(rt.begin_capture()), *BEGINS.lock().unwrap()),
        (ERR_INVALID_VALUE, 1)
    );
    let inside = buf(0xc100, &rt);
    assert_eq!(
        status_of(half_onto_itself(&mut rt, 0xc100)),
        ERR_INVALID_VALUE
    );
    assert_eq!(end_ok(&mut rt), 0);
    assert_eq!(status_of(half_onto_itself(&mut rt, 0xc100)), 0);
    drop(inside);
    assert_eq!(freed(0xc100), 0);
}

/// Negative control: an end call that leaves the stream capturing (made from another thread) does
/// not mark the capture closed, so copies stay refused and drops stay queued, and a teardown there
/// frees nothing.
#[test]
fn end_that_leaves_the_stream_capturing_keeps_the_capture_open() {
    unsafe extern "C" fn active(
        _: Handle,
        st: *mut c_int,
        _: *mut u64,
        _: *mut Handle,
        _: *mut *const Handle,
        _: *mut usize,
    ) -> c_int {
        unsafe { *st = 1 };
        0
    }
    let mut syms = fake();
    (syms.free, syms.stream_get_capture_info) = (rec_free, active);
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    assert_eq!(status_of(rt.begin_capture()), 0);
    let _ = end_ok(&mut rt);
    // The capture is still open: pinned memory is refused too.
    assert_eq!(
        rt.host_alloc_mapped(4).err(),
        Some(VendorError::INVALID_VALUE)
    );
    let b = buf(0xd100, &rt);
    assert_eq!(
        status_of(half_onto_itself(&mut rt, 0xd100)),
        ERR_INVALID_VALUE
    );
    drop(b);
    let late = buf(0xd200, &rt);
    assert_eq!(freed(0xd100), 0);
    // Nor can teardown end it: it syncs and destroys nothing, and leaks what was dropped before it
    // and after it.
    drop(rt);
    drop(late);
    assert_eq!(
        (freed(0xd100), freed(0xd200)),
        (0, 0),
        "freed though a stream still captures"
    );
}

/// A failed end that leaves the stream capturing (wrong thread) keeps the nodes attested so far for
/// the end call that does close the capture.
#[test]
fn failed_end_keeps_attested_nodes() {
    static ACTIVE: AtomicUsize = AtomicUsize::new(0);
    static NODES: AtomicUsize = AtomicUsize::new(0);
    static ENDS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn begin(_: Handle, _: c_int) -> c_int {
        ACTIVE.store(1, SeqCst);
        0
    }
    unsafe extern "C" fn end(_: Handle, g: *mut Handle) -> c_int {
        if ENDS.fetch_add(1, SeqCst) == 0 {
            return 906;
        }
        ACTIVE.store(0, SeqCst);
        unsafe { *g = 0x77 as Handle };
        0
    }
    unsafe extern "C" fn info(
        _: Handle,
        st: *mut c_int,
        _: *mut u64,
        g: *mut Handle,
        _: *mut *const Handle,
        _: *mut usize,
    ) -> c_int {
        unsafe { (*st, *g) = (c_int::from(ACTIVE.load(SeqCst) == 1), 0x77 as Handle) };
        0
    }
    unsafe extern "C" fn nodes(_: Handle, out: *mut Handle, n: *mut usize) -> c_int {
        let k = NODES.load(SeqCst);
        unsafe {
            if !out.is_null() {
                for i in 0..k {
                    *out.add(i) = (0x100 + i) as Handle;
                }
            }
            *n = k;
        }
        0
    }
    let mut syms = fake();
    (syms.stream_begin_capture, syms.stream_end_capture) = (begin, end);
    (syms.stream_get_capture_info, syms.graph_get_nodes) = (info, nodes);
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    assert_eq!(status_of(rt.begin_capture()), 0);
    let s = status_of(unsafe {
        rt.run_lib_call(|| {
            NODES.store(1, SeqCst);
            Ok(())
        })
    });
    assert_eq!((s, rt.pending_call_len()), (0, 1));
    assert_eq!((end_ok(&mut rt), rt.pending_call_len()), (906, 1));
    assert_eq!((end_ok(&mut rt), rt.pending_call_len()), (0, 0));
}

/// Inside a capture every recording call takes the next call ordinal, from 0 at the capture's
/// begin, and its nodes are attested with it; a call that failed adds no node and takes no ordinal,
/// and a new capture starts again at 0. Negative control: the failed call between the two good ones
/// leaves the ordinals 0, 1 (no gap).
#[test]
fn recording_calls_take_consecutive_ordinals() {
    static NODES: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn info(
        _: Handle,
        st: *mut c_int,
        _: *mut u64,
        g: *mut Handle,
        _: *mut *const Handle,
        _: *mut usize,
    ) -> c_int {
        unsafe { (*st, *g) = (1, 0x77 as Handle) };
        0
    }
    unsafe extern "C" fn nodes(_: Handle, out: *mut Handle, n: *mut usize) -> c_int {
        let k = NODES.load(SeqCst);
        unsafe {
            if !out.is_null() {
                for i in 0..k {
                    *out.add(i) = (0x100 + i) as Handle;
                }
            }
            *n = k;
        }
        0
    }
    let mut syms = fake();
    (syms.stream_get_capture_info, syms.graph_get_nodes) = (info, nodes);
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    assert_eq!(status_of(rt.begin_capture()), 0);
    let add = || {
        NODES.fetch_add(1, SeqCst);
        Ok(())
    };
    assert_eq!(status_of(unsafe { rt.run_lib_call(add) }), 0);
    assert_eq!(
        status_of(unsafe { rt.run_lib_call(|| Err(VendorError::INVALID_VALUE)) }),
        ERR_INVALID_VALUE
    );
    assert_eq!(status_of(unsafe { rt.run_lib_call(add) }), 0);
    assert_eq!(
        rt.pending_calls_sorted(),
        vec![(0x100, (false, 0)), (0x101, (false, 1))]
    );
}

/// **A recording call that adds no graph node is refused and poisons its capture** (a replay would
/// skip it). Negative controls: inside a capture, a library call and a kernel launch that each take
/// effect but add no node are refused; the capture's end is then refused and makes no graph.
/// Control: the next capture, whose call adds a node, ends.
#[test]
fn a_recording_call_that_adds_no_node_poisons_the_capture() {
    static OPEN: AtomicBool = AtomicBool::new(false);
    static NODES: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn begin(_: Handle, _: c_int) -> c_int {
        OPEN.store(true, SeqCst);
        0
    }
    unsafe extern "C" fn end(_: Handle, g: *mut Handle) -> c_int {
        OPEN.store(false, SeqCst);
        unsafe { *g = 0x77 as Handle };
        0
    }
    unsafe extern "C" fn info(
        _: Handle,
        st: *mut c_int,
        _: *mut u64,
        g: *mut Handle,
        _: *mut *const Handle,
        _: *mut usize,
    ) -> c_int {
        unsafe { (*st, *g) = (c_int::from(OPEN.load(SeqCst)), 0x77 as Handle) };
        0
    }
    unsafe extern "C" fn nodes(_: Handle, out: *mut Handle, n: *mut usize) -> c_int {
        let k = NODES.load(SeqCst);
        unsafe {
            if !out.is_null() {
                for i in 0..k {
                    *out.add(i) = (0x100 + i) as Handle;
                }
            }
            *n = k;
        }
        0
    }
    let mut syms = fake();
    (
        syms.stream_begin_capture,
        syms.stream_end_capture,
        syms.stream_get_capture_info,
    ) = (begin, end, info);
    syms.graph_get_nodes = nodes;
    syms.func_get_param_info = Some(words_1);
    let ok = PinnedBytes::check(b"ptx\0", &sha256(b"ptx\0")).unwrap();
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let k = rt
        .register_pinned(&ok, c"k", [1; 3], [1; 3], 0, false)
        .unwrap();
    let mut a = KernelArgs::new();
    a.push_u64(7);
    let end_it = |rt: &mut DriverRuntime| unsafe {
        rt.end_capture_with(|e, _| {
            *e = 1 as Handle;
            0
        })
    };
    assert_eq!(status_of(rt.begin_capture()), 0);
    assert_eq!(
        status_of(unsafe { rt.run_lib_call(|| Ok(())) }),
        ERR_INVALID_VALUE,
        "a library call adding no node"
    );
    assert_eq!(
        status_of(rt.launch_with_args(k, &a, None)),
        ERR_INVALID_VALUE,
        "a launch adding no node"
    );
    assert_eq!(
        status_of(end_it(&mut rt)),
        ERR_INVALID_VALUE,
        "the poisoned capture makes no graph"
    );
    assert_eq!(status_of(rt.begin_capture()), 0);
    let add = || {
        NODES.fetch_add(1, SeqCst);
        Ok(())
    };
    assert_eq!(status_of(unsafe { rt.run_lib_call(add) }), 0);
    assert_eq!(status_of(end_it(&mut rt)), 0, "a new capture starts clean");
}

/// Negative control: an unrecorded library call is refused while a capture is open (its graph nodes
/// would be recorded nowhere), before the call runs; outside a capture it runs.
#[test]
fn an_unrecorded_library_call_is_refused_under_capture() {
    static RAN: AtomicUsize = AtomicUsize::new(0);
    let f = || {
        RAN.fetch_add(1, SeqCst);
        Ok(())
    };
    let mut rt = unsafe { DriverRuntime::new(fake(), vec![], 0) }.unwrap();
    assert_eq!(status_of(unsafe { rt.run_unrecorded_lib_call(f) }), 0);
    assert_eq!(RAN.load(SeqCst), 1);
    assert_eq!(status_of(rt.begin_capture()), 0);
    assert_eq!(
        status_of(unsafe { rt.run_unrecorded_lib_call(f) }),
        ERR_INVALID_VALUE
    );
    assert_eq!(RAN.load(SeqCst), 1, "the refused call never ran");
}

/// Negative control: when the runtime's device cannot be made current at teardown, no teardown call
/// runs (no sync, graph, module, stream or free call can act on another device); the runtime's
/// resources are leaked instead.
#[test]
fn teardown_with_failed_bind_makes_no_calls() {
    static FAIL_BIND: AtomicBool = AtomicBool::new(false);
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn set(_: c_int) -> c_int {
        c_int::from(FAIL_BIND.load(SeqCst))
    }
    unsafe extern "C" fn counted(_: Handle) -> c_int {
        CALLS.fetch_add(1, SeqCst);
        0
    }
    let mut syms = fake();
    syms.set_device = set;
    (
        syms.stream_synchronize,
        syms.graph_exec_destroy,
        syms.graph_destroy,
    ) = (counted, counted, counted);
    (
        syms.module_unload,
        syms.stream_destroy,
        syms.free,
        syms.event_destroy,
    ) = (counted, counted, counted, counted);
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let code = PinnedBytes::check(b"ptx\0", &sha256(b"ptx\0")).unwrap();
    assert!(rt
        .register_pinned(&code, c"k", [1; 3], [1; 3], 0, false)
        .is_ok());
    assert_eq!((status_of(rt.begin_capture()), end_ok(&mut rt)), (0, 0));
    assert!(rt.event_create(0).is_ok());
    CALLS.store(0, SeqCst);
    FAIL_BIND.store(true, SeqCst);
    drop(rt);
    assert_eq!(
        CALLS.load(SeqCst),
        0,
        "a failed bind must skip every device-scoped teardown call"
    );
}

/// **A negative device ordinal is refused** before any vendor call (the fake `set_device` would
/// accept it), so a runtime's device always converts to the unsigned rank the stream layer reports.
#[test]
fn negative_device_ordinal_is_refused() {
    static SETS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn set(_: c_int) -> c_int {
        SETS.fetch_add(1, SeqCst);
        0
    }
    let refused = unsafe {
        DriverRuntime::new(
            CoreSyms {
                set_device: set,
                ..fake()
            },
            vec![],
            -1,
        )
    };
    assert!(matches!(refused, Err(FfiErr::StreamCreateFailed(c)) if c == ERR_INVALID_VALUE));
    assert_eq!(
        SETS.load(SeqCst),
        0,
        "refused before the vendor sees the ordinal"
    );
    assert!(unsafe {
        DriverRuntime::new(
            CoreSyms {
                set_device: set,
                ..fake()
            },
            vec![],
            0,
        )
    }
    .is_ok());
}

/// Teardown waits for both streams before it destroys graphs, unloads modules, destroys the streams
/// and frees the queue.
#[test]
fn teardown_synchronizes_first() {
    static ORDER: Mutex<Vec<&str>> = Mutex::new(Vec::new());
    unsafe extern "C" fn sync(_: Handle) -> c_int {
        ORDER.lock().unwrap().push("sync");
        0
    }
    unsafe extern "C" fn exec_destroy(_: Handle) -> c_int {
        ORDER.lock().unwrap().push("exec_destroy");
        0
    }
    unsafe extern "C" fn unload(_: Handle) -> c_int {
        ORDER.lock().unwrap().push("unload");
        0
    }
    unsafe extern "C" fn destroy(_: Handle) -> c_int {
        ORDER.lock().unwrap().push("stream_destroy");
        0
    }
    unsafe extern "C" fn free(_: Handle) -> c_int {
        ORDER.lock().unwrap().push("free");
        0
    }
    let mut syms = fake();
    (
        syms.stream_synchronize,
        syms.graph_exec_destroy,
        syms.module_unload,
    ) = (sync, exec_destroy, unload);
    (syms.stream_destroy, syms.free) = (destroy, free);
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let code = PinnedBytes::check(b"ptx\0", &sha256(b"ptx\0")).unwrap();
    assert!(rt
        .register_pinned(&code, c"k", [1; 3], [1; 3], 0, false)
        .is_ok());
    let held = buf(0xe100, &rt);
    assert_eq!((status_of(rt.begin_capture()), end_ok(&mut rt)), (0, 0));
    drop(held);
    drop(rt);
    // Both streams: synced first, destroyed last.
    assert_eq!(
        *ORDER.lock().unwrap(),
        [
            "sync",
            "sync",
            "exec_destroy",
            "unload",
            "stream_destroy",
            "stream_destroy",
            "free"
        ]
    );
}

/// **A failed stream wait skips teardown**: when `stream_synchronize` fails, work may still be
/// running, so teardown destroys no graph, unloads no module, destroys no stream and frees no
/// buffer, neither the queued one nor one dropped after the runtime (negative control:
/// `teardown_synchronizes_first`, where the waits succeed).
#[test]
fn teardown_with_failed_sync_frees_nothing() {
    static CALLS: Mutex<Vec<&str>> = Mutex::new(Vec::new());
    unsafe extern "C" fn sync(_: Handle) -> c_int {
        CALLS.lock().unwrap().push("sync");
        700
    }
    unsafe extern "C" fn counted(_: Handle) -> c_int {
        CALLS.lock().unwrap().push("teardown");
        0
    }
    let mut syms = fake();
    (
        syms.stream_synchronize,
        syms.graph_exec_destroy,
        syms.graph_destroy,
    ) = (sync, counted, counted);
    (
        syms.module_unload,
        syms.stream_destroy,
        syms.free,
        syms.event_destroy,
    ) = (counted, counted, counted, counted);
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let code = PinnedBytes::check(b"ptx\0", &sha256(b"ptx\0")).unwrap();
    assert!(rt
        .register_pinned(&code, c"k", [1; 3], [1; 3], 0, false)
        .is_ok());
    let queued = buf(0xe100, &rt);
    let later = buf(0xe200, &rt);
    assert_eq!((status_of(rt.begin_capture()), end_ok(&mut rt)), (0, 0));
    drop(queued);
    let how = rt.teardown();
    drop(rt);
    drop(later);
    assert_eq!(
        *CALLS.lock().unwrap(),
        ["sync", "sync"],
        "both waits tried, then nothing torn down or freed"
    );
    assert_eq!(
        how.came_to_rest().map_err(|e| e.code()),
        Err(700),
        "and whoever asked is told"
    );
}

/// **A runtime given up waits for nothing and frees nothing**: after `abandon`, neither the
/// runtime's drop nor a buffer dropped before or after it makes a vendor call (control:
/// `teardown_synchronizes_first`, without `abandon`).
#[test]
fn an_abandoned_runtime_makes_no_vendor_call_when_dropped() {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn counted(_: Handle) -> c_int {
        CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        0
    }
    let mut syms = fake();
    (
        syms.stream_synchronize,
        syms.graph_exec_destroy,
        syms.graph_destroy,
    ) = (counted, counted, counted);
    (
        syms.module_unload,
        syms.stream_destroy,
        syms.free,
        syms.event_destroy,
    ) = (counted, counted, counted, counted);
    syms.host_free = counted;
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let (before, after) = (buf(0xe100, &rt), buf(0xe200, &rt));
    rt.abandon();
    drop(before);
    let how = rt.teardown();
    drop(rt);
    drop(after);
    assert_eq!(CALLS.load(std::sync::atomic::Ordering::SeqCst), 0);
    assert!(
        how.came_to_rest().is_err(),
        "a runtime given up came to rest by nobody's word"
    );
}

/// **A failed bind skips teardown and leaks later drops**: when the runtime's device cannot be made
/// current at drop, its streams were never synced and its graphs never destroyed, so a buffer
/// dropped afterwards is leaked even once a bind succeeds again (negative control: without
/// `abandon` on this path the later drop frees, as after a teardown that ran).
#[test]
fn teardown_with_failed_bind_frees_nothing_later() {
    std::thread_local! {
        static SET_FAILS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    static FREES: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn set(_: c_int) -> c_int {
        if SET_FAILS.with(std::cell::Cell::get) {
            101
        } else {
            0
        }
    }
    unsafe extern "C" fn free(_: Handle) -> c_int {
        FREES.fetch_add(1, SeqCst);
        0
    }
    let mut syms = fake();
    (syms.set_device, syms.free) = (set, free);
    let rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let later = buf(0xe300, &rt);
    SET_FAILS.with(|f| f.set(true));
    drop(rt);
    // The device binds again (a transient failure): the later drop must still not free.
    SET_FAILS.with(|f| f.set(false));
    drop(later);
    assert_eq!(
        FREES.load(SeqCst),
        0,
        "a buffer dropped after a teardown that never synced was freed"
    );
}

/// A runtime dropped with its capture open (a panic between begin and end) ends the capture,
/// destroys its graph, then frees the queue.
#[test]
fn drop_ends_an_open_capture() {
    static ENDED: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    unsafe extern "C" fn end(_: Handle, g: *mut Handle) -> c_int {
        unsafe { *g = 0x9900 as Handle };
        ENDED.lock().unwrap().push(1);
        0
    }
    unsafe extern "C" fn destroy(g: Handle) -> c_int {
        ENDED.lock().unwrap().push(g as usize);
        0
    }
    let mut syms = fake();
    (syms.free, syms.stream_end_capture, syms.graph_destroy) = (rec_free, end, destroy);
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let before = buf(0x9100, &rt);
    assert_eq!(status_of(rt.begin_capture()), 0);
    drop(before);
    assert_eq!(freed(0x9100), 0);
    drop(rt);
    assert_eq!(
        (ENDED.lock().unwrap().clone(), freed(0x9100)),
        (vec![1, 0x9900], 1)
    );
}

/// The `<dlfcn.h>` flags `LoadedLibrary::open` passes on Linux (glibc and musl).
#[cfg(target_os = "linux")]
#[test]
fn dlopen_flags_linux() {
    assert_eq!((dl::RTLD_NOW, dl::RTLD_LOCAL), (2, 0))
}

/// The fake vendor's parameter query: a kernel of no parameters (index 0 is already past the last).
/// Every kernel a test registers reports its sizes, as every deployed kernel does; a test with
/// parameters overrides it.
unsafe extern "C" fn no_params(_: Handle, _: usize, _: *mut usize, _: *mut usize) -> c_int {
    1
}
/// A fake parameter query: `n` 8-byte parameters.
unsafe fn words(n: usize, i: usize, off: *mut usize, size: *mut usize) -> c_int {
    if i >= n {
        return 1;
    }
    // SAFETY: two writable `size_t` outputs.
    unsafe { (*off, *size) = (8 * i, 8) };
    0
}
/// The fake parameter query of a kernel of one word.
pub(crate) unsafe extern "C" fn words_1(
    _: Handle,
    i: usize,
    off: *mut usize,
    size: *mut usize,
) -> c_int {
    unsafe { words(1, i, off, size) }
}
/// The fake parameter query of a kernel of four words.
pub(crate) unsafe extern "C" fn words_4(
    _: Handle,
    i: usize,
    off: *mut usize,
    size: *mut usize,
) -> c_int {
    unsafe { words(4, i, off, size) }
}
unsafe extern "C" fn h(_: Handle) -> c_int {
    0
}
unsafe extern "C" fn hh(_: Handle, _: Handle) -> c_int {
    0
}
unsafe extern "C" fn create(p: *mut Handle, _: c_uint) -> c_int {
    unsafe { *p = 8 as Handle };
    0
}
unsafe extern "C" fn load(p: *mut Handle, _: *const c_void) -> c_int {
    unsafe { *p = 8 as Handle };
    0
}
unsafe extern "C" fn set(_: c_int) -> c_int {
    0
}
unsafe extern "C" fn func_set_attribute(_: Handle, _: c_int, _: c_int) -> c_int {
    0
}
unsafe extern "C" fn launch(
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
    0
}
/// A device reporting no attribute set (a discrete GPU without host mapping).
unsafe extern "C" fn attr_none(v: *mut c_int, _: c_int, _: c_int) -> c_int {
    unsafe { *v = 0 };
    0
}
/// A device reporting can-map (19) and pageable access (88), not integrated (18).
unsafe extern "C" fn attr_coherent(v: *mut c_int, code: c_int, _: c_int) -> c_int {
    unsafe { *v = c_int::from(code == 19 || code == 88) };
    0
}
/// A device whose attribute reads fail.
unsafe extern "C" fn attr_fails(_: *mut c_int, _: c_int, _: c_int) -> c_int {
    1
}

/// The claim of a fake GPU, for a free state made without a runtime.
pub(crate) fn fake_claim() -> crate::gpu_claim::GpuClaim {
    // SAFETY: the fake writes at most the length it is given.
    unsafe { crate::gpu_claim::GpuClaim::take(fake().pci_bus_id, 0) }.unwrap()
}

/// A fake vendor whose entry points succeed without side effects: creates write a non-null handle,
/// a capture query reports no capture. A test that records calls overrides an entry point with its
/// own function-local statics.
pub(crate) fn fake() -> CoreSyms {
    unsafe extern "C" fn ty(_: Handle, _: *mut c_int) -> c_int {
        0
    }
    unsafe extern "C" fn nodes(_: Handle, _: *mut Handle, _: *mut usize) -> c_int {
        0
    }
    unsafe extern "C" fn copy(_: Handle, _: *const c_void, _: usize, _: c_int, _: Handle) -> c_int {
        0
    }
    unsafe extern "C" fn no_edges(
        _: Handle,
        _: *mut Handle,
        _: *mut Handle,
        n: *mut usize,
    ) -> c_int {
        unsafe { *n = 0 };
        0
    }
    unsafe extern "C" fn elapsed(_: *mut f32, _: Handle, _: Handle) -> c_int {
        0
    }
    unsafe extern "C" fn get(_: *mut Handle, _: Handle, _: *const c_char) -> c_int {
        0
    }
    unsafe extern "C" fn begin(_: Handle, _: c_int) -> c_int {
        0
    }
    unsafe extern "C" fn end(_: Handle, g: *mut Handle) -> c_int {
        unsafe { *g = 0x6700 as Handle };
        0
    }
    unsafe extern "C" fn cap_info(
        _: Handle,
        st: *mut c_int,
        _: *mut u64,
        _: *mut Handle,
        _: *mut *const Handle,
        _: *mut usize,
    ) -> c_int {
        unsafe { *st = 0 };
        0
    }
    unsafe extern "C" fn params(_: Handle, _: *mut c_void) -> c_int {
        0
    }
    unsafe extern "C" fn malloc(_: *mut Handle, _: usize) -> c_int {
        0
    }
    unsafe extern "C" fn memset(_: Handle, _: c_int, _: usize, _: Handle) -> c_int {
        0
    }
    unsafe extern "C" fn host_alloc(p: *mut Handle, len: usize, _: c_uint) -> c_int {
        unsafe { *p = Box::into_raw(vec![0u8; len].into_boxed_slice()).cast() }
        0
    }
    unsafe extern "C" fn dev_ptr(d: *mut Handle, h: Handle, _: c_uint) -> c_int {
        unsafe { *d = h }
        0
    }
    // Every open is of a GPU of its own (40 random bits), so no open here waits for another test's,
    // or for a child process that is just starting and still has a copy of an ended claim. The
    // claim's own tests are in `tests/ffi-fakes/tests/gpu_claim.rs`.
    unsafe extern "C" fn pci(text: *mut c_char, len: c_int, device: c_int) -> c_int {
        let machine = std::hash::BuildHasher::hash_one(&std::hash::RandomState::new(), 0);
        let id = format!(
            "{:08x}:{:02x}:{device:02x}.0\0",
            machine >> 32,
            machine & 0xff
        );
        assert!(usize::try_from(len).is_ok_and(|n| id.len() <= n));
        unsafe { std::ptr::copy_nonoverlapping(id.as_ptr(), text.cast(), id.len()) };
        0
    }
    // The current-device query fails, so every bind calls `set_device` (tests that count or fail
    // binds rely on it).
    unsafe extern "C" fn no_get(_: *mut c_int) -> c_int {
        1
    }
    CoreSyms {
        get_device: no_get,
        stream_create_with_flags: create,
        stream_destroy: h,
        stream_synchronize: h,
        stream_begin_capture: begin,
        stream_end_capture: end,
        stream_get_capture_info: cap_info,
        graph_exec_destroy: h,
        graph_destroy: h,
        graph_launch: hh,
        graph_get_nodes: nodes,
        graph_node_get_type: ty,
        graph_get_edges: GetEdges::Plain(no_edges),
        graph_kernel_node_get_params: params,
        module_load_data: load,
        module_unload: h,
        module_get_function: get,
        func_set_attribute,
        launch_kernel: launch,
        launch_ex: None,
        graph_kernel_node_get_attribute: None,
        graph_memset_node_get_params: None,
        memcpy: copy,
        memcpy_batch: None,
        memcpy_3d: None,
        malloc,
        memset_async: memset,
        free: h,
        host_alloc,
        host_alloc_policy_flag: 0,
        host_free: h,
        host_get_device_pointer: dev_ptr,
        device_get_attribute: attr_none,
        pageable_attr: Some(88),
        target_query: TargetQuery::Attrs {
            major: 75,
            minor: 76,
        },
        pci_bus_id: pci,
        event_create_with_flags: create,
        event_record: hh,
        event_synchronize: h,
        event_query: h,
        stream_wait_event: wait_event,
        event_destroy: h,
        event_elapsed_time: elapsed,
        set_device: set,
        func_get_param_info: Some(no_params),
        param_sizes_in: None,
        func_get_attribute: None,
        mem_get_info,
        mapping: None,
    }
}
/// A stream wait that succeeds and does nothing.
unsafe extern "C" fn wait_event(_: Handle, _: Handle, _: c_uint) -> c_int {
    0
}
/// The fake device's memory: 80 GiB, 70 GiB of it free.
unsafe extern "C" fn mem_get_info(free: *mut usize, total: *mut usize) -> c_int {
    unsafe {
        *free = 70 << 30;
        *total = 80 << 30;
    }
    0
}

/// The runtime reports the vendor's free and total bytes, read with its device already bound (the
/// fake read records the current device at the moment of the call); a failed bind returns its error
/// without reading, and a vendor error is an error, never a zero reading (negative controls).
#[test]
fn mem_info_reads_the_bound_devices_memory() {
    static DEVICE: AtomicUsize = AtomicUsize::new(usize::MAX);
    static AT_READ: AtomicUsize = AtomicUsize::new(usize::MAX);
    unsafe extern "C" fn set(d: c_int) -> c_int {
        DEVICE.store(usize::try_from(d).unwrap_or(usize::MAX), SeqCst);
        0
    }
    // Binds succeed while the runtime opens, then fail once FAIL_BIND is set.
    static FAIL_BIND: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn set_fails(_: c_int) -> c_int {
        if FAIL_BIND.load(SeqCst) == 1 {
            7
        } else {
            0
        }
    }
    unsafe extern "C" fn read(free: *mut usize, total: *mut usize) -> c_int {
        AT_READ.store(DEVICE.load(SeqCst), SeqCst);
        unsafe { mem_get_info(free, total) }
    }
    unsafe extern "C" fn fails(_: *mut usize, _: *mut usize) -> c_int {
        1
    }
    let rt = unsafe {
        DriverRuntime::new(
            CoreSyms {
                set_device: set,
                mem_get_info: read,
                ..fake()
            },
            vec![],
            2,
        )
    }
    .unwrap();
    DEVICE.store(usize::MAX, SeqCst);
    AT_READ.store(usize::MAX, SeqCst);
    assert_eq!(
        rt.mem_info(),
        Ok(DeviceMemory {
            free: 70 << 30,
            total: 80 << 30
        })
    );
    assert_eq!(
        AT_READ.load(SeqCst),
        2,
        "device 2 was current when the vendor read ran"
    );
    let rt_bad = unsafe {
        DriverRuntime::new(
            CoreSyms {
                set_device: set_fails,
                mem_get_info: read,
                ..fake()
            },
            vec![],
            0,
        )
    }
    .unwrap();
    FAIL_BIND.store(1, SeqCst);
    AT_READ.store(usize::MAX, SeqCst);
    assert_eq!(status_of(rt_bad.mem_info()), 7);
    assert_eq!(
        AT_READ.load(SeqCst),
        usize::MAX,
        "a failed bind reads nothing"
    );
    let rt = unsafe {
        DriverRuntime::new(
            CoreSyms {
                mem_get_info: fails,
                ..fake()
            },
            vec![],
            0,
        )
    }
    .unwrap();
    assert_eq!(status_of(rt.mem_info()), 1);
}

/// Negative control: `mem_info` is refused while a capture is open, before the vendor read runs (as
/// the copies are); once the capture ends the same runtime reads its memory again.
#[test]
fn mem_info_is_refused_during_capture() {
    static READS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn counted(free: *mut usize, total: *mut usize) -> c_int {
        READS.fetch_add(1, SeqCst);
        unsafe { mem_get_info(free, total) }
    }
    let mut rt = unsafe {
        DriverRuntime::new(
            CoreSyms {
                mem_get_info: counted,
                ..fake()
            },
            vec![],
            0,
        )
    }
    .unwrap();
    assert_eq!(status_of(rt.begin_capture()), 0);
    assert_eq!(status_of(rt.mem_info()), ERR_INVALID_VALUE);
    assert_eq!(
        READS.load(SeqCst),
        0,
        "the vendor read never ran during the capture"
    );
    assert_eq!(end_ok(&mut rt), 0);
    assert_eq!(
        rt.mem_info(),
        Ok(DeviceMemory {
            free: 70 << 30,
            total: 80 << 30
        })
    );
    assert_eq!(READS.load(SeqCst), 1);
}

/// Negative controls: an event is refused once destroyed (no use after free), an image that does
/// not fit its slice is refused before the vendor loader runs, and a shared-memory limit the device
/// refuses refuses the kernel; the runtime's device is made current before each load, and shared
/// memory above 48 KiB raises the function's limit.
#[test]
fn runtime_refuses_destroyed_events_and_partial_images() {
    static LOADS: AtomicUsize = AtomicUsize::new(0);
    static DEVICE: AtomicUsize = AtomicUsize::new(usize::MAX);
    unsafe extern "C" fn load(p: *mut Handle, _: *const c_void) -> c_int {
        LOADS.fetch_add(1, SeqCst);
        unsafe { *p = 8 as Handle };
        0
    }
    unsafe extern "C" fn set(d: c_int) -> c_int {
        DEVICE.store(usize::try_from(d).unwrap_or(usize::MAX), SeqCst);
        0
    }
    // Records the shared-memory limit a kernel asks for; the fake device opts in up to 227 KiB.
    static SHARED: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn attr(_: Handle, attr: c_int, value: c_int) -> c_int {
        SHARED.store(value.cast_unsigned() as usize, SeqCst);
        c_int::from(attr != 8 || value > 227 * 1024)
    }
    let mut syms = fake();
    (
        syms.module_load_data,
        syms.set_device,
        syms.func_set_attribute,
    ) = (load, set, attr);
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 3) }.unwrap();
    let (s, e) = (0, rt.event_create(0).unwrap());
    assert_eq!(
        (
            s,
            status_of(rt.event_record(e)),
            status_of(rt.event_sync(e)),
            rt.event_elapsed(e, e)
        ),
        (0, 0, 0, Ok(0.0))
    );
    assert_eq!(
        (
            status_of(rt.event_destroy(e)),
            status_of(rt.event_destroy(e)),
            status_of(rt.event_record(e)),
            status_of(rt.event_sync(e))
        ),
        (0, ERR_INVALID_VALUE, ERR_INVALID_VALUE, ERR_INVALID_VALUE)
    );
    assert_eq!(
        (
            rt.event_elapsed(e, e),
            status_of(rt.event_record(EventHandle(7)))
        ),
        (Err(VendorError::INVALID_VALUE), ERR_INVALID_VALUE)
    );
    DEVICE.store(0, SeqCst);
    let (bad, ok) = (
        PinnedBytes::check(b"no NUL", &sha256(b"no NUL")).unwrap(),
        PinnedBytes::check(b"ptx\0", &sha256(b"ptx\0")).unwrap(),
    );
    let kernel = |at: usize| rt.ids_at(at).0;
    assert_eq!(
        (
            rt.register_pinned(&bad, c"k", [1; 3], [1; 3], 0, false),
            LOADS.load(SeqCst),
            rt.register_pinned(&ok, c"k", [1; 3], [1; 3], 0, false),
            LOADS.load(SeqCst),
            DEVICE.load(SeqCst)
        ),
        (Err(VendorError::INVALID_VALUE), 0, Ok(kernel(0)), 1, 3)
    );
    let reg = |shared: u32| {
        (
            rt.register_pinned(&ok, c"k", [1; 3], [1; 3], shared, false),
            SHARED.swap(0, SeqCst),
        )
    };
    assert_eq!(
        [reg(48 << 10), reg(96 << 10), reg(228 << 10)],
        [
            (Ok(kernel(1)), 0),
            (Ok(kernel(2)), 96 << 10),
            (Err(VendorError::INVALID_VALUE), 228 << 10)
        ]
    );
    // Negative control: a shared-memory request the vendor's `int` attribute cannot hold is refused
    // before any vendor call, never clamped to i32::MAX.
    assert_eq!(
        reg(u32::MAX),
        (Err(VendorError::INVALID_VALUE), 0),
        "above i32::MAX: refused, not clamped"
    );
    // Each registration gets the next index in the append-only kernel list, never a vendor handle,
    // so two loads never share an id. A refused load (before or inside the vendor calls) takes
    // none: the good load after it gets an id no earlier load returned.
    assert_eq!(reg(0), (Ok(kernel(3)), 0));
    assert_eq!(
        rt.register_pinned(&bad, c"k", [1; 3], [1; 3], 0, false),
        Err(VendorError::INVALID_VALUE)
    );
    assert_eq!(reg(0), (Ok(kernel(4)), 0));
}

/// A mapped pinned buffer is read and written only inside its length. Negative controls: a read or
/// copy past the end, or whose end overflows; an allocation with no device pointer. Each is
/// refused.
#[test]
fn mapped_host_bytes_stay_in_bounds() {
    let rt = unsafe { DriverRuntime::new(fake(), vec![], 0) }.unwrap();
    let mut m = rt.host_alloc_mapped(16).unwrap();
    m.write(4, &[9u8; 4]);
    let mut seen = [7u8; 6];
    assert!(m.read(3, &mut seen).is_ok());
    assert_eq!(seen, [0, 9, 9, 9, 9, 0]);
    assert_eq!(m.to_vec(4, 4).unwrap(), vec![9u8; 4]);
    assert_eq!((m.len(), m.is_empty()), (16, false));
    // Negative controls: a read or copy past the end, or whose end overflows, is refused and writes
    // nothing.
    let mut past = [7u8; 2];
    assert_eq!(m.read(15, &mut past), Err(VendorError::INVALID_VALUE));
    assert_eq!(past, [7, 7]);
    assert_eq!(
        m.read(usize::MAX, &mut past),
        Err(VendorError::INVALID_VALUE)
    );
    assert_eq!(m.to_vec(16, 1), Err(VendorError::INVALID_VALUE));
    assert!(m.to_vec(16, 0).is_ok_and(|v| v.is_empty()));
    assert_ne!(m.dev_addr(), 0);
    assert_eq!(m.device(), 0);

    unsafe extern "C" fn no_ptr(_: *mut Handle, _: Handle, _: c_uint) -> c_int {
        1
    }
    let rt3 = unsafe {
        DriverRuntime::new(
            CoreSyms {
                host_get_device_pointer: no_ptr,
                ..fake()
            },
            vec![],
            0,
        )
    }
    .unwrap();
    assert!(rt3.host_alloc_mapped(16).is_err());
}

/// **`event_sync` waits only on a recorded event**: an event never recorded, or whose last record
/// call failed, is refused ([`VendorError::INVALID_VALUE`]) with no vendor call, since CUDA and HIP
/// report such an event complete at once (the wait would be a silent no-op). Positive control: once
/// recorded, the wait reaches the vendor.
#[test]
fn event_sync_refuses_an_event_never_recorded() {
    static SYNCS: AtomicUsize = AtomicUsize::new(0);
    static RECORD_FAILS: AtomicBool = AtomicBool::new(false);
    unsafe extern "C" fn sync(_: Handle) -> c_int {
        SYNCS.fetch_add(1, SeqCst);
        0
    }
    unsafe extern "C" fn record(_: Handle, _: Handle) -> c_int {
        c_int::from(RECORD_FAILS.load(SeqCst))
    }
    let mut rt = unsafe {
        DriverRuntime::new(
            CoreSyms {
                event_synchronize: sync,
                event_record: record,
                ..fake()
            },
            vec![],
            0,
        )
    }
    .unwrap();
    let e = rt.event_create(0).unwrap();
    assert_eq!(
        rt.event_sync(e),
        Err(VendorError::INVALID_VALUE),
        "an unrecorded event was waited on"
    );
    assert_eq!(
        SYNCS.load(SeqCst),
        0,
        "no vendor wait for an unrecorded event"
    );
    assert!(rt.event_record(e).is_ok());
    assert!(rt.event_sync(e).is_ok());
    assert_eq!(SYNCS.load(SeqCst), 1);
    // A failed record leaves the event unrecorded again.
    RECORD_FAILS.store(true, SeqCst);
    assert!(rt.event_record(e).is_err());
    assert_eq!(rt.event_sync(e), Err(VendorError::INVALID_VALUE));
    assert_eq!(SYNCS.load(SeqCst), 1);
}

/// `dlopen`'s two refusals, each by name: a name with a NUL byte (no C string), and a library that
/// is not there.
#[test]
fn library_open_refusals_name_their_variant() {
    assert!(
        matches!(LoadedLibrary::open("libc\0.so.6"), Err(FfiErr::InvalidLibraryName(n)) if n == "libc\0.so.6")
    );
    assert!(matches!(
        LoadedLibrary::open("libcoral-no-such-library.so.0"),
        Err(FfiErr::LibraryNotLoaded { library, .. }) if library == "libcoral-no-such-library.so.0"
    ));
    assert!(
        LoadedLibrary::open("libc.so.6").is_ok(),
        "the positive control: libc opens"
    );
}

#[path = "amdgpu_meta_tests.rs"]
mod amdgpu_meta_tests;
#[path = "blob_tests.rs"]
mod blob_tests;
#[path = "cluster_desc_tests.rs"]
mod cluster_desc_tests;
#[path = "graph_destroy_tests.rs"]
mod graph_destroy_tests;

/// **Whether the GPU reaches the host's pages is what its one attribute says.** Controls: a failed
/// read fails the open (an error, never `false`), and for a vendor without the attribute no query
/// is made.
#[test]
fn whether_the_gpu_reaches_the_hosts_pages_is_read_at_open() {
    let rt = |f, attr| unsafe {
        DriverRuntime::new(
            CoreSyms {
                device_get_attribute: f,
                pageable_attr: attr,
                ..fake()
            },
            vec![],
            0,
        )
    };
    assert!(
        !rt(attr_none, Some(88))
            .unwrap()
            .device_facts()
            .reaches_host_pages
    );
    assert!(
        rt(attr_coherent, Some(88))
            .unwrap()
            .device_facts()
            .reaches_host_pages
    );
    assert!(
        !rt(attr_coherent, None)
            .unwrap()
            .device_facts()
            .reaches_host_pages,
        "not asked"
    );
    assert!(
        matches!(
            rt(attr_fails, Some(88)),
            Err(FfiErr::DeviceAttributeFailed(1))
        ),
        "a failed read is an error"
    );
}

/// Negative controls for a cooperative kernel: a binding without the cooperative entry points
/// refuses to register one; it launches only through `cuLaunchKernelEx` with the one cooperative
/// attribute (another kernel never does); node read-back refuses its node without the cooperative
/// attribute (it would replay without the vendor's co-residency refusal) and another kernel's node
/// with it.
#[test]
fn cooperative_kernels_launch_and_read_back_cooperatively() {
    static COOP: AtomicUsize = AtomicUsize::new(0);
    static PLAIN: AtomicUsize = AtomicUsize::new(0);
    static ATTR: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn get(f: *mut Handle, _: Handle, name: *const c_char) -> c_int {
        // Kernel "c" is function 0x20, any other 0x10.
        let c = unsafe { CStr::from_ptr(name) } == c"c";
        unsafe { *f = if c { 0x20 } else { 0x10 } as Handle };
        0
    }
    unsafe extern "C" fn coop(
        c: *const LaunchConfig,
        _: Handle,
        _: *mut Handle,
        _: *mut Handle,
    ) -> c_int {
        // Exactly one attribute, the cooperative one, set.
        let c = unsafe { &*c };
        let a = unsafe { &*c.attrs };
        if c.num_attrs != 1 || a.id != 2 || a.value[0] != 1 {
            return 1;
        }
        COOP.fetch_add(1, SeqCst);
        0
    }
    #[allow(clippy::too_many_arguments, reason = "the vendor's signature")]
    unsafe extern "C" fn plain(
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
        PLAIN.fetch_add(1, SeqCst);
        0
    }
    unsafe extern "C" fn attr(_: Handle, id: c_uint, v: *mut [u64; 8]) -> c_int {
        // No node has a cluster: the cluster attribute's value union stays zero.
        if id == 4 {
            return 0;
        }
        if id != 2 {
            return 1;
        }
        unsafe { (*v)[0] = ATTR.load(SeqCst) as u64 };
        0
    }
    unsafe extern "C" fn kernel_ty(_: Handle, ty: *mut c_int) -> c_int {
        unsafe { *ty = crate::node::NODE_TYPE_KERNEL };
        0
    }
    let code = PinnedBytes::check(b"ptx\0", &sha256(b"ptx\0")).unwrap();
    let rt0 = unsafe { DriverRuntime::new(fake(), vec![], 0) }.unwrap();
    assert_eq!(
        status_of(rt0.register_pinned(&code, c"c", [1; 3], [1; 3], 0, true)),
        ERR_NOT_SUPPORTED
    );
    let mut syms = fake();
    (syms.module_get_function, syms.launch_kernel) = (get, plain);
    capture_one_node!(syms);
    syms.graph_node_get_type = kernel_ty;
    syms.launch_ex = Some(coop as LaunchExFn);
    syms.func_get_param_info = Some(words_4);
    syms.graph_kernel_node_get_attribute = Some(attr as NodeAttrFn);
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let c = rt
        .register_pinned(&code, c"c", [1; 3], [1; 3], 0, true)
        .unwrap();
    let k = rt
        .register_pinned(&code, c"k", [1; 3], [1; 3], 0, false)
        .unwrap();
    let mut args = KernelArgs::new();
    args.push_u64(1).push_u64(2).push_u64(3).push_u64(4);
    assert_eq!(status_of(rt.begin_capture()), 0);
    assert_eq!(status_of(rt.launch_with_args(c, &args, None)), 0);
    assert_eq!((COOP.load(SeqCst), PLAIN.load(SeqCst)), (1, 0));
    // The capture holds c's launch only: a recording call must add a node, and k's launch below
    // runs eagerly.
    let exec = unsafe {
        rt.end_capture_with(|e, _| {
            *e = 1 as Handle;
            0
        })
    }
    .unwrap();
    assert_eq!(status_of(rt.launch_with_args(k, &args, None)), 0);
    assert_eq!((COOP.load(SeqCst), PLAIN.load(SeqCst)), (1, 1));
    let mut vals = [7u64; 4];
    let mut table: Vec<Handle> = vals.iter_mut().map(|v| (v as *mut u64).cast()).collect();
    let t = table.as_mut_ptr();
    let mut read = |func: usize, attr: usize| {
        ATTR.store(attr, SeqCst);
        status_of(first_node(&mut rt, exec, |_| {
            (t, func as Handle, [1; 3], [1; 3], 0)
        }))
    };
    assert_eq!(
        read(0x20, 1),
        0,
        "a cooperative kernel's node with the attribute reads back"
    );
    assert_eq!(
        read(0x20, 0),
        ERR_INVALID_VALUE,
        "a cooperative kernel's node without the attribute must be refused"
    );
    assert_eq!(
        read(0x10, 0),
        0,
        "another kernel's node without the attribute reads back"
    );
    assert_eq!(
        read(0x10, 1),
        ERR_INVALID_VALUE,
        "another kernel's node with the attribute must be refused"
    );
}

/// Negative control: vendor entry points that would let a capture branch onto a second stream or
/// edit a captured graph are refused before the lookup, in spellings of CUDA's driver and
/// runtime APIs. Entry points that do neither pass the filter (here they are simply absent from
/// libc).
#[test]
fn capture_branching_entry_points_are_refused() {
    type F = unsafe extern "C" fn();
    let libc = LoadedLibrary::open("libc.so.6").unwrap();
    for name in [
        "cuStreamWaitValue32",
        "cudaStreamBeginCaptureToGraph",
        "cudaStreamUpdateCaptureDependencies_v2",
        "cuGraphAddKernelNode_v2",
        "cuGraphAddDependencies",
        "cudaGraphExecUpdate",
        "cuGraphExecKernelNodeSetParams_v2",
        "cuGraphKernelNodeSetParams",
        "cuGraphKernelNodeSetAttribute",
        "cuGraphKernelNodeCopyAttributes",
    ] {
        assert!(
            matches!(
                unsafe { libc.get::<F>(name) },
                Err(FfiErr::SymbolRefused(_))
            ),
            "{name} must be refused before the lookup"
        );
    }
    for name in [
        "cuLaunchKernelEx",
        "cuGraphKernelNodeGetAttribute",
        "cuGraphLaunch",
        "cudaGraphInstantiate",
        "cuFuncSetAttribute",
    ] {
        assert!(
            matches!(
                unsafe { libc.get::<F>(name) },
                Err(FfiErr::SymbolMissing { .. })
            ),
            "{name} must reach the lookup"
        );
    }
}

/// The fake properties struct: 16 u64 words (128 bytes), the name's 32-byte array at byte 64.
const FAKE_PROPS: (usize, usize, usize) = (128, 64, 32);
/// The name the fake `hipGetDevicePropertiesR0600` writes (no NUL added when it fills the whole
/// array).
static FAKE_NAME: Mutex<&[u8]> = Mutex::new(b"".as_slice());
/// The device name the fake writes at offset 0 (32 bytes; no NUL added when it fills them).
static FAKE_MODEL: Mutex<&[u8]> = Mutex::new(b"".as_slice());
unsafe extern "C" fn fake_props(p: *mut c_void, _: c_int) -> c_int {
    let name = *FAKE_NAME.lock().unwrap();
    let (size, off, len) = FAKE_PROPS;
    // SAFETY: the runtime passes a buffer of `size` bytes.
    let buf = unsafe { std::slice::from_raw_parts_mut(p.cast::<u8>(), size) };
    buf.fill(0xff);
    buf[off..off + len].fill(b'x');
    let model = *FAKE_MODEL.lock().unwrap();
    buf[..model.len()].copy_from_slice(model);
    if model.len() < 32 {
        buf[model.len()] = 0;
    }
    buf[off..off + name.len()].copy_from_slice(name);
    if name.len() < len {
        buf[off + name.len()] = 0;
    }
    0
}
/// A device reporting compute capability 9.0 (attributes 75 and 76).
unsafe extern "C" fn attr_sm90(v: *mut c_int, code: c_int, _: c_int) -> c_int {
    unsafe { *v = if code == 75 { 9 } else { 0 } };
    0
}

/// The device target is read once at open. CUDA: the two compute-capability attributes. HIP: the
/// real MI210 name `gfx90a:sramecc+:xnack-` is `[9, 0, 10]` (the flags are not part of the target).
/// Negative controls: a name with no NUL in its fixed array and an unparsable name fail the open.
#[test]
fn device_target_read_at_open() {
    let cuda = unsafe {
        DriverRuntime::new(
            CoreSyms {
                device_get_attribute: attr_sm90,
                ..fake()
            },
            vec![],
            0,
        )
    };
    assert_eq!(cuda.unwrap().device_target(), [9, 0, 0]);
    let (size, name_offset, name_len) = FAKE_PROPS;
    let query = TargetQuery::GcnArchName {
        get_properties: fake_props,
        size,
        name_offset,
        name_len,
        model: (0, 32),
    };
    let hip = |name: &'static [u8]| {
        *FAKE_NAME.lock().unwrap() = name;
        unsafe {
            DriverRuntime::new(
                CoreSyms {
                    target_query: query,
                    ..fake()
                },
                vec![],
                0,
            )
        }
        .map(|r| r.device_target())
    };
    assert_eq!(hip(b"gfx90a:sramecc+:xnack-").unwrap(), [9, 0, 10]);
    assert!(
        matches!(hip(&[b'g'; 32]), Err(FfiErr::DeviceTargetName(_))),
        "no NUL in the array: refused"
    );
    assert!(
        matches!(hip(b"gfx90a:XNACK-"), Err(FfiErr::DeviceTargetName(_))),
        "unparsable name: refused"
    );
    // Page retry on, or no word on it: refused by the whole name, so that the GPU reaches no page
    // of the host process.
    for on in [
        "gfx90a:sramecc+:xnack+",
        "gfx90a:xnack+",
        "gfx90a:sramecc+",
        "gfx90a",
        "gfx90a:xnack-:xnack+",
    ] {
        let r = hip(on.as_bytes());
        assert!(
            matches!(&r, Err(FfiErr::DeviceMemoryMode(name)) if name == on),
            "{on}: {:?}",
            r.err()
        );
        assert!(
            r.err()
                .is_some_and(|e| e.to_string().contains("does not say xnack-")),
            "{on}"
        );
    }
    assert_eq!(
        hip(b"gfx90a:xnack-:sramecc-").unwrap(),
        [9, 0, 10],
        "control: off, in another place"
    );

    // The device name, read at the same open for the record (here, not in a test of its own: the
    // fake's names are shared). HIP: `name` as the driver wrote it; CUDA gives none. Controls: an
    // empty name and one with no NUL in its array give none, and neither fails the open.
    assert_eq!(
        unsafe {
            DriverRuntime::new(
                CoreSyms {
                    device_get_attribute: attr_sm90,
                    ..fake()
                },
                vec![],
                0,
            )
        }
        .unwrap()
        .device_name(),
        None
    );
    let named = |model: &'static [u8]| {
        *FAKE_NAME.lock().unwrap() = b"gfx90a:sramecc+:xnack-";
        *FAKE_MODEL.lock().unwrap() = model;
        let r = unsafe {
            DriverRuntime::new(
                CoreSyms {
                    target_query: query,
                    ..fake()
                },
                vec![],
                0,
            )
        };
        r.map(|r| r.device_name().map(str::to_owned))
    };
    assert_eq!(
        named(b"AMD Instinct MI210").unwrap().as_deref(),
        Some("AMD Instinct MI210")
    );
    assert_eq!(named(b"").unwrap(), None, "an empty name");
    assert_eq!(named(&[b'A'; 32]).unwrap(), None, "no NUL in the array");
    *FAKE_MODEL.lock().unwrap() = b"";
}

/// The architecture-name parse: real names, and refusals of a leading-zero major, a three-hex-digit
/// tail, a bad suffix character and other malformed names.
#[test]
fn gcn_arch_names_parse_strictly() {
    assert_eq!(
        parse_gcn_arch_name(b"gfx90a:sramecc+:xnack-"),
        Some([9, 0, 10])
    );
    assert_eq!(parse_gcn_arch_name(b"gfx90a"), Some([9, 0, 10]));
    assert_eq!(
        parse_gcn_arch_name(b"gfx942:sramecc+:xnack-"),
        Some([9, 4, 2])
    );
    assert_eq!(parse_gcn_arch_name(b"gfx1100"), Some([11, 0, 0]));
    assert_eq!(parse_gcn_arch_name(b"gfx090a"), None, "leading-zero major");
    assert_eq!(
        parse_gcn_arch_name(b"gfx90aa"),
        None,
        "three-hex-digit tail"
    );
    assert_eq!(
        parse_gcn_arch_name(b"gfx90a:sramecc*"),
        None,
        "bad suffix character"
    );
    assert_eq!(parse_gcn_arch_name(b"gfx90A"), None, "uppercase hex");
    assert_eq!(parse_gcn_arch_name(b"gfx9a"), None, "too short");
    assert_eq!(parse_gcn_arch_name(b"gfx11000"), None, "too long");
    assert_eq!(parse_gcn_arch_name(b"sm_90"), None, "no gfx prefix");
    assert_eq!(parse_gcn_arch_name(b""), None);
}

mod raw_copy;
mod recorded_nodes;
mod rows;
mod pushes;
mod any_order;
mod mapped_memory;
mod begins_with_zeros;
mod call_identity;
mod bind_device;
mod graph_edges;
mod launch_alloc;
mod launch_record;
mod streams;
mod coll;
mod coll_env;
mod pinned_tree;
mod opening;
mod pinned_closure;
mod host_alloc;
mod one_copy;
mod ids;
mod pin;
pub(crate) mod pinned_lib;

/// **A library path override is refused** (`override_refusal`): a set, non-empty `CORAL_*_LIB` is
/// refused; unset or empty is not (negative and positive controls of the vendor-library pin).
#[test]
fn library_path_override_refused() {
    let x = std::ffi::OsStr::new("/tmp/libcublasLt.so.planted");
    assert!(matches!(
        override_refusal("CORAL_CUBLASLT_LIB", Some(x)),
        Some(FfiErr::EnvRefused(ref e)) if e == "CORAL_CUBLASLT_LIB"
    ));
    assert!(override_refusal("CORAL_CUBLASLT_LIB", None).is_none());
    assert!(override_refusal("CORAL_CUBLASLT_LIB", Some(std::ffi::OsStr::new(""))).is_none());
}

/// **A loader variable is refused before a runtime open, in every build** (`open_refusal`, the
/// environment passed in as a value so the test host's own variables do not matter): each of
/// `LD_PRELOAD`, `LD_LIBRARY_PATH` and `LD_AUDIT` set non-empty is refused, naming it; empty or
/// absent passes; a set override is refused first.
#[test]
fn loader_variables_are_refused() {
    let env = |n: &str, v: &str| {
        LoaderEnv::of([(std::ffi::OsString::from(n), std::ffi::OsString::from(v))].into_iter())
    };
    for var in ["LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT"] {
        assert!(matches!(
            open_refusal("CORAL_CUDART_LIB", None, &env(var, "/tmp/planted")),
            Some(FfiErr::EnvRefused(ref e)) if e == var
        ));
        assert!(open_refusal("CORAL_CUDART_LIB", None, &env(var, "")).is_none());
    }
    assert!(open_refusal("CORAL_CUDART_LIB", None, &LoaderEnv::default()).is_none());
    let set = Some(std::ffi::OsStr::new("/tmp/libcudart.so"));
    assert!(matches!(
        open_refusal("CORAL_CUDART_LIB", set, &env("LD_PRELOAD", "/tmp/planted")),
        Some(FfiErr::EnvRefused(ref e)) if e == "CORAL_CUDART_LIB"
    ));
}

/// **A refused variable is told in words**: one of the loader's with what to do about it, another
/// by its name alone, and a refusal that has a whole sentence by that sentence.
#[test]
fn a_refused_variable_is_told_in_words() {
    let said = |s: &str| FfiErr::EnvRefused(s.to_string()).to_string();
    let rule = "is set: a pinned library reads no code, path or selection from the environment";
    for var in crate::LOADER_ENV {
        assert_eq!(said(var), format!("{var} {rule}; unset it and start again"));
    }
    assert_eq!(said("CORAL_CUDART_LIB"), format!("CORAL_CUDART_LIB {rule}"));
    let whole = "NCCL_ALGO=ring is not set, and the collective library needs it";
    assert_eq!(said(whole), whole);
}

/// **A set override is refused by the process-environment check** (`refuse_override`), naming it.
/// The variable is unique to this test; whatever loader variables the test host sets, the override
/// is judged first.
#[test]
fn a_set_override_is_refused_on_the_process_environment() {
    const VAR: &str = "CORAL_UNPINNED_PLANTED_LIB";
    std::env::set_var(VAR, "/tmp/libplanted.so");
    assert!(matches!(refuse_override(VAR), Err(FfiErr::EnvRefused(ref e)) if e == VAR));
    std::env::remove_var(VAR);
}

/// A graph's template is destroyed once, at its first launch: its read-back works before, and is
/// refused after (negative control); a second launch and the teardown destroy nothing more.
#[test]
fn a_graphs_template_is_released_at_its_first_launch_and_read_back_is_refused_after() {
    static DESTROYS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn destroy(_: Handle) -> c_int {
        DESTROYS.fetch_add(1, SeqCst);
        0
    }
    let mut rt = unsafe {
        DriverRuntime::new(
            CoreSyms {
                graph_destroy: destroy,
                ..fake()
            },
            vec![],
            0,
        )
    }
    .unwrap();
    assert_eq!((status_of(rt.begin_capture()), end_ok(&mut rt)), (0, 0));
    let g = rt.ids_at(0).1;
    assert_eq!(
        status_of(rt.graph_edges(g)),
        0,
        "read back before the first launch"
    );
    assert_eq!(DESTROYS.load(SeqCst), 0);
    assert_eq!(status_of(rt.graph_launch(g)), 0);
    assert_eq!(
        DESTROYS.load(SeqCst),
        1,
        "the template is destroyed at the first launch"
    );
    assert_eq!(
        status_of(rt.graph_edges(g)),
        ERR_INVALID_VALUE,
        "a read-back after the release must be refused"
    );
    assert_eq!(
        status_of(rt.graph_launch(g)),
        0,
        "the executable still launches"
    );
    drop(rt);
    assert_eq!(
        DESTROYS.load(SeqCst),
        1,
        "the template is destroyed once, not again at teardown"
    );
}

/// **Launch sizes fail closed**: a kernel with known parameter sizes admits exactly its arguments,
/// each slot of its parameter's exact size (a word of 8 or 4 bytes, a blob of the struct's size).
/// Negative controls: one argument short; a blob of the wrong size; a 4-byte word for an 8-byte
/// parameter and an 8-byte word for a 4-byte one; a kernel that was never registered.
#[test]
fn launch_sizes_fail_closed() {
    let mut kernels = crate::checks::book::Registry::new();
    let k = kernels.register(vec![8, 4, 16]);
    assert!(kernels.may_launch(k, &[8, 4, 16]), "the kernel's own");
    for (pushed, why) in [
        (&[8, 4][..], "one argument short"),
        (&[8, 4, 12], "a blob of the wrong size"),
        (&[4, 4, 16], "a 4-byte word for an 8-byte parameter"),
        (&[8, 8, 16], "an 8-byte word for a 4-byte parameter"),
    ] {
        assert!(!kernels.may_launch(k, pushed), "{why}");
    }
    assert!(!kernels.may_launch(k + 1, &[8, 4, 16]), "no such kernel");
}

/// **An object is known by its path and its file together** ([`outside`]): one loaded at the open,
/// and one of a hipBLASLt tree while its file is a sealed one. Controls: another file at each path,
/// and the same file once the tree is gone.
#[test]
fn a_path_alone_admits_no_object() {
    let object = |p: &str, id| (p.to_string(), Some(id));
    let at_open = [object("/lib64/libc.so.6", (1, 1)), (String::new(), None)];
    let trees = [("/tmp/tree/libhipblaslt.so.1".to_string(), (2, 2))];
    let judged = |p: &str, id, sealed: &[(u64, u64)]| {
        outside(
            &at_open,
            &trees,
            &[at_open[0].clone(), at_open[1].clone(), object(p, id)],
            sealed,
        )
    };
    let (libc, tree) = ("/lib64/libc.so.6", "/tmp/tree/libhipblaslt.so.1");
    assert_eq!(judged(libc, (1, 1), &[]), None);
    assert_eq!(
        judged(libc, (1, 9), &[]).as_deref(),
        Some(libc),
        "another file at the path of one loaded at the open"
    );
    assert_eq!(judged(tree, (2, 2), &[(2, 2)]), None);
    assert_eq!(
        judged(tree, (2, 9), &[(2, 2)]).as_deref(),
        Some(tree),
        "another file at the tree's path"
    );
    assert_eq!(
        judged(tree, (2, 9), &[(2, 9)]).as_deref(),
        Some(tree),
        "another sealed file there"
    );
    assert_eq!(
        judged(tree, (2, 2), &[]).as_deref(),
        Some(tree),
        "the tree is gone"
    );
}

/// **A teardown whose waits succeeded says so, once the runtime has dropped** and not before. If
/// either of the two waits fails, it returns that wait's code.
#[test]
fn a_teardown_tells_whether_the_gpu_came_to_rest() {
    std::thread_local! {
        static FAILS_AT: std::cell::Cell<i32> = const { std::cell::Cell::new(-1) };
    }
    unsafe extern "C" fn sync(_: Handle) -> c_int {
        FAILS_AT.with(|f| {
            f.set(f.get() - 1);
            if f.get() == -1 {
                719
            } else {
                0
            }
        })
    }
    let ends = |fails_at: i32| {
        FAILS_AT.with(|f| f.set(fails_at));
        let mut syms = fake();
        syms.stream_synchronize = sync;
        let rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
        let (early, how) = (rt.teardown(), rt.teardown());
        assert!(early.came_to_rest().is_err(), "it has not dropped yet");
        drop(rt);
        how.came_to_rest().map_err(|e| e.code())
    };
    assert_eq!([ends(-1), ends(0), ends(1)], [Ok(()), Err(719), Err(719)]);
}

/// **Refusing a GPU once its runtime was open says whether it came to rest**, beside the reason.
/// Cases: a clean end, each of the teardown's two waits failing, and work that never ends, which
/// the limit cuts off with nothing torn down.
#[test]
fn a_gpu_refused_after_its_runtime_opened_says_whether_it_came_to_rest() {
    std::thread_local! {
        static FAILS_AT: std::cell::Cell<i32> = const { std::cell::Cell::new(-1) };
        static ENDED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    unsafe extern "C" fn sync(_: Handle) -> c_int {
        FAILS_AT.with(|f| f.set(f.get() - 1));
        if FAILS_AT.with(std::cell::Cell::get) == -1 {
            719
        } else {
            0
        }
    }
    unsafe extern "C" fn end(_: Handle) -> c_int {
        ENDED.with(|n| n.set(n.get() + 1));
        0
    }
    unsafe extern "C" fn never(_: Handle) -> c_int {
        ERR_NOT_READY.cast_signed()
    }
    // Only the case whose work never ends reaches its limit. The others end at once, but have a
    // long limit, since a busy machine may stop this thread for longer than a short one.
    let refused = |fails_at: i32,
                   query: unsafe extern "C" fn(Handle) -> c_int,
                   limit: std::time::Duration| {
        FAILS_AT.with(|f| f.set(fails_at));
        ENDED.with(|n| n.set(0));
        let mut syms = fake();
        (
            syms.stream_synchronize,
            syms.stream_destroy,
            syms.event_query,
        ) = (sync, end, query);
        let rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
        let said = rt.refuse(FfiErr::ClosureOutside("a library".into()), limit);
        let words = said.to_string();
        let FfiErr::AfterOpen { why, rest } = said else {
            panic!("{said:?}")
        };
        assert!(
            matches!(*why, FfiErr::ClosureOutside(_))
                && words.starts_with("pinned closure: a library"),
            "{words}"
        );
        assert_eq!(
            words.contains("did not come to rest"),
            rest.is_err(),
            "{words}"
        );
        (rest.map_err(|e| e.code()), ENDED.with(std::cell::Cell::get))
    };
    let ends = |fails_at| {
        refused(
            fails_at,
            fake().event_query,
            std::time::Duration::from_secs(60),
        )
    };
    assert_eq!(
        [ends(-1), ends(0), ends(1)],
        [(Ok(()), 2), (Err(719), 0), (Err(719), 0)]
    );
    assert_eq!(
        refused(-1, never, std::time::Duration::from_millis(20)),
        (Err(ERR_NOT_READY), 0),
        "at the limit it is given up"
    );
}
