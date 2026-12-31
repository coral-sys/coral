//! **A fake vendor runtime for the FFI crates' own tests** (coral-ffi-fakes, outside the trusted
//! base, never in a serving build): every entry point succeeds and does nothing, except that
//! `set_device` records the calling thread's current device ([`current_device`]). A test opens a
//! [`coral_driver_ffi::DriverRuntime`] over [`fake_syms`] on some device, moves the thread to
//! another device ([`set_current_device`], as a second runtime on the same thread would) and checks
//! that a vendor call it makes through the wrapper saw the runtime's own device current.
use std::cell::Cell;
use std::ffi::{c_char, c_int, c_uint, c_void};

use coral_driver_ffi::checks::meta::param_sizes;
use coral_driver_ffi::{CoreSyms, GetEdges, Handle, TargetQuery};

thread_local! {
    /// The fake vendor's current device on this thread (device 0 until a `set_device`).
    static CURRENT: Cell<c_int> = const { Cell::new(0) };
}

/// The device the fake vendor has current on this thread.
pub fn current_device() -> c_int {
    CURRENT.with(Cell::get)
}

/// Make `device` current on this thread, as another runtime's call would.
pub fn set_current_device(device: c_int) {
    CURRENT.with(|c| c.set(device));
}

thread_local!(static SET_FAILS: Cell<bool> = const { Cell::new(false) });

/// Makes every later `set_device` on this thread fail (101) and leave the current device as it is,
/// or with `false` succeed again.
pub fn fail_set_device(fails: bool) {
    SET_FAILS.with(|f| f.set(fails));
}

unsafe extern "C" fn set(d: c_int) -> c_int {
    if SET_FAILS.with(Cell::get) {
        return 101;
    }
    set_current_device(d);
    0
}
unsafe extern "C" fn get_dev(d: *mut c_int) -> c_int {
    unsafe { *d = current_device() };
    0
}
unsafe extern "C" fn create(p: *mut Handle, _: c_uint) -> c_int {
    // SAFETY: the runtime passes one writable handle.
    unsafe { *p = std::ptr::null_mut() };
    0
}
unsafe extern "C" fn noop_handle(_: Handle) -> c_int {
    0
}
unsafe extern "C" fn hh(_: Handle, _: Handle) -> c_int {
    0
}
unsafe extern "C" fn wait_event(_: Handle, _: Handle, _: c_uint) -> c_int {
    0
}
unsafe extern "C" fn begin(_: Handle, _: c_int) -> c_int {
    0
}
// An end that succeeds writes a graph (`DriverRuntime::end_capture_with` refuses a null one).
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
    // SAFETY: the runtime passes a writable status word.
    unsafe { *st = 0 };
    0
}
unsafe extern "C" fn nodes(_: Handle, _: *mut Handle, _: *mut usize) -> c_int {
    0
}
unsafe extern "C" fn noop_int_out(_: Handle, _: *mut c_int) -> c_int {
    0
}
unsafe extern "C" fn no_edges(_: Handle, _: *mut Handle, _: *mut Handle, n: *mut usize) -> c_int {
    // SAFETY: the runtime passes a writable count.
    unsafe { *n = 0 };
    0
}
unsafe extern "C" fn params(_: Handle, _: *mut c_void) -> c_int {
    0
}
unsafe extern "C" fn load(_: *mut Handle, _: *const c_void) -> c_int {
    0
}
unsafe extern "C" fn get(_: *mut Handle, _: Handle, _: *const c_char) -> c_int {
    0
}
unsafe extern "C" fn func_attr(_: Handle, _: c_int, _: c_int) -> c_int {
    0
}
#[allow(clippy::too_many_arguments)]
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
unsafe extern "C" fn copy(_: Handle, _: *const c_void, _: usize, _: c_int, _: Handle) -> c_int {
    0
}
unsafe extern "C" fn malloc(_: *mut Handle, _: usize) -> c_int {
    0
}
unsafe extern "C" fn memset(_: Handle, _: c_int, _: usize, _: Handle) -> c_int {
    0
}
unsafe extern "C" fn host_alloc(_: *mut Handle, _: usize, _: c_uint) -> c_int {
    0
}
unsafe extern "C" fn dev_ptr(_: *mut Handle, _: Handle, _: c_uint) -> c_int {
    0
}
unsafe extern "C" fn attr(v: *mut c_int, _: c_int, _: c_int) -> c_int {
    // SAFETY: the runtime passes one writable int.
    unsafe { *v = 0 };
    0
}
/// The fake GPUs' addresses: each thread has GPUs of its own, one a device, that no other thread or
/// process has. So tests that run at the same time never claim one GPU, and a second open of a
/// device on one thread is refused, as on a real one.
unsafe extern "C" fn pci(text: *mut c_char, len: c_int, device: c_int) -> c_int {
    // SAFETY: the caller's contract.
    unsafe { write_address(text, len, &address(MACHINE.with(|m| *m), device)) }
}
thread_local!(static MACHINE: u64 = machine());
/// The made-up machine of this process: the one that `FAKE_MACHINE` names by a number, so that
/// several processes are on the same GPUs, or one of its own.
fn machine() -> u64 {
    let named = std::env::var("FAKE_MACHINE").ok();
    named.map_or_else(random, |n| n.parse().expect("FAKE_MACHINE is a number"))
}
/// Random bits, from the operating system.
pub fn random() -> u64 {
    std::hash::BuildHasher::hash_one(&std::hash::RandomState::new(), 0)
}
/// The PCI address of GPU `device` of the made-up machine `machine`, of whose number it holds 40
/// bits.
pub fn address(machine: u64, device: c_int) -> String {
    format!(
        "{:08x}:{:02x}:{device:02x}.0",
        machine >> 32,
        machine & 0xff
    )
}
/// **A GPU of its own at every read**, whatever the device: with it a test holds two runtimes on
/// one device index, which no real process can, to check that a handle is told from another by its
/// runtime and not by its index.
///
/// # Safety
/// `text` is `len` writable bytes.
pub unsafe extern "C" fn another_gpu(text: *mut c_char, len: c_int, device: c_int) -> c_int {
    // SAFETY: the caller's contract.
    unsafe { write_address(text, len, &address(random(), device)) }
}
/// Write `address` and a NUL to `text`; 1, writing nothing, when it has no room.
///
/// # Safety
/// `text` is `len` writable bytes.
pub unsafe fn write_address(text: *mut c_char, len: c_int, address: &str) -> c_int {
    let id = format!("{address}\0");
    if usize::try_from(len).map_or(true, |n| n < id.len()) {
        return 1;
    }
    // SAFETY: `text` holds `len` bytes, at least the address's.
    unsafe { std::ptr::copy_nonoverlapping(id.as_ptr(), text.cast(), id.len()) };
    0
}
unsafe extern "C" fn elapsed(_: *mut f32, _: Handle, _: Handle) -> c_int {
    0
}
unsafe extern "C" fn mem_info(_: *mut usize, _: *mut usize) -> c_int {
    0
}

/// **The fake vendor's entry points**: each succeeds and does nothing; `set_device` records
/// [`current_device`].
pub fn fake_syms() -> CoreSyms {
    CoreSyms {
        stream_create_with_flags: create,
        stream_destroy: noop_handle,
        stream_synchronize: noop_handle,
        stream_begin_capture: begin,
        stream_end_capture: end,
        stream_get_capture_info: cap_info,
        graph_exec_destroy: noop_handle,
        graph_destroy: noop_handle,
        graph_launch: hh,
        graph_get_nodes: nodes,
        graph_node_get_type: noop_int_out,
        graph_get_edges: GetEdges::Plain(no_edges),
        graph_kernel_node_get_params: params,
        module_load_data: load,
        module_unload: noop_handle,
        module_get_function: get,
        func_set_attribute: func_attr,
        launch_kernel: launch,
        launch_ex: None,
        graph_kernel_node_get_attribute: None,
        graph_memset_node_get_params: None,
        memcpy: copy,
        memcpy_batch: None,
        memcpy_3d: None,
        malloc,
        memset_async: memset,
        free: noop_handle,
        host_alloc,
        host_alloc_policy_flag: 0,
        host_free: noop_handle,
        host_get_device_pointer: dev_ptr,
        device_get_attribute: attr,
        pageable_attr: Some(88),
        target_query: TargetQuery::Attrs {
            major: 75,
            minor: 76,
        },
        pci_bus_id: pci,
        event_create_with_flags: create,
        event_record: hh,
        event_synchronize: noop_handle,
        event_query: noop_handle,
        stream_wait_event: wait_event,
        event_destroy: noop_handle,
        event_elapsed_time: elapsed,
        set_device: set,
        get_device: get_dev,
        func_get_param_info: None,
        param_sizes_in: Some(|code, name| param_sizes(code, name).ok()),
        func_get_attribute: None,
        mem_get_info: mem_info,
        mapping: None,
    }
}
