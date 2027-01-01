//! The plain handles callers hold: events, device buffers and slices, pinned host allocations and
//! kernel argument lists.

use std::cell::Cell;
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use coral_tcb::digest::sha256;
use crate::gpu_claim::GpuClaim;
use crate::runtime::lock;
use crate::{Handle, LoadedLibrary, DriverRuntime, VendorError};

pub(crate) mod blocks;
mod live;
pub use crate::checks::args::{KernelArgs, MAX_KERNEL_ARGS};
pub use crate::checks::read::RawAddr;
mod mapped;
pub use mapped::{
    ChunkAccess, ChunkProperties, ChunkSizes, MapRefused, MappedDeviceMemory, MappingCalls,
    MemLocation,
};

/// An event of a [`DriverRuntime`]: an index into its event table (private), so safe code can
/// neither forge a vendor handle nor use one after [`DriverRuntime::event_destroy`] (the runtime
/// refuses a destroyed or unknown index).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EventHandle(pub(crate) u64);

/// A runtime's device bind: the vendor's `set_device` and `get_device`, and the device.
pub(crate) type BindFns = (
    unsafe extern "C" fn(c_int) -> c_int,
    unsafe extern "C" fn(*mut c_int) -> c_int,
    c_int,
);

thread_local! {
    /// The `set_device` and the device this thread last made current through [`make_current`];
    /// `None` on a new thread.
    static MADE_CURRENT: Cell<Option<(usize, c_int)>> = const { Cell::new(None) };
}

/// **Make `device` current on the calling thread**: call `set_device` unless this thread's last
/// call here made this device current and the vendor's `get_device` still answers it. So a thread
/// that keeps one device makes one `set_device` call, and a device that another caller made current
/// is seen, since the vendor is asked each time.
///
/// The vendor's answer alone is not enough: on a new thread it is device 0 though no context is
/// current there. CUDA's runtime calls (`cuda...`) then make one current themselves; its driver
/// calls (`cu...`) may answer 201.
pub(crate) fn make_current(
    set: unsafe extern "C" fn(c_int) -> c_int,
    get: unsafe extern "C" fn(*mut c_int) -> c_int,
    device: c_int,
) -> Result<(), VendorError> {
    let ours = Some((set as usize, device));
    let mut current: c_int = -1;
    // SAFETY: one writable int; the caller keeps the vendor library loaded.
    if MADE_CURRENT.get() == ours && unsafe { get(&mut current) } == 0 && current == device {
        return Ok(());
    }
    // SAFETY: plain int argument; the caller keeps the vendor library loaded.
    VendorError::check(unsafe { set(device) })?;
    MADE_CURRENT.set(ours);
    Ok(())
}

/// A vendor free: device memory's, or pinned host memory's.
type FreeFn = unsafe extern "C" fn(Handle) -> c_int;

/// What a [`DriverRuntime`] shares with its buffers and mapped host allocations: the vendor `free`
/// and `host_free`, the libraries (loaded until the last owner is gone), the capture state and the
/// deferred frees. An allocation of either kind that is dropped while the runtime is open is
/// queued: a queued copy or kernel or a graph may still use it, a free is illegal inside a capture,
/// and a drop waits for no stream (HIP's own frees wait for the device). The runtime's teardown
/// waits for its streams, destroys its graphs, then frees the queue; what is dropped after that is
/// freed at once. Only one thing is freed before teardown: a block of mapped host memory whose
/// allocations were all given back while nothing ran ([`crate::Idle::give_back`]).
pub(crate) struct DeviceFree {
    free: FreeFn,
    /// The vendor's pinned host free (`cudaFreeHost` / `hipHostFree`), for [`MappedHostAlloc`]s.
    host_free: FreeFn,
    /// The vendor's `set_device` and `get_device` and the runtime's device, made current before
    /// every free.
    bind: BindFns,
    /// Whether the runtime's capture is open: read by copies and launches.
    pub(crate) capturing: AtomicBool,
    state: Mutex<FreeState>,
    /// The device ranges of the live buffers and mapped host allocations (`DriverRuntime::copy_raw`
    /// copies inside them).
    pub(crate) live: live::LiveRanges,
    _libs: Vec<LoadedLibrary>,
}

/// The deferred frees and how teardown ended: whether it has freed the queue, whether it found work
/// possibly still running (every allocation is then leaked), the queue (each allocation with the
/// vendor function that frees it), and the claim on the GPU. The claim stands here so that the GPU
/// stays claimed for as long as anything may still make a vendor call for it, such as a buffer's
/// free or a communicator's end. It is `None` once a teardown failed in part or whole: then the
/// process holds the claim to its end.
struct FreeState {
    closed: bool,
    abandoned: bool,
    /// Why teardown abandoned.
    fault: Option<VendorError>,
    deferred: Vec<(Handle, FreeFn)>,
    /// The mapped memory that was dropped, in the same way.
    mapped: Vec<mapped::Dropped>,
    claim: Option<GpuClaim>,
}

impl FreeState {
    /// Keep the GPU claimed until the process ends.
    fn keep_claim(&mut self) {
        if let Some(claim) = self.claim.take() {
            claim.keep();
        }
    }
}

/// **How a runtime's teardown ended**, for whoever closes a GPU by name, since a drop returns
/// nothing. It is taken before the drop (`DriverRuntime::teardown`) and asked after it.
#[must_use = "a teardown that gave the GPU up is told here alone"]
pub struct Teardown {
    owner: Arc<DeviceFree>,
}

impl Teardown {
    pub(crate) fn new(owner: Arc<DeviceFree>) -> Self {
        Teardown { owner }
    }

    /// **Whether nothing of the runtime runs any more**: its teardown waited for both streams and
    /// both waits succeeded.
    ///
    /// # Errors
    /// The first fault that made the teardown give the GPU up, its work possibly still running;
    /// `INVALID_VALUE` for a runtime that was abandoned before its drop, or that has not dropped
    /// yet.
    pub fn came_to_rest(self) -> Result<(), VendorError> {
        let s = lock(&self.owner.state);
        match s.fault {
            Some(fault) => Err(fault),
            None if s.closed => Ok(()),
            None => Err(VendorError::INVALID_VALUE),
        }
    }
}

/// **A runtime's device, bindable from a destructor** that may run after the runtime is borrowed
/// elsewhere (a collective communicator's teardown): it makes the runtime's device current on the
/// calling thread, and keeps the vendor libraries loaded while it lives (it shares the runtime's
/// `DeviceFree`).
#[derive(Clone)]
pub struct DeviceBind {
    owner: Arc<DeviceFree>,
}

impl DeviceBind {
    pub(crate) fn new(owner: Arc<DeviceFree>) -> Self {
        DeviceBind { owner }
    }

    /// Make the device current on the calling thread (`cudaSetDevice` / `hipSetDevice`).
    pub fn bind(&self) -> Result<(), VendorError> {
        // The vendor library stays loaded while `owner` lives.
        make_current(self.owner.bind.0, self.owner.bind.1, self.owner.bind.2)
    }

    /// **Keep the device's libraries loaded and its GPU claimed until the process ends**: called
    /// when a destructor could not destroy something of the device, which may then still exist on
    /// the GPU.
    pub fn keep(&self) {
        std::mem::forget(Arc::clone(&self.owner));
    }

    /// **The status of a vendor call that ends something made on the GPU**, handed back; a nonzero
    /// one is `keep`'s case.
    pub fn ended(&self, status: c_int) -> c_int {
        if status != 0 {
            self.keep();
        }
        status
    }

    /// The device's ordinal.
    pub fn device(&self) -> i32 {
        self.owner.bind.2
    }
}

// SAFETY: the queued handles are device pointers and pinned host pointers, valid from any host thread (vendor contract);
// the `Mutex` gates them.
unsafe impl Send for DeviceFree {}
unsafe impl Sync for DeviceFree {}

impl DeviceFree {
    /// The free state of a runtime with vendor `free` and `host_free`, device bind `bind`,
    /// libraries `libs` and claim `claim` on the device's GPU.
    pub(crate) fn new(
        free: FreeFn,
        host_free: FreeFn,
        bind: BindFns,
        libs: Vec<LoadedLibrary>,
        claim: GpuClaim,
    ) -> Self {
        let state = Mutex::new(FreeState {
            closed: false,
            abandoned: false,
            fault: None,
            deferred: Vec::new(),
            mapped: Vec::new(),
            claim: Some(claim),
        });
        DeviceFree {
            free,
            host_free,
            bind,
            capturing: AtomicBool::new(false),
            state,
            live: live::LiveRanges::default(),
            _libs: libs,
        }
    }
    /// Make the runtime's device current, then free `ptr` with the vendor's `free`: its status, or
    /// the bind's error when the device cannot be made current (then `ptr` leaks, safe, rather than
    /// be freed with another device current).
    ///
    /// # Safety
    /// `ptr` is a live allocation of the runtime that `free` releases, owned by nothing else, that
    /// no queued copy or kernel and no graph still uses.
    unsafe fn free_bound(&self, ptr: Handle, free: FreeFn) -> Result<(), VendorError> {
        make_current(self.bind.0, self.bind.1, self.bind.2)?;
        // SAFETY: the caller's contract; freed here once.
        VendorError::check(unsafe { free(ptr) })
    }
    /// Keep the GPU claimed until the process ends: something made on it could not be ended.
    pub(crate) fn keep_claim(&self) {
        lock(&self.state).keep_claim();
    }
    /// **The status of a vendor call that ends something made on the GPU**, handed back. A nonzero
    /// one keeps the GPU claimed until the process ends, since what the call should have ended may
    /// still be there. Only for a call that is not tried again, so not for a failed query or
    /// submit, a destroy that is retried, or a failed end of a capture, after which the driver is
    /// asked once more (`DriverRuntime::close_capture`).
    pub(crate) fn ended(&self, status: c_int) -> c_int {
        if status != 0 {
            self.keep_claim();
        }
        status
    }
    /// Open a capture (before the vendor call); `false`, changing nothing, if one is already open.
    pub(crate) fn begin_capture(&self) -> bool {
        !self.capturing.swap(true, Ordering::AcqRel)
    }
    /// Close the capture, or undo a [`DeviceFree::begin_capture`] whose vendor call failed.
    pub(crate) fn end_capture(&self) {
        self.capturing.store(false, Ordering::Release);
    }
    /// Free the queue and free every later drop at once (called once the runtime's streams are
    /// synced and its graphs destroyed). `live` is empty from here on: its runtime makes no copy.
    pub(crate) fn flush(&self) {
        self.live.forget_all();
        let mut s = lock(&self.state);
        s.closed = true;
        let (deferred, mapped) = (
            std::mem::take(&mut s.deferred),
            std::mem::take(&mut s.mapped),
        );
        // No vendor call runs under the lock: HIP's free may wait for work on this device that is
        // not this runtime's.
        drop(s);
        for (p, free) in deferred {
            // SAFETY: a live allocation whose only owner was dropped, after teardown synced the streams and destroyed the
            // graphs; it leaves the queue here, so a failed free leaks it and nothing frees it twice.
            if let Err(e) = unsafe { self.free_bound(p, free) } {
                self.keep_claim();
                crate::report(format_args!(
                    "coral-ffi-common: a deferred free returned {e}"
                ));
            }
        }
        for dropped in mapped {
            self.end_mapped(dropped);
        }
    }
    /// Leak the queue and every later drop (called when teardown could not wait for the device's
    /// work: a kernel may still use any allocation), and keep the GPU claimed until the process
    /// ends.
    pub(crate) fn abandon(&self) {
        let mut s = lock(&self.state);
        s.abandoned = true;
        s.mapped.clear();
        s.deferred.clear();
        s.keep_claim();
    }
    /// [`DeviceFree::abandon`], by the runtime's teardown, because of `fault`.
    pub(crate) fn abandon_for(&self, fault: VendorError) {
        self.abandon();
        lock(&self.state).fault = Some(fault);
    }
    /// Whether [`DeviceFree::abandon`] was called.
    pub(crate) fn abandoned(&self) -> bool {
        lock(&self.state).abandoned
    }
    /// **Queue the allocation `ptr` (device address `at`, freed by `free`), whose owner was just
    /// dropped, until teardown.** It calls no vendor function and waits for no stream, since a
    /// collective whose peer never joins never ends. The allocation leaks once the runtime is
    /// abandoned. Once teardown has freed the queue ([`DeviceFree::flush`]) nothing can use it, so
    /// it is freed right away.
    ///
    /// From here on `live` does not hold the address, so no copy may name it. The address is not
    /// free for reuse: until the vendor has freed it, the vendor gives it to no other allocation.
    fn release(&self, ptr: Handle, at: u64, free: FreeFn) {
        self.live.release(at);
        let mut s = lock(&self.state);
        // A second guard: an abandoned queue is never flushed, so this only keeps it from growing.
        if s.abandoned {
            return;
        }
        if !s.closed {
            s.deferred.push((ptr, free));
            return;
        }
        // `closed` never goes back, so the decision stands without the lock.
        drop(s);
        // SAFETY: `ptr` is live and owned by the dropped allocation alone; teardown synced this runtime's
        // streams, queues nothing more and destroyed its graphs, so nothing of this runtime uses it. Another runtime's
        // work is its caller's to end first (assumption `graph-buffer-liveness`).
        unsafe { self.free_now(ptr, free) }
    }

    /// **Free the pinned host memory `ptr` at once, also while the runtime is open**: for a block
    /// of which every part came back while nothing ran ([`crate::Idle::give_back`]). Inside a
    /// capture, where a free is illegal, it is queued as a dropped one is; it leaks once the
    /// runtime is abandoned.
    ///
    /// # Safety
    /// As [`DeviceFree::free_bound`].
    unsafe fn give_back(&self, ptr: Handle, free: FreeFn) {
        if self.capturing.load(Ordering::Acquire) {
            let mut s = lock(&self.state);
            if !s.abandoned {
                s.deferred.push((ptr, free));
            }
        } else if !self.abandoned() {
            // SAFETY: the caller's.
            unsafe { self.free_now(ptr, free) }
        }
    }

    /// [`DeviceFree::free_bound`], for a drop, which has no caller to tell of an error.
    ///
    /// # Safety
    /// As [`DeviceFree::free_bound`].
    unsafe fn free_now(&self, ptr: Handle, free: FreeFn) {
        // SAFETY: the caller's.
        if let Err(e) = unsafe { self.free_bound(ptr, free) } {
            // A drop has no caller to report a failed free to; the allocation leaks.
            self.keep_claim();
            crate::report(format_args!(
                "coral-ffi-common: a dropped allocation's free returned {e}"
            ));
        }
    }
}

/// **A device allocation**, released when dropped. Its memory comes back only when its runtime
/// closes (see `DeviceFree`), so a caller that needs many buffers in turn reuses them. A
/// copy by raw address ([`DriverRuntime::copy_raw`]) stays inside one live allocation. It is not
/// `Clone`, so no other owner has its bytes. It is all of what the driver gave, or one of the parts
/// that [`DriverRuntime::malloc_row`] cut it into: the driver gets it back when the last of them
/// went.
pub struct DeviceBuffer {
    ptr: Handle,
    len: usize,
    whole: Arc<Whole>,
}

/// What one call of the driver's `malloc` gave, released once, when the last buffer in it is
/// dropped.
struct Whole {
    ptr: Handle,
    owner: Arc<DeviceFree>,
}

// SAFETY: device pointers are valid from any host thread (vendor contract); `DeviceFree` is `Send + Sync`; a
// `Whole` gives its address to nobody and only frees it.
unsafe impl Send for DeviceBuffer {}
unsafe impl Send for Whole {}
unsafe impl Sync for Whole {}

impl Drop for Whole {
    fn drop(&mut self) {
        let at = self.ptr.addr() as u64;
        self.owner.live.release_whole(at);
        self.owner.release(self.ptr, at, self.owner.free);
    }
}

impl DeviceBuffer {
    /// Take ownership of a device allocation on `rt`'s device that `rt`'s vendor `free` releases.
    ///
    /// # Safety
    /// `ptr` is a live allocation of at least `len` bytes on `rt`'s device, owned by nothing else.
    pub unsafe fn from_raw(rt: &DriverRuntime, ptr: Handle, len: usize) -> Self {
        let owner = rt.device_free();
        let at = RawAddr::Device(ptr.addr() as u64);
        owner.live.hold(at, len);
        DeviceBuffer {
            ptr,
            len,
            whole: Arc::new(Whole { ptr, owner }),
        }
    }
    /// **This allocation as parts of `len` bytes, side by side**: each a buffer of its own, so a
    /// copy by raw address stays inside one of them. Bytes behind the last whole part are in none.
    /// Only such an allocation is told to the look for copies that go by one call
    /// (`LiveRanges::wholes`): nothing else on the GPU is laid for it.
    pub(crate) fn into_parts(self, len: usize) -> Vec<DeviceBuffer> {
        let count = self.len.checked_div(len).unwrap_or(0);
        let (first, whole) = (self.ptr, Arc::clone(&self.whole));
        let at = RawAddr::Device(first.addr() as u64);
        whole.owner.live.hold_whole(at, self.len);
        // Before the parts are held: the first of them begins where this one does.
        drop(self);
        (0..count)
            .map(|i| {
                let ptr = first.wrapping_byte_add(i * len);
                let at = RawAddr::Device(ptr.addr() as u64);
                whole.owner.live.hold(at, len);
                DeviceBuffer {
                    ptr,
                    len,
                    whole: Arc::clone(&whole),
                }
            })
            .collect()
    }
    /// **A checked device allocation on `rt`'s device** ([`DriverRuntime::malloc`]): binds the
    /// device, calls `f(&mut ptr, len)` and takes the pointer. Refused before the call for
    /// `len == 0`, and after it when `f` reports success with a null pointer (no null buffer is
    /// made, so none is freed).
    /// # Safety
    /// `f` is a vendor device allocation: on status 0 a non-null pointer it writes is a fresh
    /// allocation of `len` bytes on the current device that `rt`'s vendor `free` releases.
    pub unsafe fn alloc_with(
        rt: &DriverRuntime,
        len: usize,
        f: impl FnOnce(*mut Handle, usize) -> c_int,
    ) -> Result<Self, VendorError> {
        if len == 0 {
            return Err(VendorError::INVALID_VALUE);
        }
        rt.bind_device()?;
        let mut ptr: Handle = std::ptr::null_mut();
        VendorError::check(f(&mut ptr, len))?;
        if ptr.is_null() {
            return Err(VendorError::INVALID_VALUE);
        }
        // SAFETY: `ptr` is a fresh non-null allocation of `len` bytes that `rt`'s `free` releases (caller).
        Ok(unsafe { Self::from_raw(rt, ptr, len) })
    }
    /// The allocation size in bytes.
    pub fn len(&self) -> usize {
        self.len
    }
    /// Whether this allocation is zero-sized.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// The device address of byte 0.
    pub fn addr(&self) -> u64 {
        self.ptr as u64
    }
    /// The same as the vendor takes it.
    pub(crate) fn as_raw(&self) -> Handle {
        self.ptr
    }
}

impl Drop for DeviceBuffer {
    /// From here on no copy may name it (`DeviceFree::live`). Its bytes come back with its
    /// allocation.
    fn drop(&mut self) {
        self.whole.owner.live.release(self.ptr.addr() as u64);
    }
}

/// **A library handle made on device `made_on` runs on a stream of device `stream` only when they
/// are one device** (a cuBLASLt or hipBLASLt handle carries its device's state).
pub fn handle_on(made_on: &DeviceBind, stream: i32) -> Result<(), VendorError> {
    if made_on.device() == stream {
        Ok(())
    } else {
        Err(VendorError::INVALID_VALUE)
    }
}

/// `[off, off + len)` lies inside a buffer of `cap` bytes.
pub(crate) fn fits(off: usize, len: usize, cap: usize) -> bool {
    off.checked_add(len).is_some_and(|e| e <= cap)
}

/// **Mapped pinned host memory**: host bytes only by copying them in ([`MappedHostAlloc::write`])
/// or out ([`MappedHostAlloc::read`]) through raw pointers, device bytes at `dev_addr`. Safe code
/// never holds a reference into the allocation, since a device copy or kernel may be writing it at
/// any time (only the caller's own protocol says which bytes are settled); no raw host pointer
/// leaves this crate.
///
/// It is a range of a block that the driver gave (`blocks`), and holds that block. The block is
/// released once, when the last range of it is dropped, through the issuing runtime's shared free
/// state (as a [`DeviceBuffer`] is, so an error return or an unwinding panic releases it). The drop
/// waits for no stream and frees nothing while the runtime is open: the memory comes back at the
/// runtime's teardown, so a caller that needs many transfers reuses its allocations. An allocation
/// that is not needed any more can be given back before that by [`crate::Idle::give_back`].
///
/// The block leaks (is never freed) when the device cannot be made current, when teardown found
/// work possibly still running or could not make the device current (`abandon`), when the vendor
/// free fails, when an allocation of it is `std::mem::forget`-ten, when its runtime is forgotten
/// (teardown never flushes the queue), and when a panic aborts the process.
pub struct MappedHostAlloc {
    pub(crate) ptr: *mut u8,
    pub(crate) len: usize,
    pub(crate) dev: u64,
    pub(crate) device: i32,
    /// The block that it is a range of. The block's owner is the issuing runtime's free state.
    pub(crate) block: Arc<blocks::Block>,
    /// Whether it ends in [`crate::Idle::give_back`], while nothing runs.
    pub(crate) given_back: bool,
}

// SAFETY: an owned allocation, usable from any host thread; `DeviceFree` is `Send + Sync`.
unsafe impl Send for MappedHostAlloc {}

impl Drop for MappedHostAlloc {
    /// From here on no copy may name it (`DeviceFree::live`). Its bytes come back with its block.
    fn drop(&mut self) {
        self.block.owner.live.release(self.dev);
        if !self.given_back {
            self.block.dropped.store(true, Ordering::Release);
        }
    }
}

impl MappedHostAlloc {
    /// The device address of byte 0.
    pub fn dev_addr(&self) -> u64 {
        self.dev
    }
    /// The device (rank) whose address space maps it.
    pub fn device(&self) -> i32 {
        self.device
    }
    /// The allocation size in bytes.
    pub fn len(&self) -> usize {
        self.len
    }
    /// Whether this allocation is zero-sized.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// **Copy bytes `[off, off + dst.len())` out into `dst`**; refused
    /// ([`VendorError::INVALID_VALUE`], `dst` untouched) when the range does not fit. A copy, never
    /// a reference: the bytes are those the allocation held when read.
    pub fn read(&self, off: usize, dst: &mut [u8]) -> Result<(), VendorError> {
        if !fits(off, dst.len(), self.len) {
            return Err(VendorError::INVALID_VALUE);
        }
        // SAFETY: the range lies in the live allocation (checked above); `dst` is a Rust slice, so it cannot overlap
        // pinned memory no reference was ever made into.
        unsafe { std::ptr::copy_nonoverlapping(self.ptr.add(off), dst.as_mut_ptr(), dst.len()) }
        Ok(())
    }
    /// Bytes `[off, off + len)` copied into a new vector (see [`MappedHostAlloc::read`]).
    pub fn to_vec(&self, off: usize, len: usize) -> Result<Vec<u8>, VendorError> {
        if !fits(off, len, self.len) {
            return Err(VendorError::INVALID_VALUE);
        }
        let mut v = vec![0u8; len];
        self.read(off, &mut v)?;
        Ok(v)
    }
    /// Copy `src` into bytes `[off, off + src.len())`; panics when out of bounds.
    pub fn write(&mut self, off: usize, src: &[u8]) {
        assert!(
            fits(off, src.len(), self.len),
            "MappedHostAlloc::write out of bounds"
        );
        // SAFETY: the range lies in the live allocation (checked above) and cannot overlap `src`, a Rust slice.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.add(off), src.len()) }
    }
}

/// What a launch is to the driver.
impl KernelArgs {
    /// **By-value arguments as records** `(slot, length, digest)`: node read-back compares a
    /// captured launch's bytes with the digest, so that is computed only while `capturing`.
    pub(crate) fn by_value_records(&self, capturing: bool) -> Vec<(usize, usize, [u8; 32])> {
        let digest = |bytes: &[u8]| if capturing { sha256(bytes) } else { [0; 32] };
        let structs = self.blobs().iter();
        structs
            .map(|b| (b.slot(), b.bytes().len(), digest(b.bytes())))
            .collect()
    }

    /// **The launch's kernel-parameter pointer table**: one pointer an argument, to its own bytes,
    /// null after. A number's are the low ones of its word (the host is little-endian), a struct's
    /// are aligned to 128.
    pub(crate) fn pointer_table(&self) -> [*mut c_void; MAX_KERNEL_ARGS] {
        let mut table = [std::ptr::null_mut(); MAX_KERNEL_ARGS];
        for (p, word) in table.iter_mut().zip(self.words()) {
            *p = std::ptr::from_ref(word).cast_mut().cast();
        }
        for b in self.blobs() {
            table[b.slot()] = b.units().as_ptr().cast_mut().cast();
        }
        table
    }
}

/// Assumption `device-store`'s Tested-by: a buffer's address and length are the allocation's.
#[cfg(test)]
mod device_range_tests {
    use super::*;

    /// A vendor `free` that frees nothing: these buffers name no real allocation.
    unsafe extern "C" fn no_free(_: Handle) -> c_int {
        0
    }

    unsafe extern "C" fn no_bind(_: c_int) -> c_int {
        0
    }

    fn buffer(addr: usize, len: usize) -> DeviceBuffer {
        unsafe extern "C" fn no_get(_: *mut c_int) -> c_int {
            1
        }
        let owner = Arc::new(DeviceFree::new(
            no_free,
            no_free,
            (no_bind, no_get, 0),
            Vec::new(),
            crate::tests::fake_claim(),
        ));
        let ptr = std::ptr::without_provenance_mut(addr);
        DeviceBuffer {
            ptr,
            len,
            whole: Arc::new(Whole { ptr, owner }),
        }
    }

    #[test]
    fn a_buffer_says_its_address_and_length() {
        let b = buffer(0x7000_0000, 64);
        assert_eq!((b.addr(), b.len()), (0x7000_0000, 64));
    }

    /// A handle made on device 0 runs on a device-0 stream. Negative control: a device-1 stream is
    /// refused.
    #[test]
    fn handle_on_refuses_another_device() {
        let b = buffer(0x7000_0000, 64);
        let bind = DeviceBind::new(Arc::clone(&b.whole.owner));
        assert_eq!(handle_on(&bind, 0), Ok(()));
        assert_eq!(handle_on(&bind, 1), Err(VendorError::INVALID_VALUE));
    }
}
