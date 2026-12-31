//! **A recording fake vendor** for CPU runs of a backend over the real FFI layer (outside the
//! trusted base; never in a served build): [`recording_syms`] is [`fake_syms`] whose device and
//! pinned host allocations are zeroed host memory (a mapped allocation's device address is its host
//! address), whose copies move their bytes, and whose launches, copies, uploads, events and graph
//! launches are recorded in order ([`take_calls`]). Two device allocations made one after the other
//! touch (`ground`), and a copy that a driver refuses is refused here (`no_copy`); [`instantiate`]
//! is its graph instantiation, and [`lt`] the nine hipBLASLt entry points (the matmul records and
//! counts its calls, the algorithm check succeeds with workspace 0). Kernels and library calls do
//! nothing, but for what a test asks of one ([`crate::bodies`], [`crate::rccl::move_gathers`]).
//! What runs on it tests only the calls our code makes, never a kernel or the vendor's runtime.
use std::ffi::{c_int, c_uint, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

use coral_driver_ffi::{CoreSyms, Handle};

use crate::faults::{fails, Call as Fault, FAILED};
use crate::ground::{self, Whose};
use crate::test_support::fake_syms;

/// One recorded vendor call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Call {
    /// A device allocation: its address and length.
    Malloc(u64, usize),
    /// A device free.
    Free(u64),
    /// A free of a pinned host allocation.
    HostFree(u64),
    /// A kernel launch: function handle, grid, block, dynamic shared bytes, stream, the bytes of
    /// each argument at the sizes registered for its symbol ([`crate::graph::register_params`];
    /// empty when none were), and the cluster of blocks that it asked for, called or replayed.
    Launch {
        func: u64,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        stream: u64,
        args: Vec<Box<[u8]>>,
        cluster: Option<[u32; 3]>,
    },
    /// A hipBLASLt or cuBLASLt product.
    Matmul(Matmul),
    /// A copy: destination, source, length, kind, stream (its bytes moved: the fake device's memory
    /// is host memory).
    Copy {
        dst: u64,
        src: u64,
        len: usize,
        kind: i32,
        stream: u64,
    },
    /// One call for many copies on a stream, behind each of its pieces: their number, and the
    /// stream.
    CopyBatch(usize, u64),
    /// One copy in three dimensions was queued, of so many slices, on a stream. Each slice stands
    /// before it as a [`Call::Copy`].
    CopyRows(usize, u64),
    /// A copy whose source is not a device allocation (an upload from a host or staging slot): its
    /// destination and, for up to [`UPLOAD_KEEP`] bytes, the bytes it copied (empty above that; the
    /// `Copy` call has the length).
    Upload { dst: u64, bytes: Vec<u8> },
    /// An event recorded on a stream.
    EventRecord(u64, u64),
    /// A host wait for an event.
    EventSync(u64),
    /// A query of an event, made on GPU `device`, and whether the answer was that it completed.
    EventQuery {
        device: c_int,
        event: u64,
        done: bool,
    },
    /// A stream waiting for an event.
    StreamWait(u64, u64),
    /// A host wait for a stream of GPU `device`, one refused by a planted fault too.
    StreamSync { device: c_int, stream: u64 },
    /// A graph launch: executable, stream.
    GraphLaunch(u64, u64),
    /// The end of a graph's executable on GPU `device`, one refused by a planted fault too.
    GraphDestroy { device: c_int, exec: u64 },
    /// A rank's end of its communicator, which RCCL calls an abort, one refused by a planted fault
    /// too.
    CommEnd(crate::rccl::Comm),
    /// An RCCL communicator joined ([`crate::rccl`]).
    CommInit(crate::rccl::Comm),
    /// An RCCL collective or one side of a pair, enqueued ([`crate::rccl`]).
    Coll(crate::rccl::Coll),
    /// `ncclGroupStart` (`true`) or `ncclGroupEnd` (`false`).
    Group(bool),
}

/// One hipBLASLt or cuBLASLt product as the library received it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Matmul {
    /// The operands' addresses: A, B, C and D.
    pub ops: [u64; 4],
    /// The rows and columns of their layouts.
    pub shapes: [(u64, u64); 4],
    /// The workspace's address and length.
    pub workspace: (u64, usize),
    /// The stream.
    pub stream: u64,
    /// What is multiplied how.
    pub how: Product,
}

/// What a hipBLASLt or cuBLASLt product is besides its operands, as the library was told.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Product {
    /// The compute type and the scale type of its descriptor.
    pub types: [c_int; 2],
    /// The descriptor's transposes of A and B, 0 for one that was never set.
    pub trans: [u32; 2],
    /// The bits of alpha and of beta, both `f32`.
    pub scalars: [u32; 2],
    /// The element types of A, B, C and D.
    pub elements: [c_int; 4],
    /// The leading dimensions of their layouts.
    pub leads: [i64; 4],
    /// The algorithm's words: hipBLASLt's three, then zeros, or cuBLASLt's eight.
    pub algorithm: [u64; 8],
}

static CALLS: Mutex<Vec<Call>> = Mutex::new(Vec::new());
/// Whether the next call that carries operands is recorded with its first two swapped
/// ([`swap_next_words`]).
static SWAP_NEXT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// **Record the next call with its first two operands swapped** (a planted fault): the next kernel
/// launch, product, copy or collective is recorded as a vendor would see it if our wrapper had
/// passed two words the wrong way round. A test that compares what the vendor received with the
/// plan's words must refuse it.
pub fn swap_next_words() {
    SWAP_NEXT.store(true, Ordering::SeqCst);
}

/// `c` with its first two operands swapped, or `None` for a call that carries none.
fn swapped(c: &Call) -> Option<Call> {
    let mut c = c.clone();
    match &mut c {
        Call::Launch { args, .. } if args.len() > 1 => args.swap(0, 1),
        Call::Matmul(m) => m.ops.swap(0, 1),
        Call::Copy { dst, src, .. } => std::mem::swap(dst, src),
        Call::Coll(x) => std::mem::swap(&mut x.send, &mut x.recv),
        _ => return None,
    }
    Some(c)
}
/// The code the next queuing call (a launch, a copy, a stream wait or a graph launch) returns after
/// it is recorded and done; 0: none. Set by [`fail_next`], taken by the first such call.
static FAIL_NEXT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// **Make the next queuing call fail with `code` after it took effect**: it is recorded (and a copy
/// moves its bytes) as if the vendor queued it, and then returns `code`, as a vendor may report an
/// error of a call that was queued (or of earlier work). With it a test checks that a backend then
/// treats the call as possibly in flight.
pub fn fail_next(code: c_int) {
    FAIL_NEXT.store(code, Ordering::SeqCst);
}

/// The code a queuing call returns: the one [`fail_next`] set, once, else 0.
pub(crate) fn queued_status() -> c_int {
    FAIL_NEXT.swap(0, Ordering::SeqCst)
}
static NEXT_EVENT: AtomicU64 = AtomicU64::new(0xe000_0000);
/// The flags that each event was created with.
static EVENT_FLAGS: Mutex<BTreeMap<u64, c_uint>> = Mutex::new(BTreeMap::new());

/// A new event with these flags, as the runtime's own call makes it.
pub fn new_event(flags: c_uint) -> u64 {
    let e = NEXT_EVENT.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut all) = EVENT_FLAGS.lock() {
        all.insert(e, flags);
    }
    e
}

/// The flags that event `e` was created with; `None` for one that this fake did not make.
pub fn event_flags(e: u64) -> Option<c_uint> {
    EVENT_FLAGS.lock().ok()?.get(&e).copied()
}

/// Whether the calls are dropped ([`keep_no_calls`]).
static DROPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// **Keep no call from here on**, for a program that runs long and never asks for them: a call
/// holds up to a megabyte of what it uploads ([`UPLOAD_KEEP`]). It is for the whole process.
pub fn keep_no_calls() {
    DROPS.store(true, Ordering::SeqCst);
    take_calls();
}

pub(crate) fn push(c: Call) {
    if DROPS.load(Ordering::SeqCst) {
        return;
    }
    let planted = if SWAP_NEXT.load(Ordering::SeqCst) {
        swapped(&c)
    } else {
        None
    };
    if planted.is_some() {
        SWAP_NEXT.store(false, Ordering::SeqCst);
    }
    let c = planted.unwrap_or(c);
    if let Ok(mut v) = CALLS.lock() {
        v.push(c);
    }
}

/// Every call recorded since the last take, in order, left in place (tests that run at once share
/// the recorder).
pub fn calls_so_far() -> Vec<Call> {
    CALLS.lock().map(|v| v.clone()).unwrap_or_default()
}

/// Every call recorded since the last take, in order.
pub fn take_calls() -> Vec<Call> {
    CALLS
        .lock()
        .map(|mut v| std::mem::take(&mut *v))
        .unwrap_or_default()
}

/// Live device allocations: address -> length. Each is zeroed host memory, so a copy really moves
/// bytes and a readback returns what was uploaded or copied there.
static LIVE: Mutex<BTreeMap<u64, usize>> = Mutex::new(BTreeMap::new());
/// The device each live device allocation was made on (the thread's current device at `malloc`).
static DEVICE_OF: Mutex<BTreeMap<u64, c_int>> = Mutex::new(BTreeMap::new());
/// Live pinned host allocations: address -> length.
static HOST: Mutex<BTreeMap<u64, usize>> = Mutex::new(BTreeMap::new());
/// Bytes held by live fake allocations (device and pinned host), for a failure's message.
static TOTAL: AtomicU64 = AtomicU64::new(0);
/// The largest upload whose bytes the recorder keeps ([`Call::Upload`]).
pub const UPLOAD_KEEP: usize = 1 << 20;

/// A zeroed, 256-aligned allocation of `len` bytes of `whose`, right after the last one
/// ([`crate::ground`]; pages never touched cost no memory), registered in `map`, or a printed
/// failure naming its size and the bytes held so far.
fn zeroed(
    len: usize,
    whose: Whose,
    map: &Mutex<BTreeMap<u64, usize>>,
    what: &str,
) -> Option<*mut u8> {
    match ground::take(whose, len) {
        Some(m) => {
            if let Ok(mut live) = map.lock() {
                live.insert(m as u64, len.max(1));
            }
            TOTAL.fetch_add(len.max(1) as u64, Ordering::Relaxed);
            Some(m)
        }
        None => {
            eprintln!(
                "fake driver: {what} of {len} bytes refused (the system gave no addresses; {} bytes held so far): check the address-space limit",
                TOTAL.load(Ordering::Relaxed)
            );
            None
        }
    }
}

/// Free `p` if `map` holds it.
fn release(p: Handle, map: &Mutex<BTreeMap<u64, usize>>) {
    if let Some(len) = map
        .lock()
        .ok()
        .and_then(|mut live| live.remove(&(p as u64)))
    {
        TOTAL.fetch_sub(len as u64, Ordering::Relaxed);
        // SAFETY: `zeroed` had `p` from there with this length, and it is freed once: it is out of the map above.
        unsafe { ground::give_back(p as u64, len) };
    }
}

/// How `len` bytes from `a` on lie in the memory that the driver gave out: `Some(true)`, whole in
/// one allocation; `Some(false)`, partly in one or over the border of two; `None`, in none.
fn lies(a: u64, len: usize) -> Option<bool> {
    if let Some(whole) = crate::mapped::lies(a, len) {
        return Some(whole);
    }
    let end = a.checked_add(len as u64)?;
    [&LIVE, &HOST].into_iter().find_map(|map| {
        let map = map.lock().ok()?;
        let (base, held) = map.range(..end).next_back()?;
        let its_end = base + *held as u64;
        (a < its_end).then_some(*base <= a && end <= its_end)
    })
}

/// **Why a driver does not take a copy**, if it does not.
///
/// - A range that is not whole in one allocation. AMD's HIP returns `hipErrorInvalidValue` for more
///   bytes than its allocation has from there on (`ihipMemcpy_validate_memory`,
///   clr/hipamd/src/hip_memory.cpp). NVIDIA's text refuses a range that is partly memory it knows,
///   with `CUDA_ERROR_INVALID_VALUE` (`cudaMemcpyAsync`, CUDA Runtime API); of two buffers of a GPU
///   that touch it says nothing, so nobody may rely on that.
/// - A copy to a device whose target is none of its memory, or from one whose source is none: HIP
///   returns the same (`ihipMemcpy`), and NVIDIA calls it undefined.
/// - No address, or neither side the driver's, unless the call may be between two places of the
///   host.
///
/// Not refused: 0 bytes. HIP returns success and does nothing, and NVIDIA's text does not speak of
/// it.
fn no_copy(dst: u64, src: u64, len: usize, kind: c_int) -> Option<&'static str> {
    if len == 0 {
        return None;
    }
    if dst == 0 || src == 0 {
        return Some("no address");
    }
    let (to, from) = (lies(dst, len), lies(src, len));
    match kind {
        _ if to == Some(false) => Some("its target is not whole in one allocation"),
        _ if from == Some(false) => Some("its source is not whole in one allocation"),
        TO_DEVICE if to.is_none() => Some("its target is no memory of the driver's"),
        FROM_DEVICE if from.is_none() => Some("its source is no memory of the driver's"),
        ON_HOST | ANY => None,
        _ if to.is_none() && from.is_none() => Some("neither side is memory of the driver's"),
        _ => None,
    }
}
/// The kinds of a copy, one numbering for both vendors (`hipMemcpyKind`, `cudaMemcpyKind`).
const ON_HOST: c_int = 0;
const TO_DEVICE: c_int = 1;
const FROM_DEVICE: c_int = 2;
const ANY: c_int = 4;
/// `hipErrorInvalidValue` and `cudaErrorInvalidValue`.
const INVALID_VALUE: c_int = 1;

/// Whether `a` is inside a live device allocation, or in a mapped chunk.
fn is_device(a: u64) -> bool {
    LIVE.lock().is_ok_and(|m| {
        m.range(..=a)
            .next_back()
            .is_some_and(|(b, l)| a < b + *l as u64)
    }) || crate::mapped::around(a).is_some()
}

/// Whether `a` is inside a live pinned host allocation: one the runtime made and has not freed.
pub fn is_host_allocation(a: u64) -> bool {
    HOST.lock().is_ok_and(|m| {
        m.range(..=a)
            .next_back()
            .is_some_and(|(b, l)| a < b + *l as u64)
    })
}

/// The GPU whose memory `a` is in, if it is a GPU's.
pub fn gpu_of(a: u64) -> Option<c_int> {
    allocation_of(a).map(|(_, _, gpu)| gpu)
}

/// The live device allocations of GPU `device`, in address order: the first byte and the length of
/// each.
pub fn allocations_on(device: c_int) -> Vec<(u64, usize)> {
    let (Ok(live), Ok(on)) = (LIVE.lock(), DEVICE_OF.lock()) else {
        return vec![];
    };
    live.iter()
        .filter(|(base, _)| on.get(base) == Some(&device))
        .map(|(b, l)| (*b, *l))
        .collect()
}

/// The live device allocation holding `a`: its first byte, its length and the device it was made
/// on. Mapped chunks that stand side by side are one.
pub(crate) fn allocation_of(a: u64) -> Option<(u64, usize, c_int)> {
    let live = LIVE
        .lock()
        .ok()?
        .range(..=a)
        .next_back()
        .filter(|(b, l)| a < **b + **l as u64)
        .map(|(b, l)| (*b, *l));
    let Some((base, len)) = live else {
        return crate::mapped::around(a);
    };
    let dev = DEVICE_OF.lock().ok()?.get(&base).copied()?;
    Some((base, len, dev))
}

unsafe extern "C" fn malloc(p: *mut Handle, len: usize) -> c_int {
    let Some(m) = zeroed(
        len,
        Whose::Gpu(crate::test_support::current_device()),
        &LIVE,
        "a device allocation",
    ) else {
        return 2;
    };
    // SAFETY: the runtime passes one writable pointer.
    unsafe { *p = m.cast() };
    if let Ok(mut d) = DEVICE_OF.lock() {
        d.insert(m as u64, crate::test_support::current_device());
    }
    if let Ok(mut f) = FRESH.lock() {
        f.insert(m as u64);
    }
    push(Call::Malloc(m as u64, len));
    0
}
/// The device allocations that nobody has set yet. The system gave their memory with zeros in it.
static FRESH: Mutex<BTreeSet<u64>> = Mutex::new(BTreeSet::new());

thread_local! {
    /// This thread asked for zeros and has not waited since: its next wait for a stream is for them
    /// ([`stream_sync`]).
    static ZEROS: Cell<bool> = const { Cell::new(false) };
}

/// `cudaMemsetAsync` / `hipMemsetAsync`. A range that is not whole in one device allocation is
/// refused. **Zeros over the whole of an allocation that is new touch nothing**, since its memory
/// has them already: a pretend GPU has as many bytes as a real one, and the machine under it has
/// them only for the pages that somebody touched.
unsafe extern "C" fn memset(p: Handle, byte: c_int, len: usize, _: Handle) -> c_int {
    let at = p as u64;
    let Some((base, held, _)) =
        allocation_of(at).filter(|(base, held, _)| at - base + len as u64 <= *held as u64)
    else {
        eprintln!(
            "fake driver: {len} bytes from {p:?} on are not to be set: they are not whole in one device allocation"
        );
        return INVALID_VALUE;
    };
    let fresh = FRESH.lock().is_ok_and(|mut f| f.remove(&base));
    if !(fresh && byte == 0 && at == base && len == held) {
        // SAFETY: the range lies in one live allocation, which is host memory here (checked above).
        unsafe { std::ptr::write_bytes(p.cast::<u8>(), byte.to_le_bytes()[0], len) };
    }
    ZEROS.set(true);
    0
}
unsafe extern "C" fn free(p: Handle) -> c_int {
    let device = DEVICE_OF
        .lock()
        .ok()
        .and_then(|mut d| d.remove(&(p as u64)));
    if let Some(d) = device {
        crate::rccl::hang::on_gone(p as u64, d);
    }
    if let Ok(mut f) = FRESH.lock() {
        f.remove(&(p as u64));
    }
    release(p, &LIVE);
    push(Call::Free(p as u64));
    0
}
/// **How many pinned allocations a process holds at once at most**: the next one is refused,
/// however small. Linux gives a process 65,530 mappings (`vm.max_map_count`), and AMD's driver
/// makes one for a pinned allocation: on an MI210 it gave some 65,300 of 128 KiB and refused the
/// next with code 2, and gave all 349 that were asked of 64 MiB. Of smaller ones it gave some more,
/// and of NVIDIA's nobody has seen it: here both hold to one number. So a program that pins a
/// buffer for each small thing it keeps is refused before it is on a card.
pub const MOST_PINNED: usize = 64_999;

unsafe extern "C" fn host_alloc(p: *mut Handle, len: usize, _: c_uint) -> c_int {
    let held = HOST.lock().map_or(MOST_PINNED, |m| m.len());
    if held >= MOST_PINNED {
        eprintln!("fake driver: a pinned host allocation of {len} bytes refused: {held} are held");
        return 2;
    }
    let Some(m) = zeroed(len, Whose::Host, &HOST, "a pinned host allocation") else {
        return 2;
    };
    // SAFETY: the runtime passes one writable pointer.
    unsafe { *p = m.cast() };
    0
}
unsafe extern "C" fn host_free(p: Handle) -> c_int {
    release(p, &HOST);
    push(Call::HostFree(p as u64));
    0
}
/// A mapped pinned allocation's device address is its host address (the fake device's memory is
/// host memory).
unsafe extern "C" fn dev_ptr(d: *mut Handle, h: Handle, _: c_uint) -> c_int {
    // SAFETY: the runtime passes one writable pointer.
    unsafe { *d = h };
    0
}
/// A stream of its own handle, so that two streams (of one device or of two) never share a capture.
unsafe extern "C" fn stream_create(p: *mut Handle, _: c_uint) -> c_int {
    static NEXT: AtomicU64 = AtomicU64::new(0xc000_0000);
    // SAFETY: the runtime passes one writable pointer.
    unsafe { *p = NEXT.fetch_add(1, Ordering::Relaxed) as Handle };
    0
}
unsafe extern "C" fn event_create(p: *mut Handle, flags: c_uint) -> c_int {
    // SAFETY: the runtime passes one writable pointer.
    unsafe { *p = new_event(flags) as Handle };
    0
}
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn launch(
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
    _: *mut Handle,
) -> c_int {
    let _call = crate::host_time::inside(true);
    launch_in(
        f,
        ([gx, gy, gz], [bx, by, bz]),
        shared,
        stream,
        params,
        None,
    )
}
/// A launch of function `f` with a grid and a block, in `cluster` if there is one.
pub(crate) fn launch_in(
    f: Handle,
    (grid, block): ([u32; 3], [u32; 3]),
    shared: u32,
    stream: Handle,
    params: *mut Handle,
    cluster: Option<[u32; 3]>,
) -> c_int {
    // Inside a capture the launch adds a kernel node (with a copy of its arguments); a replay of
    // the graph records it.
    if crate::graph::capture_launch(stream, f as u64, grid, block, shared, params, cluster) {
        return 0;
    }
    if fails(Fault::Launch) {
        return FAILED;
    }
    let args = crate::graph::arguments(f as u64, params);
    crate::hang::queued(stream as u64);
    match launched(
        f as u64,
        (grid, block),
        shared,
        stream as u64,
        args,
        cluster,
    ) {
        0 => queued_status(),
        refused => refused,
    }
}
/// A launch that runs now, called or replayed: recorded, then the kernel's body if it has one
/// ([`crate::bodies`]), whose answer this is; no body behind work that hangs ([`crate::hang`]).
pub(crate) fn launched(
    func: u64,
    (grid, block): ([u32; 3], [u32; 3]),
    shared: u32,
    stream: u64,
    args: Vec<Box<[u8]>>,
    cluster: Option<[u32; 3]>,
) -> c_int {
    if let Some(refused) = crate::mapped::wrong_argument(&args) {
        return refused;
    }
    push(Call::Launch {
        func,
        grid,
        block,
        shared,
        stream,
        args: args.clone(),
        cluster,
    });
    if crate::hang::blocked_by_hang(stream) {
        return 0;
    }
    use crate::rccl::behind::{then, Work};
    then(stream, Work::Body(func, grid, args))
}
/// The next copy out of `.0` moves the bytes at `.1` instead ([`misread_next`]).
static MISREAD: Mutex<Option<(u64, u64)>> = Mutex::new(None);

/// **The next copy out of `src` moves the bytes at `other` instead** (a planted fault), recorded as
/// the copy that was asked for: a readback that brings another buffer's words. `other` must be live
/// fake device memory of the copy's length.
pub fn misread_next(src: u64, other: u64) {
    if let Ok(mut m) = MISREAD.lock() {
        *m = Some((src, other));
    }
}

/// Where a copy of `len` bytes out of `src` really reads.
fn read_from(src: u64, len: usize) -> u64 {
    let Ok(mut m) = MISREAD.lock() else {
        return src;
    };
    let Some((_, other)) = m.take_if(|(from, _)| *from == src) else {
        return src;
    };
    match allocation_of(other) {
        Some((base, held, _)) if other - base + len as u64 <= held as u64 => other,
        _ => src,
    }
}

/// **The copy's bytes.** Into fake GPU memory they go page by page, and a page that holds them
/// already is not written: that memory takes no room before it is written ([`crate::ground`]), so
/// the zeros of a made-up checkpoint take none on a fake GPU. (Three servers of three layers of
/// Qwen3.6 side by side hold 23 to 27 GB so while they load, and 54 GB if every page is written.)
///
/// # Safety
/// As [`std::ptr::copy`], and where `to` is fake GPU memory also: the `len` bytes at `from` are
/// initialized, and those at `to` lie in one live allocation ([`no_copy`] saw to it). Such memory
/// may be read before it is written: [`crate::ground`] maps it readable, and it is zeros then.
unsafe fn put(from: *const u8, to: *mut u8, len: usize) {
    const PAGE: usize = 4096;
    let (a, b) = (from as usize, to as usize);
    if !is_device(to as u64) || (a < b + len && b < a + len) {
        // SAFETY: the caller's.
        return unsafe { std::ptr::copy(from, to, len) };
    }
    let mut at = 0;
    while at < len {
        let n = (PAGE - (b + at) % PAGE).min(len - at);
        // SAFETY: `at + n` is at most `len`, and the ranges do not overlap. Both are initialized and readable: the source by the caller's word, the target as above.
        unsafe {
            let (f, t) = (from.add(at), to.add(at));
            if std::slice::from_raw_parts(f, n) != std::slice::from_raw_parts(t, n) {
                std::ptr::copy_nonoverlapping(f, t, n);
            }
        }
        at += n;
    }
}
unsafe extern "C" fn copy(
    dst: Handle,
    src: *const c_void,
    len: usize,
    kind: c_int,
    stream: Handle,
) -> c_int {
    let _call = crate::host_time::inside(true);
    if fails(Fault::Copy) {
        return FAILED;
    }
    if let Some(why) = no_copy(dst as u64, src as u64, len, kind) {
        eprintln!("fake driver: a copy of {len} bytes from {src:?} to {dst:?}, of kind {kind}, is refused: {why}");
        return INVALID_VALUE;
    }
    crate::gpu_time::copies(stream as u64);
    if len > 0 {
        if !is_device(src as u64) {
            let bytes = if len <= UPLOAD_KEEP {
                // SAFETY: the runtime checked `src` is `len` readable bytes (a host or staging slot).
                unsafe { std::slice::from_raw_parts(src.cast::<u8>(), len) }.to_vec()
            } else {
                Vec::new()
            };
            push(Call::Upload {
                dst: dst as u64,
                bytes,
            });
            // SAFETY: as above.
            crate::rccl::fused::on_copy(dst as u64, unsafe {
                std::slice::from_raw_parts(src.cast::<u8>(), len)
            });
        }
        let from = read_from(src as u64, len) as *const u8;
        let (from, to) = (from as usize, dst as usize);
        // SAFETY: both ranges are host memory the runtime checked (a device allocation is host memory here), or `from` is a
        // planted misread's, inside one live allocation; the runtime refuses overlapping copies (`raw_copy_ok`). Behind a gather
        // the bytes move later, and until then the runtime keeps both ranges, as it does for a GPU.
        let moves = move || unsafe { put(from as *const u8, to as *mut u8, len) };
        crate::rccl::behind::then(
            stream as u64,
            crate::rccl::behind::Work::Copy(Box::new(moves)),
        );
    }
    push(Call::Copy {
        dst: dst as u64,
        src: src as u64,
        len,
        kind,
        stream: stream as u64,
    });
    queued_status()
}
type CopyFn = unsafe extern "C" fn(Handle, *const c_void, usize, c_int, Handle) -> c_int;
static PIECES_BY: std::sync::OnceLock<CopyFn> = std::sync::OnceLock::new();

/// **Each piece of a call for many copies goes by `copy` from now on**, a test's own entry point
/// for one copy, which it puts in front of the recorder's: so it sees every piece, as those of
/// plain copies. The first one given stays.
pub fn pieces_go_by(copy: CopyFn) {
    let _first = PIECES_BY.set(copy);
}

/// One call for many copies: the last piece first, as the driver may take them in any order, each
/// by [`pieces_go_by`]. A call that does not ask for the stream's order is refused.
#[allow(clippy::too_many_arguments, reason = "the vendor's signature")]
unsafe extern "C" fn copy_batch(
    to: *mut Handle,
    from: *mut Handle,
    sizes: *mut usize,
    count: usize,
    attributes: *mut coral_driver_ffi::CopyAttributes,
    holds_from: *mut usize,
    num_attrs: usize,
    _fail_at: *mut usize,
    stream: Handle,
) -> c_int {
    // SAFETY: the runtime passes one attribute and one number.
    let in_order = num_attrs == 1
        && unsafe { (*attributes, *holds_from) } == (coral_driver_ffi::CopyAttributes::STREAM, 0);
    if !in_order || count == 0 || count > coral_driver_ffi::BATCH {
        return INVALID_VALUE;
    }
    let one = PIECES_BY.get().copied().unwrap_or(copy);
    for i in (0..count).rev() {
        // SAFETY: the runtime passes three lists of `count` entries, whose ranges it checked as those of a copy alone.
        let st = unsafe {
            one(
                *to.add(i),
                (*from.add(i)).cast_const(),
                *sizes.add(i),
                4,
                stream,
            )
        };
        if st != 0 {
            return st;
        }
    }
    push(Call::CopyBatch(count, stream as u64));
    0
}
/// **One copy in three dimensions** (`cuMemcpy3DAsync`), slice by slice, the last one first, each
/// by [`pieces_go_by`]: so whoever watches copies sees each slice where cuda.h says that it lies,
/// worked out here and not by our binding. Refused by name: what cuda.h refuses (a pitch under the
/// width, a side with no memory), slices of more than one row, which nothing here asks for, and a
/// side whose slices do not all lie in one allocation, of which NVIDIA's text says nothing.
///
/// # Safety
/// As the vendor's: `c` is a readable `CUDA_MEMCPY3D`, and each slice of it a range that the caller
/// may copy.
pub unsafe extern "C" fn copy_rows(c: *const coral_driver_ffi::Copy3d, stream: Handle) -> c_int {
    // SAFETY: the caller's.
    let c = unsafe { *c };
    let first = |side: &coral_driver_ffi::Copy3dSide| match side.kind {
        1 => side.host as usize,
        2 => usize::try_from(side.device).unwrap_or(0),
        _ => 0,
    };
    let far = |side: &coral_driver_ffi::Copy3dSide| side.height * side.pitch;
    let whole = |side: &coral_driver_ffi::Copy3dSide| {
        lies(
            first(side) as u64,
            c.depth.saturating_sub(1) * far(side) + c.width,
        ) == Some(true)
    };
    let sides = [&c.src, &c.dst];
    let why =
        if c.height != 1 || c.depth == 0 || c.width == 0 || sides.iter().any(|s| s.first != [0; 4])
        {
            Some("it is not some rows of bytes, one a slice")
        } else if sides
            .iter()
            .any(|s| s.pitch < c.width || s.height < c.height)
        {
            Some("a pitch or a height is under its row's or slice's")
        } else if sides
            .iter()
            .any(|s| !s.array.is_null() || !s.reserved.is_null() || first(s) == 0)
        {
            Some("a side is no plain memory")
        } else if !sides.into_iter().all(whole) {
            Some("a side is not whole in one allocation")
        } else {
            None
        };
    if let Some(why) = why {
        eprintln!(
            "fake driver: a copy of {} slices of {} bytes is refused: {why}",
            c.depth, c.width
        );
        return INVALID_VALUE;
    }
    let one = PIECES_BY.get().copied().unwrap_or(copy);
    for z in (0..c.depth).rev() {
        let to = std::ptr::with_exposed_provenance_mut(first(&c.dst) + z * far(&c.dst));
        let from = std::ptr::with_exposed_provenance(first(&c.src) + z * far(&c.src));
        // SAFETY: the caller's; the slice lies in an allocation on each side, asked above.
        let st = unsafe { one(to, from, c.width, 4, stream) };
        if st != 0 {
            return st;
        }
    }
    push(Call::CopyRows(c.depth, stream as u64));
    0
}
unsafe extern "C" fn record(e: Handle, s: Handle) -> c_int {
    let _call = crate::host_time::inside(true);
    // Inside a capture it is no event of the GPU: nobody can wait for it but the capture's own
    // streams.
    if crate::graph::capture_record(e as u64, s) {
        return 0;
    }
    push(Call::EventRecord(e as u64, s as u64));
    crate::gpu_time::stamp(e as u64, s as u64);
    crate::host_time::stamp(e as u64, s as u64);
    crate::rccl::on_record(e as u64, s as u64);
    crate::hang::on_record(e as u64, s as u64);
    0
}
/// A host wait for an event: it fails by name when a collective it covers misses a half
/// (`crate::rccl`).
unsafe extern "C" fn sync(e: Handle) -> c_int {
    let _call = crate::host_time::inside(false);
    push(Call::EventSync(e as u64));
    if fails(Fault::EventWait) {
        return FAILED;
    }
    crate::gpu_time::wait(e as u64);
    crate::host_time::wait(e as u64);
    crate::hang::wait_event(e as u64);
    crate::rccl::wait_event(e as u64)
}
/// `hipErrorNotReady` and `cudaErrorNotReady`: an event whose collective misses a half is not done.
const NOT_READY: c_int = 600;
/// A query: not ready while a collective it covers misses a half, an error by name once that
/// outlasts the grace.
unsafe extern "C" fn query(e: Handle) -> c_int {
    let _call = crate::host_time::inside(false);
    let status = if fails(Fault::EventWait) {
        FAILED
    } else if crate::gpu_time::is_pending(e as u64)
        || crate::host_time::is_pending(e as u64)
        || crate::hang::event(e as u64)
    {
        NOT_READY
    } else {
        crate::rccl::query_event(e as u64, NOT_READY)
    };
    push(Call::EventQuery {
        device: crate::test_support::current_device(),
        event: e as u64,
        done: status == 0,
    });
    status
}
unsafe extern "C" fn wait(s: Handle, e: Handle, _: c_uint) -> c_int {
    let _call = crate::host_time::inside(true);
    if let Some(answer) = crate::graph::capture_wait(s, e as u64) {
        return answer;
    }
    push(Call::StreamWait(s as u64, e as u64));
    crate::host_time::stream_waits(s as u64, e as u64);
    crate::rccl::on_stream_wait(s as u64, e as u64);
    crate::hang::on_stream_wait(s as u64, e as u64);
    queued_status()
}
/// A host wait for a stream: as an event sync, over every collective issued or waited for on it.
/// **The one behind new memory is part of giving it out** (`DriverRuntime::malloc` asks for zeros
/// and waits for them): it is not on the list of calls and meets no planted fault, for both speak
/// of the waits for a GPU's work. It waits for that work all the same, if there is any.
unsafe extern "C" fn stream_sync(s: Handle) -> c_int {
    let _call = crate::host_time::inside(false);
    if !ZEROS.replace(false) {
        push(Call::StreamSync {
            device: crate::test_support::current_device(),
            stream: s as u64,
        });
        if fails(Fault::StreamWait) {
            return FAILED;
        }
    }
    crate::host_time::wait_stream(s as u64);
    crate::hang::wait_stream(s as u64);
    crate::rccl::wait_stream(s as u64)
}
/// The code object of each kernel function, by its place among those the process loaded.
static CODE_OF: Mutex<BTreeMap<u64, u64>> = Mutex::new(BTreeMap::new());
/// How many code objects were loaded.
static MODULES: AtomicU64 = AtomicU64::new(0);

/// How many code objects the process has loaded.
pub fn modules() -> u64 {
    MODULES.load(Ordering::SeqCst)
}

/// **The code object that function `func` of a launch is of**: its place among all that the process
/// loaded, from 0.
pub fn code_of(func: u64) -> Option<u64> {
    CODE_OF.lock().ok()?.get(&func).copied()
}

unsafe extern "C" fn func(p: *mut Handle, module: Handle, name: *const std::ffi::c_char) -> c_int {
    static NEXT: AtomicU64 = AtomicU64::new(0xf000_0000);
    let f = NEXT.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut m) = CODE_OF.lock() {
        m.insert(f, (module as u64).wrapping_sub(MODULE));
    }
    if !name.is_null() {
        // SAFETY: the runtime passes the symbol as a NUL-terminated string.
        let symbol = unsafe { std::ffi::CStr::from_ptr(name) }
            .to_string_lossy()
            .into_owned();
        crate::graph::name_function(f, symbol);
    }
    // SAFETY: the runtime passes one writable pointer.
    unsafe { *p = f as Handle };
    0
}
/// The first code object's handle.
const MODULE: u64 = 0xd000_0000;
unsafe extern "C" fn module(p: *mut Handle, _: *const c_void) -> c_int {
    // SAFETY: the runtime passes one writable pointer.
    unsafe { *p = (MODULE + MODULES.fetch_add(1, Ordering::SeqCst)) as Handle };
    0
}
unsafe extern "C" fn mem_info(free: *mut usize, total: *mut usize) -> c_int {
    // SAFETY: the runtime passes two writable sizes.
    unsafe {
        *free = 60 << 30;
        *total = 64 << 30;
    }
    0
}

/// **The recording fake vendor's entry points**: [`fake_syms`] with distinct device address ranges
/// and every launch, copy, event and graph launch recorded.
pub fn recording_syms() -> CoreSyms {
    let mut s = fake_syms();
    s.malloc = malloc;
    s.memset_async = memset;
    s.free = free;
    s.stream_create_with_flags = stream_create;
    s.event_create_with_flags = event_create;
    s.launch_kernel = launch;
    s.memcpy = copy;
    s.memcpy_batch = Some(copy_batch);
    s.event_record = record;
    s.event_synchronize = sync;
    s.stream_synchronize = stream_sync;
    s.event_query = query;
    s.event_elapsed_time = crate::gpu_time::elapsed;
    s.stream_wait_event = wait;
    s.graph_launch = crate::graph::launch;
    s.stream_begin_capture = crate::graph::begin;
    s.stream_end_capture = crate::graph::end;
    s.stream_get_capture_info = crate::graph::info;
    s.graph_get_nodes = crate::graph::get_nodes;
    s.graph_node_get_type = crate::graph::node_type;
    s.graph_get_edges = coral_driver_ffi::GetEdges::Plain(crate::graph::get_edges);
    s.graph_kernel_node_get_params = crate::graph::kernel_params;
    s.graph_destroy = crate::graph::destroy;
    s.graph_exec_destroy = crate::graph::exec_destroy;
    s.module_get_function = func;
    s.module_load_data = module;
    s.mem_get_info = mem_info;
    s.host_alloc = host_alloc;
    s.host_free = host_free;
    s.host_get_device_pointer = dev_ptr;
    s
}

/// The fake graph instantiation: an executable of the captured graph ([`crate::graph`]), which its
/// launch replays.
///
/// # Safety
/// Called only by the runtime or a backend through the vendor table: each pointer argument is the
/// call's own out-pointer or handle.
pub unsafe extern "C" fn instantiate(
    e: *mut Handle,
    g: Handle,
    a: *mut Handle,
    b: *mut std::ffi::c_char,
    n: usize,
) -> c_int {
    // SAFETY: the caller's contract, passed on.
    unsafe { crate::graph::instantiate(e, g, a, b, n) }
}

/// The fake's `hipGraphRemoveDependencies` ([`crate::graph::BadRemoval`] makes it go wrong).
///
/// # Safety
/// Called only by the runtime through the vendor table: `from` and `to` are arrays of `n` node
/// handles each.
pub unsafe extern "C" fn remove_edges(
    graph: Handle,
    from: *const Handle,
    to: *const Handle,
    n: usize,
) -> c_int {
    // SAFETY: the caller's contract, passed on.
    unsafe { crate::graph::remove_edges(graph, from, to, n) }
}

/// **The nine hipBLASLt entry points**, each with the C signature the pinned library exports.
pub mod lt {
    use super::{push, Call, Matmul, Product};
    use std::collections::BTreeMap;
    use std::ffi::{c_int, c_void};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;

    type P = *mut c_void;
    type C = *const c_void;

    static MATMULS: AtomicU64 = AtomicU64::new(0);
    /// The element type, the rows, the columns and the leading dimension of each layout made, by
    /// handle (a destroyed layout stays: no handle is given twice).
    static LAYOUTS: Mutex<BTreeMap<u64, (c_int, u64, u64, i64)>> = Mutex::new(BTreeMap::new());
    /// What each descriptor made says of its product (its types and transposes), by handle.
    static DESCRIPTORS: Mutex<BTreeMap<u64, Product>> = Mutex::new(BTreeMap::new());

    static CREATED_ON: Mutex<Vec<c_int>> = Mutex::new(Vec::new());

    /// The device that was current at each handle's creation, in order.
    pub fn created_on() -> Vec<c_int> {
        CREATED_ON.lock().map(|on| on.clone()).unwrap_or_default()
    }

    /// How many matmuls ran since the process started.
    pub fn matmuls() -> u64 {
        MATMULS.load(Ordering::Relaxed)
    }

    /// Product `m` ran, called now or by a graph replay: recorded and counted.
    pub(crate) fn ran(m: Matmul) {
        push(Call::Matmul(m));
        MATMULS.fetch_add(1, Ordering::Relaxed);
    }

    /// `hipblasLtCreate`.
    ///
    /// # Safety
    /// Called only by the runtime or a backend through the vendor table: each pointer argument is
    /// the call's own out-pointer or handle.
    pub unsafe extern "C" fn create(p: *mut P) -> c_int {
        if let Ok(mut on) = CREATED_ON.lock() {
            on.push(crate::test_support::current_device());
        }
        // SAFETY: one writable pointer.
        unsafe { *p = 0x4c00 as P };
        0
    }
    /// `hipblasLtDestroy`, `hipblasLtMatmulDescDestroy`, `hipblasLtMatrixLayoutDestroy`.
    ///
    /// # Safety
    /// Called only by the runtime or a backend through the vendor table: each pointer argument is
    /// the call's own out-pointer or handle.
    pub unsafe extern "C" fn destroy(_: P) -> c_int {
        0
    }
    /// `hipblasLtMatmul`: recorded and counted, nothing written.
    ///
    /// # Safety
    /// Called only by the runtime or a backend through the vendor table: each pointer argument is
    /// the call's own out-pointer or handle.
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "C" fn matmul(
        _: P,
        descriptor: P,
        alpha: C,
        a: C,
        a_layout: P,
        b: C,
        b_layout: P,
        beta: C,
        c: C,
        c_layout: P,
        d: P,
        d_layout: P,
        algorithm: C,
        workspace: P,
        workspace_len: usize,
        stream: P,
    ) -> c_int {
        let given = Given {
            descriptor,
            ops: [a as u64, b as u64, c as u64, d as u64],
            layouts: [a_layout, b_layout, c_layout, d_layout],
            workspace: (workspace as u64, workspace_len),
            stream,
        };
        // SAFETY: the binding passes two `f32` of the host and the 24 bytes of a `hipblasLtMatmulAlgo_t`.
        let m = unsafe { given.received([alpha, beta], algorithm, 3) };
        // Inside a capture the product adds two library nodes; a replay of the graph records and
        // counts it.
        if !crate::graph::capture_matmul(stream, m) {
            crate::hang::queued(m.stream);
            ran(m);
        }
        0
    }
    /// What a library was given of a product, either vendor's: its descriptor, its operands with
    /// their layouts, the workspace and the stream.
    pub(crate) struct Given {
        pub(crate) descriptor: P,
        pub(crate) ops: [u64; 4],
        pub(crate) layouts: [P; 4],
        pub(crate) workspace: (u64, usize),
        pub(crate) stream: P,
    }

    impl Given {
        /// The product as the library received it, with alpha and beta at `scalars` and the `words`
        /// words of its algorithm.
        ///
        /// # Safety
        /// `scalars` are two readable `f32`, and `algorithm` is `words` readable words, at most 8.
        pub(crate) unsafe fn received(self, scalars: [C; 2], algorithm: C, words: usize) -> Matmul {
            let layout = |l: P| {
                LAYOUTS
                    .lock()
                    .ok()
                    .and_then(|m| m.get(&(l as u64)).copied())
                    .unwrap_or_default()
            };
            let layouts = self.layouts.map(layout);
            let of = DESCRIPTORS
                .lock()
                .ok()
                .and_then(|m| m.get(&(self.descriptor as u64)).copied())
                .unwrap_or_default();
            let mut all = [0; 8];
            for (i, w) in all.iter_mut().enumerate().take(words) {
                // SAFETY: the caller's contract.
                *w = unsafe { algorithm.cast::<u64>().add(i).read_unaligned() };
            }
            // SAFETY: the caller's contract.
            let scalars = scalars.map(|x| unsafe { x.cast::<f32>().read_unaligned() }.to_bits());
            let (elements, leads) = (layouts.map(|l| l.0), layouts.map(|l| l.3));
            Matmul {
                ops: self.ops,
                shapes: layouts.map(|l| (l.1, l.2)),
                workspace: self.workspace,
                stream: self.stream as u64,
                how: Product {
                    scalars,
                    elements,
                    leads,
                    algorithm: all,
                    ..of
                },
            }
        }
    }

    /// Descriptor `descriptor` has transpose `v` of A (`at` 0) or of B (1).
    pub(crate) fn transpose(descriptor: P, at: usize, v: u32) {
        if let Some(d) = DESCRIPTORS
            .lock()
            .ok()
            .as_mut()
            .and_then(|m| m.get_mut(&(descriptor as u64)))
        {
            d.trans[at] = v;
        }
    }
    /// `hipblasLtMatmulDescCreate`.
    ///
    /// # Safety
    /// Called only by the runtime or a backend through the vendor table: each pointer argument is
    /// the call's own out-pointer or handle.
    pub unsafe extern "C" fn desc_create(p: *mut P, compute: c_int, scale: c_int) -> c_int {
        static NEXT: AtomicU64 = AtomicU64::new(0x4d00_0000);
        let d = NEXT.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut m) = DESCRIPTORS.lock() {
            m.insert(
                d,
                Product {
                    types: [compute, scale],
                    ..Product::default()
                },
            );
        }
        // SAFETY: one writable pointer.
        unsafe { *p = d as P };
        0
    }
    /// `hipblasLtMatmulDescSetAttribute`: the transposes (attributes 0 and 1) are kept.
    ///
    /// # Safety
    /// Called only by the runtime or a backend through the vendor table: each pointer argument is
    /// the call's own out-pointer or handle.
    pub unsafe extern "C" fn desc_set(
        descriptor: P,
        attribute: c_int,
        value: C,
        len: usize,
    ) -> c_int {
        if let (Ok(at @ 0..=1), 4) = (usize::try_from(attribute), len) {
            // SAFETY: the binding passes `len` readable bytes, here 4.
            let v = unsafe { value.cast::<u32>().read_unaligned() };
            transpose(descriptor, at, v);
        }
        0
    }
    /// `hipblasLtMatrixLayoutCreate`.
    ///
    /// # Safety
    /// Called only by the runtime or a backend through the vendor table: each pointer argument is
    /// the call's own out-pointer or handle.
    pub unsafe extern "C" fn layout_create(
        p: *mut P,
        element: c_int,
        rows: u64,
        cols: u64,
        lead: i64,
    ) -> c_int {
        static NEXT: AtomicU64 = AtomicU64::new(0x4e00_0000);
        let l = NEXT.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut m) = LAYOUTS.lock() {
            m.insert(l, (element, rows, cols, lead));
        }
        // SAFETY: one writable pointer.
        unsafe { *p = l as P };
        0
    }
    /// `hipblaslt_ext::matmulIsAlgoSupported`: supported, workspace 0.
    ///
    /// # Safety
    /// Called only by the runtime or a backend through the vendor table: each pointer argument is
    /// the call's own out-pointer or handle.
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "C-unwind" fn algo_check(
        _: P,
        _: P,
        _: C,
        _: P,
        _: P,
        _: C,
        _: P,
        _: P,
        _: *mut c_void,
        ws: *mut usize,
    ) -> c_int {
        // SAFETY: one writable size.
        unsafe { *ws = 0 };
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How many bytes of this process lie in the machine's memory.
    fn resident_bytes() -> usize {
        let pages = std::fs::read_to_string("/proc/self/statm").unwrap();
        pages.split(' ').nth(1).unwrap().parse::<usize>().unwrap() * 4096
    }

    /// **Zeros over the whole of a pretend GPU's new memory take none of the machine's**, whatever
    /// its size: a server asks for all of a card, and several start on one machine. Other bytes
    /// over a part of new memory are written, and so are zeros over memory that was set before;
    /// bytes past an allocation are refused.
    #[test]
    fn zeros_over_new_memory_touch_nothing() {
        // Small enough for the machine if a fault should touch all of it.
        const LARGE: usize = 4 << 30;
        let s = recording_syms();
        let ask = |len| {
            let mut p = std::ptr::null_mut();
            // SAFETY: one writable pointer.
            assert_eq!(unsafe { (s.malloc)(&mut p, len) }, 0);
            p
        };
        // SAFETY: the call itself checks the range against the allocations.
        let set = |p, byte, len| unsafe { (s.memset_async)(p, byte, len, std::ptr::null_mut()) };
        let (large, before) = (ask(LARGE), resident_bytes());
        assert_eq!(set(large, 0, LARGE), 0);
        assert!(
            resident_bytes() < before + (1 << 30),
            "{before} bytes before, {} behind it",
            resident_bytes()
        );
        let small = ask(64);
        // SAFETY: 64 live bytes of the pretend GPU, which are the host's.
        let bytes = || unsafe { std::slice::from_raw_parts(small.cast::<u8>(), 64) }.to_vec();
        assert_eq!(
            (
                set(small, 7, 32),
                bytes()[..33].iter().map(|b| u32::from(*b)).sum::<u32>()
            ),
            (0, 7 * 32)
        );
        assert_eq!((set(small, 0, 64), bytes()), (0, vec![0; 64]));
        assert_eq!(set(small, 0, 65), INVALID_VALUE);
        // The wait behind them is none for a GPU's work, and the next one is.
        let stream: Handle = std::ptr::without_provenance_mut(0x5EED_0000);
        let waits = || {
            calls_so_far()
                .iter()
                .filter(|c| {
                    matches!(
                        c,
                        Call::StreamSync {
                            stream: 0x5EED_0000,
                            ..
                        }
                    )
                })
                .count()
        };
        // SAFETY: the fake reads no stream.
        let wait = || unsafe { (s.stream_synchronize)(stream) };
        assert_eq!((wait(), waits(), wait(), waits()), (0, 0, 0, 1));
        for p in [large, small] {
            // SAFETY: each was given once.
            assert_eq!(unsafe { (s.free)(p) }, 0);
        }
    }

    /// Distinct, non-overlapping device ranges, and every allocation, launch and copy recorded in
    /// order. (The crate's tests run at once and share the call list: none of them empties it, each
    /// reads only its own calls.)
    #[test]
    fn allocations_are_ranges_and_calls_are_recorded() {
        let s = recording_syms();
        let (mut a, mut b): (Handle, Handle) = (std::ptr::null_mut(), std::ptr::null_mut());
        unsafe {
            assert_eq!((s.malloc)(&mut a, 1000), 0);
            assert_eq!((s.malloc)(&mut b, 10), 0);
        }
        assert!(
            !a.is_null() && !b.is_null() && a != b,
            "two live allocations"
        );
        let copy = s.memcpy;
        unsafe {
            assert_eq!(copy(b, a as *const c_void, 10, 3, std::ptr::null_mut()), 0);
        }
        // Only this test's calls: the other tests of the crate run at once and share the recorder.
        let (x, y) = (a as u64, b as u64);
        let mine = |c: &Call| match c {
            Call::Malloc(p, _) => *p == x || *p == y,
            Call::Copy { dst, src, .. } => *dst == y && *src == x,
            _ => false,
        };
        let calls: Vec<Call> = calls_so_far().into_iter().filter(mine).collect();
        assert_eq!(calls[0], Call::Malloc(a as u64, 1000));
        assert_eq!(calls[1], Call::Malloc(b as u64, 10));
        assert_eq!(
            calls[2],
            Call::Copy {
                dst: b as u64,
                src: a as u64,
                len: 10,
                kind: 3,
                stream: 0
            }
        );
        unsafe {
            assert_eq!((s.free)(a), 0);
            assert_eq!((s.free)(b), 0);
        }
    }

    /// An allocation starts at a multiple of 256, is zeros to its last byte, and a page that nobody
    /// touches costs no memory: 8 GB add less than 1 GB to what the process holds. Control: a
    /// gigabyte that is written adds as much. Once freed, it is no allocation, and a second free
    /// frees nothing.
    #[test]
    fn memory_that_nobody_touches_costs_nothing() {
        let held = || {
            let statm = std::fs::read_to_string("/proc/self/statm").expect("this process's memory");
            statm
                .split(' ')
                .nth(1)
                .and_then(|x| x.parse::<usize>().ok())
                .expect("its resident pages")
                * 4096
        };
        // A list of its own: the crate's tests run at once, and one of them may be given an address
        // that this one freed.
        static MINE: Mutex<BTreeMap<u64, usize>> = Mutex::new(BTreeMap::new());
        let (sizes, before) = ([1, 255, 256, 257, 8 << 30], held());
        let all = sizes.map(|n| {
            let p = zeroed(n, Whose::Gpu(-1), &MINE, "a test's allocation").expect("memory");
            // SAFETY: the first and the last byte of the allocation.
            assert_eq!(
                (p as usize % 256, unsafe { (*p, *p.add(n - 1)) }),
                (0, (0, 0)),
                "{n} bytes"
            );
            p
        });
        assert!(
            held() < before + (1 << 30),
            "{} bytes more",
            held() - before
        );
        // SAFETY: the first gigabyte of the last allocation, which is 8.
        unsafe { all[4].write_bytes(1, 1 << 30) };
        assert!(
            held() >= before + (1 << 30) / 2,
            "control: written memory counts"
        );
        for p in all {
            release(p.cast(), &MINE);
            assert!(MINE.lock().is_ok_and(|m| !m.contains_key(&(p as u64))));
            release(p.cast(), &MINE);
        }
        assert!(
            held() < before + (1 << 30) / 2,
            "a free gives the memory back"
        );
    }
}

/// What the drivers refuse of a copy, on both fakes, by the entry point itself: our runtime refuses
/// most of it before.
#[cfg(test)]
mod copy_tests {
    use super::*;
    use crate::test_support::set_current_device;

    /// A GPU of `syms`' with two buffers of `sizes`, made one after the other.
    fn two(syms: &CoreSyms, on: c_int, sizes: [usize; 2]) -> [u64; 2] {
        set_current_device(on);
        sizes.map(|n| {
            let mut p = std::ptr::null_mut();
            // SAFETY: one writable pointer.
            assert_eq!(unsafe { (syms.malloc)(&mut p, n) }, 0);
            p as u64
        })
    }

    fn call(syms: &CoreSyms, to: u64, from: u64, n: usize, kind: c_int) -> c_int {
        let f = syms.memcpy;
        // SAFETY: each range of a call that is taken is memory of the test's; one that is refused is not touched.
        unsafe {
            f(
                to as Handle,
                from as *const c_void,
                n,
                kind,
                std::ptr::null_mut(),
            )
        }
    }

    extern "C" {
        // `<sys/mman.h>` and `<unistd.h>` of Linux.
        fn mprotect(at: *mut c_void, len: usize, protection: c_int) -> c_int;
        fn sysconf(name: c_int) -> std::ffi::c_long;
    }

    /// A page of fake GPU memory that holds the copied bytes already is not written: here it may
    /// not be, and a write would end this program. The pages around it get theirs.
    #[test]
    fn a_page_that_holds_the_bytes_already_is_not_written() {
        // SAFETY: a question. 30 is `_SC_PAGESIZE`; the system's page may be larger than the 4096 bytes that a copy goes by.
        let page = usize::try_from(unsafe { sysconf(30) }).expect("the size of a page");
        let syms = recording_syms();
        let [to, _] = two(&syms, -21, [5 * page, 1]);
        let whole = to.next_multiple_of(page as u64);
        let mut host = vec![7u8; 3 * page];
        host[page..2 * page].fill(0);
        let lock = |p: c_int| {
            // SAFETY: one whole page inside the allocation, which nobody else uses.
            assert_eq!(
                unsafe { mprotect((whole + page as u64) as *mut c_void, page, p) },
                0
            );
        };
        lock(1); // `PROT_READ`
        assert_eq!(call(&syms, whole, host.as_ptr() as u64, host.len(), 1), 0);
        lock(1 | 2); // `PROT_READ | PROT_WRITE`
                     // SAFETY: three pages inside the allocation.
        assert!(unsafe { std::slice::from_raw_parts(whole as *const u8, 3 * page) } == host);
    }

    /// The bytes of a copy into fake GPU memory are the source's, wherever it begins and ends in a
    /// page and whatever stood there, and the bytes beside it stay.
    #[test]
    fn a_copy_leaves_the_sources_bytes_and_no_others() {
        const PAGE: usize = 4096;
        let syms = recording_syms();
        // Its second page is 9s, as all that stands in the target: a copy that begins at a page
        // leaves that page alone, and writes the ones beside it.
        let mut host: Vec<u8> = (0..251).cycle().take(3 * PAGE).collect();
        host[PAGE..2 * PAGE].fill(9);
        for (skip, n) in [
            (0, 0),
            (0, 1),
            (0, 3 * PAGE),
            (PAGE, 2 * PAGE),
            (PAGE - 1, 2),
            (1, PAGE),
            (100, 2 * PAGE + 7),
            (3, 3 * PAGE),
        ] {
            let [to, _] = two(&syms, -22, [6 * PAGE, 1]);
            let base = to.next_multiple_of(PAGE as u64); // each allocation begins 256 bytes further into a page
                                                         // SAFETY: five pages inside the allocation, which is this test's alone.
            unsafe { (base as *mut u8).write_bytes(9, 5 * PAGE) };
            let mut want = vec![9; 5 * PAGE];
            want[skip..skip + n].copy_from_slice(&host[..n]);
            assert_eq!(
                call(&syms, base + skip as u64, host.as_ptr() as u64, n, 1),
                0
            );
            // SAFETY: as above.
            assert!(
                unsafe { std::slice::from_raw_parts(base as *const u8, 5 * PAGE) } == want,
                "{n} bytes from byte {skip}"
            );
        }
    }

    /// **Two buffers of whole grains touch, and no copy goes over their border**: from it, onto it,
    /// by a byte. The two halves alone are taken, and so is all of one buffer. A buffer that is no
    /// whole number of grains ends before the next one begins, and the bytes between are nobody's.
    #[test]
    fn a_copy_over_the_border_of_two_buffers_is_refused() {
        for (on, syms) in [
            (-11, recording_syms()),
            (-12, crate::cuda::recording_syms()),
        ] {
            let [a, b] = two(&syms, on, [4096, 512]);
            assert_eq!(b, a + 4096, "they touch");
            let [far, odd] = two(&syms, on, [8192, 300]);
            let [last, _] = two(&syms, on, [256, 256]);
            assert_eq!((odd, last), (far + 8192, odd + 512));
            let to = |from, n| call(&syms, far, from, n, 4);
            assert_eq!(
                [to(b - 8, 16), to(b - 1, 2), to(a, 4097), to(b + 511, 2)],
                [1; 4],
                "from over a border"
            );
            assert_eq!(
                [to(b - 8, 8), to(b, 8), to(a, 4096), to(b, 512)],
                [0; 4],
                "control: whole in one"
            );
            let onto = |at, n| call(&syms, at, far, n, 4);
            assert_eq!(
                [
                    onto(b - 8, 16),
                    onto(a, 4608),
                    onto(odd, 301),
                    onto(odd + 299, 1),
                    onto(odd + 300, 1)
                ],
                [1, 1, 1, 0, 0]
            );
        }
    }

    /// The rest of what no driver takes, and what one does. The last case above is why the kind
    /// matters: bytes that are nobody's look like the host's own to a copy that says nothing of its
    /// direction.
    #[test]
    fn a_copy_needs_the_memory_that_its_kind_names() {
        for (on, syms) in [
            (-13, recording_syms()),
            (-14, crate::cuda::recording_syms()),
        ] {
            let [a, _] = two(&syms, on, [256, 256]);
            let mut mine = [7u8; 16];
            let host = mine.as_mut_ptr() as u64;
            let mut slot = std::ptr::null_mut();
            // SAFETY: one writable pointer.
            assert_eq!(unsafe { (syms.host_alloc)(&mut slot, 256, 0) }, 0);
            let slot = slot as u64;
            let copy = |to, from, kind| call(&syms, to, from, 16, kind);
            assert_eq!(
                [
                    copy(a, host, 1),
                    copy(host, a, 2),
                    copy(a, slot, 1),
                    copy(slot, a, 2),
                    copy(a + 32, a, 3)
                ],
                [0; 5],
                "control"
            );
            assert_eq!(
                [
                    copy(host, a, 1),
                    copy(a, host, 2),
                    copy(0, a, 4),
                    copy(a, 0, 4)
                ],
                [1; 4]
            );
            assert_eq!(
                [
                    call(&syms, slot + 248, a, 16, 2),
                    call(&syms, a, slot + 248, 16, 1)
                ],
                [1; 2],
                "over a slot's end"
            );
            assert_eq!(
                [call(&syms, a, a + 64, 0, 4), call(&syms, 0, 0, 0, 4)],
                [0; 2],
                "0 bytes are taken, and nothing is done"
            );
            // SAFETY: a pinned allocation and a buffer of this test's.
            unsafe { ((syms.host_free)(slot as Handle), (syms.free)(a as Handle)) };
            assert_eq!(
                [copy(a, host, 1), copy(host, a, 2)],
                [1; 2],
                "a freed buffer"
            );
        }
    }
}

#[cfg(test)]
mod runtime_tests {
    use super::*;
    use coral_driver_ffi::DriverRuntime;

    /// **A weight-sized mapped slot uploads through the real runtime**: a 1.05 GB mapped pinned
    /// allocation and a device allocation of the same size, and an upload between them whose bytes
    /// land and are recorded. A fake that gives no host pointer has the slot refused.
    #[test]
    fn a_weight_sized_slot_uploads() {
        // SAFETY: the recorder's entry points have the signatures CoreSyms names and write only their out-pointers.
        let mut rt =
            unsafe { DriverRuntime::new(recording_syms(), vec![], 0) }.expect("the runtime");
        let len = 1_050_000_000usize;
        let mut slot = rt
            .host_alloc_mapped(len)
            .expect("a weight-sized mapped slot");
        let dev = rt.malloc(len).expect("a weight-sized device allocation");
        let at = dev.addr() + len as u64 - 4;
        slot.write(len - 4, &[1, 2, 3, 4]);
        rt.copy_raw(
            0,
            coral_driver_ffi::RawAddr::Device(at),
            coral_driver_ffi::RawAddr::MappedHost(slot.dev_addr() + len as u64 - 4),
            4,
        )
        .expect("the upload");
        rt.stream_sync().expect("the sync");
        // SAFETY: the fake device's memory is host memory; these 4 bytes are inside the live allocation.
        let got = unsafe { std::slice::from_raw_parts(at as *const u8, 4) };
        assert_eq!(got, &[1, 2, 3, 4]);
        assert!(calls_so_far().contains(&Call::Upload {
            dst: at,
            bytes: vec![1, 2, 3, 4]
        }));
        drop((slot, dev));
    }
}
