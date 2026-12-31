//! The runtime both vendors expose with the same C signatures: two non-blocking streams, the kernel
//! registry and launches, events, allocation, copies, graph capture bookkeeping and node read-back.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::gpu_claim::{GpuClaim, PciBusIdFn};
use crate::mem::DeviceFree;
use crate::{
    module_image_fits, CuGraphEdgeData, EdgeType, EdgeInfo, read_kernel_param_bytes, DeviceBuffer,
    EventHandle, FfiErr, Handle, KernelArgs, LoadedLibrary, MappedHostAlloc, NodeInfo, NodeKind,
    PinnedBytes, RawAddr,
};
use crate::VendorError;
use crate::checks::read::{
    one_way_apart, parse_gcn_arch_name, raw_copy_ok, xnack_off, NodeList, TakenCopy,
};

mod branch;
mod cluster;
mod graph_read;
mod host;
mod capture;
mod events;
mod ids;
mod rows;
use crate::checks::book::{
    CaptureBook, EventBook, GraphBook, GraphEnd, GraphLaunch, Registry, SlotMasks,
};
pub use cluster::ClusterReq;
pub use ids::{GraphHandle, KernelHandle};
pub use rows::{Copy3d, Copy3dFn, Copy3dSide};
type Status = c_int;
type HandleFn = unsafe extern "C" fn(Handle) -> Status;
type CreateFn = unsafe extern "C" fn(*mut Handle, c_uint) -> Status;
type LaunchFn = unsafe extern "C" fn(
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
) -> Status;
/// `cudaMemcpyAsync` / `hipMemcpyAsync(dst, src, len, kind, stream)`: one shape for both.
type CopyFn = unsafe extern "C" fn(Handle, *const c_void, usize, c_int, Handle) -> Status;
/// `hipMemcpyBatchAsync(dsts, srcs, sizes, count, attrs, attr_starts, num_attrs, fail_at, stream)`:
/// copies each of `count` pieces from its source to its destination.
type BatchFn = unsafe extern "C" fn(
    *mut Handle,
    *mut Handle,
    *mut usize,
    usize,
    *mut CopyAttributes,
    *mut usize,
    usize,
    *mut usize,
    Handle,
) -> Status;
/// `hipMemcpyAttributes` (driver_types.h), with the layout of `CUmemcpyAttributes`: how the pieces
/// of a batch are copied.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CopyAttributes {
    source_order: c_int,
    source_hint: [c_int; 2],
    target_hint: [c_int; 2],
    flags: c_uint,
}

impl CopyAttributes {
    /// **Each source is read in stream order** (`hipMemcpySrcAccessOrderStream`): after all work
    /// that the stream was given before the call. The other two orders may read a source before an
    /// earlier step has written it.
    pub const STREAM: CopyAttributes = CopyAttributes {
        source_order: 1,
        source_hint: [0; 2],
        target_hint: [0; 2],
        flags: 0,
    };
}
/// `CUlaunchAttribute` (cuda.h): an attribute id, padding to 8 bytes, and the 64-byte value union.
#[repr(C)]
pub struct LaunchAttr {
    pub id: c_uint,
    pub pad: c_uint,
    pub value: [u64; 8],
}
/// `CUlaunchConfig` (cuda.h): grid, block, dynamic shared memory, stream and the attribute list.
#[repr(C)]
pub struct LaunchConfig {
    pub grid: [c_uint; 3],
    pub block: [c_uint; 3],
    pub shared_mem_bytes: c_uint,
    pub stream: Handle,
    pub attrs: *mut LaunchAttr,
    pub num_attrs: c_uint,
}
/// `cuLaunchKernelEx(config, f, params, extra)`; with the cooperative attribute set, the vendor
/// refuses the launch unless every block of the grid can be resident on the device at once.
pub type LaunchExFn =
    unsafe extern "C" fn(*const LaunchConfig, Handle, *mut Handle, *mut Handle) -> Status;
/// `cuGraphKernelNodeGetAttribute(node, attr, value)`, the value a 64-byte union.
pub type NodeAttrFn = unsafe extern "C" fn(Handle, c_uint, *mut [u64; 8]) -> Status;
/// `CU_LAUNCH_ATTRIBUTE_COOPERATIVE` (= `CU_KERNEL_NODE_ATTRIBUTE_COOPERATIVE`, cuda.h): an `int`
/// in the value union.
const ATTR_COOPERATIVE: c_uint = 2;
/// `cudaStreamNonBlocking` / `hipStreamNonBlocking`.
const STREAM_NON_BLOCKING: c_uint = 1;
/// `cudaStreamCaptureModeThreadLocal` / `hipStreamCaptureModeThreadLocal`.
const CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
/// The dynamic shared memory a kernel may use without opting in (48 KiB on both vendors); more
/// needs the `MAX_DYNAMIC_SHARED_SIZE_BYTES` attribute.
const DEFAULT_SHARED_MEM_BYTES: u32 = 48 * 1024;

impl TakenCopy {
    /// Its destination and its source, as the driver takes them.
    fn ends(&self) -> Result<(Handle, *const c_void), VendorError> {
        let place =
            |a: RawAddr| usize::try_from(a.parts().0).map_err(|_| VendorError::INVALID_VALUE);
        let (dst, src) = (place(self.dst)?, place(self.src)?);
        Ok((
            std::ptr::with_exposed_provenance_mut(dst),
            std::ptr::with_exposed_provenance(src),
        ))
    }
}

/// The places `0..n` by rising `key`: a proposal for the checks that read along it
/// ([`one_way_apart`], [`NodeList::of`]).
pub(crate) fn rising<K: Ord>(n: usize, key: impl Fn(usize) -> K) -> Vec<u32> {
    let mut places: Vec<u32> = (0..).take(n).collect();
    places.sort_unstable_by_key(|&i| key(i as usize));
    places
}

/// **Whether copies give the same bytes in any order** ([`one_way_apart`]): read as they stand, and
/// where their targets do not rise, once more along the places by rising target.
pub(crate) fn in_any_order(pieces: &[TakenCopy]) -> bool {
    one_way_apart(pieces, None)
        || one_way_apart(
            pieces,
            Some(&rising(pieces.len(), |i| pieces[i].dst.parts().0)),
        )
}

/// The most pieces that [`DriverRuntime::copy_batch`] gives the driver in one call: ROCm 7.15
/// faulted above it (vLLM 0.34.0, `cache_kernels.cu`).
pub const BATCH: usize = 8_192;

/// The graph edge query, whose shape differs between the vendors. Both fill parallel `from` / `to`
/// node arrays (null for a count query) and the edge count.
#[derive(Copy, Clone)] // refusal_cover: other
pub enum GetEdges {
    /// `cuGraphGetEdges_v2(graph, from, to, edgeData, numEdges)`. The read passes a non-null
    /// `edgeData` array (one `CUgraphEdgeData` per edge), so every edge comes back with its type
    /// and ports ([`crate::CuGraphEdgeData`]).
    WithData(
        unsafe extern "C" fn(Handle, *mut Handle, *mut Handle, *mut c_void, *mut usize) -> Status,
    ),
    /// `hipGraphGetEdges(graph, from, to, numEdges)`.
    Plain(unsafe extern "C" fn(Handle, *mut Handle, *mut Handle, *mut usize) -> Status),
}

/// The resolved vendor entry points the [`DriverRuntime`] calls. Each vendor crate fills every
/// field from its own library with [`crate::LoadedLibrary::get`]; the field types are the shared C
/// signatures.
#[derive(Copy, Clone)]
pub struct CoreSyms {
    pub stream_create_with_flags: CreateFn,
    pub stream_destroy: HandleFn,
    pub stream_synchronize: HandleFn,
    pub stream_begin_capture: unsafe extern "C" fn(Handle, c_int) -> Status,
    pub stream_end_capture: unsafe extern "C" fn(Handle, *mut Handle) -> Status,
    /// `cudaStreamGetCaptureInfo_v2` / `hipStreamGetCaptureInfo_v2`.
    pub stream_get_capture_info: unsafe extern "C" fn(
        Handle,
        *mut c_int,
        *mut u64,
        *mut Handle,
        *mut *const Handle,
        *mut usize,
    ) -> Status,
    pub graph_exec_destroy: HandleFn,
    pub graph_destroy: HandleFn,
    pub graph_launch: unsafe extern "C" fn(Handle, Handle) -> Status,
    pub graph_get_nodes: unsafe extern "C" fn(Handle, *mut Handle, *mut usize) -> Status,
    pub graph_node_get_type: unsafe extern "C" fn(Handle, *mut c_int) -> Status,
    /// The dependency edges of a graph ([`DriverRuntime::graph_edges`]).
    pub graph_get_edges: GetEdges,
    /// Fills the vendor's kernel-node params struct (passed as `*mut c_void`).
    pub graph_kernel_node_get_params: unsafe extern "C" fn(Handle, *mut c_void) -> Status,
    pub module_load_data: unsafe extern "C" fn(*mut Handle, *const c_void) -> Status,
    pub module_unload: HandleFn,
    pub module_get_function: unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> Status,
    /// `cuFuncSetAttribute` / `hipFuncSetAttribute`, given the module function handle
    /// `module_get_function` returns.
    pub func_set_attribute: unsafe extern "C" fn(Handle, c_int, c_int) -> Status,
    pub launch_kernel: LaunchFn,
    /// The attributed launch, used with the cooperative attribute for kernels registered
    /// cooperative (`None`: the binding has none, and registering such a kernel is refused). It
    /// also carries the cluster and programmatic attributes (`runtime::cluster`).
    pub launch_ex: Option<LaunchExFn>,
    /// Kernel-node attribute read-back, for the cooperative and cluster attributes (`None`: as for
    /// `launch_ex`).
    pub graph_kernel_node_get_attribute: Option<NodeAttrFn>,
    /// `cuGraphMemsetNodeGetParams(node, params)`: with it, the read-back asks what each node of a
    /// library call is ([`crate::LibNode`]). `None` on HIP: reading its library nodes back has not
    /// been tried on a GPU.
    pub graph_memset_node_get_params:
        Option<unsafe extern "C" fn(Handle, *mut crate::MemsetNodeParams) -> Status>,
    /// The direction is taken from the addresses (kind 4), since either side may be a mapped host
    /// allocation.
    pub memcpy: CopyFn,
    /// One call for many copies ([`DriverRuntime::copy_batch`]). `None`: the library has none, or
    /// not in the form used here, and each piece is a call of its own.
    pub memcpy_batch: Option<BatchFn>,
    /// One call for copies that lie at one even distance on both sides
    /// ([`DriverRuntime::copy_batch`]). `None`: not bound, and each of them is a call of its own.
    pub memcpy_3d: Option<Copy3dFn>,
    pub malloc: unsafe extern "C" fn(*mut Handle, usize) -> Status,
    /// `cudaMemsetAsync` / `hipMemsetAsync(dst, byte, len, stream)` ([`DriverRuntime::malloc`]).
    pub memset_async: unsafe extern "C" fn(Handle, c_int, usize, Handle) -> Status,
    pub free: HandleFn,
    /// `cudaHostAlloc` / `hipHostMalloc`: pinned host memory; with flags 0, pinned for the
    /// allocating context only.
    pub host_alloc: unsafe extern "C" fn(*mut Handle, usize, c_uint) -> Status,
    /// The flag, given to every `host_alloc` call, that places pinned memory by the calling
    /// thread's memory policy (`numactl`). 0: the vendor has none.
    pub host_alloc_policy_flag: c_uint,
    /// `cudaFreeHost` / `hipHostFree`.
    pub host_free: HandleFn,
    /// `cudaHostGetDevicePointer` / `hipHostGetDevicePointer` (flags 0).
    pub host_get_device_pointer: unsafe extern "C" fn(*mut Handle, Handle, c_uint) -> Status,
    /// `cudaDeviceGetAttribute` / `hipDeviceGetAttribute`.
    pub device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> Status,
    /// The attribute that says whether the GPU can access the host's pageable memory
    /// ([`DeviceFacts::reaches_host_pages`]). `None`: no attribute is read, and the device's name
    /// says it ([`TargetQuery::GcnArchName`]).
    pub pageable_attr: Option<c_int>,
    /// How the device's target (its GPU architecture) is read when the runtime opens.
    pub target_query: TargetQuery,
    /// `cudaDeviceGetPCIBusId` / `hipDeviceGetPCIBusId`: the PCI address the runtime claims its GPU
    /// by.
    pub pci_bus_id: PciBusIdFn,
    pub event_create_with_flags: CreateFn,
    pub event_record: unsafe extern "C" fn(Handle, Handle) -> Status,
    pub event_synchronize: HandleFn,
    /// `cudaEventQuery` / `hipEventQuery`: 0 when the event's last record completed,
    /// [`crate::ERR_NOT_READY`] when not yet.
    pub event_query: HandleFn,
    /// `cudaStreamWaitEvent` / `hipStreamWaitEvent(stream, event, flags = 0)`: the stream's later
    /// work waits on the device for the event's last record.
    pub stream_wait_event: unsafe extern "C" fn(Handle, Handle, c_uint) -> Status,
    pub event_destroy: HandleFn,
    pub event_elapsed_time: unsafe extern "C" fn(*mut f32, Handle, Handle) -> Status,
    /// `cudaSetDevice` / `hipSetDevice`: make a device the calling thread's current one.
    pub set_device: unsafe extern "C" fn(c_int) -> Status,
    /// `cudaGetDevice` / `hipGetDevice`: the calling thread's current device (a bind skips a
    /// matching `set_device`).
    pub get_device: unsafe extern "C" fn(*mut c_int) -> Status,
    /// `cuFuncGetParamInfo(func, index, &offset, &size)`: the parameter sizes that every launch is
    /// checked against. `None` where the vendor has no such query (HIP).
    pub func_get_param_info:
        Option<unsafe extern "C" fn(Handle, usize, *mut usize, *mut usize) -> Status>,
    /// The parameter sizes that a code object's own bytes give for the kernel of this name, where
    /// the vendor has no query.
    pub param_sizes_in: Option<crate::ReadParamSizes>,
    /// `cuFuncGetAttribute(&value, attribute, func)` (`None` on HIP): a kernel's cluster
    /// requirement ([`ClusterReq`]).
    pub func_get_attribute: Option<unsafe extern "C" fn(*mut c_int, c_int, Handle) -> Status>,
    /// `cudaMemGetInfo` / `hipMemGetInfo`: the current device's free and total memory, in bytes.
    pub mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> Status,
    /// The calls for device memory that is mapped chunk by chunk ([`crate::MappedDeviceMemory`]).
    /// `None`: the driver has none, or they are not taken.
    pub mapping: Option<crate::MappingCalls>,
}

/// **A device's memory, in bytes**, as its vendor runtime reports it ([`DriverRuntime::mem_info`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceMemory {
    /// Free bytes, as the vendor reports them.
    pub free: u64,
    /// The device's memory.
    pub total: u64,
}

/// **How a vendor reports the device's target**, read once when the runtime opens
/// ([`DriverRuntime::device_target`]).
#[derive(Clone, Copy)] // refusal_cover: other
pub enum TargetQuery {
    /// Two device attributes through `device_get_attribute`: the major and the minor version
    /// (CUDA's compute capability). The third part of the target is 0.
    Attrs {
        /// The major-version attribute code.
        major: c_int,
        /// The minor-version attribute code.
        minor: c_int,
    },
    /// The architecture name in the vendor's device-properties struct (HIP's `gcnArchName`, such as
    /// `gfx90a:sramecc+:xnack-`), parsed by [`parse_gcn_arch_name`].
    GcnArchName {
        /// The versioned properties call, `(struct*, device)`, of the struct whose layout the other
        /// fields give.
        get_properties: unsafe extern "C" fn(*mut c_void, c_int) -> Status,
        /// The struct's size in bytes (a multiple of 8).
        size: usize,
        /// The byte offset of the name's fixed array.
        name_offset: usize,
        /// The fixed array's length in bytes.
        name_len: usize,
        /// The byte offset and length of the device's marketing name's fixed array (HIP's `name`,
        /// such as `AMD Instinct MI210`), read for a run's record only
        /// ([`DriverRuntime::device_name`]); no check rests on it.
        model: (usize, usize),
    },
}

/// A registered kernel: its module and entry function and the default launch shape. What its
/// launches must hand it is in [`Kernels::registry`], under the same number.
struct Kernel {
    module: Handle,
    function: Handle,
    grid: [u32; 3],
    block: [u32; 3],
    shared_mem_bytes: u32,
    /// Launched only cooperatively; every graph node of it must read back with the cooperative
    /// attribute.
    cooperative: bool,
    /// Its compile-time cluster requirement and the cluster its launches and graph nodes carry
    /// (assumption `cluster-launch`).
    cluster: cluster::KernelCluster,
}

/// The registered kernels, by number.
struct Kernels {
    rows: Vec<Kernel>,
    /// Each one's parameter sizes, from the vendor or the code object's metadata, and the kinds of
    /// slot that its launches agreed on, which bound node read-back's reads.
    registry: Registry,
}

/// The events, by [`EventHandle`] number.
struct Events {
    handles: Vec<Handle>,
    book: EventBook,
}

/// The captured graphs, by number.
struct Graphs {
    rows: Vec<Graph>,
    book: GraphBook,
}

/// Lock `m`, poisoned or not: a table changes by steps such as a push or an entry set, removed or
/// cleared, and none of them leaves an entry half written.
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}
/// What `m` holds, poisoned or not (as [`lock`]), for a caller that has it alone.
fn own<T>(m: &mut Mutex<T>) -> &mut T {
    m.get_mut().unwrap_or_else(PoisonError::into_inner)
}
/// A table index from the `u64` that names an event or a node; one past `usize` maps to an index no
/// table has.
fn idx(id: u64) -> usize {
    usize::try_from(id).unwrap_or(usize::MAX)
}
/// A captured graph: the template (for node read-back), its executable (for launch), cached node
/// handles, and the TCB-attested call each captured node came from.
struct Graph {
    graph: Handle,
    exec: Handle,
    nodes: Option<NodeList>,
    call_nodes: CallMap,
    blob_nodes: BlobMap,
}

impl Graph {
    /// Lets go of what the read-back needed, once the template is destroyed.
    fn forget_nodes(&mut self) {
        self.nodes = None;
        self.call_nodes = CallMap::new();
        self.blob_nodes = BlobMap::new();
    }
}

/// **How many streams a [`DriverRuntime`] has**: stream 0, the main stream, and stream 1, the side
/// stream that a capture may fork onto and join back. This is a limit of this wrapper only: more
/// streams would only need more handles here.
pub const STREAMS: u32 = 2;

/// **The live vendor runtime** on one device: [`CoreSyms`], two non-blocking streams, the kernels,
/// graphs and events, all released on drop (`LiveCudaFfi` and `LiveHipFfi` dereference to it).
/// Every call that hands the vendor one of its handles (stream, module or function, event, graph,
/// allocation) first makes the runtime's device current on the calling thread
/// ([`DriverRuntime::bind_device`]), so each call acts on its device whichever device the thread
/// last used.
pub struct DriverRuntime {
    sym: CoreSyms,
    device: c_int,
    /// Stream 0: every launch, copy, capture and graph launch that names no stream.
    stream: Handle,
    /// Stream 1, a second non-blocking stream: only calls that name a stream put work on it. While
    /// a capture is open, copies are refused, and launches and event records reach it only once it
    /// joined that capture (a branch of the graph, [`DriverRuntime::stream_at`]) by a
    /// [`DriverRuntime::stream_wait_event`].
    side: Handle,
    graphs: Mutex<Graphs>,
    kernels: Mutex<Kernels>,
    /// A vendor reads an event never recorded as complete, so [`DriverRuntime::event_query`] and
    /// [`DriverRuntime::stream_wait_event`] refuse one whose last record call did not succeed.
    events: Mutex<Events>,
    /// The open capture's attested nodes: each node the capture gained, with the recording call
    /// that added it.
    pending_calls: Mutex<CallMap>,
    pending_blobs: Mutex<BlobMap>,
    /// The open capture: the numbers of its recording calls, and whether stream 1 is joined back.
    capture: Mutex<CaptureBook>,
    /// The block that mapped pinned memory is cut from (`DriverRuntime::host_alloc_mapped`). It is
    /// dropped after the teardown has flushed the queue, so a block that nothing else holds is
    /// freed then.
    cut: Mutex<crate::mem::blocks::Cut>,
    /// Shared with every buffer allocated here; holds the libraries, so it is dropped last.
    device_free: Arc<DeviceFree>,
    /// How many host allocations were given back before teardown ([`Idle::give_back`]): a
    /// [`TakenCopy`] accepted before the last of them is refused.
    given_back: u64,
    /// How many calls moved the slices of a copy in three dimensions
    /// ([`DriverRuntime::rows_sent`]).
    rows_sent: u64,
    facts: DeviceFacts,
    target: [u32; 3],
    model: Option<String>,
    serial: u64,
}

/// **Facts about the opened device**, read once from the vendor's device attributes when the
/// runtime opens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceFacts {
    /// Whether the GPU reaches every page of the host process, not only device memory and mapped
    /// host allocations. If so, a wrong pointer in a kernel can read or write the process's memory,
    /// where it would otherwise cause a fault. CUDA reports it with heterogeneous memory management
    /// (HMM) or shared page tables. It is never set for an AMD GPU: one whose name does not say
    /// `xnack-` fails the open. A failed read fails the open too.
    pub reaches_host_pages: bool,
}
/// Captured node -> (whether a kernel launch added it, else a trusted library call; the ordinal of
/// that recording call in its capture, counted from 0 at the capture's begin).
type CallMap = HashMap<usize, (bool, u64)>;

/// Captured kernel node -> its blob arguments' `(slot, length, SHA-256)`, compared with the node's
/// bytes at read-back.
type BlobMap = HashMap<usize, Vec<(usize, usize, [u8; 32])>>;
// SAFETY: the raw fields are opaque vendor handles, usable from any host thread (vendor contract).
// The registries change only under their `Mutex`es or through `&mut self`. What destroys an event or
// a graph takes `&mut self`, so a handle that a `&self` method read from a registry stays live while
// the method uses it. A poisoned lock is recovered: no change leaves an entry half written ([`lock`]).
unsafe impl Send for DriverRuntime {}
unsafe impl Sync for DriverRuntime {}

/// Read the device's target the way `sym.target_query` says; a failed call or an unparsable name
/// fails the open.
///
/// # Safety
/// `sym.device_get_attribute` and the query's `get_properties` are the vendor entry points their
/// names give; for [`TargetQuery::GcnArchName`], `size` is the exact size of the struct
/// `get_properties` fills and the name's fixed array lies inside it.
unsafe fn read_target(sym: &CoreSyms, device: c_int) -> Result<([u32; 3], Option<String>), FfiErr> {
    match sym.target_query {
        TargetQuery::Attrs { major, minor } => {
            let read = |code: c_int| -> Result<u32, FfiErr> {
                let mut v: c_int = 0;
                // SAFETY: one-int output.
                VendorError::check(unsafe { (sym.device_get_attribute)(&mut v, code, device) })
                    .map_err(|e| FfiErr::DeviceAttributeFailed(e.code()))?;
                u32::try_from(v)
                    .map_err(|_| FfiErr::DeviceTargetName(format!("attribute {code} is {v}")))
            };
            Ok(([read(major)?, read(minor)?, 0], None))
        }
        TargetQuery::GcnArchName {
            get_properties,
            size,
            name_offset,
            name_len,
            model,
        } => {
            let inside = |off: usize, len: usize| off.checked_add(len).is_some_and(|e| e <= size);
            if size % 8 != 0 || !inside(name_offset, name_len) || !inside(model.0, model.1) {
                return Err(FfiErr::DeviceTargetName(format!(
                    "bad layout {size}/{name_offset}/{name_len}"
                )));
            }
            // u64 words: the struct holds `size_t` fields, so the buffer is 8-byte aligned.
            let mut props = vec![0u64; size / 8];
            // SAFETY: the buffer is `size` bytes, the exact struct size (caller's contract).
            VendorError::check(unsafe { get_properties(props.as_mut_ptr().cast(), device) })
                .map_err(|e| FfiErr::DeviceAttributeFailed(e.code()))?;
            let bytes: Vec<u8> = props.iter().flat_map(|w| w.to_ne_bytes()).collect();
            let field = &bytes[name_offset..name_offset + name_len];
            let Some(nul) = field.iter().position(|&b| b == 0) else {
                return Err(FfiErr::DeviceTargetName(
                    "architecture name has no NUL".into(),
                ));
            };
            let said = || String::from_utf8_lossy(&field[..nul]).into_owned();
            let target = parse_gcn_arch_name(&field[..nul])
                .ok_or_else(|| FfiErr::DeviceTargetName(said()))?;
            if !xnack_off(&field[..nul]) {
                return Err(FfiErr::DeviceMemoryMode(said()));
            }
            Ok((target, model_name(&bytes[model.0..model.0 + model.1])))
        }
    }
}

/// **A serial no earlier call of this process returned**: one process-wide counter from 1; the
/// process aborts rather than wrap (2^64 runtimes are never opened).
fn next_serial() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    if n == u64::MAX {
        crate::process_end::abort_saying("coral-ffi-common: no serial is left for a runtime");
    }
    n
}

/// **The device name in fixed array `field`**: its bytes before the first NUL, as text (a byte that
/// is not UTF-8 shown as U+FFFD); `None` when the array holds no NUL or nothing before it. For a
/// run's record only.
pub(crate) fn model_name(field: &[u8]) -> Option<String> {
    let nul = field.iter().position(|&b| b == 0)?;
    (nul > 0).then(|| String::from_utf8_lossy(&field[..nul]).into_owned())
}

impl DriverRuntime {
    /// Claim the GPU (`GpuClaim`), make `device` current, read its facts and target, then create
    /// the two non-blocking streams and an empty runtime over `sym`. A negative `device` is refused
    /// before any vendor call (`ERR_INVALID_VALUE`), so [`DriverRuntime::device`] is never
    /// negative; a GPU that cannot be claimed is refused before anything is made on it (a kernel
    /// tester's memory of a shared GPU is claimed once `device` is current, since it is asked for
    /// its size); a failed query creates no stream, and a failed second stream destroys the first.
    /// The claim ends after the runtime and all that holds its `DeviceFree` (buffers,
    /// communicators, BLASLt handles tied to the device) are gone. It is kept until the process
    /// ends by a runtime whose work may still run, and by a failed vendor call that should have
    /// ended something of these.
    ///
    /// # Safety
    /// Each field of `sym` is the vendor entry point its name gives, with that C signature (the
    /// vendor crates fill it with [`crate::LoadedLibrary::get`]) from one of `libs`, which the
    /// runtime and its buffers keep loaded.
    pub unsafe fn new(
        sym: CoreSyms,
        libs: Vec<LoadedLibrary>,
        device: i32,
    ) -> Result<Self, FfiErr> {
        if device < 0 {
            return Err(FfiErr::StreamCreateFailed(crate::ERR_INVALID_VALUE));
        }
        // SAFETY: `sym.pci_bus_id` is the vendor entry point its name gives (the caller's contract).
        let mut claim = unsafe { GpuClaim::take(sym.pci_bus_id, device) }?;
        crate::mem::make_current(sym.set_device, sym.get_device, device)
            .map_err(|e| FfiErr::StreamCreateFailed(e.code()))?;
        if claim.is_shared() {
            let (mut free, mut total) = (0usize, 0usize);
            // SAFETY: two writable `usize`s; `device` is current.
            VendorError::check(unsafe { (sym.mem_get_info)(&mut free, &mut total) })
                .map_err(|e| FfiErr::DeviceAttributeFailed(e.code()))?;
            claim
                .take_memory(total as u64)
                .map_err(|why| FfiErr::GpuNotClaimed { device, why })?;
        }
        // The device's facts first: a failed query then leaves no stream behind to destroy.
        let attr = |code: c_int| -> Result<bool, FfiErr> {
            let mut v: c_int = 0;
            // SAFETY: one-int output; `device` is current.
            VendorError::check(unsafe { (sym.device_get_attribute)(&mut v, code, device) })
                .map_err(|e| FfiErr::DeviceAttributeFailed(e.code()))?;
            Ok(v != 0)
        };
        let facts = DeviceFacts {
            reaches_host_pages: sym.pageable_attr.map_or(Ok(false), attr)?,
        };
        // SAFETY: as for `attr`; the properties call writes at most `size` bytes into an 8-byte-aligned buffer of
        // `size` bytes, the struct size of the versioned entry point `sym` binds.
        let (target, model) = unsafe { read_target(&sym, device) }?;
        let mut stream: Handle = std::ptr::null_mut();
        // SAFETY: one-pointer output.
        VendorError::check(unsafe {
            (sym.stream_create_with_flags)(&mut stream, STREAM_NON_BLOCKING)
        })
        .map_err(|e| FfiErr::StreamCreateFailed(e.code()))?;
        let mut side: Handle = std::ptr::null_mut();
        // SAFETY: one-pointer output.
        if let Err(e) = VendorError::check(unsafe {
            (sym.stream_create_with_flags)(&mut side, STREAM_NON_BLOCKING)
        }) {
            // SAFETY: `stream` is the live stream just created, destroyed once.
            let rest = VendorError::check(unsafe { (sym.stream_destroy)(stream) });
            if rest.is_err() {
                claim.keep();
            }
            return Err(FfiErr::AfterOpen {
                why: Box::new(FfiErr::StreamCreateFailed(e.code())),
                rest,
            });
        }
        let serial = next_serial();
        Ok(DriverRuntime {
            sym,
            device,
            stream,
            side,
            graphs: Mutex::new(Graphs {
                rows: Vec::new(),
                book: GraphBook::new(),
            }),
            kernels: Mutex::new(Kernels {
                rows: Vec::new(),
                registry: Registry::new(),
            }),
            events: Mutex::new(Events {
                handles: Vec::new(),
                book: EventBook::new(),
            }),
            pending_calls: Mutex::new(HashMap::new()),
            pending_blobs: Mutex::new(HashMap::new()),
            capture: Mutex::new(CaptureBook::new()),
            cut: Mutex::default(),
            given_back: 0,
            rows_sent: 0,
            device_free: Arc::new(DeviceFree::new(
                sym.free,
                sym.host_free,
                (sym.set_device, sym.get_device, device),
                libs,
                claim,
            )),
            facts,
            target,
            model,
            serial,
        })
    }

    /// **This runtime's serial**: no other runtime of this process has it (one counter,
    /// `next_serial`), so a backend handle made over this runtime can take it as its own number.
    pub fn serial(&self) -> u64 {
        self.serial
    }

    /// **The device's target**, read at open: `[major, minor, 0]` for a CUDA compute capability,
    /// `[major, minor, stepping]` for an AMD GPU architecture.
    pub fn device_target(&self) -> [u32; 3] {
        self.target
    }

    /// **The device's name as the driver reports it** (HIP's `name`, such as `AMD Instinct MI210`),
    /// read at open, for a run's record beside its target; `None` on CUDA (its runtime is asked no
    /// properties struct) or when the driver gave none. No check rests on it.
    pub fn device_name(&self) -> Option<&str> {
        self.model.as_deref()
    }

    /// The device's facts, read at open.
    pub fn device_facts(&self) -> DeviceFacts {
        self.facts
    }

    /// Whether a stream capture is currently open on this runtime.
    pub(crate) fn is_capturing(&self) -> bool {
        self.device_free.capturing.load(Ordering::Acquire)
    }

    /// **Whether a stream capture is open on this runtime, read-only**: the runtime's own capture
    /// state (the one every capture path sets and clears), for a caller outside this crate. Reads;
    /// changes nothing.
    pub fn capturing(&self) -> bool {
        self.is_capturing()
    }
    /// The driver's calls for mapped memory, if it has them.
    pub(crate) fn mapping(&self) -> Option<crate::MappingCalls> {
        self.sym.mapping
    }
    pub(crate) fn device_free(&self) -> Arc<DeviceFree> {
        Arc::clone(&self.device_free)
    }

    /// **One integer attribute of the runtime's device**: `device_get_attribute` with the vendor's
    /// attribute code `code` (`cudaDeviceGetAttribute` / `hipDeviceGetAttribute`), read now. Reads;
    /// changes nothing. Refused: a failed read (its status).
    pub fn device_attribute(&self, code: c_int) -> Result<c_int, FfiErr> {
        let mut v: c_int = 0;
        // SAFETY: one-int output; `sym.device_get_attribute` is the vendor entry point its name gives (`DriverRuntime::new`).
        VendorError::check(unsafe { (self.sym.device_get_attribute)(&mut v, code, self.device) })
            .map_err(|e| FfiErr::DeviceAttributeFailed(e.code()))?;
        Ok(v)
    }

    /// The device this runtime was opened on.
    pub fn device(&self) -> i32 {
        self.device
    }

    /// **The runtime's device as a [`DeviceBind`](crate::DeviceBind)**: what a collective
    /// communicator keeps to make its device current in its teardown.
    pub fn device_bind(&self) -> crate::mem::DeviceBind {
        crate::mem::DeviceBind::new(Arc::clone(&self.device_free))
    }

    /// Make the runtime's device current on the calling thread: the first vendor call of every
    /// method that hands the vendor one of the runtime's handles.
    pub fn bind_device(&self) -> Result<(), VendorError> {
        crate::mem::make_current(self.sym.set_device, self.sym.get_device, self.device)
    }

    /// **The runtime's device memory**: free and total bytes as the vendor reports them, read with
    /// the device bound; refused while a capture is open (as the copies are). Advisory: it only
    /// sizes allocations, each still made through the checked allocator.
    pub fn mem_info(&self) -> Result<DeviceMemory, VendorError> {
        if self.is_capturing() {
            return Err(VendorError::INVALID_VALUE);
        }
        self.bind_device()?;
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: two writable `usize`s.
        VendorError::check(unsafe { (self.sym.mem_get_info)(&mut free, &mut total) })?;
        Ok(DeviceMemory {
            free: free as u64,
            total: total as u64,
        })
    }

    /// Load the pinned code image `code` (exactly the bytes whose SHA-256 [`PinnedBytes::check`]
    /// matched), look up entry `name`, and register it with a default grid, block and shared
    /// memory. An image not whole inside `code` ([`module_image_fits`]) is refused before any
    /// vendor call. Shared memory above the 48 KiB default raises the function's dynamic
    /// shared-memory limit, and the kernel is refused if the vendor refuses that. A `cooperative`
    /// kernel launches only through the vendor's cooperative launch, which refuses a grid whose
    /// blocks cannot all be resident at once, and node read-back refuses a node of it without the
    /// cooperative attribute (and a node of any other kernel with it); a binding with no
    /// cooperative launch or attribute read-back refuses it before any vendor call.
    pub fn register_pinned(
        &self,
        code: &PinnedBytes<'_>,
        name: &CStr,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        cooperative: bool,
    ) -> Result<KernelHandle, VendorError> {
        let code = code.bytes();
        // A shared-memory request the vendor's `int` attribute cannot hold is refused, never
        // clamped.
        if !module_image_fits(code) || c_int::try_from(shared_mem_bytes).is_err() {
            return Err(VendorError::INVALID_VALUE);
        }
        if cooperative
            && (self.sym.launch_ex.is_none() || self.sym.graph_kernel_node_get_attribute.is_none())
        {
            return Err(VendorError::NOT_SUPPORTED);
        }
        self.bind_device()?;
        let mut module: Handle = std::ptr::null_mut();
        // SAFETY: `code` holds a whole image (checked above) and lives for the call; `module` is a one-pointer output.
        VendorError::check(unsafe {
            (self.sym.module_load_data)(&mut module, code.as_ptr().cast())
        })?;
        let mut function: Handle = std::ptr::null_mut();
        // SAFETY: `module` is live; `name` is a live C string.
        let mut r = VendorError::check(unsafe {
            (self.sym.module_get_function)(&mut function, module, name.as_ptr())
        });
        if r.is_ok() && shared_mem_bytes > DEFAULT_SHARED_MEM_BYTES {
            r = c_int::try_from(shared_mem_bytes)
                .map_err(|_| VendorError::INVALID_VALUE)
                .and_then(|n| {
                    // SAFETY: `function` is live; attribute 8 is MAX_DYNAMIC_SHARED_SIZE_BYTES in both vendors' headers.
                    VendorError::check(unsafe { (self.sym.func_set_attribute)(function, 8, n) })
                });
        }
        if let Err(s) = r {
            // SAFETY: `module` is live and unloaded once.
            self.device_free
                .ended(unsafe { (self.sym.module_unload)(module) });
            return Err(s);
        }
        let mut k = lock(&self.kernels);
        // A vendor with no parameter query has a reader of its code objects.
        let found = match self.sym.func_get_param_info {
            Some(_) => self.param_sizes(function),
            None => (self.sym.param_sizes_in).and_then(|read| read(code, name.to_bytes())),
        };
        // A kernel whose parameter sizes neither the vendor nor the code object reports is refused
        // (CUDA always reports them; HIP reads the metadata note), so every launch of every kernel
        // is size-checked.
        let Some(param_sizes) = found else {
            drop(k);
            // SAFETY: `module` is live and unloaded once.
            self.device_free
                .ended(unsafe { (self.sym.module_unload)(module) });
            return Err(VendorError::NOT_SUPPORTED);
        };
        let cluster = cluster::KernelCluster::registered(self.cluster_req(function));
        k.rows.push(Kernel {
            module,
            function,
            grid,
            block,
            shared_mem_bytes,
            cooperative,
            cluster,
        });
        Ok(self.kernel_id(k.registry.register(param_sizes)))
    }

    /// Registered kernel `id`'s function handle (as graph read-back reports it), default grid,
    /// block and shared memory (`None`: another runtime's kernel).
    pub fn kernel_launch(&self, id: KernelHandle) -> Option<(u64, [u32; 3], [u32; 3], u32)> {
        lock(&self.kernels)
            .rows
            .get(self.kernel_at(id).ok()?)
            .map(|k| (k.function as u64, k.grid, k.block, k.shared_mem_bytes))
    }

    /// Registered kernel `id`'s parameter sizes in bytes, as read at registration
    /// (`cuFuncGetParamInfo`; on HIP, the code object's metadata note). `None`: another runtime's
    /// kernel.
    pub fn kernel_param_sizes(&self, id: KernelHandle) -> Option<Vec<usize>> {
        lock(&self.kernels)
            .registry
            .sizes(self.kernel_at(id).ok()?)
            .map(<[usize]>::to_vec)
    }

    /// Launch kernel `id` with no arguments on the stream (or into the open capture).
    pub fn launch(&mut self, id: KernelHandle) -> Result<(), VendorError> {
        self.launch_raw(id, None, None)
    }

    /// Launch kernel `id` with `args` and an optional grid override (the registered grid
    /// otherwise). The vendor copies the argument values at launch (and into the node during a
    /// capture).
    pub fn launch_with_args(
        &mut self,
        id: KernelHandle,
        args: &KernelArgs,
        grid: Option<[u32; 3]>,
    ) -> Result<(), VendorError> {
        self.launch_with_args_on(0, id, args, grid)
    }
    fn launch_raw(
        &self,
        id: KernelHandle,
        args: Option<&KernelArgs>,
        grid: Option<[u32; 3]>,
    ) -> Result<(), VendorError> {
        let k = self.kernel_at(id)?;
        self.bind_device()?;
        self.launch_on(self.stream, k, args, grid)
    }

    /// **Launch kernel `id` with `args` on stream `s`** ([`STREAMS`] streams): stream 0 is
    /// [`DriverRuntime::launch_with_args`]; stream 1 is refused while a capture is open unless it
    /// joined that capture, so a launch on it becomes a node of the same graph and never runs
    /// eagerly beside the capture. Refused with [`VendorError::INVALID_VALUE`], before any vendor
    /// call, for any other stream, and with [`VendorError::NOT_FOUND`], also before any vendor
    /// call, for another runtime's kernel. Inside a capture the launch is a recording call: the
    /// nodes it adds are attested with its call ordinal, and a blob argument's digest is recorded
    /// for the read-back to compare.
    pub fn launch_with_args_on(
        &mut self,
        s: u32,
        id: KernelHandle,
        args: &KernelArgs,
        grid: Option<[u32; 3]>,
    ) -> Result<(), VendorError> {
        if s >= STREAMS {
            return Err(VendorError::INVALID_VALUE);
        }
        let k = self.kernel_at(id)?;
        self.bind_device()?;
        // Asks the vendor about both streams while a capture is open: after the refusals that need
        // no vendor call.
        let stream = self.stream_at(s)?;
        let r = self.launch_on(stream, k, Some(args), grid);
        self.note_side_op(s, &r);
        r
    }

    /// One launch of the kernel at index `at` on `stream` (one of this runtime's two), the
    /// runtime's device already bound.
    fn launch_on(
        &self,
        stream: Handle,
        at: usize,
        args: Option<&KernelArgs>,
        grid: Option<[u32; 3]>,
    ) -> Result<(), VendorError> {
        let blobs = args.map_or_else(Vec::new, |a| a.by_value_records(self.is_capturing()));
        // The parameter sizes read in place under the lock: no host allocation for a launch without
        // blobs (empty `collect`). The launch's masks are recorded only once the vendor
        // accepted it (`note_launch`).
        let (f, cooperative, cluster, g, b, shared) = {
            let ks = lock(&self.kernels);
            let k = ks.rows.get(at).ok_or(VendorError::NOT_FOUND)?;
            // A launch gives exactly the kernel's parameters, each slot of its parameter's exact
            // size.
            let pushed = args.map_or(&[][..], KernelArgs::sizes);
            if !ks.registry.may_launch(at, pushed) {
                return Err(VendorError::INVALID_VALUE);
            }
            (
                k.function,
                k.cooperative,
                k.cluster,
                grid.unwrap_or(k.grid),
                k.block,
                k.shared_mem_bytes,
            )
        };
        let mut table = args.map(KernelArgs::pointer_table);
        let params = table
            .as_mut()
            .map_or(std::ptr::null_mut(), |t| t.as_mut_ptr());
        let null = std::ptr::null_mut();
        // One launch, cooperative or plain; either way a captured blob launch records its blobs'
        // digests below.
        let launch = || {
            if cooperative || cluster.set.is_some() {
                // Registration and `set_cluster` refused either on a binding without the entry
                // point.
                let launch_ex = self.sym.launch_ex.ok_or(VendorError::NOT_SUPPORTED)?;
                let (mut attrs, n) = cluster::launch_attrs(cooperative, &cluster);
                let config = LaunchConfig {
                    grid: g,
                    block: b,
                    shared_mem_bytes: shared,
                    stream,
                    attrs: attrs.as_mut_ptr(),
                    num_attrs: n,
                };
                // SAFETY: as for `launch_kernel` below; `config` and its `n` attributes outlive the call.
                return VendorError::check(unsafe { launch_ex(&config, f, params, null) });
            }
            // SAFETY: `f` is a loaded function; `stream` is live; `params` is null or points at one
            // live pointer per argument slot of `args` (a blob slot at its checked-length bytes), which outlives the
            // call.
            VendorError::check(unsafe {
                (self.sym.launch_kernel)(
                    f, g[0], g[1], g[2], b[0], b[1], b[2], shared, stream, params, null,
                )
            })
        };
        if !self.is_capturing() {
            launch()?;
        } else {
            // Every captured launch is a recording call: its nodes are attested with its ordinal,
            // never read from argument slots.
            let (added, _call) = self.record_capture_nodes(true, launch)?;
            if !blobs.is_empty() {
                let mut m = lock(&self.pending_blobs);
                for h in added {
                    m.insert(h as usize, blobs.clone());
                }
            }
        }
        self.note_launch(at, args);
        Ok(())
    }

    /// **Record a launch of the kernel at index `at` that the vendor accepted** (after it returned
    /// success): its slot masks narrow the kernel's agreed masks, which bound graph read-back. A
    /// refused launch records nothing (it put no node in a graph and ran nothing).
    fn note_launch(&self, at: usize, args: Option<&KernelArgs>) {
        let (pointers, wide) = args.map_or((0, 0), KernelArgs::masks);
        let slots = SlotMasks { pointers, wide };
        lock(&self.kernels).registry.launched(at, slots);
    }

    /// The slot masks kernel `id`'s launches agreed on (`None` before one; outer `None`: no such
    /// kernel).
    #[cfg(test)]
    pub(crate) fn launch_masks(&self, id: KernelHandle) -> Option<Option<(u64, u64)>> {
        let (ks, at) = (lock(&self.kernels), self.kernel_at(id).ok()?);
        ks.rows.get(at)?;
        Some(ks.registry.agreed(at).map(|m| (m.pointers, m.wide)))
    }

    /// Each parameter's size of loaded function `f`, if the vendor reports them
    /// (`cuFuncGetParamInfo`; at most [`crate::MAX_KERNEL_ARGS`] parameters).
    fn param_sizes(&self, f: Handle) -> Option<Vec<usize>> {
        let info = self.sym.func_get_param_info?;
        let mut sizes = Vec::new();
        for i in 0..=crate::MAX_KERNEL_ARGS {
            let (mut offset, mut size) = (0usize, 0usize);
            // SAFETY: `f` is a loaded function; two `size_t` outputs. An index past the last parameter is an error.
            if unsafe { info(f, i, &mut offset, &mut size) } != 0 {
                return Some(sizes);
            }
            sizes.push(size);
        }
        None
    }

    /// Synchronize both of the runtime's streams: stream 1, then stream 0. `Ok` only when both
    /// syncs succeeded.
    pub fn stream_sync(&mut self) -> Result<(), VendorError> {
        self.bind_device()?;
        // SAFETY: `self.side` is live.
        VendorError::check(unsafe { (self.sym.stream_synchronize)(self.side) })?;
        // SAFETY: `self.stream` is live.
        VendorError::check(unsafe { (self.sym.stream_synchronize)(self.stream) })
    }
    #[cfg(test)]
    pub(crate) fn pending_call_len(&self) -> usize {
        lock(&self.pending_calls).len()
    }
    /// End the capture and instantiate it with `instantiate(&mut exec, graph)`. Returns the graph.
    ///
    /// The call returns [`VendorError::INVALID_VALUE`], and a graph that the vendor made is
    /// destroyed and never instantiated, in three cases:
    /// - stream 1 has captured work that no wait on stream 0 joined back;
    /// - a recording call of the capture took effect but added no node (`record_capture_nodes`);
    /// - either stream still captures after the end call (`close_capture`): nothing is instantiated
    ///   while the runtime still counts as capturing.
    ///
    /// # Safety
    /// `instantiate` is the vendor's graph instantiation: on status 0 it has written a live
    /// executable of `graph`.
    pub unsafe fn end_capture_with(
        &mut self,
        instantiate: impl FnOnce(*mut Handle, Handle) -> c_int,
    ) -> Result<GraphHandle, VendorError> {
        let refuse = !lock(&self.capture).makes_a_graph();
        self.bind_device()?;
        let mut graph: Handle = std::ptr::null_mut();
        // SAFETY: `self.stream` is live; `graph` is a one-pointer output.
        let s = unsafe { (self.sym.stream_end_capture)(self.stream, &mut graph) };
        let closed = self.close_capture();
        if s != 0 || refuse || !closed {
            if s == 0 && !graph.is_null() {
                // SAFETY: `graph` is the live graph of the capture just ended, destroyed once; never instantiated.
                self.device_free
                    .ended(unsafe { (self.sym.graph_destroy)(graph) });
            }
            // A capture still open keeps its attested nodes for the end call that does close it.
            if closed {
                lock(&self.pending_calls).clear();
                lock(&self.pending_blobs).clear();
            }
            return Err(if s != 0 {
                VendorError::of(s.cast_unsigned())
            } else {
                VendorError::INVALID_VALUE
            });
        }
        let call_nodes = std::mem::take(&mut *lock(&self.pending_calls));
        let blob_nodes = std::mem::take(&mut *lock(&self.pending_blobs));
        // A success that wrote no graph is refused: a null graph is never instantiated (nor
        // destroyed).
        if graph.is_null() {
            return Err(VendorError::INVALID_VALUE);
        }
        let mut exec: Handle = std::ptr::null_mut();
        let s = instantiate(&mut exec, graph);
        // An instantiation that reports success but wrote no executable is refused too: no null
        // executable is kept.
        if s != 0 || exec.is_null() {
            // SAFETY: `graph` is live and destroyed once.
            self.device_free
                .ended(unsafe { (self.sym.graph_destroy)(graph) });
            return Err(if s != 0 {
                VendorError::of(s.cast_unsigned())
            } else {
                VendorError::INVALID_VALUE
            });
        }
        let mut gs = lock(&self.graphs);
        gs.rows.push(Graph {
            graph,
            exec,
            nodes: None,
            call_nodes,
            blob_nodes,
        });
        Ok(self.graph_id(gs.book.made()))
    }
    /// Launch executable graph `exec` on the stream.
    ///
    /// The first launch releases the graph's template (the captured graph its executable was
    /// instantiated from, kept only for the read-back of its nodes and edges, which comes before
    /// any launch): it is destroyed, with its node handles and attestation tables, and any later
    /// read-back of `exec` is refused. Another runtime's graph and one already destroyed are
    /// refused before any vendor call.
    pub fn graph_launch(&mut self, exec: GraphHandle) -> Result<(), VendorError> {
        let at = self.graph_at(exec)?;
        if matches!(own(&mut self.graphs).book.to_end(at), GraphEnd::Refused) {
            return Err(VendorError::INVALID_VALUE);
        }
        self.bind_device()?;
        let gs = own(&mut self.graphs);
        let launch = gs.book.launch(at);
        let g = gs.rows.get_mut(at).ok_or(VendorError::INVALID_VALUE)?;
        if matches!(launch, GraphLaunch::EndTemplate) {
            // SAFETY: the template is live, owned by this runtime and destroyed once (`GraphBook::launch`); the
            // executable stays valid without it (vendor contract).
            self.device_free
                .ended(unsafe { (self.sym.graph_destroy)(g.graph) });
            g.forget_nodes();
        }
        // SAFETY: `g.exec` and `self.stream` are live.
        VendorError::check(unsafe { (self.sym.graph_launch)(g.exec, self.stream) })
    }

    /// **Destroy executable graph `exec` before teardown**: the vendor destroys its executable
    /// once, and its template too when no launch released it yet. From then on every launch,
    /// read-back and destroy of `exec` is refused and teardown skips it; its index is never reused.
    /// Refused with [`VendorError::INVALID_VALUE`], calling nothing, for another runtime's graph
    /// and for one already destroyed. A failed destroy of the executable leaves the graph live in
    /// the table (teardown destroys it later) and returns the vendor's code. It frees no buffer: a
    /// dropped buffer that the graph named stays queued until teardown (assumption
    /// `graph-buffer-liveness`).
    ///
    /// # Safety
    /// No launch of `exec` is still queued or running on either stream: the caller has seen its
    /// last launch complete.
    pub unsafe fn destroy_graph(&mut self, exec: GraphHandle) -> Result<(), VendorError> {
        let at = self.graph_at(exec)?;
        let end = own(&mut self.graphs).book.to_end(at);
        if matches!(end, GraphEnd::Refused) {
            return Err(VendorError::INVALID_VALUE);
        }
        self.bind_device()?;
        let gs = own(&mut self.graphs);
        let g = gs.rows.get_mut(at).ok_or(VendorError::INVALID_VALUE)?;
        // SAFETY: `g.exec` is the live executable of graph `exec`, owned by this runtime, not yet destroyed
        // (`GraphBook::to_end`), and no launch of it is queued or running (this function's safety contract).
        // A failure is not yet `DeviceFree::ended`'s: the graph stays in the table, and the drop tries it again.
        VendorError::check(unsafe { (self.sym.graph_exec_destroy)(g.exec) })?;
        gs.book.ended(at);
        if matches!(end, GraphEnd::Both) {
            // SAFETY: the template is live, owned by this runtime and destroyed once (the book says from here on that
            // the graph ended).
            self.device_free
                .ended(unsafe { (self.sym.graph_destroy)(g.graph) });
        }
        g.forget_nodes();
        Ok(())
    }

    /// **Wait for both streams without a limit** ([`DriverRuntime::stream_sync`]), and give the
    /// runtime back as [`Idle`]. A failed sync gives its code and no `Idle`.
    pub fn idle(&mut self) -> Result<Idle<'_>, VendorError> {
        self.stream_sync()?;
        Ok(Idle(self))
    }

    /// **Wait for both streams for as long as `go_on` says**: an event is recorded after everything
    /// on each stream and asked again and again; `go_on` is called before each round, and its error
    /// ends the wait. Never a blocking vendor wait, so it also ends behind work that does not. An
    /// error leaves the two events to teardown: they may be pending.
    pub fn idle_while(
        &mut self,
        mut go_on: impl FnMut() -> Result<(), VendorError>,
    ) -> Result<Idle<'_>, VendorError> {
        let marks = [self.event_create(0)?, self.event_create(0)?];
        self.event_record_on(1, marks[0])?;
        self.event_record_on(0, marks[1])?;
        loop {
            go_on()?;
            if self.event_query(marks[0])? && self.event_query(marks[1])? {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        for e in marks {
            self.event_destroy(e)?;
        }
        Ok(Idle(self))
    }

    /// **Run trusted vendor-library call `f` on this stream as a recording call**: inside an open
    /// capture the nodes it adds are attested as [`NodeKind::Lib`] with its call ordinal
    /// (`record_capture_nodes`); outside one it simply runs.
    /// # Safety
    /// `f` must invoke only a trusted vendor library (cublasLt / hipblasLt / NCCL / RCCL) on
    /// `self.raw_stream()`.
    pub unsafe fn run_lib_call(
        &self,
        f: impl FnOnce() -> Result<(), VendorError>,
    ) -> Result<(), VendorError> {
        self.bind_device()?;
        if !self.is_capturing() {
            return f();
        }
        self.record_capture_nodes(false, f).map(|_| ())
    }

    /// **Run an unrecorded trusted vendor-library call `f` on this stream, outside any capture**:
    /// refused with [`VendorError::INVALID_VALUE`], before `f` runs, while a capture is open on
    /// this runtime, since the graph nodes it would add are recorded nowhere
    /// ([`DriverRuntime::run_lib_call`] records them under its call ordinal). Every unrecorded
    /// library call of the vendor crates goes through here, so a captured graph's library nodes are
    /// exactly the ones a recording call attested.
    /// # Safety
    /// `f` must invoke only a trusted vendor library (cublasLt / hipblasLt / NCCL / RCCL) on
    /// `self.raw_stream()`.
    pub unsafe fn run_unrecorded_lib_call(
        &self,
        f: impl FnOnce() -> Result<(), VendorError>,
    ) -> Result<(), VendorError> {
        self.bind_device()?;
        if self.is_capturing() {
            return Err(VendorError::INVALID_VALUE);
        }
        f()
    }

    /// **The stream a copy runs on**: stream 0 or stream 1 ([`STREAMS`]);
    /// [`VendorError::INVALID_VALUE`] for any other. Copies are refused while a capture is open, so
    /// stream 1 here is never inside a capture.
    fn copy_stream(&self, s: u32) -> Result<Handle, VendorError> {
        match s {
            0 => Ok(self.stream),
            1 => Ok(self.side),
            _ => Err(VendorError::INVALID_VALUE),
        }
    }

    /// **Copy `n` bytes from address `src` to address `dst` on stream `s`**, without waiting (the
    /// copy a device backend issues; trust assumption `cuda-vendor` / `hip-vendor`). Each range
    /// must lie inside one live allocation of this runtime of the kind its [`RawAddr`] names: a
    /// device buffer, or a mapped host allocation by its device address, from when it is made until
    /// its owner releases it (`DeviceFree::live`). So no caller, verified or not, can name memory
    /// the runtime does not hold, or take host memory for device memory. Refused before the vendor
    /// call while a capture is open, for `n == 0`, for a range ending past `u64::MAX`, for
    /// overlapping ranges, and for a range no live allocation of its kind covers.
    pub fn copy_raw(
        &mut self,
        s: u32,
        dst: RawAddr,
        src: RawAddr,
        n: usize,
    ) -> Result<(), VendorError> {
        let piece = self.piece(dst, src, n)?;
        self.copy_one(s, &piece)
    }

    /// **Check a copy of `n` bytes from `src` to `dst`, to be submitted later**
    /// ([`DriverRuntime::copy_batch`]): no capture is open, the ranges are sound ([`raw_copy_ok`]),
    /// and each lies inside one live allocation of its kind.
    ///
    /// # Errors
    /// `INVALID_VALUE` when one of these does not hold.
    pub fn piece(&self, dst: RawAddr, src: RawAddr, n: usize) -> Result<TakenCopy, VendorError> {
        let live = &self.device_free.live;
        // Read before the ranges are, so that a chunk taken away in between counts.
        let unmaps = live.unmaps();
        let (Some(to), Some(from)) = (live.in_chunks(dst, n as u64), live.in_chunks(src, n as u64))
        else {
            return Err(VendorError::INVALID_VALUE);
        };
        if self.is_capturing() || !raw_copy_ok(dst.parts().0, src.parts().0, n) {
            return Err(VendorError::INVALID_VALUE);
        }
        let unmaps = (to || from).then_some(unmaps);
        Ok(TakenCopy {
            dst,
            src,
            n,
            runtime: self.serial(),
            given_back: self.given_back,
            unmaps,
        })
    }

    /// Whether both ranges of `piece` are still allocated: it is this runtime's, and no allocation
    /// was given back since it was accepted. An allocation that was only dropped is freed at
    /// teardown, after a sync.
    /// A piece in mapped chunks is looked up again if any chunk was taken away since.
    fn stands(&self, piece: &TakenCopy) -> bool {
        let live = &self.device_free.live;
        let mapped =
            || live.covers(piece.dst, piece.n as u64) && live.covers(piece.src, piece.n as u64);
        (piece.runtime, piece.given_back) == (self.serial(), self.given_back)
            && piece.unmaps.is_none_or(|n| n == live.unmaps() || mapped())
    }

    /// Submit one accepted copy on stream `s`; refused while a capture is open or when its ranges
    /// may be gone (`stands`).
    fn copy_one(&mut self, s: u32, piece: &TakenCopy) -> Result<(), VendorError> {
        let st = self.copy_stream(s)?;
        if self.is_capturing() || !self.stands(piece) {
            return Err(VendorError::INVALID_VALUE);
        }
        let (d, s) = piece.ends()?;
        self.bind_device()?;
        // SAFETY: the ranges are disjoint, and each lies inside one allocation of this runtime
        // (`piece`), which stays allocated while the copy runs (`stands`). Kind 4
        // (`cudaMemcpyDefault` / `hipMemcpyDefault`) takes the direction from the addresses
        // (unified addressing), as either side may be a mapped host allocation.
        VendorError::check(unsafe { (self.sym.memcpy)(d, s, piece.n, 4, st) })
    }

    /// **Submit the copies `pieces` on stream `s`**, without waiting; the bytes end as if the
    /// copies ran one after the other. When the driver has a batch call and the order of the pieces
    /// does not matter ([`one_way_apart`]), it gets up to [`BATCH`] pieces a call; otherwise pieces
    /// that are the slices of one copy in three dimensions go by one call, where the driver has
    /// that one (`copy_by_rows`), and each other piece by a call of its own, as in
    /// [`DriverRuntime::copy_raw`]. Every piece is checked before the first call. A failure may
    /// leave any of them in flight.
    pub fn copy_batch(&mut self, s: u32, pieces: &[TakenCopy]) -> Result<(), VendorError> {
        if self.is_capturing() || !pieces.iter().all(|p| self.stands(p)) {
            return Err(VendorError::INVALID_VALUE);
        }
        let Some(batch) = self
            .sym
            .memcpy_batch
            .filter(|_| pieces.len() > 1 && in_any_order(pieces))
        else {
            return self.copy_by_rows(s, pieces);
        };
        let st = self.copy_stream(s)?;
        self.bind_device()?;
        for pieces in pieces.chunks(BATCH) {
            let ends = pieces
                .iter()
                .map(TakenCopy::ends)
                .collect::<Result<Vec<_>, _>>()?;
            let (mut to, mut from): (Vec<Handle>, Vec<Handle>) =
                ends.into_iter().map(|(d, s)| (d, s.cast_mut())).unzip();
            let mut sizes: Vec<usize> = pieces.iter().map(|p| p.n).collect();
            // One attribute, which applies from the first piece on.
            let (mut attributes, mut holds_from, mut fail_at) =
                (CopyAttributes::STREAM, 0_usize, 0_usize);
            // SAFETY: each range lies inside one allocation of this runtime, which stays allocated
            // while the copy runs, and the two of a piece are disjoint (as in `copy_one`). The
            // three lists have `sizes.len()` entries and outlive the call, which reads them before
            // it returns.
            VendorError::check(unsafe {
                batch(
                    to.as_mut_ptr(),
                    from.as_mut_ptr(),
                    sizes.as_mut_ptr(),
                    sizes.len(),
                    &mut attributes,
                    &mut holds_from,
                    1,
                    &mut fail_at,
                    st,
                )
            })?;
        }
        Ok(())
    }

    /// Whether bytes `[addr, addr + n)` lie inside one live device buffer of this runtime, from
    /// when it is made until its owner releases it, or in chunks that are mapped side by side;
    /// never a mapped host allocation. Always true for `n == 0`. A library product or a collective
    /// given raw addresses is refused unless this holds for each range it touches.
    pub fn covers_device(&self, addr: u64, n: u64) -> bool {
        n == 0 || self.device_free.live.covers(RawAddr::Device(addr), n)
    }

    /// Allocate `len` bytes of device memory, **all of them 0** ([`DriverRuntime::alloc_zeroed`]).
    /// Once the buffer is dropped, its memory is freed at this runtime's teardown.
    pub fn malloc(&self, len: usize) -> Result<DeviceBuffer, VendorError> {
        // SAFETY: the closure is this runtime's vendor `malloc` with a one-pointer output.
        unsafe { self.alloc_zeroed(len, |p, n| (self.sym.malloc)(p, n)) }
    }

    /// **Allocate `len` bytes with the vendor call `f` and set them all to 0 before any caller has
    /// their address** ([`DriverRuntime::malloc`]).
    ///
    /// The driver hands out memory as its last user left it, possibly another process, and a kernel
    /// may read a place that was never written, such as a pool page that belongs to no request. The
    /// bytes are set on stream 0, and that stream is waited for here, so no launch can run before
    /// they are set.
    ///
    /// Refused as [`DeviceBuffer::alloc_with`] refuses (`len == 0`, or no pointer written); while a
    /// capture is open, since the memset would go into the graph; and when setting the bytes
    /// failed: that memory is then freed as any dropped buffer is.
    ///
    /// # Safety
    /// As for [`DeviceBuffer::alloc_with`].
    pub unsafe fn alloc_zeroed(
        &self,
        len: usize,
        f: impl FnOnce(*mut Handle, usize) -> Status,
    ) -> Result<DeviceBuffer, VendorError> {
        if self.is_capturing() {
            return Err(VendorError::INVALID_VALUE);
        }
        // SAFETY: `f` is as `alloc_with` asks (caller).
        let new = unsafe { DeviceBuffer::alloc_with(self, len, f) }?;
        // SAFETY: `new` is a live allocation of `len` bytes on this runtime's device, which
        // `alloc_with` bound, and nothing else names it yet; `self.stream` is live.
        VendorError::check(unsafe { (self.sym.memset_async)(new.as_raw(), 0, len, self.stream) })?;
        // SAFETY: `self.stream` is live.
        VendorError::check(unsafe { (self.sym.stream_synchronize)(self.stream) })?;
        Ok(new)
    }

    /// The raw stream handle, for a trusted vendor-library call made inside
    /// [`DriverRuntime::run_lib_call`] (a recording call, its captured nodes attested) or
    /// [`DriverRuntime::run_unrecorded_lib_call`] (refused while a capture is open); a vendor call
    /// on it outside those would add graph nodes no read-back can attribute.
    pub fn raw_stream(&self) -> *mut c_void {
        self.stream
    }
}

/// **A runtime on whose two streams nothing is queued or running**: made only by a wait that
/// succeeded ([`DriverRuntime::idle`], [`DriverRuntime::idle_while`]). It borrows the runtime
/// exclusively, so nothing is queued while it lives.
pub struct Idle<'a>(&'a mut DriverRuntime);

impl Idle<'_> {
    /// **Destroy executable graph `exec`** ([`DriverRuntime::destroy_graph`]), waiting for nothing:
    /// the safe form, for a caller that holds no `unsafe` (the SIMT backend).
    pub fn destroy_graph(&mut self, exec: GraphHandle) -> Result<(), VendorError> {
        // SAFETY: nothing is queued or running on either stream (this type), and every launch of `exec`
        // (`graph_launch`) goes to one of them.
        unsafe { self.0.destroy_graph(exec) }
    }

    /// **Give the mapped host allocation `m` back before teardown**, waiting for nothing: no work
    /// runs that could use it, and from here on no copy may name it. Its block is freed as soon as
    /// every allocation cut from it was given back this way and the runtime cuts no more from it.
    /// One allocation that was only dropped keeps its block until teardown. An allocation of
    /// another runtime is only dropped, since this runtime being idle says nothing about that one's
    /// work. The caller ensures that no captured graph names the bytes (assumption
    /// `graph-buffer-liveness`).
    pub fn give_back(&mut self, mut m: crate::MappedHostAlloc) {
        m.given_back = std::sync::Arc::ptr_eq(&m.block.owner, &self.0.device_free);
        self.0.given_back += 1;
    }
}

/// How long the vendor crates let [`DriverRuntime::refuse`] wait for the streams of a runtime that
/// they refuse as they open it.
pub const REFUSED_END_LIMIT: std::time::Duration = std::time::Duration::from_secs(60);

impl DriverRuntime {
    /// **Give up the device**: its work may still run (an abort of its collectives failed, or did
    /// not end it), so from here on nothing of this runtime is freed or waited for: every queued or
    /// later-dropped buffer and host allocation is leaked, and so are the runtime's graphs,
    /// streams, events and modules when it drops. The vendor's libraries stay loaded for the
    /// process.
    pub fn abandon(&mut self) {
        self.device_free.abandon();
        std::mem::forget(Arc::clone(&self.device_free));
    }

    /// **End this runtime, on which nothing was launched, because `why` refuses its GPU**: wait for
    /// both streams for at most `limit`, then drop the runtime. The returned error says whether the
    /// GPU came to rest; one that did not is given up ([`DriverRuntime::abandon`]).
    pub fn refuse(mut self, why: FfiErr, limit: std::time::Duration) -> FfiErr {
        let until = std::time::Instant::now() + limit;
        let waited = self
            .idle_while(|| {
                if std::time::Instant::now() < until {
                    Ok(())
                } else {
                    Err(VendorError::NOT_READY)
                }
            })
            .map(|_idle| ());
        let how = self.teardown();
        if waited.is_err() {
            self.abandon();
        }
        drop(self);
        FfiErr::AfterOpen {
            why: Box::new(why),
            rest: waited.and_then(|()| how.came_to_rest()),
        }
    }

    /// **A handle that tells how this runtime's teardown ended**, to be asked once the runtime has
    /// dropped. It keeps the GPU claimed while it lives.
    pub fn teardown(&self) -> crate::Teardown {
        crate::Teardown::new(Arc::clone(&self.device_free))
    }
}

impl Drop for DriverRuntime {
    fn drop(&mut self) {
        // Abandoned (`DriverRuntime::abandon`): a stream sync or a free may never return.
        if self.device_free.abandoned() {
            return;
        }
        // Every call below acts on the current device. If this runtime's device cannot be made
        // current, leak its stream, graphs, events, modules, queued frees and every later-dropped
        // buffer (safe) rather than act on another device, or free memory its unsynchronized work
        // or live graphs may still use (not safe).
        if let Err(code) = self.bind_device() {
            self.device_free.abandon_for(code);
            crate::report(format_args!(
                "coral-ffi-common: device {} teardown skipped, set_device returned {code}",
                self.device
            ));
            return;
        }
        if self.is_capturing() {
            // A panic left the capture open: end it so the stream can be destroyed and buffers
            // freed.
            let mut graph: Handle = std::ptr::null_mut();
            // SAFETY: `self.stream` is live; `graph` is a one-pointer output.
            let s = unsafe { (self.sym.stream_end_capture)(self.stream, &mut graph) };
            if !self.close_capture() {
                // A stream still captures (this is not the thread that began it): neither its
                // streams nor its graphs can be ended here, so leak them and every allocation.
                self.device_free.abandon_for(
                    VendorError::check(s)
                        .err()
                        .unwrap_or(VendorError::INVALID_VALUE),
                );
                crate::report(format_args!(
                    "coral-ffi-common: device {} teardown skipped, a capture stayed open",
                    self.device
                ));
                return;
            }
            if s == 0 && !graph.is_null() {
                // SAFETY: `graph` is the live graph of the capture just ended, destroyed once.
                self.device_free
                    .ended(unsafe { (self.sym.graph_destroy)(graph) });
            }
        }
        // SAFETY: both streams are live. Queued work finishes before its modules unload and its buffers are freed.
        let side = VendorError::check(unsafe { (self.sym.stream_synchronize)(self.side) });
        // SAFETY: as above.
        let main = VendorError::check(unsafe { (self.sym.stream_synchronize)(self.stream) });
        if let Err(e) = side.and(main) {
            // Work may still be running (a sticky fault, a hung collective): leak its graphs,
            // modules, streams and every deferred or later-dropped buffer (safe) rather than free
            // memory a running kernel may use.
            self.device_free.abandon_for(e);
            crate::report(format_args!(
                "coral-ffi-common: device {} teardown skipped, stream_synchronize returned {}",
                self.device,
                e.code()
            ));
            return;
        }
        // A poisoned table is still destroyed: its entries are whole (`lock`).
        let graphs = own(&mut self.graphs);
        for (at, g) in graphs.rows.iter().enumerate() {
            let end = graphs.book.to_end(at);
            if matches!(end, GraphEnd::Refused) {
                continue;
            }
            // SAFETY: both handles are live, owned by this runtime and destroyed once (a graph
            // `destroy_graph` destroyed is skipped).
            self.device_free
                .ended(unsafe { (self.sym.graph_exec_destroy)(g.exec) });
            if matches!(end, GraphEnd::Both) {
                // SAFETY: as above (a launched graph's template was destroyed at its first launch).
                self.device_free
                    .ended(unsafe { (self.sym.graph_destroy)(g.graph) });
            }
        }
        let events = own(&mut self.events);
        for (at, &e) in events.handles.iter().enumerate() {
            if events.book.is_live(at) {
                // SAFETY: a live event owned by this runtime, destroyed once.
                self.device_free
                    .ended(unsafe { (self.sym.event_destroy)(e) });
            }
        }
        for k in &own(&mut self.kernels).rows {
            // SAFETY: `k.module` is live and unloaded once.
            self.device_free
                .ended(unsafe { (self.sym.module_unload)(k.module) });
        }
        // SAFETY: `self.side` and `self.stream` are the live streams, each destroyed once.
        self.device_free
            .ended(unsafe { (self.sym.stream_destroy)(self.side) });
        // SAFETY: as above.
        self.device_free
            .ended(unsafe { (self.sym.stream_destroy)(self.stream) });
        // No graph is left that could use a deferred buffer or mapped allocation.
        self.device_free.flush();
    }
}
