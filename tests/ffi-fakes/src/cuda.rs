//! **The recording fake as an NVIDIA driver** ([`recording_syms`], [`instantiate`]) **and
//! cuBLASLt** ([`lt`]): the calls, their recording, copies, events, captures and replays are the
//! [`crate::recorder`]'s and [`crate::graph`]'s; what differs from AMD's is here. It shows the
//! calls that our code makes and how it takes what a graph reads back as, never a kernel or
//! NVIDIA's software.
//!
//! - **What a capture reads back as** is taken from eleven whole Llama steps captured on an H100
//!   ([`STEPS`]). A launch of ours is one kernel node with its arguments. A product is one or two
//!   nodes ([`Product`]): a kernel whose `kernelParams` is null, before it a 4-byte memset, or
//!   after it a second kernel on a typed edge. Which of them follows from the algorithm, so a test
//!   says it with each algorithm ([`accept`]).
//! - **It refuses** what the driver and the library were seen to refuse there: a workspace off 256
//!   bytes, A, B or D off 16 bytes. It also refuses an algorithm that no test accepted, a function
//!   that no test registered (`graph::register_params`), and a plain query of typed edges.
//! - **A kernel that was built for a cluster of blocks** (`graph::register_clustered`) is launched
//!   in that cluster, over a grid that is a multiple of it, or not at all. That is more than
//!   NVIDIA's driver asks: of a kernel whose binary has no shape, as DeepGEMM's, it cannot know
//!   that a launch forgot the cluster, and the kernel gives wrong numbers. The node of such a
//!   launch keeps the shape, and so does each replay. No card was asked for these answers: they
//!   follow the text of cuda.h (trust assumption `cluster-launch`).
//! - **A call or an attribute it does not know ends the process by name**, so that nothing passes
//!   on an answer that nobody looked up.
use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, c_uint, c_void};
use std::sync::Mutex;

use coral_driver_ffi::{CoreSyms, CuGraphEdgeData, GetEdges, Handle, MemsetNodeParams, TargetQuery};

use crate::graph;
use crate::recorder::launch_in;

/// `CUDA_ERROR_INVALID_VALUE`.
const INVALID_VALUE: c_int = 1;
/// `CUDA_ERROR_LOSSY_QUERY`, as an H100's driver gave it: typed edges were asked for without a
/// place for their data.
pub const LOSSY_QUERY: c_int = 402;
/// `CUDA_ERROR_NOT_FOUND`.
pub const NOT_FOUND: c_int = 500;
/// `CUBLAS_STATUS_INVALID_VALUE`.
pub const CUBLAS_INVALID_VALUE: c_int = 7;
/// `CUBLAS_STATUS_NOT_SUPPORTED`.
pub const CUBLAS_NOT_SUPPORTED: c_int = 15;

/// The kernel that does a product's work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Main {
    /// Its launch grid.
    pub grid: [u32; 3],
    /// Its dynamic shared memory, in bytes.
    pub shared: u32,
}

/// **What a captured cuBLASLt product is in its graph.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Product {
    /// One kernel.
    One(Main),
    /// A memset of the workspace's first 4 bytes, then the kernel.
    Cleared(Main),
    /// The kernel, then one that sums up its parts, whose grid is this. It may start before the
    /// first has ended: a typed edge.
    Split(Main, [u32; 3]),
}

impl Product {
    fn nodes(self) -> Vec<LibNode> {
        match self {
            Product::One(k) => vec![LibNode::Main(k)],
            Product::Cleared(k) => vec![LibNode::Clear, LibNode::Main(k)],
            Product::Split(k, sum) => vec![LibNode::Main(k), LibNode::Sum(sum)],
        }
    }
}

/// One node of a captured call of NVIDIA's: a product's, or a collective's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LibNode {
    Clear,
    Main(Main),
    Sum([u32; 3]),
    /// The kernel of an NCCL call ([`crate::nccl`]).
    Nccl,
}

impl LibNode {
    /// Its `CUgraphNodeType`.
    pub(crate) fn kind(self) -> c_int {
        match self {
            LibNode::Clear => 2,
            LibNode::Main(_) | LibNode::Sum(_) | LibNode::Nccl => 0,
        }
    }
    /// Whether it may start before the node ahead of it has ended.
    pub(crate) fn starts_early(self) -> bool {
        matches!(self, LibNode::Sum(_))
    }
    /// Its function, grid, block and shared bytes; the library's functions are none that we loaded.
    pub(crate) fn launch(self) -> (u64, [u32; 3], [u32; 3], u32) {
        match self {
            LibNode::Clear => (0, [0; 3], [0; 3], 0),
            LibNode::Main(k) => (0x4b00_0001, k.grid, [384, 1, 1], k.shared),
            LibNode::Sum(grid) => (0x4b00_0002, grid, [32, 16, 1], 0),
            LibNode::Nccl => (0x4b00_0003, [32, 1, 1], [384, 1, 1], 0),
        }
    }
}

/// **One whole Llama 3.1 8B step as an H100 captured it**: every graph was one chain, so its calls
/// and products say all of it.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    /// A prompt step (one attention launch a layer) or a decode step (two).
    pub prompt: bool,
    /// Its rows, and the requests that share them.
    pub rows: [u32; 2],
    /// The products of each of the [`LAYERS`] layers in order (qkv, o, gate and up, down), then the
    /// head's.
    pub products: [Product; 5],
    /// The nodes and the typed edges that the driver listed.
    pub listed: [usize; 2],
}

/// The layers of a [`Step`].
pub const LAYERS: usize = 32;

impl Step {
    /// The step's calls in order: `None` a launch of ours, `Some` a product.
    pub fn calls(&self) -> Vec<Option<Product>> {
        let [qkv, o, gate, down, head] = self.products.map(Some);
        let attention: &[Option<Product>] = if self.prompt { &[None] } else { &[None, None] };
        // Embedding and first norm; rotary, cache write and attention between qkv and o; the two
        // norms with their adds, and SwiGLU.
        let layer = [
            &[qkv, None, None],
            attention,
            &[o, None, gate, None, down, None],
        ]
        .concat();
        [
            vec![None; 2],
            layer.repeat(LAYERS),
            vec![head],
            vec![None; 3],
        ]
        .concat()
    }
}

const fn main(x: u32, y: u32, shared: u32) -> Main {
    Main {
        grid: [x, y, 1],
        shared,
    }
}
const fn one(x: u32, y: u32, shared: u32) -> Product {
    Product::One(main(x, y, shared))
}
const fn cleared(y: u32, shared: u32) -> Product {
    Product::Cleared(main(2, y, shared))
}
const fn split(x: u32, y: u32, shared: u32, sum: u32) -> Product {
    Product::Split(main(x, y, shared), [128, sum, 1])
}
const fn step(prompt: bool, rows: [u32; 2], listed: [usize; 2], products: [Product; 5]) -> Step {
    Step {
        prompt,
        rows,
        products,
        listed,
    }
}

/// The products of a decode step of 1 to 8 rows.
const FEW: [Product; 5] = [
    one(4, 24, 164_308),
    split(2, 64, 164_292, 1),
    one(2, 66, 225_652),
    split(2, 64, 164_292, 1),
    cleared(66, 217_268),
];

/// **The eleven steps** that were captured, on cuBLASLt 13.2.
pub const STEPS: [Step; 11] = [
    step(false, [1, 1], [423, 64], FEW),
    step(false, [2, 2], [423, 64], FEW),
    step(false, [8, 8], [423, 64], FEW),
    step(
        false,
        [16, 16],
        [422, 64],
        [
            one(4, 24, 180_692),
            split(4, 16, 219_468, 1),
            one(2, 66, 219_484),
            split(2, 64, 180_676, 1),
            one(2, 66, 219_292),
        ],
    ),
    step(
        false,
        [32, 32],
        [390, 32],
        [
            one(4, 24, 213_460),
            one(2, 64, 180_692),
            one(2, 66, 221_508),
            split(2, 64, 213_444, 2),
            one(2, 66, 225_436),
        ],
    ),
    step(
        true,
        [64, 1],
        [359, 32],
        [
            one(2, 64, 231_868),
            one(2, 64, 213_460),
            one(2, 64, 200_908),
            split(2, 64, 229_756, 4),
            cleared(66, 217_268),
        ],
    ),
    step(
        true,
        [256, 1],
        [327, 0],
        [
            one(2, 64, 217_356),
            one(2, 64, 213_268),
            one(2, 66, 213_188),
            one(2, 64, 213_268),
            cleared(66, 217_268),
        ],
    ),
    step(
        true,
        [256, 32],
        [326, 0],
        [
            one(2, 64, 217_356),
            one(2, 64, 213_268),
            one(2, 66, 213_188),
            one(2, 64, 213_268),
            one(2, 66, 225_436),
        ],
    ),
    step(
        true,
        [512, 1],
        [359, 0],
        [
            one(2, 64, 221_420),
            one(2, 64, 213_220),
            cleared(66, 211_164),
            one(2, 64, 213_220),
            cleared(66, 217_268),
        ],
    ),
    step(
        true,
        [1024, 1],
        [359, 0],
        [
            one(2, 66, 221_420),
            one(2, 64, 213_188),
            cleared(66, 213_188),
            one(2, 64, 213_188),
            cleared(66, 217_268),
        ],
    ),
    step(
        true,
        [2048, 1],
        [391, 0],
        [
            cleared(66, 213_188),
            one(2, 66, 213_188),
            cleared(66, 188_636),
            one(2, 66, 213_188),
            cleared(66, 217_268),
        ],
    ),
];

/// The algorithms that the library accepts: what a captured product of each is, and the workspace
/// it asks for.
static ALGORITHMS: Mutex<BTreeMap<[u64; 8], (Product, usize)>> = Mutex::new(BTreeMap::new());

/// **From now on cuBLASLt accepts algorithm `algo`** with `workspace` bytes, and a captured product
/// of it is `product`.
pub fn accept(algo: [u64; 8], product: Product, workspace: usize) {
    if let Ok(mut a) = ALGORITHMS.lock() {
        a.insert(algo, (product, workspace));
    }
}

/// A call that the fake has no answer for: the process ends, and says which. (A panic cannot leave
/// a C function.)
fn unknown(call: &str) -> ! {
    eprintln!(
        "fake CUDA: {call}: a call that this fake does not know (tests/ffi-fakes/src/cuda.rs)"
    );
    std::process::abort()
}

/// A refusal, its reason printed.
fn refuse(status: c_int, why: &str) -> c_int {
    eprintln!("fake CUDA: refused with {status}: {why}");
    status
}

/// **The fake driver's entry points**, on a GPU that says it is an H100's (`sm_90`). Every field is
/// named here, so a new one does not compile until someone says what NVIDIA's driver does.
pub fn recording_syms() -> CoreSyms {
    let r = crate::recorder::recording_syms();
    CoreSyms {
        stream_create_with_flags: r.stream_create_with_flags,
        stream_destroy: r.stream_destroy,
        stream_synchronize: r.stream_synchronize,
        stream_begin_capture: r.stream_begin_capture,
        stream_end_capture: r.stream_end_capture,
        stream_get_capture_info: r.stream_get_capture_info,
        graph_exec_destroy: r.graph_exec_destroy,
        graph_destroy: r.graph_destroy,
        graph_launch: r.graph_launch,
        graph_get_nodes: r.graph_get_nodes,
        graph_node_get_type: r.graph_node_get_type,
        graph_get_edges: GetEdges::WithData(get_edges),
        graph_kernel_node_get_params: kernel_params,
        module_load_data: r.module_load_data,
        module_unload: r.module_unload,
        module_get_function: function,
        func_set_attribute: set_function_attribute,
        launch_kernel: launch,
        launch_ex: Some(launch_ex),
        graph_kernel_node_get_attribute: Some(node_attribute),
        graph_memset_node_get_params: Some(memset_params),
        memcpy: r.memcpy,
        // As the binding has it: copies at an even distance go by one call, each other one by a
        // call of its own.
        memcpy_batch: None,
        memcpy_3d: Some(crate::recorder::copy_rows),
        // The fake has no second GPU to reach: asking for one is refused by our own binding.
        malloc: r.malloc,
        memset_async: r.memset_async,
        free: r.free,
        host_alloc: r.host_alloc,
        host_alloc_policy_flag: r.host_alloc_policy_flag,
        host_free: r.host_free,
        host_get_device_pointer: r.host_get_device_pointer,
        device_get_attribute: device_attribute,
        pageable_attr: Some(88),
        target_query: TargetQuery::Attrs {
            major: 75,
            minor: 76,
        },
        pci_bus_id: r.pci_bus_id,
        event_create_with_flags: r.event_create_with_flags,
        event_record: r.event_record,
        event_synchronize: r.event_synchronize,
        event_query: r.event_query,
        stream_wait_event: r.stream_wait_event,
        event_destroy: r.event_destroy,
        event_elapsed_time: r.event_elapsed_time,
        set_device: r.set_device,
        get_device: r.get_device,
        func_get_param_info: Some(parameter),
        param_sizes_in: None,
        func_get_attribute: Some(function_attribute),
        mem_get_info: memory,
        mapping: Some(crate::mapped::calls()),
    }
}

/// `cudaGraphInstantiate`.
///
/// # Safety
/// Called only by the runtime: `exec` is one writable pointer.
pub unsafe extern "C" fn instantiate(exec: *mut Handle, captured: Handle, flags: u64) -> c_int {
    if flags != 0 {
        unknown(&format!("cudaGraphInstantiate(flags {flags})"));
    }
    let null = std::ptr::null_mut();
    // SAFETY: the caller's contract; the recorder's instantiation reads no log.
    unsafe { graph::instantiate(exec, captured, null, null.cast(), 0) }
}

/// `cudaDeviceGetAttribute`: the codes of driver_types.h that cuda-ffi reads.
unsafe extern "C" fn device_attribute(v: *mut c_int, code: c_int, _: c_int) -> c_int {
    let is = match code {
        16 => 132,     // MultiProcessorCount
        18 => 0,       // Integrated
        19 => 1,       // CanMapHostMemory
        75 => 9,       // ComputeCapabilityMajor
        76 => 0,       // ComputeCapabilityMinor
        81 => 233_472, // MaxSharedMemoryPerMultiprocessor
        88 => 0,       // PageableMemoryAccess
        _ => unknown(&format!("cudaDeviceGetAttribute({code})")),
    };
    // SAFETY: the runtime passes one writable number.
    unsafe { *v = is };
    0
}

/// `cudaMemGetInfo`, of a card with 80 GB.
unsafe extern "C" fn memory(free: *mut usize, total: *mut usize) -> c_int {
    // SAFETY: the runtime passes two writable sizes.
    unsafe { (*free, *total) = (79 << 30, 80 << 30) };
    0
}

/// `cuModuleGetFunction`: only a symbol that a test registered is in the module.
unsafe extern "C" fn function(f: *mut Handle, module: Handle, name: *const c_char) -> c_int {
    let mut made: Handle = std::ptr::null_mut();
    // SAFETY: the runtime's own arguments, and one writable handle.
    let status =
        unsafe { (crate::recorder::recording_syms().module_get_function)(&mut made, module, name) };
    if status == 0 && graph::sizes_of(made as u64).is_none() {
        return refuse(NOT_FOUND, "a function whose parameters no test registered");
    }
    // SAFETY: the runtime passes one writable handle.
    unsafe { *f = made };
    status
}

/// `cuFuncSetAttribute`: the limit of a function's shared memory (8).
unsafe extern "C" fn set_function_attribute(_: Handle, code: c_int, _: c_int) -> c_int {
    if code != 8 {
        unknown(&format!("cuFuncSetAttribute({code})"));
    }
    0
}

/// `cuFuncGetAttribute`: whether a cluster must be set (10), which it says of none, and the width,
/// height and depth of the one that the binary has (11 to 13), 0 without one.
unsafe extern "C" fn function_attribute(v: *mut c_int, code: c_int, f: Handle) -> c_int {
    let has = |side: usize| {
        graph::cluster_of(f as u64)
            .filter(|c| c.compiled)
            .map_or(0, |c| c.shape[side] as c_int)
    };
    let is = match code {
        10 => 0,
        11 => has(0),
        12 => has(1),
        13 => has(2),
        _ => unknown(&format!("cuFuncGetAttribute({code})")),
    };
    // SAFETY: the runtime passes one writable number.
    unsafe { *v = is };
    0
}

/// `cuFuncGetParamInfo`: each parameter at its size, on the largest power of two, up to 8, that
/// divides it.
unsafe extern "C" fn parameter(f: Handle, i: usize, offset: *mut usize, size: *mut usize) -> c_int {
    let sizes = graph::sizes_of(f as u64).unwrap_or_default();
    let Some(&n) = sizes.get(i) else {
        return INVALID_VALUE;
    };
    let aligned = |at: usize, n: usize| at.next_multiple_of(1 << n.trailing_zeros().min(3));
    let ends = sizes[..i].iter().fold(0, |at, &n| aligned(at, n) + n);
    // SAFETY: the runtime passes two writable sizes.
    unsafe { (*offset, *size) = (aligned(ends, n), n) };
    0
}

/// `cuLaunchKernel`: a launch in no cluster.
#[allow(clippy::too_many_arguments, reason = "the vendor's signature")]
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
    if let Some(c) = graph::cluster_of(f as u64) {
        return refuse(
            INVALID_VALUE,
            &format!(
                "a kernel built for a cluster of {:?} blocks is launched in none",
                c.shape
            ),
        );
    }
    launch_in(
        f,
        ([gx, gy, gz], [bx, by, bz]),
        shared,
        stream,
        params,
        None,
    )
}

/// The most blocks that an H100 holds in one cluster.
const MOST_IN_A_CLUSTER: u32 = 8;

/// `cuLaunchKernelEx`: a launch in a cluster (attribute 4). Nothing that the server runs makes a
/// cooperative launch (attribute 2) or one that starts early (6), so either ends the process.
unsafe extern "C" fn launch_ex(
    config: *const coral_driver_ffi::LaunchConfig,
    f: Handle,
    params: *mut Handle,
    _: *mut Handle,
) -> c_int {
    let _call = crate::host_time::inside(true);
    // SAFETY: the runtime passes a live config, whose `attrs` has `num_attrs` entries.
    let (c, attrs) = unsafe {
        let c = &*config;
        (
            c,
            if c.num_attrs == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(c.attrs, c.num_attrs as usize)
            },
        )
    };
    if let Some(other) = attrs.iter().find(|a| a.id != 4) {
        unknown(&format!("cuLaunchKernelEx(attribute {})", other.id));
    }
    let [one] = attrs else {
        unknown(&format!("cuLaunchKernelEx with {} attributes", attrs.len()))
    };
    let low = |v: u64| u32::try_from(v & 0xffff_ffff).unwrap_or(u32::MAX);
    let shape = [
        low(one.value[0]),
        low(one.value[0] >> 32),
        low(one.value[1]),
    ];
    let blocks = shape.iter().try_fold(1u32, |n, side| n.checked_mul(*side));
    if blocks.is_none_or(|n| n == 0 || n > MOST_IN_A_CLUSTER) {
        return refuse(INVALID_VALUE, &format!("a cluster of {shape:?} blocks"));
    }
    if c.grid
        .iter()
        .zip(shape)
        .any(|(grid, side)| grid % side != 0)
    {
        return refuse(
            INVALID_VALUE,
            &format!("a grid of {:?} blocks in clusters of {shape:?}", c.grid),
        );
    }
    match graph::cluster_of(f as u64) {
        Some(built) if built.shape == shape => {}
        built => {
            return refuse(
                INVALID_VALUE,
                &format!("a launch in clusters of {shape:?} of a kernel built for {built:?}"),
            )
        }
    }
    launch_in(
        f,
        (c.grid, c.block),
        c.shared_mem_bytes,
        c.stream,
        params,
        Some(shape),
    )
}

/// `cuGraphKernelNodeGetAttribute`: no node is cooperative (2), and the cluster (4) is that of the
/// launch, 0 for none.
unsafe extern "C" fn node_attribute(node: Handle, code: c_uint, v: *mut [u64; 8]) -> c_int {
    if code != 2 && code != 4 {
        unknown(&format!("cuGraphKernelNodeGetAttribute({code})"));
    }
    let Some(n) = graph::node_of(node) else {
        return INVALID_VALUE;
    };
    let [x, y, z] = n
        .cluster
        .filter(|_| code == 4)
        .unwrap_or([0; 3])
        .map(u64::from);
    // SAFETY: the runtime passes the 64-byte value union.
    unsafe { *v = [x | (y << 32), z, 0, 0, 0, 0, 0, 0] };
    0
}

/// `cuGraphGetEdges_v2`: each edge with its type and ports.
unsafe extern "C" fn get_edges(
    captured: Handle,
    from: *mut Handle,
    to: *mut Handle,
    data: *mut c_void,
    n: *mut usize,
) -> c_int {
    let all = match graph::edges(captured) {
        Ok(all) => all,
        Err(status) => return status,
    };
    if !from.is_null() && data.is_null() && all.iter().any(|e| e.2) {
        return LOSSY_QUERY;
    }
    let data: *mut CuGraphEdgeData = data.cast();
    // SAFETY: a writable count and, when the arrays are non-null, `*n` writable places in each.
    unsafe {
        if !from.is_null() && !to.is_null() {
            for (i, &(a, b, early)) in all.iter().enumerate().take(*n) {
                (*from.add(i), *to.add(i)) = (a, b);
                if !data.is_null() {
                    // `CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC` out of the port of that name.
                    let kind = u8::from(early);
                    data.add(i).write(CuGraphEdgeData {
                        from_port: kind,
                        to_port: 0,
                        ty: kind,
                        reserved: [0; 5],
                    });
                }
            }
        }
        *n = all.len();
    }
    0
}

/// `CUDA_KERNEL_NODE_PARAMS_v2`.
#[repr(C)]
struct KernelParams {
    func: Handle,
    grid: [c_uint; 3],
    block: [c_uint; 3],
    shared: c_uint,
    params: *mut Handle,
    extra: *mut Handle,
    kern: Handle,
    ctx: Handle,
}

/// `cuGraphKernelNodeGetParams_v2`: a product's own kernel, and a collective's, reads back with a
/// null `kernelParams`.
unsafe extern "C" fn kernel_params(node: Handle, p: *mut c_void) -> c_int {
    let Some(n) = graph::node_of(node).filter(|n| n.cublaslt != Some(LibNode::Clear)) else {
        return INVALID_VALUE;
    };
    let null = std::ptr::null_mut();
    let params = if matches!(n.cublaslt, Some(LibNode::Main(_) | LibNode::Nccl)) {
        null
    } else {
        graph::arguments_at(node) as *mut Handle
    };
    let v = KernelParams {
        func: n.func as Handle,
        grid: n.grid,
        block: n.block,
        shared: n.shared,
        params,
        extra: std::ptr::null_mut(),
        kern: std::ptr::null_mut(),
        ctx: std::ptr::null_mut(),
    };
    // SAFETY: the runtime passes its tail-padded params struct, at least as long as `KernelParams`.
    unsafe { std::ptr::write_unaligned(p.cast::<KernelParams>(), v) };
    0
}

/// `cuGraphMemsetNodeGetParams`: a product's memset, of the first 4 bytes of its workspace.
unsafe extern "C" fn memset_params(node: Handle, p: *mut MemsetNodeParams) -> c_int {
    let Some(n) = graph::node_of(node).filter(|n| n.cublaslt == Some(LibNode::Clear)) else {
        return INVALID_VALUE;
    };
    let dst = n.matmul.map_or(0, |m| m.workspace.0);
    // SAFETY: the runtime passes one writable params struct.
    unsafe {
        p.write(MemsetNodeParams {
            dst,
            pitch: 0,
            value: 0,
            element: 1,
            width: 4,
            height: 1,
        })
    };
    0
}

/// **The ten cuBLASLt entry points**, each with the signature of cublasLt.h. Making and ending
/// handles, descriptors and layouts, and what a product was given, are [`crate::recorder::lt`]'s.
pub mod lt {
    use super::{graph, refuse, unknown, ALGORITHMS, CUBLAS_INVALID_VALUE, CUBLAS_NOT_SUPPORTED};
    pub use crate::recorder::lt::{create, desc_create, destroy, layout_create};
    use crate::recorder::lt::{ran, transpose, Given};
    use std::ffi::{c_int, c_void};

    type P = *mut c_void;
    type C = *const c_void;

    /// `cublasLtMatmulHeuristicResult_t`.
    #[repr(C)]
    struct Checked {
        algo: [u64; 8],
        workspace: usize,
        state: c_int,
        waves: f32,
        reserved: [c_int; 4],
    }

    /// The 64 bytes at `algo`.
    ///
    /// # Safety
    /// 64 readable bytes, or null.
    unsafe fn read(algo: C) -> [u64; 8] {
        if algo.is_null() {
            return [0; 8];
        }
        // SAFETY: the caller's contract.
        unsafe { algo.cast::<[u64; 8]>().read_unaligned() }
    }

    /// `cublasLtMatmulDescSetAttribute`: the transposes of A (3) and B (4), which are kept.
    ///
    /// # Safety
    /// `value` is `size` readable bytes.
    pub unsafe extern "C" fn desc_set(descriptor: P, code: c_int, value: C, size: usize) -> c_int {
        let at = match (code, size) {
            (3, 4) => 0,
            (4, 4) => 1,
            _ => unknown(&format!(
                "cublasLtMatmulDescSetAttribute({code}, {size} bytes)"
            )),
        };
        // SAFETY: the caller's contract, here 4 bytes.
        transpose(descriptor, at, unsafe {
            value.cast::<u32>().read_unaligned()
        });
        0
    }

    /// `cublasLtMatrixLayoutSetAttribute`: the count of a batch (5) and the step from one matrix to
    /// the next (6).
    ///
    /// # Safety
    /// None beyond the C signature: the value is not read.
    pub unsafe extern "C" fn layout_set(_: P, code: c_int, _: C, size: usize) -> c_int {
        if !matches!((code, size), (5, 4) | (6, 8)) {
            unknown(&format!(
                "cublasLtMatrixLayoutSetAttribute({code}, {size} bytes)"
            ));
        }
        0
    }

    /// `cublasLtMatmulAlgoCheck`: an algorithm that a test accepted, with the workspace that it
    /// said.
    ///
    /// # Safety
    /// `algo` is 64 readable bytes and `result` one writable result.
    pub unsafe extern "C" fn algo_check(
        _: P,
        _: P,
        _: P,
        _: P,
        _: P,
        _: P,
        algo: C,
        result: P,
    ) -> c_int {
        // SAFETY: the caller's contract.
        let algo = unsafe { read(algo) };
        let Some((_, workspace)) = ALGORITHMS.lock().ok().and_then(|a| a.get(&algo).copied())
        else {
            return refuse(CUBLAS_NOT_SUPPORTED, "an algorithm that no test accepted");
        };
        // SAFETY: the caller's contract.
        unsafe {
            result.cast::<Checked>().write(Checked {
                algo,
                workspace,
                state: 0,
                waves: 1.0,
                reserved: [0; 4],
            })
        };
        0
    }

    /// `cublasLtMatmul`: recorded and counted, or captured as the nodes of its algorithm; nothing
    /// is written. As on an H100 a workspace off 256 bytes is an invalid value, and A, B or D off
    /// 16 is not supported.
    ///
    /// # Safety
    /// `algo` is 64 readable bytes, `alpha` and `beta` are an `f32` each; the operands are only
    /// recorded.
    #[allow(clippy::too_many_arguments, reason = "the vendor's signature")]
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
        algo: C,
        workspace: P,
        workspace_len: usize,
        stream: P,
    ) -> c_int {
        // SAFETY: the caller's contract.
        let known = ALGORITHMS
            .lock()
            .ok()
            .and_then(|all| all.get(&unsafe { read(algo) }).copied());
        let Some((product, needs)) = known else {
            return refuse(
                CUBLAS_NOT_SUPPORTED,
                "a product of an algorithm that no test accepted",
            );
        };
        if !(workspace as u64).is_multiple_of(256) || workspace_len < needs {
            return refuse(
                CUBLAS_INVALID_VALUE,
                "a workspace that is too short, or not on 256 bytes",
            );
        }
        let ops = [a as u64, b as u64, c as u64, d as u64];
        if [ops[0], ops[1], ops[3]]
            .iter()
            .any(|x| !x.is_multiple_of(16))
        {
            return refuse(CUBLAS_NOT_SUPPORTED, "A, B or D not on 16 bytes");
        }
        let layouts = [a_layout, b_layout, c_layout, d_layout];
        let given = Given {
            descriptor,
            ops,
            layouts,
            workspace: (workspace as u64, workspace_len),
            stream,
        };
        // SAFETY: the caller's contract.
        let m = unsafe { given.received([alpha, beta], algo, 8) };
        if !graph::capture_cublaslt(stream, m, &product.nodes()) {
            crate::hang::queued(m.stream);
            ran(m);
        }
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recorder::Matmul;

    const KERNEL: Main = Main {
        grid: [2, 64, 1],
        shared: 164_292,
    };
    const WORKSPACE: u64 = 0x7000;

    /// The graph of one product, its nodes, and the driver.
    fn captured(is: Product) -> (CoreSyms, Handle, Vec<Handle>) {
        let s = recording_syms();
        let null = std::ptr::null_mut();
        let (mut stream, mut g, mut n): (Handle, Handle, usize) = (null, null, 0);
        let (workspace, how) = ((WORKSPACE, 1024), Default::default());
        let m = Matmul {
            ops: [16; 4],
            shapes: [(1, 1); 4],
            workspace,
            stream: 0,
            how,
        };
        // SAFETY: each out-pointer is a live local.
        unsafe {
            assert_eq!((s.stream_create_with_flags)(&mut stream, 1), 0);
            assert_eq!((s.stream_begin_capture)(stream, 0), 0);
            assert!(graph::capture_cublaslt(stream, m, &is.nodes()));
            assert_eq!((s.stream_end_capture)(stream, &mut g), 0);
            assert_eq!((s.graph_get_nodes)(g, null.cast(), &mut n), 0);
            let mut nodes = vec![null; n];
            assert_eq!((s.graph_get_nodes)(g, nodes.as_mut_ptr(), &mut n), 0);
            (s, g, nodes)
        }
    }

    /// A kernel node's grid, block and shared bytes, and whether its `kernelParams` is null.
    type Launch = ([u32; 3], [u32; 3], u32, bool);

    /// A node's type, and for a kernel its launch.
    fn read(s: &CoreSyms, node: Handle) -> (c_int, Option<Launch>) {
        let mut ty = -1;
        // SAFETY: a struct of numbers and pointers, for which zeros are a value.
        let mut p: KernelParams = unsafe { std::mem::zeroed() };
        // SAFETY: each out-pointer is a live local of the type that the call writes.
        let status = unsafe {
            assert_eq!((s.graph_node_get_type)(node, &mut ty), 0);
            (s.graph_kernel_node_get_params)(node, (&raw mut p).cast())
        };
        (
            ty,
            (status == 0).then(|| (p.grid, p.block, p.shared, p.params.is_null())),
        )
    }

    /// **Each product reads back as the H100's**: the main kernel with null `kernelParams` and the
    /// one that sums up with them set, for a cleared product a memset of 4 bytes at the workspace's
    /// start, and for a split one a typed edge, out of port 1.
    #[test]
    fn a_product_reads_back_as_on_the_h100() {
        let main = (0, Some((KERNEL.grid, [384, 1, 1], KERNEL.shared, true)));
        let sum = (0, Some(([128, 2, 1], [32, 16, 1], 0, false)));
        let (plain, typed) = ((0, 0, 0), (1, 0, 1));
        for (is, nodes, edges) in [
            (Product::One(KERNEL), vec![main], vec![]),
            (Product::Cleared(KERNEL), vec![(2, None), main], vec![plain]),
            (
                Product::Split(KERNEL, [128, 2, 1]),
                vec![main, sum],
                vec![typed],
            ),
        ] {
            let (s, g, at) = captured(is);
            assert_eq!(
                at.iter().map(|&n| read(&s, n)).collect::<Vec<_>>(),
                nodes,
                "{is:?}"
            );
            let GetEdges::WithData(get) = s.graph_get_edges else {
                panic!("CUDA's edges have data")
            };
            let null: Handle = std::ptr::null_mut();
            let (mut from, mut to, mut data) =
                ([null; 4], [null; 4], [CuGraphEdgeData::default(); 4]);
            let mut n = 0;
            // SAFETY: four places in each array.
            unsafe {
                assert_eq!(
                    (get(g, null.cast(), null.cast(), null, &mut n), n),
                    (0, edges.len()),
                    "the count"
                );
                n = 4;
                assert_eq!(
                    get(
                        g,
                        from.as_mut_ptr(),
                        to.as_mut_ptr(),
                        data.as_mut_ptr().cast(),
                        &mut n
                    ),
                    0
                );
            }
            let ports: Vec<_> = data[..n]
                .iter()
                .map(|d| (d.from_port, d.to_port, d.ty))
                .collect();
            assert_eq!(ports, edges, "{is:?}");
            // SAFETY: as above.
            let without = unsafe { get(g, from.as_mut_ptr(), to.as_mut_ptr(), null, &mut n) };
            assert_eq!(
                without,
                if edges == [typed] { LOSSY_QUERY } else { 0 },
                "{is:?}"
            );
            let mut set = MemsetNodeParams::default();
            // SAFETY: a live local.
            let status = unsafe { memset_params(at[0], &mut set) };
            if matches!(is, Product::Cleared(_)) {
                assert_eq!(
                    (status, set),
                    (
                        0,
                        MemsetNodeParams {
                            dst: WORKSPACE,
                            element: 1,
                            width: 4,
                            height: 1,
                            ..set
                        }
                    )
                );
            } else {
                assert_eq!(status, INVALID_VALUE, "no memset");
            }
        }
    }

    /// Each parameter stands where C puts it, a struct of three words on 4 bytes, and the one after
    /// the last is refused.
    #[test]
    fn the_driver_gives_a_functions_parameters() {
        graph::register_params("cuda_tests_parameters", &[4, 8, 1, 12]);
        let s = recording_syms();
        let (null, mut f): (Handle, Handle) = (std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: live locals and a C string.
        unsafe {
            assert_eq!(
                (s.module_get_function)(&mut f, null, c"cuda_tests_parameters".as_ptr()),
                0
            );
            assert_eq!(
                (s.module_get_function)(&mut null.clone(), null, c"cuda_tests_not_there".as_ptr()),
                NOT_FOUND
            );
        }
        let get = |i| {
            let (mut offset, mut size) = (0, 0);
            // SAFETY: two live locals.
            (unsafe { parameter(f, i, &mut offset, &mut size) } == 0).then_some((offset, size))
        };
        assert_eq!(
            [0, 1, 2, 3, 4].map(get),
            [
                Some((0, 4)),
                Some((8, 8)),
                Some((16, 1)),
                Some((20, 12)),
                None
            ]
        );
    }

    /// `cuLaunchKernelEx` of `f` on `stream`: a grid of `grid` blocks of 64 threads, with the one
    /// attribute `id`, which holds the numbers `shape`.
    fn in_cluster(f: Handle, shape: [u32; 3], id: c_uint, grid: [u32; 3], stream: Handle) -> c_int {
        let value = [
            u64::from(shape[0]) | u64::from(shape[1]) << 32,
            u64::from(shape[2]),
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        let mut attr = coral_driver_ffi::LaunchAttr { id, pad: 0, value };
        let config = coral_driver_ffi::LaunchConfig {
            grid,
            block: [64, 1, 1],
            shared_mem_bytes: 0,
            stream,
            attrs: &mut attr,
            num_attrs: 1,
        };
        let mut word = 7u64;
        let mut params: [Handle; 1] = [(&raw mut word).cast()];
        // SAFETY: a live config with its one attribute, and the one parameter of 8 bytes.
        unsafe { launch_ex(&config, f, params.as_mut_ptr(), std::ptr::null_mut()) }
    }

    /// The kernel `name`, with one parameter of 8 bytes, built for `cluster`.
    fn loaded(name: &std::ffi::CStr, cluster: Option<graph::Cluster>) -> Handle {
        let symbol = name.to_str().expect("a symbol");
        match cluster {
            Some(c) => graph::register_clustered(None, symbol, &[8], c),
            None => graph::register_params(symbol, &[8]),
        }
        let mut f: Handle = std::ptr::null_mut();
        // SAFETY: a live local and a C string.
        assert_eq!(
            unsafe {
                (recording_syms().module_get_function)(&mut f, std::ptr::null_mut(), name.as_ptr())
            },
            0
        );
        f
    }

    /// The clusters of the launches of `f` that ran, called and replayed.
    fn ran(f: Handle) -> Vec<Option<[u32; 3]>> {
        let of = |c: &crate::recorder::Call| match c {
            crate::recorder::Call::Launch { func, cluster, .. } if *func == f as u64 => {
                Some(*cluster)
            }
            _ => None,
        };
        crate::recorder::calls_so_far()
            .iter()
            .filter_map(of)
            .collect()
    }

    /// **A kernel built for a cluster runs in it or not at all.** Planted: a launch that forgot the
    /// cluster, one in another shape, a grid that is no multiple, a cluster larger than the card
    /// holds or of no block, and a kernel built for none that is launched in one. Each is refused,
    /// and none is recorded.
    #[test]
    fn a_kernel_built_for_a_cluster_is_launched_in_it_alone() {
        let null: Handle = std::ptr::null_mut();
        let built = graph::Cluster {
            shape: [2, 1, 1],
            compiled: false,
        };
        let (f, plain) = (
            loaded(c"cuda_tests_cluster", Some(built)),
            loaded(c"cuda_tests_no_cluster", None),
        );
        let alone = |f: Handle| {
            let mut word = 7u64;
            let mut params: [Handle; 1] = [(&raw mut word).cast()];
            // SAFETY: the one parameter of 8 bytes.
            unsafe {
                (recording_syms().launch_kernel)(
                    f,
                    132,
                    1,
                    1,
                    64,
                    1,
                    1,
                    0,
                    null,
                    params.as_mut_ptr(),
                    null.cast(),
                )
            }
        };
        assert_eq!(
            (in_cluster(f, [2, 1, 1], 4, [132, 1, 1], null), alone(plain)),
            (0, 0)
        );
        assert_eq!((ran(f), ran(plain)), (vec![Some([2, 1, 1])], vec![None]));
        assert_eq!(alone(f), INVALID_VALUE, "no cluster");
        for (shape, grid) in [
            ([1, 2, 1], 132),
            ([2, 1, 1], 133),
            ([4, 1, 1], 132),
            ([16, 1, 1], 160),
            ([0, 1, 1], 132),
        ] {
            assert_eq!(
                in_cluster(f, shape, 4, [grid, 2, 1], null),
                INVALID_VALUE,
                "{shape:?} over {grid}"
            );
        }
        assert_eq!(
            in_cluster(plain, [2, 1, 1], 4, [132, 1, 1], null),
            INVALID_VALUE,
            "built for none"
        );
        assert_eq!(
            (ran(f).len(), ran(plain).len()),
            (1, 1),
            "nothing refused was recorded"
        );
    }

    /// The driver tells of a cluster that the binary has, and of none that the kernel's maker gives
    /// at the launch.
    #[test]
    fn the_driver_says_a_cluster_that_the_binary_has() {
        let shape = [2, 4, 1];
        let of = |name, compiled| {
            let f = loaded(name, Some(graph::Cluster { shape, compiled }));
            [10, 11, 12, 13].map(|code| {
                let mut v = -1;
                // SAFETY: a live local.
                assert_eq!(unsafe { function_attribute(&mut v, code, f) }, 0);
                v
            })
        };
        assert_eq!(of(c"cuda_tests_cluster_in_binary", true), [0, 2, 4, 1]);
        assert_eq!(of(c"cuda_tests_cluster_at_launch", false), [0; 4]);
    }

    /// **A captured launch keeps its cluster**: its node reads back with it, a plain one's with
    /// none, and each replay runs in it.
    #[test]
    fn a_captured_launch_keeps_its_cluster() {
        let s = recording_syms();
        let null: Handle = std::ptr::null_mut();
        let f = loaded(
            c"cuda_tests_cluster_captured",
            Some(graph::Cluster {
                shape: [1, 2, 4],
                compiled: false,
            }),
        );
        let plain = loaded(c"cuda_tests_captured_alone", None);
        let (mut stream, mut g, mut exec, mut n) = (null, null, null, 2);
        let mut nodes = [null; 2];
        // SAFETY: each out-pointer is a live local.
        unsafe {
            assert_eq!((s.stream_create_with_flags)(&mut stream, 1), 0);
            assert_eq!((s.stream_begin_capture)(stream, 0), 0);
            assert_eq!(in_cluster(f, [1, 2, 4], 4, [3, 2, 8], stream), 0);
            assert_eq!(
                (s.launch_kernel)(plain, 1, 1, 1, 1, 1, 1, 0, stream, null.cast(), null.cast()),
                0
            );
            assert_eq!((s.stream_end_capture)(stream, &mut g), 0);
            assert_eq!(
                ((s.graph_get_nodes)(g, nodes.as_mut_ptr(), &mut n), n),
                (0, 2)
            );
        }
        assert_eq!(ran(f), [], "a captured launch does not run");
        let read = |node, code| {
            let mut v = [9; 8];
            // SAFETY: a live local.
            assert_eq!(unsafe { node_attribute(node, code, &mut v) }, 0);
            v
        };
        assert_eq!(read(nodes[0], 4), [1 | 2 << 32, 4, 0, 0, 0, 0, 0, 0]);
        assert_eq!((read(nodes[0], 2), read(nodes[1], 4)), ([0; 8], [0; 8]));
        // SAFETY: a live local, and the graph that the capture gave.
        unsafe {
            assert_eq!(instantiate(&mut exec, g, 0), 0);
            assert_eq!(
                (
                    (s.graph_launch)(exec, stream),
                    (s.graph_launch)(exec, stream)
                ),
                (0, 0)
            );
        }
        assert_eq!(
            (ran(f), ran(plain)),
            (vec![Some([1, 2, 4]); 2], vec![None; 2])
        );
    }

    /// What the end of the process names, and the call that ends it.
    type Unknown = (&'static str, fn() -> c_int);

    /// The calls and codes that the fake does not know.
    const UNKNOWN: [Unknown; 7] = [
        // SAFETY (all): the fake ends the process before it reads or writes an argument.
        ("cudaDeviceGetAttribute(9999)", || unsafe {
            device_attribute(&mut 0, 9999, 0)
        }),
        ("cuFuncSetAttribute(3)", || unsafe {
            set_function_attribute(std::ptr::null_mut(), 3, 0)
        }),
        ("cuFuncGetAttribute(3)", || unsafe {
            function_attribute(&mut 0, 3, std::ptr::null_mut())
        }),
        ("cuGraphKernelNodeGetAttribute(3)", || unsafe {
            node_attribute(std::ptr::null_mut(), 3, &mut [0; 8])
        }),
        ("cuLaunchKernelEx(attribute 2)", || {
            in_cluster(
                std::ptr::null_mut(),
                [1; 3],
                2,
                [1; 3],
                std::ptr::null_mut(),
            )
        }),
        ("cublasLtMatmulDescSetAttribute(9", || unsafe {
            lt::desc_set(std::ptr::null_mut(), 9, std::ptr::null(), 4)
        }),
        ("cublasLtMatrixLayoutSetAttribute(9", || unsafe {
            lt::layout_set(std::ptr::null_mut(), 9, std::ptr::null(), 4)
        }),
    ];

    /// **What the fake does not know ends the process, by name**, each in a process of its own.
    #[test]
    fn an_unknown_call_ends_the_process_by_name() {
        const WHICH: &str = "CORAL_TEST_UNKNOWN_CALL";
        if let Some(i) = std::env::var(WHICH)
            .ok()
            .and_then(|i| i.parse::<usize>().ok())
        {
            // It does not come back; if it does, the status says so, and the parent finds a child
            // that ended well.
            println!("came back with {}", UNKNOWN[i].1());
            return;
        }
        for (i, (name, _)) in UNKNOWN.iter().enumerate() {
            let out = std::process::Command::new(std::env::current_exe().expect("this binary"))
                .args([
                    "cuda::tests::an_unknown_call_ends_the_process_by_name",
                    "--exact",
                    "--nocapture",
                ])
                .env(WHICH, i.to_string())
                .output()
                .expect("the child");
            let said = String::from_utf8_lossy(&out.stderr);
            assert!(
                !out.status.success() && said.contains(&format!("fake CUDA: {name}")),
                "{name}: {}: {said}",
                out.status
            );
        }
    }
}
