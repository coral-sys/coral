//! **Live FFI bindings for the CUDA backend**, over the process's CUDA runtime (`libcudart.so.13`)
//! and driver (`libcuda.so.1`), both opened by [`CudaClosure`]. Modules, launches, graph launch,
//! node read-back come from the driver; streams, capture, copies, events, allocation and
//! `cudaGraphInstantiate` come from the runtime.
//!
//! **The driver's one call for many copies (`cuMemcpyBatchAsync`) is not bound, and may not be.**
//! With driver 580.196.07 on an H100 it gave wrong bytes without an error, and stopped the card, by
//! itself: with no kernel and no graph beside it (`the_call_for_many_copies_is_not_bound` in
//! `tests.rs` has the numbers). So each piece is a call of its own, or a slice of a copy in three
//! dimensions (`cuMemcpy3DAsync`) where checked code finds that the pieces lie so
//! (`coral_driver_ffi::checks::rows`).
//!
//! [`LiveCudaFfi`] dereferences to the vendor-neutral [`DriverRuntime`] of `std/drivers/ffi`, so
//! that type's methods are available on it. `std/drivers/ffi` is the only crate of the workspace
//! that this one builds on; `std/backends/cuda` builds on this one.
//!
//! An `unsafe` block here resolves a symbol as its C type, calls a vendor function, or calls an
//! unsafe function of `std/drivers/ffi` that takes vendor entry points. On a machine without a
//! driver an open returns `Err`, as on the CPU-only CI machines, and never panics.
//!
//! The runtime opens from pinned bytes, and the driver only at the digests of a listed build
//! ([`CudaClosure::require_pinned`]). Neither opens by its name, and a set `CORAL_*_LIB` variable
//! is refused, never read. cuBLASLt opens only from pinned bytes
//! ([`cublaslt::CublasLt::require_pinned`]). Nothing opens while a loader variable
//! (`LD_LIBRARY_PATH`, `LD_PRELOAD`, `LD_AUDIT`) is set.
#![doc = "There is no soname cuBLASLt open:\n\n```compile_fail,E0599\nlet _ = coral_driver_cuda::CublasLt::new();\n```"]

use std::ffi::{c_char, c_int, CStr};
use std::ops::{Deref, DerefMut};

pub use coral_driver_ffi::{
    ClusterReq, DeviceBuffer, DeviceFacts, DeviceMemory, EventHandle, FfiErr, Idle, KernelArgs,
    KernelHandle, LibBatch, MappedDeviceMemory, MappedHostAlloc, PinnedBytes, DriverRuntime,
    RawAddr, TakenCopy, Teardown, VendorError,
};
use coral_driver_ffi::{
    refuse_closure_override, refuse_override, report, CoreSyms, GetEdges, Handle, LoadedLibrary,
    MappingCalls, TargetQuery, REFUSED_END_LIMIT,
};

pub mod closure;
pub mod cublaslt;
pub mod driver;
#[cfg(coral_fake_driver)]
mod fake;
pub mod graph;
pub mod nccl;
pub mod tensormap;
pub mod untested;
pub mod vendor;
pub use closure::{name_refused, CudaClosure};
pub use driver::DriverBuild;
pub use cublaslt::CublasLt;
pub use graph::*;
pub use tensormap::TensorMapEncoder;
pub use untested::{unlisted_version, UnlistedBuild};

/// The variable that would name another CUDA runtime library. It is refused when set, never read as
/// a path.
pub const CUDART_LIB_ENV: &str = "CORAL_CUDART_LIB";
/// `cudaDevAttrMultiProcessorCount` (driver_types.h): the device's streaming multiprocessors.
const DEV_ATTR_MULTIPROCESSOR_COUNT: c_int = 16;
/// **The most processors (streaming multiprocessors) that a GPU may report.** A kernel that keeps a
/// record for each processor finds its own by the processor's number, and its contract has room for
/// this many (`gated_delta_prompt`, trust assumption `h100-processor-slots`). The driver reports
/// how many processors there are, not how high their numbers go: that the numbers stay below this
/// bound is assumed, not checked.
pub const MOST_PROCESSORS: u32 = 1024;
/// `cudaDevAttrMaxSharedMemoryPerMultiprocessor` (driver_types.h): the most shared memory that a
/// processor gives to all its blocks together, in bytes.
const DEV_ATTR_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: c_int = 81;
/// **The most shared memory that a processor of a GPU may report**: 256 KiB, all the memory of that
/// kind that a processor of an H100 has; it makes only a part of it available. A contract uses this
/// bound to show that two blocks of a kernel do not fit on one processor.
pub const MOST_PROCESSOR_SHARED: u32 = 262_144;
/// `cudaDevAttrPageableMemoryAccess` (driver_types.h): the device reaches pageable host memory.
const DEV_ATTR_PAGEABLE_MEMORY_ACCESS: c_int = 88;
/// `cudaDevAttrComputeCapabilityMajor` (driver_types.h): the device target's major version.
const DEV_ATTR_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
/// `cudaDevAttrComputeCapabilityMinor` (driver_types.h): the device target's minor version.
const DEV_ATTR_COMPUTE_CAPABILITY_MINOR: c_int = 76;
/// The variable that would name another CUDA driver library. It is refused when set, never read as
/// a path.
pub const CUDA_LIB_ENV: &str = "CORAL_CUDA_LIB";
/// The CUDA driver library's soname.
pub const DEFAULT_CUDA_LIB: &str = "libcuda.so.1";

/// `cudaGraphInstantiate(exec*, graph, flags)`.
type Instantiate = unsafe extern "C" fn(*mut Handle, Handle, u64) -> c_int;

/// **The live CUDA runtime**: the open libraries and a [`DriverRuntime`] over their entry points.
pub struct LiveCudaFfi {
    // The runtime (and each buffer it allocated) keeps both libraries open.
    rt: DriverRuntime,
    instantiate: Instantiate,
    name: Option<String>,
}

impl Deref for LiveCudaFfi {
    type Target = DriverRuntime;
    fn deref(&self) -> &DriverRuntime {
        &self.rt
    }
}
impl DerefMut for LiveCudaFfi {
    fn deref_mut(&mut self) -> &mut DriverRuntime {
        &mut self.rt
    }
}

impl LiveCudaFfi {
    /// [`LiveCudaFfi::open_pinned`] on the process's CUDA closure. Refused when none is open, and
    /// while a loader variable or a library override is set.
    pub fn open_on_device(device: i32) -> Result<Self, FfiErr> {
        refuse_override(CUDART_LIB_ENV)?;
        refuse_override(CUDA_LIB_ENV)?;
        let closure = CudaClosure::opened()?;
        Self::open_pinned(&closure, device)
    }

    /// **The runtime on `device`**, with its entry points resolved from the closure's two
    /// libraries. `cudaSetDevice` is called only by the runtime, before each device-bound call.
    /// Refused while a library override is set, when the environment is no longer as the closure's
    /// open left it, when starting the GPU loaded a library from outside
    /// ([`CudaClosure::check_later_loads`]), and when the GPU reports no processors or no shared
    /// memory, or more than [`MOST_PROCESSORS`] or [`MOST_PROCESSOR_SHARED`].
    ///
    /// It writes a line to stderr, which says whether the GPU reaches pageable host memory,
    /// as the driver reports it (nothing here checks it). Where it does, a stray address in a
    /// kernel reaches this process's memory instead of faulting, so that a launch stays in its
    /// buffers rests on the kernel's contract alone.
    pub fn open_pinned(closure: &CudaClosure, device: i32) -> Result<Self, FfiErr> {
        refuse_closure_override(CUDART_LIB_ENV)?;
        refuse_closure_override(CUDA_LIB_ENV)?;
        closure::check_env()?;
        let (rt, dr) = (closure.runtime()?.clone(), closure.libcuda().clone());
        let (sym, instantiate) = resolve(&rt, &dr)?;
        // SAFETY: `sym` and `instantiate` were resolved above from `rt` and `dr`, which the runtime keeps open.
        let live = unsafe { DriverRuntime::new(sym, vec![rt, dr.clone()], device)? };
        let live = LiveCudaFfi {
            rt: live,
            instantiate,
            name: gpu_name(&dr, device),
        };
        if let Err(why) = closure.check_later_loads() {
            return Err(live.rt.refuse(why, REFUSED_END_LIMIT));
        }
        if let Err(why) = processors(&live.rt).and_then(|(n, shared)| processors_known(n, shared)) {
            return Err(live.rt.refuse(why, REFUSED_END_LIMIT));
        }
        let to = if live.device_facts().reaches_host_pages {
            "reaches"
        } else {
            "does not reach"
        };
        report(format_args!(
            "coral-cuda-ffi: GPU {device} {to} pageable host memory (cudaDevAttrPageableMemoryAccess)"
        ));
        Ok(live)
    }

    /// **The GPU's name** (`NVIDIA H100 80GB HBM3`), for a run's record only: no check rests on it.
    /// `None` when the driver did not give one.
    pub fn device_name(&self) -> Option<&str> {
        self.name.as_deref()
    }
}

/// The name that the driver `dr` gives GPU `device`. Called once a runtime is open on it, since the
/// driver is initialized by then.
fn gpu_name(dr: &LoadedLibrary, device: i32) -> Option<String> {
    let (mut gpu, mut name): (c_int, [c_char; 256]) = (0, [0; 256]);
    let len = c_int::try_from(name.len() - 1).ok()?;
    // SAFETY: the C signatures of the two symbols (cuda.h; `CUdevice` is an int). The first writes
    // one int, the second a NUL-terminated string of at most `len` bytes, and `name` ends in a zero
    // byte it cannot reach.
    unsafe {
        let get = dr
            .get::<unsafe extern "C" fn(*mut c_int, c_int) -> c_int>("cuDeviceGet")
            .ok()?;
        let read = dr
            .get::<unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int>("cuDeviceGetName")
            .ok()?;
        if get(&mut gpu, device) != 0 || read(name.as_mut_ptr(), len, gpu) != 0 {
            return None;
        }
        let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
        (!name.is_empty()).then_some(name)
    }
}

/// **Resolve every entry point that [`LiveCudaFfi`] binds** from the runtime library `rt` and the
/// driver `dr`. It calls none of them, so the CPU loader test can run it against a stub library
/// that exports every bound name.
pub(crate) fn resolve(
    rt: &LoadedLibrary,
    dr: &LoadedLibrary,
) -> Result<(CoreSyms, Instantiate), FfiErr> {
    // SAFETY: each field's type is the C signature of the named symbol (cuda_runtime_api.h, cuda.h).
    // Node read-back uses the driver: the runtime's kernel-node query refuses (error 98) for
    // kernels loaded with cuModuleLoadData.
    unsafe {
        let sym = CoreSyms {
            stream_create_with_flags: rt.get("cudaStreamCreateWithFlags")?,
            stream_destroy: rt.get("cudaStreamDestroy")?,
            stream_synchronize: rt.get("cudaStreamSynchronize")?,
            stream_begin_capture: rt.get("cudaStreamBeginCapture")?,
            stream_end_capture: rt.get("cudaStreamEndCapture")?,
            stream_get_capture_info: dr.get("cuStreamGetCaptureInfo_v2")?,
            graph_exec_destroy: rt.get("cudaGraphExecDestroy")?,
            graph_destroy: rt.get("cudaGraphDestroy")?,
            graph_launch: dr.get("cuGraphLaunch")?,
            graph_get_nodes: dr.get("cuGraphGetNodes")?,
            graph_node_get_type: dr.get("cuGraphNodeGetType")?,
            graph_get_edges: GetEdges::WithData(dr.get("cuGraphGetEdges_v2")?),
            graph_kernel_node_get_params: dr.get("cuGraphKernelNodeGetParams_v2")?,
            module_load_data: dr.get("cuModuleLoadData")?,
            module_unload: dr.get("cuModuleUnload")?,
            module_get_function: dr.get("cuModuleGetFunction")?,
            func_set_attribute: dr.get("cuFuncSetAttribute")?,
            launch_kernel: dr.get("cuLaunchKernel")?,
            launch_ex: Some(dr.get("cuLaunchKernelEx")?),
            graph_kernel_node_get_attribute: Some(dr.get("cuGraphKernelNodeGetAttribute")?),
            graph_memset_node_get_params: Some(dr.get("cuGraphMemsetNodeGetParams")?),
            memcpy: rt.get("cudaMemcpyAsync")?,
            // The driver's call for many copies gives wrong bytes (see the top of this file).
            memcpy_batch: None,
            memcpy_3d: Some(dr.get("cuMemcpy3DAsync_v2")?),
            malloc: rt.get("cudaMalloc")?,
            memset_async: rt.get("cudaMemsetAsync")?,
            free: rt.get("cudaFree")?,
            host_alloc: rt.get("cudaHostAlloc")?,
            // `cudaHostAlloc` has no flag for this and refuses flags that it does not know.
            host_alloc_policy_flag: 0,
            host_free: rt.get("cudaFreeHost")?,
            host_get_device_pointer: rt.get("cudaHostGetDevicePointer")?,
            device_get_attribute: rt.get("cudaDeviceGetAttribute")?,
            pageable_attr: Some(DEV_ATTR_PAGEABLE_MEMORY_ACCESS),
            target_query: TargetQuery::Attrs {
                major: DEV_ATTR_COMPUTE_CAPABILITY_MAJOR,
                minor: DEV_ATTR_COMPUTE_CAPABILITY_MINOR,
            },
            pci_bus_id: rt.get("cudaDeviceGetPCIBusId")?,
            event_create_with_flags: rt.get("cudaEventCreateWithFlags")?,
            event_record: rt.get("cudaEventRecord")?,
            event_synchronize: rt.get("cudaEventSynchronize")?,
            event_query: rt.get("cudaEventQuery")?,
            stream_wait_event: rt.get("cudaStreamWaitEvent")?,
            event_destroy: rt.get("cudaEventDestroy")?,
            event_elapsed_time: rt.get("cudaEventElapsedTime")?,
            set_device: rt.get("cudaSetDevice")?,
            get_device: rt.get("cudaGetDevice")?,
            // Required (driver 12.4 and later): every launch is checked against its kernel's
            // parameters.
            func_get_param_info: Some(dr.get("cuFuncGetParamInfo")?),
            param_sizes_in: None,
            func_get_attribute: Some(dr.get("cuFuncGetAttribute")?),
            mem_get_info: rt.get("cudaMemGetInfo")?,
            mapping: mapping_calls(dr),
        };
        Ok((sym, rt.get::<Instantiate>("cudaGraphInstantiate")?))
    }
}

/// **The driver's calls for memory that is mapped chunk by chunk** ([`MappedDeviceMemory`]).
/// `None`: this driver lacks one of them, and it is asked for none.
fn mapping_calls(dr: &LoadedLibrary) -> Option<MappingCalls> {
    // SAFETY: each field's type is the C signature of the named symbol (cuda.h, "Virtual Memory Management").
    unsafe {
        Some(MappingCalls {
            granularity: dr.get("cuMemGetAllocationGranularity").ok()?,
            reserve: dr.get("cuMemAddressReserve").ok()?,
            free_addresses: dr.get("cuMemAddressFree").ok()?,
            create: dr.get("cuMemCreate").ok()?,
            release: dr.get("cuMemRelease").ok()?,
            map: dr.get("cuMemMap").ok()?,
            set_access: dr.get("cuMemSetAccess").ok()?,
            unmap: dr.get("cuMemUnmap").ok()?,
        })
    }
}

/// **The device's streaming multiprocessors** (`cudaDevAttrMultiProcessorCount`), read from `rt`'s
/// device. Refused: a failed read, and a negative count (the error names it). A count of 0 is
/// returned as read; the caller has to refuse it.
pub fn compute_units(rt: &DriverRuntime) -> Result<u32, FfiErr> {
    let v = rt.device_attribute(DEV_ATTR_MULTIPROCESSOR_COUNT)?;
    u32::try_from(v)
        .map_err(|_| FfiErr::DeviceTargetName(format!("cudaDevAttrMultiProcessorCount is {v}")))
}

/// The device's processors, and the most shared memory that each makes available, as the driver
/// reports them.
fn processors(rt: &DriverRuntime) -> Result<(u32, u32), FfiErr> {
    let shared = rt.device_attribute(DEV_ATTR_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)?;
    let said = |_| {
        FfiErr::DeviceTargetName(format!(
            "cudaDevAttrMaxSharedMemoryPerMultiprocessor is {shared}"
        ))
    };
    Ok((compute_units(rt)?, u32::try_from(shared).map_err(said)?))
}

/// Refuses a GPU of `n` processors that each make `shared` bytes of shared memory available when
/// either is 0 or more than the kernels' contracts allow for.
fn processors_known(n: u32, shared: u32) -> Result<(), FfiErr> {
    if (1..=MOST_PROCESSORS).contains(&n) && (1..=MOST_PROCESSOR_SHARED).contains(&shared) {
        return Ok(());
    }
    Err(FfiErr::DeviceTargetName(format!(
        "it has {n} processors with {shared} bytes of shared memory each, and the kernels' contracts are for 1 to {MOST_PROCESSORS} with at most {MOST_PROCESSOR_SHARED}"
    )))
}

#[cfg(test)]
mod closure_tests;
#[cfg(test)]
mod tests;
