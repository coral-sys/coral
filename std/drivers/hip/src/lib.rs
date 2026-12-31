//! **DriverRuntime-loaded FFI bindings for the HIP backend.** They load the ROCm runtime
//! (`libamdhip64.so`) at run time. [`LiveHipFfi`] dereferences to the vendor-neutral
//! [`DriverRuntime`] of `std/drivers/ffi`, so it has all of its methods.
//!
//! - [`closure`]: the pinned ROCm closure, the shared libraries that all of the below bind;
//! - [`graph`]: instantiation of a captured graph and read-back of its nodes;
//! - [`hipblaslt`]: the optional `libhipblaslt.so`;
//! - [`rccl`]: the pinned RCCL, its communicators and collectives;
//! - [`tuner`]: RCCL's reviewed tuner plugin;
//! - [`vendor`]: the traits through which the shared SIMT backend uses all of this.
//!
//! Outside its tests, this crate uses `std/drivers/ffi` alone, as its layer demands.
//! `std/backends/hip` adapts it.
//!
//! Every `unsafe` block is a vendor call (directly, or through a function of `std/drivers/ffi`) or
//! a typed symbol lookup, except the one `atexit` call in [`closure`]. A missing library is a
//! graceful `Err(FfiErr::LibraryNotLoaded { .. })`, as on a CI machine without a GPU, never a
//! panic.
//!
//! The runtime opens only by its default soname or from the pinned closure, and hipBLASLt only from
//! a pinned tree ([`hipblaslt::HipblasLt::require_pinned`]). A set `CORAL_*_LIB` variable is
//! refused, never read (`coral_driver_ffi::refuse_override`), and no runtime opens while a loader
//! variable (`LD_LIBRARY_PATH`, `LD_PRELOAD`, `LD_AUDIT`) is set: each is refused, in every build.
//! Once the process's pinned ROCm closure is open ([`closure::RocmClosure`]), the runtime, RCCL and
//! hipBLASLt all bind its one `libamdhip64`.
#![doc = "There is no soname or path hipBLASLt open:\n\n```compile_fail,E0599\nlet _ = coral_driver_hip::hipblaslt::HipblasLt::new();\n```\n\n```compile_fail,E0599\nlet _ = coral_driver_hip::hipblaslt::HipblasLt::open_with(\"libhipblaslt.so\");\n```"]

use std::ffi::{c_char, c_int, c_uint};
use std::ops::{Deref, DerefMut};

pub use coral_driver_ffi::{
    ClusterReq, DeviceBuffer, DeviceFacts, DeviceMemory, EventHandle, FfiErr, Idle, KernelArgs,
    KernelHandle, MappedHostAlloc, PinnedBytes, DriverRuntime, RawAddr, TakenCopy, Teardown,
    VendorError,
};
use coral_driver_ffi::checks::meta::param_sizes;
use coral_driver_ffi::{
    refuse_override, CoreSyms, GetEdges, Handle, LoadedLibrary, TargetQuery, REFUSED_END_LIMIT,
};

pub mod closure;
pub mod graph;
pub mod hipblaslt;
pub mod rccl;
pub mod tuner;
pub mod vendor;
pub use closure::RocmClosure;
pub use graph::*;
pub use rccl::{RCCL_BFLOAT16, RCCL_FLOAT32, RCCL_INT32};
pub use tuner::RcclTuner;

/// The library path override, refused when it is set: no variable chooses the runtime library.
pub const HIP_LIB_ENV: &str = "CORAL_HIP_LIB";
/// `hipHostMallocNumaUser` (hip_runtime_api.h): the memory lies where the calling thread's memory
/// policy says. Without the flag the runtime takes it from the memory node of the device's
/// processor, whatever the policy is.
pub(crate) const HOST_MALLOC_NUMA_USER: c_uint = 0x2000_0000;
/// `sizeof(hipDeviceProp_tR0600)` (hip_runtime_api.h), the struct that
/// `hipGetDevicePropertiesR0600` fills: the same in ROCm 6.0 through 7.2 on x86-64 Linux.
pub const DEVICE_PROP_R0600_SIZE: usize = 1472;
/// `offsetof(hipDeviceProp_tR0600, gcnArchName)`: the device's architecture name
/// (`gfx90a:sramecc+:xnack-`).
pub const DEVICE_PROP_R0600_GCN_ARCH_NAME_OFFSET: usize = 1160;
/// `sizeof(((hipDeviceProp_tR0600 *)0)->gcnArchName)`: the name's fixed, NUL-terminated array.
pub const DEVICE_PROP_R0600_GCN_ARCH_NAME_LEN: usize = 256;
/// `offsetof(hipDeviceProp_tR0600, name)` and the array's size: the device's name
/// (`AMD Instinct MI210`), its first field.
pub const DEVICE_PROP_R0600_NAME: (usize, usize) = (0, 256);
/// The library that [`LiveHipFfi::open_on_device`] opens when no pinned closure is open.
pub const DEFAULT_HIP_LIB: &str = "libamdhip64.so";

/// `hipGraphInstantiate(exec*, graph, error_node*, log, log_len)`.
type Instantiate =
    unsafe extern "C" fn(*mut Handle, Handle, *mut Handle, *mut c_char, usize) -> c_int;

/// **The live HIP runtime**: the open library and a [`DriverRuntime`] over its entry points.
pub struct LiveHipFfi {
    // The runtime (and each buffer it allocated) keeps the library open.
    rt: DriverRuntime,
    instantiate: Instantiate,
    remove: RemoveDependencies,
}

impl Deref for LiveHipFfi {
    type Target = DriverRuntime;
    fn deref(&self) -> &DriverRuntime {
        &self.rt
    }
}
impl DerefMut for LiveHipFfi {
    fn deref_mut(&mut self) -> &mut DriverRuntime {
        &mut self.rt
    }
}

impl LiveHipFfi {
    /// Opens the HIP runtime on `device`, resolves every entry point and creates the stream. Once
    /// the process's pinned ROCm closure is open ([`RocmClosure::require_pinned`]), the runtime
    /// comes from it ([`LiveHipFfi::open_pinned`]), never by soname, so the process holds one HIP
    /// runtime; otherwise it is the library that [`hip_lib_path`] names.
    ///
    /// The runtime makes `device` current (`hipSetDevice`, called only by the runtime) before each
    /// device-bound call.
    pub fn open_on_device(device: i32) -> Result<Self, FfiErr> {
        // A set override is refused first, in every build, closure or not, so it is never silently
        // ignored.
        closure::refuse_closure_override(HIP_LIB_ENV)?;
        if let Some(closure) = RocmClosure::current()? {
            return Self::open_pinned(&closure, device);
        }
        refuse_override(HIP_LIB_ENV)?;
        closure::prepare_alone()?;
        Self::open_lib(&hip_lib_path(), device)
    }

    /// **Opens the runtime from the process's pinned ROCm closure** on `device`. The entry points
    /// are resolved on the closure's `libamdhip64.so.<n>` handle (loaded from its sealed memory
    /// file), with no soname and no path. A set `CORAL_HIP_LIB` is refused, in every build, and so
    /// is a runtime that loaded a library from outside the pinned files when it started
    /// ([`RocmClosure::check_later_loads`]).
    pub fn open_pinned(closure: &RocmClosure, device: i32) -> Result<Self, FfiErr> {
        closure::refuse_closure_override(HIP_LIB_ENV)?;
        let live = Self::from_lib(closure.runtime()?.clone(), device)?;
        match closure.check_later_loads() {
            Ok(()) => Ok(live),
            Err(why) => Err(live.rt.refuse(why, REFUSED_END_LIMIT)),
        }
    }

    /// Opens the runtime library `library`, resolves every entry point and creates the stream.
    fn open_lib(library: &str, device: i32) -> Result<Self, FfiErr> {
        Self::from_lib(LoadedLibrary::open(library)?, device)
    }

    /// Resolves every entry point from the open runtime library `lib` and creates the stream.
    fn from_lib(lib: LoadedLibrary, device: i32) -> Result<Self, FfiErr> {
        let (sym, instantiate, remove) = resolve(&lib)?;
        // SAFETY: `sym` was resolved above from `lib`, which the runtime keeps open.
        Ok(LiveHipFfi {
            rt: unsafe { DriverRuntime::new(sym, vec![lib], device)? },
            instantiate,
            remove,
        })
    }
}

/// **Resolves every entry point that [`LiveHipFfi`] binds** from `lib`, calling none. The CPU
/// loader test runs it against a stub library that exports every bound name.
pub(crate) fn resolve(
    lib: &LoadedLibrary,
) -> Result<(CoreSyms, Instantiate, RemoveDependencies), FfiErr> {
    // SAFETY: each field's type is the C signature of the named symbol (hip_runtime_api.h).
    unsafe {
        let sym = CoreSyms {
            stream_create_with_flags: lib.get("hipStreamCreateWithFlags")?,
            stream_destroy: lib.get("hipStreamDestroy")?,
            stream_synchronize: lib.get("hipStreamSynchronize")?,
            stream_begin_capture: lib.get("hipStreamBeginCapture")?,
            stream_end_capture: lib.get("hipStreamEndCapture")?,
            stream_get_capture_info: lib.get("hipStreamGetCaptureInfo_v2")?,
            graph_exec_destroy: lib.get("hipGraphExecDestroy")?,
            graph_destroy: lib.get("hipGraphDestroy")?,
            graph_launch: lib.get("hipGraphLaunch")?,
            graph_get_nodes: lib.get("hipGraphGetNodes")?,
            graph_node_get_type: lib.get("hipGraphNodeGetType")?,
            graph_get_edges: GetEdges::Plain(lib.get("hipGraphGetEdges")?),
            graph_kernel_node_get_params: lib.get("hipGraphKernelNodeGetParams")?,
            module_load_data: lib.get("hipModuleLoadData")?,
            module_unload: lib.get("hipModuleUnload")?,
            module_get_function: lib.get("hipModuleGetFunction")?,
            func_set_attribute: lib.get("hipFuncSetAttribute")?,
            launch_kernel: lib.get("hipModuleLaunchKernel")?,
            // No cooperative kernel runs on HIP: registering one is refused.
            launch_ex: None,
            graph_kernel_node_get_attribute: None,
            // Nothing records how the nodes of RCCL and hipBLASLt read back, so they are not
            // queried.
            graph_memset_node_get_params: None,
            memcpy: lib.get("hipMemcpyAsync")?,
            memcpy_batch: lib.get("hipMemcpyBatchAsync").ok(),
            // The call for many copies takes these too.
            memcpy_3d: None,
            malloc: lib.get("hipMalloc")?,
            memset_async: lib.get("hipMemsetAsync")?,
            free: lib.get("hipFree")?,
            host_alloc: lib.get("hipHostMalloc")?,
            host_alloc_policy_flag: HOST_MALLOC_NUMA_USER,
            host_free: lib.get("hipHostFree")?,
            host_get_device_pointer: lib.get("hipHostGetDevicePointer")?,
            device_get_attribute: lib.get("hipDeviceGetAttribute")?,
            // The device's name says it (`xnack-`).
            pageable_attr: None,
            // The versioned entry point of the struct layout above, never the unversioned
            // `hipGetDeviceProperties`.
            target_query: TargetQuery::GcnArchName {
                get_properties: lib.get("hipGetDevicePropertiesR0600")?,
                size: DEVICE_PROP_R0600_SIZE,
                name_offset: DEVICE_PROP_R0600_GCN_ARCH_NAME_OFFSET,
                name_len: DEVICE_PROP_R0600_GCN_ARCH_NAME_LEN,
                model: DEVICE_PROP_R0600_NAME,
            },
            pci_bus_id: lib.get("hipDeviceGetPCIBusId")?,
            event_create_with_flags: lib.get("hipEventCreateWithFlags")?,
            event_record: lib.get("hipEventRecord")?,
            event_synchronize: lib.get("hipEventSynchronize")?,
            event_query: lib.get("hipEventQuery")?,
            stream_wait_event: lib.get("hipStreamWaitEvent")?,
            event_destroy: lib.get("hipEventDestroy")?,
            event_elapsed_time: lib.get("hipEventElapsedTime")?,
            set_device: lib.get("hipSetDevice")?,
            get_device: lib.get("hipGetDevice")?,
            // HIP has no parameter-size query: the sizes stand in the code object's metadata note.
            func_get_param_info: None,
            param_sizes_in: Some(|code, name| param_sizes(code, name).ok()),
            func_get_attribute: None,
            mem_get_info: lib.get("hipMemGetInfo")?,
            // An unmap of HIP's waits until the card is idle, so this card keeps to memory that is
            // allocated once.
            mapping: None,
        };
        let remove = lib.get::<RemoveDependencies>("hipGraphRemoveDependencies")?;
        Ok((sym, lib.get::<Instantiate>("hipGraphInstantiate")?, remove))
    }
}

/// The library that [`LiveHipFfi::open_on_device`] opens without a closure.
pub fn hip_lib_path() -> String {
    DEFAULT_HIP_LIB.into()
}

#[cfg(test)]
mod tests;

/// **The marker of a fake-driver build**: present in a binary only when it was built with
/// `--cfg coral_fake_driver` (the release build's guard, `tools/served_build_guard.sh`, refuses a
/// binary that holds these bytes).
#[cfg(coral_fake_driver)]
#[used]
pub static CORAL_FAKE_DRIVER_MARKER: [u8; 24] = *b"coral-fake-driver-build!";

#[cfg(coral_fake_driver)]
impl LiveHipFfi {
    /// **A HIP runtime over the entry points `sym`** (a test's recording fake, `recorder` in
    /// `coral-ffi-fakes`), with `instantiate` as its graph instantiation and `remove` as the call
    /// that takes edges out of a graph. It holds `lib` open for as long as it lives.
    ///
    /// It exists only in a build with `--cfg coral_fake_driver`, which no served build sets
    /// (`tools/served_build_guard.sh`). Nothing run on it is evidence about a kernel or about ROCm,
    /// only about the calls our code makes (trust assumption `std/drivers/hip`). It is refused
    /// while a variable is set that the real closure's open refuses ([`closure::name_refused`]), so
    /// a job script that sets one fails here too, and it turns off the cache of ROCm's compiler as
    /// the real open does ([`closure::COMGR_CACHE_OFF`]).
    ///
    /// # Safety
    /// Every entry point of `sym`, `instantiate` and `remove` has the C signature `CoreSyms` names
    /// for HIP and writes only its out-pointers.
    pub unsafe fn with_syms(
        lib: LoadedLibrary,
        sym: CoreSyms,
        instantiate: unsafe extern "C" fn(
            *mut Handle,
            Handle,
            *mut Handle,
            *mut c_char,
            usize,
        ) -> c_int,
        remove: RemoveDependencies,
        device: i32,
    ) -> Result<Self, FfiErr> {
        // The marker is read, so the linker keeps it in any binary that can reach this constructor.
        std::hint::black_box(&CORAL_FAKE_DRIVER_MARKER);
        closure::prepare_env()?;
        // SAFETY: the caller's contract above; `lib` is kept open by the runtime.
        Ok(LiveHipFfi {
            rt: unsafe { DriverRuntime::new(sym, vec![lib], device)? },
            instantiate,
            remove,
        })
    }
}
