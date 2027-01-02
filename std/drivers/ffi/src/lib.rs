//! **Trusted FFI core shared by `std/drivers/cuda` and `std/drivers/hip`.** CUDA's and HIP's entry
//! points for streams, modules, launches, events, graphs and allocations share their C signatures
//! and error codes, apart from the few that a [`CoreSyms`] field tells apart. This crate holds that
//! shared part once:
//!
//! - [`LoadedLibrary`]: `dlopen` a vendor library and resolve typed symbols from it;
//! - [`DriverRuntime`] (in `runtime`): two non-blocking streams, the kernel registry, launches,
//!   events, graph capture bookkeeping and node read-back, over a [`CoreSyms`] table each vendor
//!   crate fills in;
//! - [`DeviceBuffer`] (released on drop), [`KernelArgs`], [`EventHandle`] (in
//!   `mem`): the plain handles callers hold;
//! - [`MappedDeviceMemory`] (in `mem`): device memory that is mapped chunk by chunk, where the
//!   driver has the calls for it;
//! - [`NodeKind`] (a fail-closed `TryFrom` of the vendor node type code) and [`NodeInfo`] (in
//!   `node`);
//! - [`PinnedBytes`] (in `pin`): code whose SHA-256 (`coral_tcb::digest`) is pinned, input of
//!   [`DriverRuntime::register_pinned`];
//! - [`checks`]: what a driver decides before a vendor call, proved with Verus;
//! - [`process_end::end_at_once`]: ends the process without running any exit code (assumption
//!   `process-end`);
//! - [`process_memory::keep_in_memory`]: keeps all that the process has mapped in the host's memory
//!   (assumption `host-lock`);
//! - [`process_memory::drop_page_cache`]: asks Linux to drop the pages that it caches of a file
//!   (the same row);
//! - [`HostPages`] and [`Ring`] (in `one_copy`): a load's buffer, which holds memory only from its
//!   fill to its copy, and the pinned ring that sends it;
//! - [`LibMatmul`] (in `lib_call`): one BLASLt product by raw device address, as a verified launch
//!   admitted it.
//!
//! # Unsafe discipline
//!
//! Every `unsafe` block does one of these:
//!
//! - one vendor call through an already resolved function pointer, or one call of a reviewed tuner
//!   plug-in's function;
//! - one call of the dynamic loader (the `dl*` functions), with the read of what it returned, or
//!   the conversion of a looked-up symbol's address to or from its function type
//!   ([`LoadedLibrary::get`]);
//! - one operating system call: the end of the process
//!   ([`process_end::end_at_once`]), memory locking and cache hints (`mem::blocks::keep_in_memory`,
//!   [`process_memory`]), the mapping of [`HostPages`], and the memory files, mappings and private
//!   directory of a pinned tree;
//! - a read of the argument bytes of a node struct that the vendor filled in
//!   ([`read_kernel_param_bytes`]);
//! - a bounds-checked copy into or out of a [`MappedHostAlloc`], a slice over the
//!   whole of a [`HostPages`], or the address of a mapped allocation inside its block
//!   ([`DriverRuntime::host_alloc_mapped`]);
//! - a call of one of this crate's own `unsafe` functions, or an `unsafe impl` of `Send` or `Sync`,
//!   each with its reason beside it.
//!
//! # What is established, and what is not
//!
//! Of what stands here [`checks`] and `pin` ([`PinnedBytes`], [`module_image_fits`]) are proved;
//! all else is trusted code. A [`PinnedBytes`]
//! exists only for bytes whose SHA-256 is the digest that the caller gave. The caller supplies that
//! digest, and vouches for the code behind it. It also supplies the C signature of every symbol it
//! takes with [`LoadedLibrary::get`] (`unsafe`). Trusted: the vendor's library, the operating
//! system's loader, and the trust assumptions of this crate. A call fails with [`FfiErr`] or
//! [`VendorError`].
//!
//! # Example
//!
//! Neither step needs a GPU or a vendor library.
//!
//! ```
//! use coral_driver_ffi::{FfiErr, LoadedLibrary, PinnedBytes};
//! use coral_tcb::digest::sha256;
//!
//! let code = b"code bytes";
//! assert!(PinnedBytes::check(code, &sha256(code)).is_ok());
//! assert!(PinnedBytes::check(code, &[0; 32]).is_err());
//!
//! let missing = LoadedLibrary::open("/nonexistent/libvendor.so");
//! assert!(matches!(missing, Err(FfiErr::LibraryNotLoaded { .. })));
//! ```

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::num::NonZeroU32;

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod blaslt;
pub mod checks;
pub mod coll;
pub mod coll_lib;
mod coll_env;
mod comm_cell;
pub mod gpu;
mod gpu_claim;
mod lib_call;
mod mem;
mod node;
mod one_copy;
mod opening;
mod pin;
mod pinned_closure;
mod pinned_lib;
mod pinned_tree;
pub mod process_end;
pub mod process_memory;
mod runtime;
mod tuner;
pub use mem::{
    blocks::PAGE, ChunkAccess, ChunkProperties, ChunkSizes, DeviceBind, DeviceBuffer, EventHandle,
    KernelArgs, MapRefused, MappedDeviceMemory, MappedHostAlloc, MappingCalls, MemLocation,
    RawAddr, Teardown, MAX_KERNEL_ARGS, handle_on,
};
pub use coll_env::{process_vars, CollEnv, CollEnvScope, COLL_DIAGNOSTICS};
pub use crate::checks::env::EnvVar;
pub use comm_cell::{AbortFlag, CommAbortFn, CommAbortHandle, CommCell, LoadLatch, LATER_LOADS};
pub use gpu_claim::{share_gpus, GpuClaimRefusal, PciBusIdFn, PIECE, TESTERS};
/// Reads the sizes of a kernel's parameters out of a code object, by its bytes and the kernel's
/// name.
pub type ReadParamSizes = fn(&[u8], &[u8]) -> Option<Vec<usize>>;
pub use crate::checks::lt::{
    batch_span_bytes, dtype_bytes, first_transposed, null_algo, span_bytes, LibBatch, LibMatmul,
    LibMatrix, LibRun, LibShape, LtAdmitted, LtPins, LtRowAxis, LtTemplate, LtTemplateMat,
    CUBLAS_OP_N, CUBLAS_OP_T, R_16BF, R_32F,
};
pub use lib_call::call_is_live;
pub use one_copy::{DriverCalls, HostPages, Ring};
pub use checks::loaded::{FileId, LoadedObject};
pub use opening::{
    outside, refuse_closure_override, refuse_found, LoaderPlaces, OpeningEnv, SYSTEM_PLACES,
};
pub use pin::{module_image_fits, PinnedBytes};
pub use pinned_closure::{
    lib_stem, load_plan, names_of, check_single_thread, process_threads, LoadPlan, PinnedClosure,
    OS_RUNTIME,
};
pub use pinned_lib::{pinned, PinnedLibrary};
pub use pinned_tree::{
    file_list_digest, id_in_maps, loaded_ids, loaded_objects, preload_list, private_dir,
    sealed_ids, LoaderEnv, PinnedTree, LATER_LOAD_ALLOWED, LOADER_ENV, PINNED_FD_DIR,
};
pub use node::{
    CuGraphEdgeData, EdgeInfo, EdgeType, LibNode, MemsetNodeParams, NodeInfo, NodeKind,
    UnknownNodeKind, NODE_TYPE_EMPTY, NODE_TYPE_EVENT_RECORD, NODE_TYPE_KERNEL, NODE_TYPE_MEMCPY,
    NODE_TYPE_MEMSET, NODE_TYPE_WAIT_EVENT,
};
pub use checks::read::{parse_gcn_arch_name, raw_copy_ok, TakenCopy};
pub use runtime::{
    Copy3d, Copy3dFn, Copy3dSide, CopyAttributes, CoreSyms, DeviceFacts, DeviceMemory, GetEdges,
    LaunchAttr, LaunchConfig, LaunchExFn, NodeAttrFn, ClusterReq, GraphHandle, Idle, KernelHandle,
    DriverRuntime, TargetQuery, BATCH, REFUSED_END_LIMIT, STREAMS,
};
pub use tuner::{PinnedTuner, ReviewedTuner};

/// An opaque vendor handle (stream, event, module, function, graph, device pointer).
pub type Handle = *mut c_void;

/// `cudaErrorInvalidValue` / `hipErrorInvalidValue` (1).
pub const ERR_INVALID_VALUE: u32 = 1;
/// `cudaErrorNotFound` / `hipErrorNotFound` (500): returned, for example, for a kernel id that
/// names no kernel of the runtime.
pub const ERR_NOT_FOUND: u32 = 500;
/// `cudaErrorNotReady` / `hipErrorNotReady` (600): an event query whose event's work is not done
/// yet.
pub const ERR_NOT_READY: u32 = 600;
/// `cudaErrorNotSupported` / `hipErrorNotSupported` (801): returned, for example, for a graph node
/// of an [`UnknownNodeKind`].
pub const ERR_NOT_SUPPORTED: u32 = 801;

/// **A failed vendor runtime call**: the nonzero CUDA or HIP status (`cudaError_t` / `hipError_t`)
/// it returned, or the code with which this crate refuses a call before it reaches the vendor (such
/// as [`ERR_INVALID_VALUE`] or [`ERR_NOT_FOUND`]). Success is `Ok`, so a status cannot be dropped
/// or read as success by mistake.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct VendorError(NonZeroU32);

impl VendorError {
    /// [`ERR_NOT_READY`] as an error: a wait that a limit ended.
    pub const NOT_READY: VendorError = VendorError::of(ERR_NOT_READY);
    /// [`ERR_INVALID_VALUE`] as an error.
    pub const INVALID_VALUE: VendorError = VendorError::of(ERR_INVALID_VALUE);
    /// [`ERR_NOT_FOUND`] as an error.
    pub const NOT_FOUND: VendorError = VendorError::of(ERR_NOT_FOUND);
    /// [`ERR_NOT_SUPPORTED`] as an error.
    pub const NOT_SUPPORTED: VendorError = VendorError::of(ERR_NOT_SUPPORTED);

    /// The vendor status code (never 0).
    pub fn code(self) -> u32 {
        self.0.get()
    }

    /// The error a nonzero `code` names. Every caller passes a nonzero code; a 0 becomes
    /// `u32::MAX`, so no error ever carries the success code.
    pub(crate) const fn of(code: u32) -> VendorError {
        match NonZeroU32::new(code) {
            Some(n) => VendorError(n),
            None => VendorError(NonZeroU32::MAX),
        }
    }

    /// A raw vendor status (a C `int`) as a result: 0 is success.
    pub fn check(s: c_int) -> Result<(), VendorError> {
        NonZeroU32::new(s.cast_unsigned()).map_or(Ok(()), |n| Err(VendorError(n)))
    }
}

/// The bare status code as a decimal number.
impl std::fmt::Display for VendorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for VendorError {}

mod dl {
    use std::ffi::{c_char, c_int, c_void};
    // `<dlfcn.h>` values: Linux glibc and musl share them; macOS's `RTLD_LOCAL` is 4. Other targets
    // fail to build.
    /// `dlopen` flag: resolve every symbol at load time, so a missing one fails the load, not a
    /// later call.
    pub const RTLD_NOW: c_int = 2;
    /// `dlopen` flag: keep the library's symbols out of the global namespace (Linux glibc and musl
    /// value).
    #[cfg(all(target_os = "linux", any(target_env = "gnu", target_env = "musl")))]
    pub const RTLD_LOCAL: c_int = 0;
    /// `dlopen` flag: keep the library's symbols out of the global namespace (macOS value).
    #[cfg(target_os = "macos")]
    pub const RTLD_LOCAL: c_int = 4;
    #[cfg(not(any(
        all(target_os = "linux", any(target_env = "gnu", target_env = "musl")),
        target_os = "macos"
    )))]
    compile_error!(
        "coral-ffi-common: no RTLD_NOW / RTLD_LOCAL values for this target; add its <dlfcn.h> values to `dl`"
    );
    extern "C" {
        pub fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        pub fn dlclose(handle: *mut c_void) -> c_int;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        pub fn dlerror() -> *const c_char;
    }
    /// `dladdr1` flag: also return the address's `ElfW(Sym)` symbol table entry (glibc
    /// `<dlfcn.h>`).
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    pub const RTLD_DL_SYMENT: c_int = 1;
    /// ELF symbol type of a function (`<elf.h>`, the low four bits of `st_info`).
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    pub const STT_FUNC: u8 = 2;
    /// glibc's `Dl_info`, the object and nearest symbol `dladdr1` finds for an address.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[repr(C)]
    pub struct DlInfo {
        pub fname: *const c_char,
        pub fbase: *mut c_void,
        pub sname: *const c_char,
        pub saddr: *mut c_void,
    }
    /// `Elf64_Sym` (`<elf.h>`), the symbol table entry `dladdr1` returns for `RTLD_DL_SYMENT`.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Elf64Sym {
        pub st_name: u32,
        pub st_info: u8,
        pub st_other: u8,
        pub st_shndx: u16,
        pub st_value: u64,
        pub st_size: u64,
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    extern "C" {
        pub fn dladdr1(
            addr: *const c_void,
            info: *mut DlInfo,
            extra: *mut *mut c_void,
            flags: c_int,
        ) -> c_int;
    }
}

/// Errors opening a vendor library or creating its first handle.
#[derive(Debug)] // refusal_cover: refusal
pub enum FfiErr {
    LibraryNotLoaded {
        library: String,
        message: String,
    },
    SymbolMissing {
        symbol: String,
        message: String,
    },
    /// The first vendor create call (stream, library handle or device selection) returned this
    /// status.
    StreamCreateFailed(u32),
    /// A device attribute read at runtime open (the device facts) returned this status.
    DeviceAttributeFailed(u32),
    /// The device's target, read at runtime open, is not a target this runtime names (the reported
    /// value).
    DeviceTargetName(String),
    /// The GPU's name, as the driver gives it, does not say that page retry (XNACK) is off, so the
    /// GPU may reach every page of the host process.
    DeviceMemoryMode(String),
    /// GPU `device` (its index) could not be claimed for this session, so it was not opened.
    GpuNotClaimed {
        device: i32,
        why: GpuClaimRefusal,
    },
    InvalidLibraryName(String),
    /// A vendor entry point that branches a stream capture or edits a captured graph
    /// ([`CAPTURE_BRANCHING`]).
    SymbolRefused(String),
    /// An environment variable the library reads to find or choose its code (a path, a solution or
    /// a selection knob) is set when a pinned library is opened (its name).
    EnvRefused(String),
    /// An opening would set a variable of the environment while the process runs this many threads
    /// (more than one: C code on another could read the environment while it is written).
    EnvThreads(usize),
    /// A library of a pinned closure is not loaded, or is loaded from outside its pinned tree (the
    /// reason).
    ClosureOutside(String),
    /// Library bytes whose SHA-256 is not the pin they were opened under.
    PinMismatch {
        expected: [u8; 32],
        got: [u8; 32],
    },
    /// A symbol about to be called with a typed signature is not the start of a function symbol of
    /// that name (the symbol, the reason): refused before any call.
    NotAFunction {
        symbol: String,
        reason: String,
    },
    Io(std::io::Error),
    /// A GPU was refused, for the reason `why`, after a stream or the whole runtime was open on it
    /// ([`DriverRuntime::refuse`]). `rest` says how the runtime's end went; an error means that the
    /// GPU's work did not come to rest and the GPU stays claimed. Every other refusal of an opening
    /// comes before that point.
    AfterOpen {
        why: Box<FfiErr>,
        rest: Result<(), VendorError>,
    },
}

impl std::fmt::Display for FfiErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FfiErr::LibraryNotLoaded { library, message } => {
                write!(f, "failed to dlopen {library}: {message}")
            }
            FfiErr::SymbolMissing { symbol, message } => {
                write!(f, "dlsym({symbol}) returned null: {message}")
            }
            FfiErr::StreamCreateFailed(code) => {
                write!(f, "vendor stream/handle create returned {code}")
            }
            FfiErr::DeviceAttributeFailed(code) => write!(f, "vendor device attribute read returned {code}"),
            FfiErr::DeviceTargetName(s) => write!(f, "device target not recognized: {s:?}"),
            FfiErr::DeviceMemoryMode(s) => write!(
                f,
                "the GPU's name is {s:?} and does not say xnack-: with page retry (XNACK) on it reaches every page of this process"
            ),
            FfiErr::GpuNotClaimed { device, why } => write!(
                f,
                "GPU {device} was not opened: {why}. One Coral session may use a GPU at a time, or kernel testers that share it; the check sees only Coral \
                 processes in this network namespace, not another container or another program"
            ),
            FfiErr::InvalidLibraryName(s) => write!(f, "library name contains NUL: {s:?}"),
            FfiErr::SymbolRefused(s) => write!(f, "{s} branches a stream capture or edits a captured graph: refused"),
            // The rule of a collective library's list, in words of its own.
            FfiErr::EnvRefused(s) if s.contains(' ') => write!(f, "{s}"),
            FfiErr::EnvRefused(s) => {
                write!(f, "{s} is set: a pinned library reads no code, path or selection from the environment")?;
                if LOADER_ENV.contains(&s.as_str()) {
                    write!(f, "; unset it and start again")?;
                }
                Ok(())
            }
            FfiErr::EnvThreads(n) => write!(f, "a variable that C code reads is to be set with {n} threads running, not one"),
            FfiErr::ClosureOutside(s) => write!(f, "pinned closure: {s}"),
            FfiErr::PinMismatch { expected, got } => {
                let hex = |d: &[u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
                write!(f, "library bytes hash to {}, not the pin {}", hex(got), hex(expected))
            }
            FfiErr::NotAFunction { symbol, reason } => write!(f, "{symbol} is not a function symbol: {reason}"),
            FfiErr::Io(e) => write!(f, "{e}"),
            FfiErr::AfterOpen { why, rest } => {
                write!(f, "{why}")?;
                match rest {
                    Ok(()) => Ok(()),
                    Err(e) if *e == VendorError::NOT_READY => write!(f, "; the GPU did not come to rest within the limit, and is held"),
                    Err(e) => write!(f, "; the GPU did not come to rest, code {}, and is held", e.code()),
                }
            }
        }
    }
}

impl std::error::Error for FfiErr {}

/// **One line on stderr, or nothing when it cannot be written.** A teardown says what it leaks with
/// this and never with `eprintln!`, which panics when stderr is a closed pipe (lint `no-print`): a
/// panic would skip the rest of the teardown.
pub fn report(line: std::fmt::Arguments<'_>) {
    std::io::Write::write_fmt(&mut std::io::stderr().lock(), format_args!("{line}\n")).ok();
}

/// **The refusal of a library path override**: `env` set to a non-empty `value` is refused
/// ([`FfiErr::EnvRefused`]); unset or empty is not.
pub fn override_refusal(env: &str, value: Option<&std::ffi::OsStr>) -> Option<FfiErr> {
    value
        .is_some_and(|v| !v.is_empty())
        .then(|| FfiErr::EnvRefused(env.into()))
}

/// **The refusal of a vendor library open**: a set, non-empty path override `env` (`value`) is
/// refused, and so is any loader variable `loader` holds set non-empty (`LD_LIBRARY_PATH`,
/// `LD_PRELOAD`, `LD_AUDIT`: each makes the loader take a shared object from a path no pin covers,
/// [`LoaderEnv::refused`]); otherwise nothing is.
pub fn open_refusal(
    env: &str,
    value: Option<&std::ffi::OsStr>,
    loader: &LoaderEnv,
) -> Option<FfiErr> {
    override_refusal(env, value).or_else(|| loader.refused().map(|n| FfiErr::EnvRefused(n.into())))
}

/// **Refuse a library path override or a loader variable, in every build**: `Err(EnvRefused(name))`
/// when `env` is set non-empty (no variable chooses a vendor library, so an override is never
/// silently ignored) or when a loader variable ([`LoaderEnv::of_process`]: the current and the
/// start-time environment, and the system preload list) is set non-empty ([`open_refusal`] on the
/// process environment). An open that takes its library from a pinned closure already open calls
/// [`refuse_closure_override`] instead, since the closure's own open refused the loader variables.
pub fn refuse_override(env: &str) -> Result<(), FfiErr> {
    match open_refusal(
        env,
        std::env::var_os(env).as_deref(),
        &LoaderEnv::of_process(),
    ) {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// **Vendor entry points that branch a stream capture or edit a captured graph.**
/// [`LoadedLibrary::get`] refuses them before any lookup, by name fragment, so every vendor's and
/// version's spelling is covered:
///
/// - a value wait, which joins a second stream into a capture with no event recorded in it. An
///   event wait is bound, but inside a capture [`DriverRuntime::stream_wait_event`] accepts one
///   only on CUDA and only for an event recorded in that capture, so a capture branches only by
///   event edges between its own nodes;
/// - capturing into an existing graph, or rewiring a capture's dependencies;
/// - adding graph nodes or edges;
/// - rewriting a node's or an executable's parameters or attributes, which could also drop a node's
///   cooperative attribute.
///
/// Every symbol lookup of this crate checks this list, and outside `std/drivers` no crate that
/// ships may call a vendor through `unsafe` (lint `tcb-unsafe`). So a runtime's captures are its
/// streams' calls in issue order, joined by those event edges, which the read-back at the end of
/// the capture checks (assumption `graph-edges`). The one edit that is bound is
/// `hipGraphRemoveDependencies`: before a HIP graph is made executable, the HIP driver may take out
/// edges that the others imply, and then reads the edges again.
pub const CAPTURE_BRANCHING: &[&str] = &[
    "StreamWaitValue",
    "CaptureToGraph",
    "UpdateCaptureDependencies",
    "GraphAdd",
    "GraphExecUpdate",
    "SetParams",
    "NodeSetAttribute",
    "CopyAttributes",
];

/// An open `dlopen` handle, closed when the last clone is dropped (a [`DriverRuntime`] and its
/// buffers hold clones).
#[derive(Clone)]
pub struct LoadedLibrary {
    handle: std::sync::Arc<LibHandle>,
}
struct LibHandle(*mut c_void);

impl LoadedLibrary {
    /// `dlopen(name, RTLD_NOW | RTLD_LOCAL)`.
    pub fn open(name: &str) -> Result<Self, FfiErr> {
        let c = CString::new(name).map_err(|_| FfiErr::InvalidLibraryName(name.into()))?;
        // SAFETY: drains the thread-local dlerror state.
        unsafe { dl::dlerror() };
        // SAFETY: `c` is a live C string; the flags are int constants.
        let handle = unsafe { dl::dlopen(c.as_ptr(), dl::RTLD_NOW | dl::RTLD_LOCAL) };
        if handle.is_null() {
            let message = read_dlerror().unwrap_or_else(|| "dlopen returned null".into());
            return Err(FfiErr::LibraryNotLoaded {
                library: name.into(),
                message,
            });
        }
        Ok(LoadedLibrary {
            handle: std::sync::Arc::new(LibHandle(handle)),
        })
    }

    /// `dlsym(name)` as a typed function pointer.
    ///
    /// # Safety
    /// `F` must be the `unsafe extern "C" fn` type of the symbol's C declaration.
    pub unsafe fn get<F: Copy>(&self, name: &str) -> Result<F, FfiErr> {
        assert_eq!(
            std::mem::size_of::<F>(),
            std::mem::size_of::<*mut c_void>(),
            "F must be a fn pointer"
        );
        let p = self.address(name)?;
        // SAFETY: `p` is non-null and, by the caller's contract, has C type `F`.
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, F>(&p) })
    }

    /// **`dlsym(name)` as a bare address**, non-null, never read or called here: what `get`
    /// converts, and what a caller checks before any conversion
    /// (`PinnedLibrary::function_address`).
    pub(crate) fn address(&self, name: &str) -> Result<*mut c_void, FfiErr> {
        if CAPTURE_BRANCHING.iter().any(|b| name.contains(b)) {
            return Err(FfiErr::SymbolRefused(name.into()));
        }
        let c = CString::new(name).map_err(|_| FfiErr::SymbolMissing {
            symbol: name.into(),
            message: "interior NUL in the name".into(),
        })?;
        // SAFETY: `handle` is a live dlopen handle; `c` is a live C string.
        let p = unsafe { dl::dlsym(self.handle.0, c.as_ptr()) };
        if p.is_null() {
            let message = read_dlerror().unwrap_or_else(|| "symbol not found".into());
            return Err(FfiErr::SymbolMissing {
                symbol: name.into(),
                message,
            });
        }
        Ok(p)
    }
}

// SAFETY: a dlopen handle may be used and closed from any thread.
unsafe impl Send for LibHandle {}
unsafe impl Sync for LibHandle {}

impl Drop for LibHandle {
    fn drop(&mut self) {
        // SAFETY: the handle came from `dlopen` and is closed once, when its last `LoadedLibrary` clone is dropped.
        unsafe { dl::dlclose(self.0) };
    }
}

fn read_dlerror() -> Option<String> {
    // SAFETY: `dlerror` returns a thread-local NUL-terminated string or null.
    let p: *const c_char = unsafe { dl::dlerror() };
    // SAFETY: a non-null `p` is a NUL-terminated string owned by the loader.
    (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
}

/// Read the `len` bytes of argument `slot` of a captured kernel node (a blob argument, whose digest
/// the capture recorded). `None` if `params` is null, `slot` is 64 or more, or the slot is null.
///
/// # Safety
/// If `params` is non-null, it points to at least `slot + 1` `*mut c_void` slots, and slot `slot`
/// is null or points to at least `len` readable bytes.
pub unsafe fn read_kernel_param_bytes(
    params: *mut *mut c_void,
    slot: usize,
    len: usize,
) -> Option<Vec<u8>> {
    if params.is_null() || slot >= MAX_KERNEL_ARGS {
        return None;
    }
    // SAFETY: the caller's contract: slot `slot` is in the array.
    let p = unsafe { *params.add(slot) };
    // SAFETY: the caller's contract: a non-null slot points to `len` readable bytes.
    (!p.is_null()).then(|| unsafe { std::slice::from_raw_parts(p.cast::<u8>(), len) }.to_vec())
}

#[cfg(test)]
mod tests;
