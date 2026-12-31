//! **The process's one pinned ROCm closure** ([`RocmClosure`]): the HIP runtime
//! (`libamdhip64.so.<n>`) and every shared object that the runtime, RCCL and hipBLASLt load,
//! besides RCCL and hipBLASLt themselves and the OS C and C++ runtime. Each file is checked against
//! its SHA-256 pin and loaded from its sealed memory file ([`PinnedClosure`]). A process opens one
//! closure: a second open with another file list is refused, so the runtime, RCCL and hipBLASLt all
//! bind the same `libamdhip64` (assumption `std/drivers/hip`, premise rocm-closure).
//!
//! [`crate::LiveHipFfi::open_pinned`] resolves the runtime from the closure,
//! [`crate::rccl::require_pinned`] loads RCCL only against it, and a pinned hipBLASLt tree opened
//! after it takes its runtime and shared libraries from it.

use std::path::PathBuf;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use coral_driver_ffi::{
    file_list_digest, lib_stem, loaded_ids, outside, private_dir, sealed_ids, FfiErr, FileId,
    LoadedLibrary, LoadedObject, LoaderPlaces, OpeningEnv, PinnedBytes, PinnedClosure,
    SYSTEM_PLACES,
};
pub(crate) use coral_driver_ffi::refuse_closure_override;

/// The HIP runtime's library stem: the closure library whose soname starts with it is the runtime.
pub const HIP_RUNTIME_STEM: &str = "libamdhip64.so";

/// **The variable that tells ROCm where its device code archives are**: `librocm_kpack` reads these
/// `.kpack` files when a library's kernels first load. A library loaded from a memory file has no
/// path to find them beside it, so the closure uses this override of the vendor's and names each
/// sealed archive by its `/proc/self/fd/N`.
pub const KPACK_VAR: &str = "ROCM_KPACK_PATH";

/// The prefix of every variable that `librocm_kpack` reads to find, choose or disable device code.
/// A variable with this prefix that anyone but the closure set is refused at open: the pin covers
/// only the archives that the closure names.
pub const KPACK_ENV_PREFIX: &str = "ROCM_KPACK_";

/// **The prefixes of the variables that change how the closure's libraries, RCCL and `libomp`
/// work**, found in the pinned files' own bytes: the flag table of `libamdhip64` and the name that
/// each `getenv` call passes.
///
/// A flag may launch a captured graph another way (`DEBUG_HIP_GRAPH_CLASSIC_PATH`), change how a
/// kernel rounds (`AMD_GPU_FORCE_SINGLE_FP_DENORM`) or take the GPU for another
/// (`HSA_OVERRIDE_GFX_VERSION`). The last five prefixes, and `HSA_TOOLS_LIB`, load a library of the
/// caller's choice into the process, outside the pin. The runtime compiles some code of its own
/// when it starts, with the closure's `libamd_comgr`: the names from `CLANG_` to `LIBRARY_PATH` may
/// give that compiler options, header files or tools. What each variable does is not tested.
///
/// Matching by prefix also refuses names that are not known here; a whole name in this list counts
/// as a prefix too.
pub const RUNTIME_ENV_PREFIXES: &[&str] = &[
    "DEBUG_HIP_",
    "DEBUG_CLR_",
    "DEBUG_GPU_",
    "AMD_",
    "HIP_",
    "HIPRTC_",
    "HSA_",
    "GPU_",
    "ROC_",
    "PAL_",
    "OCL_",
    "OPENCL_",
    "CL_",
    "LOADER_",
    "RSMI_",
    "CPU_MEMORY_",
    "PARAMETERS_MIN_ALIGNMENT",
    "MEMOBJ_BASE_ADDR_ALIGN",
    "REMOTE_ALLOC",
    "DISABLE_DEFERRED_ALLOC",
    "PM4_TARGET_XCC",
    "CLANG_",
    "LLVM_",
    "LLD_",
    "NCC_",
    "XCC_",
    "CPATH",
    "C_INCLUDE_PATH",
    "CPLUS_INCLUDE_PATH",
    "COMPILER_PATH",
    "LIBRARY_PATH",
    "ROCP_",
    "ROCPROFILER_",
    "OMP_TOOL",
    "INTEL_LIBITTNOTIFY",
    "NVTX_INJECTION",
];

/// The names with such a prefix that may hold any value. Two only choose the visible GPUs
/// (`ROCR_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` do the same and have none of the prefixes).
/// `HIP_PATH`, like `ROCM_PATH`, is often set in a shell prepared for ROCm: the opening gives both
/// a value of its own ([`ROCM_FOLDERS`]).
pub const RUNTIME_ENV_ALLOWED: &[(&str, &str)] = &[
    ("HIP_VISIBLE_DEVICES", "chooses the visible GPUs"),
    ("GPU_DEVICE_ORDINAL", "chooses the visible GPUs"),
    ("HIP_PATH", "the opening gives it a value of its own"),
];

/// **The variable that turns off the cache of `libamd_comgr`**, set by every opening. With the
/// cache on, the code that the runtime compiles when it starts and the hipBLASLt kernels unpacked
/// from their pinned files could come from files under `~/.cache/comgr`, which no pin covers.
pub const COMGR_CACHE_OFF: (&str, &str) = ("AMD_COMGR_CACHE", "0");

/// **Whether `name` is a variable that nobody but the opening may set**: the one list of them, for
/// the device code archives ([`KPACK_ENV_PREFIX`]), the runtime ([`RUNTIME_ENV_PREFIXES`]) and
/// hipBLASLt ([`crate::hipblaslt::LIBRARY_ENV_PREFIXES`]).
pub fn name_refused(name: &str) -> bool {
    VARS.covers(name)
}

/// The variables of the ROCm opening: the names of [`name_refused`], and [`COMGR_CACHE_OFF`] set in
/// every case.
static VARS: LazyLock<OpeningEnv> = LazyLock::new(|| {
    let hipblaslt = crate::hipblaslt::LIBRARY_ENV_PREFIXES;
    let names = [&[KPACK_ENV_PREFIX], RUNTIME_ENV_PREFIXES, hipblaslt];
    OpeningEnv::new(&names, RUNTIME_ENV_ALLOWED, &[COMGR_CACHE_OFF])
});

/// **Checks that the environment is still as the opening left it** ([`OpeningEnv::check`]): before
/// hipBLASLt loads, and after RCCL has run, since RCCL puts the settings of its configuration file
/// into the environment, whatever their names.
pub(crate) fn check_env() -> Result<(), FfiErr> {
    VARS.check()
}

/// Held while [`prepare_env`] sets the environment, so that one thread at a time does and each
/// value is written once.
static ENV: Mutex<()> = Mutex::new(());

/// **Prepares the environment before a library loads**: refuses every variable that changes how the
/// closure's libraries work, then sets [`COMGR_CACHE_OFF`]. It does not ask for a process with one
/// thread, so only a fake runtime and a hipBLASLt tree with no closure open use it; the others use
/// [`prepare_alone`].
pub(crate) fn prepare_env() -> Result<(), FfiErr> {
    let _one = ENV.lock().map_err(|_| poisoned())?;
    VARS.refuse()?;
    VARS.set_always()
}

/// **[`prepare_env`] for an opening that loads the real runtime**, in a process with one thread
/// ([`OpeningEnv::prepare_alone`]). Threads that the program starts later may read the environment:
/// nothing here writes it again.
pub(crate) fn prepare_alone() -> Result<(), FfiErr> {
    VARS.prepare_alone()
}

/// **The libraries that HSA looks for by a bare name in the system's folders**: a profiling
/// library, when a GPU's runtime starts. [`RCCL_LOOKS_FOR`] has those of RCCL, looked for when a
/// communicator is made. A file trace of a server with two GPUs showed all of them; none was there.
/// No pin covers what would be found. In the pinned file's code no flag stands before HSA's search,
/// so no variable set here could stop it.
pub const RUNTIME_LOOKS_FOR: &[&str] =
    &["libhsa-amd-aqlprofile64.so.1", "libhsa-amd-aqlprofile64.so"];
/// The libraries that RCCL looks for by a bare name (see [`RUNTIME_LOOKS_FOR`]).
pub const RCCL_LOOKS_FOR: &[&str] = &[
    "libhsa-runtime64.so",
    "libnccl-net.so",
    "librccl-profiler.so",
];

/// **Refuses this machine while the loader would find one of `names`** at `at`
/// ([`coral_driver_ffi::refuse_found`]), before the library that looks for it runs. What this check
/// misses, [`RocmClosure::check_later_loads`] refuses after the load.
pub(crate) fn refuse_found(names: &[&str], at: &LoaderPlaces<'_>) -> Result<(), FfiErr> {
    let then = "start the server where the system's loader does not find it (server/devices/mi210/ROCM-INSTALLED.md)";
    coral_driver_ffi::refuse_found(names, at, "ROCm", then)
}

/// **The variables that name a ROCm folder to `libamd_comgr`**: it reads a version file there and
/// lists a folder of compiled code. No pin covers what a caller's value names, so the opening
/// points both to an empty folder of its own.
pub const ROCM_FOLDERS: [&str; 2] = ["ROCM_PATH", "HIP_PATH"];

/// The folder [`work_in_private`] made.
static WORK_DIR: OnceLock<PathBuf> = OnceLock::new();

/// **Makes `libamd_comgr` work in a folder that only this account may enter.** It makes its working
/// folders in the temporary folder, open to the user's group, and reads back what it wrote there.
/// So `TMPDIR` is set to a new folder of mode 0700 inside the previous temporary folder, and
/// [`ROCM_FOLDERS`] to an empty folder in it. Both are removed at the process's exit, unless
/// something is left in them or the process ends without running its exit functions.
fn work_in_private() -> Result<(), FfiErr> {
    extern "C" {
        fn atexit(at_exit: extern "C" fn()) -> std::ffi::c_int;
    }
    extern "C" fn remove() {
        if let Some(dir) = WORK_DIR.get() {
            std::fs::remove_dir(dir.join("no-rocm")).ok();
            std::fs::remove_dir(dir).ok();
        }
    }
    // The caller ran `prepare_alone` first, so this is the process's one thread.
    if WORK_DIR.get().is_none() {
        let dir = private_dir()?;
        let no_rocm = dir.join("no-rocm");
        std::fs::create_dir(&no_rocm).map_err(FfiErr::Io)?;
        for name in ROCM_FOLDERS {
            VARS.set(name, &no_rocm)?;
        }
        VARS.set("TMPDIR", &dir)?;
        if WORK_DIR.set(dir).is_ok() {
            // SAFETY: a function of the C signature that reads a static and removes a folder; the libraries' own ends, which
            // are registered later, run before it. A refusal to register leaves an empty folder behind.
            let _refused = unsafe { atexit(remove) };
        }
    }
    Ok(())
}

/// **The library path overrides that would choose a ROCm library that the closure provides**
/// (`CORAL_HIP_LIB` and `CORAL_HIPBLASLT_LIB`; RCCL has none). Each is refused by name while a
/// closure is open or being opened, since those libraries then come only from the closure
/// ([`refuse_closure_override`]).
pub const CLOSURE_LIB_ENVS: &[&str] = &[crate::HIP_LIB_ENV, crate::hipblaslt::HIPBLASLT_LIB_ENV];

/// The process's closure, once opened (never closed: its libraries stay loaded for the process's
/// life).
static OPEN: Mutex<Option<Arc<RocmClosure>>> = Mutex::new(None);

/// **The process's pinned ROCm closure**, opened once ([`RocmClosure::require_pinned`]).
pub struct RocmClosure {
    closure: PinnedClosure,
    /// The objects loaded when the closure's open ended.
    at_open: Vec<LoadedObject>,
    /// The files of the hipBLASLt trees opened since ([`RocmClosure::know`]).
    trees: Mutex<Vec<(String, FileId)>>,
}

// SAFETY: the closure holds dlopen handles (usable from any thread) and sealed memory files, never mutated after open; the
// list is under its lock.
unsafe impl Send for RocmClosure {}
// SAFETY: as above: every method only reads, but for `know`, which extends the list under its lock.
unsafe impl Sync for RocmClosure {}

/// A poisoned registry lock, as an error.
fn poisoned() -> FfiErr {
    FfiErr::Io(std::io::Error::other("rocm closure: registry poisoned"))
}

impl RocmClosure {
    /// **Opens the process's ROCm closure from pinned bytes.** Each file `(path, bytes, pin)` is
    /// checked against its pin, then loaded as [`PinnedClosure::require`] states: refused while a
    /// loader variable is set; refused before any load when a needed name is neither a closure
    /// soname nor the OS runtime; and refused after the load when another copy of a closure library
    /// is loaded.
    ///
    /// Before anything is loaded, any variable that changes how the libraries work is refused
    /// ([`name_refused`], `ROCM_KPACK_*` included), and then [`COMGR_CACHE_OFF`] is set. The
    /// closure's device code archives (`.kpack`) are named in [`KPACK_VAR`]. The closure must hold
    /// the HIP runtime.
    ///
    /// A second call with the same files (the same closure digest) returns the open closure; with
    /// other files it is refused.
    pub fn require_pinned(files: &[(&str, &[u8], [u8; 32])]) -> Result<Arc<RocmClosure>, FfiErr> {
        Self::require_where(files, &SYSTEM_PLACES)
    }

    /// [`RocmClosure::require_pinned`] on a machine whose loader looks at `at`.
    pub(crate) fn require_where(
        files: &[(&str, &[u8], [u8; 32])],
        at: &LoaderPlaces<'_>,
    ) -> Result<Arc<RocmClosure>, FfiErr> {
        for env in CLOSURE_LIB_ENVS {
            refuse_closure_override(env)?;
        }
        let mut open = OPEN.lock().map_err(|_| poisoned())?;
        if let Some(c) = open.as_ref() {
            let want = file_list_digest(files.iter().map(|(rel, _, pin)| (*rel, *pin)));
            return if want == c.digest() {
                Ok(Arc::clone(c))
            } else {
                Err(FfiErr::ClosureOutside(
                    "a second ROCm closure with other files: one closure per process".into(),
                ))
            };
        }
        refuse_found(RUNTIME_LOOKS_FOR, at)?;
        prepare_alone()?;
        work_in_private()?;
        let closure = PinnedClosure::require(files, Some(KPACK_VAR))?;
        if let Some(archives) = std::env::var_os(KPACK_VAR) {
            // Set by `PinnedClosure::require`: a value that anybody else had set was refused
            // before.
            VARS.note(KPACK_VAR, &archives)?;
        }
        let c = Arc::new(RocmClosure::of(closure)?);
        *open = Some(Arc::clone(&c));
        Ok(c)
    }

    /// The closure as a ROCm closure: refused without the HIP runtime.
    fn of(closure: PinnedClosure) -> Result<RocmClosure, FfiErr> {
        if closure.soname_of_stem(HIP_RUNTIME_STEM).is_none() {
            return Err(FfiErr::ClosureOutside(format!(
                "the ROCm closure holds no {HIP_RUNTIME_STEM}.<n>"
            )));
        }
        Ok(RocmClosure {
            closure,
            at_open: loaded_ids(),
            trees: Mutex::new(Vec::new()),
        })
    }

    /// Adds the files of a hipBLASLt tree, each loaded by its path in the tree's folder and with
    /// the sealed file it maps.
    pub(crate) fn know(&self, files: impl Iterator<Item = (String, FileId)>) -> Result<(), FfiErr> {
        self.trees.lock().map_err(|_| poisoned())?.extend(files);
        Ok(())
    }

    /// **Checks that no object from outside the pinned files was loaded since the closure's open**
    /// ([`outside`]; glibc's name-service module is allowed), and that
    /// [`RocmClosure::check_process`] holds.
    ///
    /// It runs when a runtime opens ([`crate::LiveHipFfi::open_pinned`]), because the runtime looks
    /// for a profiling library by its bare name in the system's folders as it starts
    /// ([`RUNTIME_LOOKS_FOR`]). It runs again after hipBLASLt loads, after a backend's first kernel
    /// load, when RCCL opens and with RCCL's own later-load check.
    pub fn check_later_loads(&self) -> Result<(), FfiErr> {
        let trees = self.trees.lock().map_err(|_| poisoned())?;
        if let Some(p) = outside(&self.at_open, &trees, &loaded_ids(), &sealed_ids()?) {
            return Err(FfiErr::ClosureOutside(format!(
                "{p} was loaded after the open and is not a sealed pinned file"
            )));
        }
        self.closure.check_process()
    }

    /// **The process's open closure**, if one was opened.
    pub fn current() -> Result<Option<Arc<RocmClosure>>, FfiErr> {
        Ok(OPEN
            .lock()
            .map_err(|_| poisoned())?
            .as_ref()
            .map(Arc::clone))
    }

    /// **The HIP runtime's handle** (the closure library whose soname has stem
    /// [`HIP_RUNTIME_STEM`]).
    pub fn runtime(&self) -> Result<&LoadedLibrary, FfiErr> {
        self.closure
            .soname_of_stem(HIP_RUNTIME_STEM)
            .and_then(|so| self.closure.library(so))
            .ok_or_else(|| {
                FfiErr::ClosureOutside(format!("the ROCm closure holds no {HIP_RUNTIME_STEM}.<n>"))
            })
    }

    /// **The closure's digest**: the SHA-256 of its `<path> <sha256>` list ([`file_list_digest`]).
    pub fn digest(&self) -> [u8; 32] {
        self.closure.digest()
    }

    /// The SHA-256 closure library `soname` was checked against, if the closure has it.
    pub fn digest_of(&self, soname: &str) -> Option<[u8; 32]> {
        self.closure.digest_of(soname)
    }

    /// **Whether file name `name` is a closure library**: its soname is `name`, or its stem is
    /// `name`'s.
    pub fn covers(&self, name: &str) -> bool {
        self.closure.library(name).is_some()
            || lib_stem(name).is_some_and(|s| self.closure.soname_of_stem(s).is_some())
    }

    /// **Checks that a library about to load against the closure needs only the closure and the OS
    /// runtime** ([`PinnedClosure::check_needed`]).
    pub fn check_needed(&self, what: &str, code: &PinnedBytes<'_>) -> Result<(), FfiErr> {
        self.closure.check_needed(what, code)
    }

    /// **The process check** ([`PinnedClosure::check_process`]), part of every later-load check.
    pub fn check_process(&self) -> Result<(), FfiErr> {
        self.closure.check_process()
    }
}
