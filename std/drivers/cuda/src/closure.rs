//! **The process's CUDA libraries, opened once** ([`CudaClosure`]): the runtime `libcudart.so.<n>`
//! from bytes checked against their SHA-256 pins and loaded from sealed memory files (common-ffi's
//! [`PinnedClosure`]), and the driver's files from the machine, at the digests of one build of the
//! caller's list ([`crate::driver`]). [`crate::LiveCudaFfi::open_pinned`] resolves its entry points
//! from the two, and cuBLASLt, opened later, is checked against this closure (assumption
//! `std/drivers/cuda`, premise cuda-closure).
use std::sync::{Arc, LazyLock, Mutex};

use coral_driver_ffi::{
    file_list_digest, loaded_ids, outside, refuse_closure_override, sealed_ids, FfiErr, FileId,
    LoadedLibrary, LoadedObject, OpeningEnv, PinnedBytes, PinnedClosure,
};

use crate::driver::{find, refuse_present, Driver, DriverBuild, Found, Loaded};
use crate::untested::{find_with_untested, UnlistedBuild};
use crate::{CUDART_LIB_ENV, CUDA_LIB_ENV};

/// The CUDA runtime's library stem: the closure library whose soname starts with it is the runtime.
pub const CUDA_RUNTIME_STEM: &str = "libcudart.so";

/// **The beginnings of the variable names that change how the CUDA runtime, the driver's libraries
/// and cuBLASLt work**: they cover every name that these libraries asked the environment for in a
/// trace of one GPU's start, except four that the trust assumption lists, and names of the same
/// kind found in their bytes. Some load a library of the caller's choice (`CUDA_INJECTION64_PATH`,
/// `CUDA_FORCE_PRELOAD_LIBRARIES`, `NVTX_INJECTION64_PATH`), some choose compiled code or a
/// product's kernel. Matching by prefix also refuses names that the trace did not show; a whole
/// name counts as a prefix.
pub const REFUSED_PREFIXES: &[&str] = &[
    "CUDA_",
    "__CUDA_",
    "CUDBG_",
    "CUBLAS_",
    "CUBLASLT_",
    "NVIDIA_",
    "__NVIDIA_",
    "NVTX_",
    "NVCL_",
    "NV_OPENCL_",
    "NV_PROFILE_",
    "__NVML_",
    "__RM_",
    "LIBNVVM_",
    "NVVM_",
    "LLVM_",
    "AS_SECURE_LOG_FILE",
    "CAN_FINALIZE_DEBUG",
    "FORCE_ENABLE_COOPERATIVE_LAUNCH_PATCH",
    "DEBUG_SEGMENTK",
    "DEBUG_SPLITK",
];

/// **The names with such a prefix that may hold any value, each with its reason.**
pub const ALLOWED: &[(&str, &str)] = &[
    (
        "CUDA_VISIBLE_DEVICES",
        "chooses which GPUs the process sees; what each GPU is, is asked of the GPU",
    ),
    ("CUDA_DEVICE_ORDER", "chooses in which order it sees them"),
    (
        "CUDA_HOME",
        "where the CUDA toolkit is, for compilers; no string of the libraries",
    ),
    ("CUDA_PATH", "as CUDA_HOME"),
    (
        "CUDA_VERSION",
        "a label that NVIDIA's container images set; no string of the libraries",
    ),
    (
        "NVIDIA_VISIBLE_DEVICES",
        "read by the container's runtime before the process starts; no string of the libraries",
    ),
    ("NVIDIA_DRIVER_CAPABILITIES", "as NVIDIA_VISIBLE_DEVICES"),
    ("NVIDIA_REQUIRE_CUDA", "as NVIDIA_VISIBLE_DEVICES"),
];

/// **Whether `name` is a variable that only the opening may set** ([`REFUSED_PREFIXES`],
/// [`ALLOWED`]).
pub fn name_refused(name: &str) -> bool {
    VARS.covers(name)
}

/// **The two variables that the opening sets**, both read by the driver: it then keeps no cache of
/// compiled code and compiles none (a module that needs compiling is refused). The served kernels
/// are already compiled for the GPU, and the cache is a folder in the user's home, which no pin
/// covers.
pub const NO_COMPILING: &[(&str, &str)] =
    &[("CUDA_CACHE_DISABLE", "1"), ("CUDA_DISABLE_PTX_JIT", "1")];

/// The variables of the CUDA opening.
static VARS: LazyLock<OpeningEnv> =
    LazyLock::new(|| OpeningEnv::new(&[REFUSED_PREFIXES], ALLOWED, NO_COMPILING));

/// **The environment is still as the opening left it** ([`OpeningEnv::check`]).
pub(crate) fn check_env() -> Result<(), FfiErr> {
    VARS.check()
}

/// The process's closure, once opened. It is never closed: its libraries stay loaded until the
/// process ends. The lock is held for the whole of an opening.
static OPEN: Mutex<Option<Arc<CudaClosure>>> = Mutex::new(None);

/// **The process's CUDA runtime and driver**, opened once ([`CudaClosure::require_pinned`]).
pub struct CudaClosure {
    runtime: PinnedClosure,
    driver: Driver,
    /// `Some`: the driver is of no build of the list.
    untested: Option<UnlistedBuild>,
    at_open: Mutex<AtOpen>,
}

/// Which driver builds a caller takes.
enum Takes<'a> {
    /// Those of its list.
    Listed(&'a [DriverBuild]),
    /// One of another version too, whose first number is not below this one.
    UntestedToo(&'a [DriverBuild], u32),
}

impl Takes<'_> {
    /// Finds the driver, and loads nothing.
    fn find(&self, root: &str) -> Result<(Found, Option<UnlistedBuild>), FfiErr> {
        match self {
            Takes::Listed(builds) => Ok((find(builds, root)?, None)),
            Takes::UntestedToo(builds, least) => find_with_untested(builds, *least, root),
        }
    }

    /// Whether the closure `c`, which is open, has such a driver.
    fn has(&self, c: &CudaClosure) -> bool {
        let listed =
            |builds: &[DriverBuild]| c.untested.is_none() && builds.contains(&c.driver.build);
        match self {
            Takes::Listed(builds) => listed(builds),
            Takes::UntestedToo(builds, _) => c.untested.is_some() || listed(builds),
        }
    }
}

/// What was loaded when the open ended, and the driver's files for NCCL, once loaded.
struct AtOpen {
    objects: Vec<LoadedObject>,
    for_nccl: Option<Loaded>,
}

// SAFETY: the closure holds dlopen handles (usable from any thread) and files, sealed memory files
// and the driver's; what changes after the open is under a lock.
unsafe impl Send for CudaClosure {}
// SAFETY: as above.
unsafe impl Sync for CudaClosure {}

/// **The objects of `at_open`, and those of `now` that map one of the files `own`.** A library from
/// outside that was loaded at the same time as those files is left out, so the next check refuses
/// it. The tests give this function such a library as data; none loads one while `open_for_nccl`
/// runs, so that `open_for_nccl` calls this and then checks again is seen only by reading it.
pub(crate) fn with_own(
    at_open: &[LoadedObject],
    now: &[LoadedObject],
    own: &[FileId],
) -> Vec<LoadedObject> {
    let is_own = |o: &&LoadedObject| o.1.is_some_and(|id| own.contains(&id));
    at_open
        .iter()
        .chain(now.iter().filter(is_own))
        .cloned()
        .collect()
}

fn poisoned() -> FfiErr {
    FfiErr::Io(std::io::Error::other("cuda closure: registry poisoned"))
}

impl CudaClosure {
    /// **Opens the process's CUDA libraries, once**: the runtime's `files` `(path, bytes, pin)`
    /// from bytes that match their pins, the driver's from files whose build is one of `drivers`.
    /// Before anything loads it refuses a set library override and a variable that only the opening
    /// may set ([`name_refused`]), sets [`NO_COMPILING`], and refuses a file that would change how
    /// the driver works ([`crate::driver::NOT_THERE`]) and a driver that is not on the list
    /// ([`crate::driver`]). A second call with the same files, and a list that holds the open
    /// driver, returns the open closure; any other is refused.
    ///
    /// In a process with more than one thread it is refused before it sets a variable (common-ffi's
    /// `OpeningEnv::prepare_alone`): C code on another thread could read the environment while it
    /// is written.
    pub fn require_pinned(
        files: &[(&str, &[u8], [u8; 32])],
        drivers: &[DriverBuild],
    ) -> Result<Arc<CudaClosure>, FfiErr> {
        Self::require_where(files, drivers, "")
    }

    /// **The same for a caller that takes an untested driver too**: one whose version is on no line
    /// of `drivers`, if the first number of its version is not below `least` and its files are of
    /// that version ([`crate::untested`]). [`CudaClosure::untested_driver`] says which one it is. A
    /// version of the list is held to its line. Nothing is claimed of a process with an untested
    /// driver. In such a process [`CudaClosure::require_pinned`] refuses, whatever its list.
    pub fn require_with_untested_driver(
        files: &[(&str, &[u8], [u8; 32])],
        drivers: &[DriverBuild],
        least: u32,
    ) -> Result<Arc<CudaClosure>, FfiErr> {
        Self::require_by(files, &Takes::UntestedToo(drivers, least), "")
    }

    /// [`CudaClosure::require_with_untested_driver`] for a test, as
    /// [`CudaClosure::require_under`].
    #[cfg(coral_fake_driver)]
    pub fn require_with_untested_driver_under(
        files: &[(&str, &[u8], [u8; 32])],
        drivers: &[DriverBuild],
        least: u32,
        root: &str,
    ) -> Result<Arc<CudaClosure>, FfiErr> {
        Self::require_by(files, &Takes::UntestedToo(drivers, least), root)
    }

    /// [`CudaClosure::require_pinned`] on a machine whose system files lie under `root`. For a test
    /// with stand-in libraries, and only in a fake-driver build, which no served build is
    /// (`tools/served_build_guard.sh`).
    #[cfg(coral_fake_driver)]
    pub fn require_under(
        files: &[(&str, &[u8], [u8; 32])],
        drivers: &[DriverBuild],
        root: &str,
    ) -> Result<Arc<CudaClosure>, FfiErr> {
        Self::require_where(files, drivers, root)
    }

    /// [`CudaClosure::require_pinned`] on a machine whose system files lie under `root`.
    pub(crate) fn require_where(
        files: &[(&str, &[u8], [u8; 32])],
        drivers: &[DriverBuild],
        root: &str,
    ) -> Result<Arc<CudaClosure>, FfiErr> {
        Self::require_by(files, &Takes::Listed(drivers), root)
    }

    /// Opens the libraries with a driver that `takes` finds.
    fn require_by(
        files: &[(&str, &[u8], [u8; 32])],
        takes: &Takes<'_>,
        root: &str,
    ) -> Result<Arc<CudaClosure>, FfiErr> {
        refuse_closure_override(CUDART_LIB_ENV)?;
        refuse_closure_override(CUDA_LIB_ENV)?;
        let mut open = OPEN.lock().map_err(|_| poisoned())?;
        if let Some(c) = open.as_ref() {
            let want = file_list_digest(files.iter().map(|(rel, _, pin)| (*rel, *pin)));
            return if want == c.digest() && takes.has(c) {
                Ok(Arc::clone(c))
            } else {
                Err(FfiErr::ClosureOutside(
                    "a second CUDA closure with other files: one closure per process".into(),
                ))
            };
        }
        VARS.prepare_alone()?;
        refuse_present(root)?;
        let (found, untested) = takes.find(root)?;
        let runtime = PinnedClosure::require(files, None)?;
        if runtime.soname_of_stem(CUDA_RUNTIME_STEM).is_none() {
            return Err(FfiErr::ClosureOutside(format!(
                "the CUDA closure holds no {CUDA_RUNTIME_STEM}.<n>"
            )));
        }
        let driver = found.load()?;
        let at_open = Mutex::new(AtOpen {
            objects: loaded_ids(),
            for_nccl: None,
        });
        let c = Arc::new(CudaClosure {
            runtime,
            driver,
            untested,
            at_open,
        });
        *open = Some(Arc::clone(&c));
        Ok(c)
    }

    /// **The process's open closure**, or `None` when none was opened.
    pub fn current() -> Result<Option<Arc<CudaClosure>>, FfiErr> {
        Ok(OPEN
            .lock()
            .map_err(|_| poisoned())?
            .as_ref()
            .map(Arc::clone))
    }

    /// **The process's open closure**, refused when none was opened: no CUDA library is ever opened
    /// by its name.
    pub(crate) fn opened() -> Result<Arc<CudaClosure>, FfiErr> {
        Self::current()?.ok_or_else(|| {
            FfiErr::ClosureOutside(
                "no CUDA library is open: CudaClosure::require_pinned opens them from their pins"
                    .into(),
            )
        })
    }

    /// **Nothing was loaded since the open but sealed pinned files** and the system module that
    /// common-ffi's `LATER_LOAD_ALLOWED` names (common-ffi's `outside`: an object that was there at
    /// the open passes by its path and its file together), the runtime is still the pinned one, and
    /// the environment is as the open left it (common-ffi's [`OpeningEnv::check`]). Opening a GPU
    /// and opening cuBLASLt run this check; a backend runs it again after its first kernel load. A
    /// library that was loaded and closed again is not seen.
    pub fn check_later_loads(&self) -> Result<(), FfiErr> {
        let at_open = self.at_open.lock().map_err(|_| poisoned())?;
        self.check_since(&at_open)
    }

    /// [`CudaClosure::check_later_loads`] against the objects of `at_open`.
    fn check_since(&self, at_open: &AtOpen) -> Result<(), FfiErr> {
        check_env()?;
        if let Some(p) = outside(&at_open.objects, &[], &loaded_ids(), &sealed_ids()?) {
            return Err(FfiErr::ClosureOutside(format!(
                "{p} was loaded after the open and is not a sealed pinned file"
            )));
        }
        self.runtime.check_process()
    }

    /// **Loads the driver's files that NCCL asks the loader for** (`Driver::load_for_nccl`), once
    /// in the process, right before NCCL's own bytes. From then on these files, and no others,
    /// count as loaded at the open. Refused when anything else was loaded since the open, before
    /// these files or together with them.
    pub(crate) fn open_for_nccl(&self) -> Result<(), FfiErr> {
        let mut at_open = self.at_open.lock().map_err(|_| poisoned())?;
        if at_open.for_nccl.is_none() {
            self.check_since(&at_open)?;
            let loaded = self.driver.load_for_nccl()?;
            at_open.objects = with_own(&at_open.objects, &loaded_ids(), &loaded.ids());
            at_open.for_nccl = Some(loaded);
        }
        // A second call asks this too, also when the check failed the first time.
        self.check_since(&at_open)
    }

    /// **The digest of the runtime's files**: the SHA-256 of their `<path> <sha256>` list
    /// (common-ffi's `PinnedTree::tree_digest`).
    pub fn digest(&self) -> [u8; 32] {
        self.runtime.digest()
    }

    /// The driver's version and the SHA-256 of its `libcuda.so.1`, as found on the machine and
    /// loaded.
    pub fn driver(&self) -> (&str, [u8; 32]) {
        (self.driver.build.version, self.driver.build.sha256)
    }

    /// **The driver, if its build is not on the list** that the closure was opened with.
    pub fn untested_driver(&self) -> Option<&UnlistedBuild> {
        self.untested.as_ref()
    }

    /// The runtime's handle.
    pub(crate) fn runtime(&self) -> Result<&LoadedLibrary, FfiErr> {
        self.runtime
            .soname_of_stem(CUDA_RUNTIME_STEM)
            .and_then(|so| self.runtime.library(so))
            .ok_or_else(|| {
                FfiErr::ClosureOutside(format!("the CUDA closure holds no {CUDA_RUNTIME_STEM}.<n>"))
            })
    }

    /// The handle of the driver's `libcuda.so.1`.
    pub(crate) fn libcuda(&self) -> &LoadedLibrary {
        &self.driver.libcuda
    }

    /// Refuses a library that is about to load unless all it needs is the closure and the system's
    /// C runtime, both loaded already (common-ffi's `PinnedClosure::check_needed`).
    pub(crate) fn check_needed(&self, what: &str, code: &PinnedBytes<'_>) -> Result<(), FfiErr> {
        self.runtime.check_needed(what, code)
    }
}
