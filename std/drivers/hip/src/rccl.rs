//! **RCCL** (`librccl.so.1`), ROCm's port of NCCL, for the HIP backend: how it is opened
//! ([`require_pinned`]), only from bytes checked against a pin and only against the process's
//! pinned ROCm closure ([`RocmClosure`]), and what is its own ([`RCCL`]). What an open library is,
//! a join, a call and a communicator, is the same for both vendors
//! ([`coral_driver_ffi::coll_lib`]).
//!
//! The collectives are those that the kernel table declares: all-reduce sum, all-gather, broadcast,
//! reduce-scatter sum and a send/receive pair.
use std::ffi::c_int;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use coral_driver_ffi::coll::AllReduce;
use coral_driver_ffi::coll_lib::{
    ByLibrary, CollLibrary, CollSet, CollVendor, CommInitRank, KeepsLoaded,
};
use coral_driver_ffi::{
    CollEnv, CollEnvScope, CommAbortFn, LoaderPlaces, PinnedBytes, PinnedLibrary, PinnedTuner,
    SYSTEM_PLACES,
};

use super::closure::{check_env, refuse_found, RCCL_LOOKS_FOR};
use super::{FfiErr, RcclTuner, RocmClosure};

type P = coral_driver_ffi::Handle;

/// `ncclFloat32` (`rccl.h`; the same code as NCCL's).
pub const RCCL_FLOAT32: c_int = 7;
/// `ncclBfloat16` (`rccl.h`; the same code as NCCL's).
pub const RCCL_BFLOAT16: c_int = 9;
/// `ncclInt32` (`rccl.h`; the same code as NCCL's): the type of the sampled token IDs that a
/// broadcast carries.
pub const RCCL_INT32: c_int = 2;
/// The element types that a collective takes.
pub const TYPES: [c_int; 3] = [RCCL_INT32, RCCL_FLOAT32, RCCL_BFLOAT16];
/// The variable from which RCCL reads the path of its tuner plugin.
pub const TUNER_ENV: &str = "NCCL_TUNER_PLUGIN";

/// **What is RCCL's own.** By the time it ran, RCCL has put its configuration file, which may set
/// any name, into the environment, so every name that may not be set is asked again (`check_env`).
/// Then nothing from outside the pinned files may have been loaded since the closure's open
/// ([`RocmClosure::check_later_loads`]): RCCL and the libraries that it loads may `dlopen` more
/// when a communicator is made and in its first call. A closure that is not open or cannot be read
/// counts as a refusal.
pub static RCCL: CollVendor = CollVendor {
    name: "RCCL",
    files: ["librccl.so.1", "coral_tuner.so"],
    types: TYPES,
    tuner: TUNER_ENV,
    look: || {
        check_env()?;
        let none = || FfiErr::ClosureOutside("no pinned ROCm closure is open".into());
        RocmClosure::current()?
            .ok_or_else(none)?
            .check_later_loads()
    },
};

/// The variable that turns off RCCL's InfiniBand transport, and the only value that an open
/// accepts. Without it RCCL loads the system's `libibverbs`, `libmlx5` and `libnl` with `dlopen` at
/// communicator setup, outside the pinned closure.
pub const IB_DISABLE: (&str, &str) = ("NCCL_IB_DISABLE", "1");

/// **The variables that can change what a collective runs**: RCCL's own (`NCCL_`, `RCCL_`,
/// `MSCCL_`), the tuner plugin's (`CORAL_COLL_`), and those of the HSA and HIP runtimes that change
/// how data moves between the GPUs (copy engines, fine-grained and peer memory, IPC, queues,
/// compute-unit masks) or how kernels run. An environment trace of the pinned RCCL 2.27.7 and its
/// bytes show that RCCL reads no name outside its prefixes but the first two of `runtime`.
pub const ENV_SCOPE: CollEnvScope = CollEnvScope {
    prefixes: &["NCCL_", "RCCL_", "MSCCL_", "CORAL_COLL_"],
    runtime: &[
        "CUDA_LAUNCH_BLOCKING",
        "HSA_NO_SCRATCH_RECLAIM",
        "HSA_FORCE_FINE_GRAIN_PCIE",
        "HSA_ENABLE_SDMA",
        "HSA_ENABLE_PEER_SDMA",
        "HSA_ENABLE_SDMA_GANG",
        "HSA_ENABLE_SDMA_COPY_SIZE_OVERRIDE",
        "HSA_ENABLE_SDMA_HDP_FLUSH",
        "HSA_ENABLE_SDMA_RECOMMENDED_ENG",
        "HSA_FORCE_SDMA_SIZE",
        "HSA_SDMA_MULTICAST",
        "HSA_REV_COPY_DIR",
        "HSA_ENABLE_IPC_MODE_LEGACY",
        "HSA_XNACK",
        "HSA_CU_MASK",
        "HSA_COOP_CU_COUNT",
        "HSA_MAX_QUEUES",
        "GPU_MAX_HW_QUEUES",
    ],
};

/// **The environment that `applied` gives RCCL**: exactly these variables of [`ENV_SCOPE`], with
/// these values.
///
/// # Errors
/// A list without [`IB_DISABLE`], since RCCL would load the system InfiniBand libraries, and what
/// [`CollEnv::new`] refuses: a name outside the scope, or one given twice.
pub fn rccl_environment(applied: &[(&str, &str)]) -> Result<CollEnv, FfiErr> {
    if !applied.contains(&IB_DISABLE) {
        return Err(FfiErr::EnvRefused(format!(
            "{}={} is not on RCCL's list (RCCL would load the system InfiniBand libraries)",
            IB_DISABLE.0, IB_DISABLE.1
        )));
    }
    CollEnv::new(ENV_SCOPE, applied)
}

/// **Sets the variables that RCCL reads** to exactly `applied`, in a process with one thread,
/// before a runtime is loaded. C code on another thread, such as ROCm's own, might read the
/// environment while it is written.
///
/// # Errors
/// Those of [`rccl_environment`]; a variable of RCCL's scope that has another value, now or when
/// the process began, by its name; and more than one thread ([`FfiErr::EnvThreads`]). Then nothing
/// is set.
pub fn set_environment(applied: &[(&str, &str)]) -> Result<(), FfiErr> {
    rccl_environment(applied)?.set_alone()
}

/// **Whether this process loaded RCCL**: claimed once, right before the one load
/// ([`require_pinned`]). Two RCCLs in one process would interpose each other's symbols and share
/// the process variables that RCCL reads, so a second load is refused, as `std/drivers/cuda`
/// refuses a second NCCL.
static RCCL_LOADED: AtomicBool = AtomicBool::new(false);

/// **Claims the process's one RCCL load** in `flag`; refused when it was claimed before.
fn claim_load(flag: &AtomicBool) -> Result<(), FfiErr> {
    if flag.swap(true, Ordering::AcqRel) {
        return Err(FfiErr::ClosureOutside(
            "a second RCCL in the process: RCCL loads once per process".into(),
        ));
    }
    Ok(())
}

/// **Whether this process already loaded RCCL**, or claimed the load and then failed (a refusal
/// before the claim does not count). The HIP backend asks before it opens RCCL.
pub fn loaded() -> bool {
    RCCL_LOADED.load(Ordering::Acquire)
}

/// **Opens RCCL only from pinned bytes, against the process's pinned ROCm closure.** No soname and
/// no path is used.
///
/// The SHA-256 of `code` must be `sha256` (the kernel table's `librccl.so.1` digest). Every
/// `DT_NEEDED` name of it must be a closure soname or the OS runtime, so its load searches no path:
/// each library that it needs, the closure's `libamdhip64` included, is already loaded under that
/// soname. `code` is written to a sealed memory file and loaded from it. Then the process is
/// checked again (no second copy of a closure library) and the entry points are resolved.
///
/// Refused, before the load:
/// - while a loader variable is set;
/// - while no closure is open ([`RocmClosure::require_pinned`]);
/// - for a second load in the process ([`loaded`]). The claim is taken right before the load,
///   after the checks of the closure and the environment, and kept even if the load fails or is
///   refused for a loader variable;
/// - while the system's folders hold a library that RCCL looks for by its bare name
///   ([`RCCL_LOOKS_FOR`]);
/// - unless the process runs under exactly the environment `applied` ([`rccl_environment`]), now
///   and when it began: every variable of [`ENV_SCOPE`] that is set is on that list with that
///   value, except the logging variables ([`coral_driver_ffi::COLL_DIAGNOSTICS`]), and every
///   variable on the list is set now. A variable of that scope can change which algorithm a
///   collective runs.
pub fn require_pinned(
    code: &[u8],
    sha256: &[u8; 32],
    applied: &[(&str, &str)],
) -> Result<CollLibrary, FfiErr> {
    require_where(code, sha256, applied, &SYSTEM_PLACES)
}

/// [`require_pinned`] on a machine whose loader looks at `at`.
pub(crate) fn require_where(
    code: &[u8],
    sha256: &[u8; 32],
    applied: &[(&str, &str)],
    at: &LoaderPlaces<'_>,
) -> Result<CollLibrary, FfiErr> {
    let checked = PinnedBytes::check(code, sha256).map_err(|got| FfiErr::PinMismatch {
        expected: *sha256,
        got,
    })?;
    refuse_found(RCCL_LOOKS_FOR, at)?;
    let closure = RocmClosure::current()?.ok_or_else(|| {
        FfiErr::ClosureOutside(
            "RCCL loads only against the process's pinned ROCm closure; none is open".into(),
        )
    })?;
    let env = rccl_environment(applied)?;
    env.check_process()?;
    closure.check_needed("librccl", &checked)?;
    claim_load(&RCCL_LOADED)?;
    let lib = PinnedLibrary::open(&checked)?;
    // RCCL and the libraries it loads may `dlopen` more at communicator setup and at the first
    // collective. Only sealed pinned files (memory files) and the OS name-service module may
    // appear, here and later.
    closure.check_later_loads()?;
    CollLibrary::open(&RCCL, lib, env)
}

/// **The sums of two cards by the kernels in `tuner`**, which stand beside RCCL's tuner in that one
/// file (`rccl/tuner/sum_two`). It is given RCCL's own join, abort and all-reduce, and its three
/// stand in their place: they hand on to RCCL's what is not a small captured sum of a group whose
/// band table asks for them.
///
/// # Safety
/// `own` gives of each name a function of the C type that is stated beside it, as the file at the
/// tuner's pin defines it (`sum_two.c`), which lives as long as `keep`; the abort ends what the
/// join makes.
unsafe fn sums_from(
    lib: &mut CollLibrary,
    own: impl Fn(&str) -> Result<P, FfiErr>,
    keep: KeepsLoaded,
) -> Result<(), FfiErr> {
    type Take = unsafe extern "C" fn(CommInitRank, CommAbortFn, AllReduce);
    let [take, join, abort, reduce, by_library] = [
        "coral_sum_take",
        "coral_sum_join",
        "coral_sum_abort",
        "coral_sum_reduce",
        "coral_sum_by_library",
    ]
    .map(own);
    let mut s = lib.symbols();
    // SAFETY: the caller's contract: each has the type that it is given here, and `lib` holds `keep` from here on, so neither file is closed while the other calls it.
    unsafe {
        let take = std::mem::transmute::<P, Take>(take?);
        take(s.comm_init_rank, s.comm_abort, s.calls.all_reduce);
        s.comm_init_rank = std::mem::transmute::<P, CommInitRank>(join?);
        s.comm_abort = std::mem::transmute::<P, CommAbortFn>(abort?);
        s.calls.all_reduce = std::mem::transmute::<P, AllReduce>(reduce?);
        s.by_library = Some(std::mem::transmute::<P, ByLibrary>(by_library?));
        lib.give_way(s, keep);
    }
    Ok(())
}

/// **RCCL with its plug-in**, whose own sums are called from now on.
pub fn with_plug_in(
    rccl: CollLibrary,
    tuner: Arc<PinnedTuner<RcclTuner>>,
) -> Result<CollSet, FfiErr> {
    // SAFETY: the file at `RcclTuner`'s pin has these functions, and the set keeps it loaded beside RCCL.
    CollSet::of(rccl, tuner, |lib, t| unsafe {
        sums_from(
            lib,
            |name| t.plugin_function(name),
            Arc::clone(t) as KeepsLoaded,
        )
    })
}

/// RCCL as a pretend library is it: nothing is loaded, so the look asks the environment alone.
#[cfg(coral_fake_driver)]
static PRETENDED: CollVendor = CollVendor {
    look: check_env,
    ..RCCL
};

/// **An RCCL handle over the functions `e`** (a test's fake) that reports `digest` as its
/// library's. The environment `applied` is checked as for a real open ([`rccl_environment`], then
/// the process check), so a job script that sets a variable outside RCCL's list fails here too.
///
/// No library is loaded and the process's one load is not claimed; the later-load check keeps only
/// its environment part. Every per-call check (lengths, types, the stream's device, overlap, abort)
/// runs unchanged. Only in a build with `--cfg coral_fake_driver` (trust assumption
/// `std/drivers/hip`).
///
/// # Errors
/// The environment refusals of [`require_pinned`].
///
/// # Safety
/// Every entry point of `e` has the signature its field names and writes only its out-pointers.
#[cfg(coral_fake_driver)]
pub unsafe fn with_entries(
    e: coral_driver_ffi::coll_lib::CollSymbols,
    digest: [u8; 32],
    applied: &[(&str, &str)],
) -> Result<CollLibrary, FfiErr> {
    // The marker is read, so the linker keeps it in any binary that can reach this constructor.
    std::hint::black_box(&crate::CORAL_FAKE_DRIVER_MARKER);
    let env = rccl_environment(applied)?;
    env.check_process()?;
    // SAFETY: the caller's word, and nothing has to be kept loaded.
    Ok(unsafe { CollLibrary::of(&PRETENDED, e, digest, env, Arc::new(())) })
}

#[cfg(test)]
mod tests;
