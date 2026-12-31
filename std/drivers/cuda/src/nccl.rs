//! **NCCL** (`libnccl.so.2`) for the CUDA backend: how it is opened ([`require_pinned`]), only from
//! bytes checked against a pin, and what is its own ([`NCCL`]). What an open library is, a join, a
//! call and a communicator, is the same for both vendors ([`coral_driver_ffi::coll_lib`]).
//!
//! The collectives are those that the kernel table declares: all-reduce sum, all-gather, broadcast,
//! reduce-scatter sum and a send/receive pair.
use std::ffi::c_int;
use std::sync::Arc;

use coral_driver_ffi::coll::{AllGather, AllReduce, ReduceScatter};
use coral_driver_ffi::coll_lib::{CollLibrary, CollSet, CollVendor, CommInitRank, KeepsLoaded};
use coral_driver_ffi::{
    lib_stem, loaded_objects, refuse_found, CommAbortFn, LoaderPlaces, PinnedBytes, PinnedLibrary,
    PinnedTuner, SYSTEM_PLACES,
};

use super::{CudaClosure, FfiErr};

pub mod env;
pub mod tuner;
#[cfg(coral_fake_driver)]
pub mod fake;
use env::{nccl_environment, refuse_settings, LOOKS_FOR, SYSTEM_CONF};

type P = coral_driver_ffi::Handle;

/// The codes of the element types that a collective takes (`nccl.h`: `ncclInt32`, `ncclFloat32`,
/// `ncclBfloat16`).
pub const TYPES: [c_int; 3] = [2, 7, 9];

/// **What is NCCL's own.** After NCCL ran, nothing from outside the pinned files may have been
/// loaded since the closure's open ([`CudaClosure::check_later_loads`], which asks the CUDA
/// variables too): NCCL may `dlopen` more when a communicator is made and in its first call, and by
/// then it has put the settings that it found into the environment.
pub static NCCL: CollVendor = CollVendor {
    name: "NCCL",
    files: ["libnccl.so.2", "coral_tuner.so"],
    types: TYPES,
    tuner: env::TUNER,
    look: || CudaClosure::opened()?.check_later_loads(),
};

/// **A second NCCL in the process**: an object of `loaded` whose library stem is `libnccl.so`
/// (common-ffi's `lib_stem`: any version, a system or a bundled copy, loaded by name or by path).
/// The pinned copy is loaded from its sealed file, whose `/proc/self/fd/N` name has no stem. Two
/// NCCLs in one process would interpose each other's symbols. This function only reads the list.
pub fn second_nccl(loaded: &[String]) -> Option<String> {
    loaded
        .iter()
        .find(|o| lib_stem(o) == Some("libnccl.so"))
        .cloned()
}

/// **Open NCCL only from pinned bytes**, against the process's open CUDA closure
/// ([`CudaClosure`]): `code` is checked against `sha256` (the kernel table's `libnccl.so.2`
/// digest), written to a sealed memory file and loaded from it.
///
/// Refused before it loads:
///
/// - a list `applied` without one of the lines that NCCL must be opened with
///   ([`nccl_environment`]);
/// - a process that does not run under exactly that list, now and as it began, or whose CUDA
///   variables are not as the closure's open left them;
/// - a settings file where NCCL would read one ([`env::SYSTEM_CONF`], [`env::NO_CONF`]);
/// - one of the libraries that NCCL looks for by a bare name, where the loader would find it
///   ([`LOOKS_FOR`]);
/// - a library that NCCL needs and that is not loaded;
/// - another NCCL in the process ([`second_nccl`]).
///
/// After the load, and at every later check ([`CollVendor::look`]), nothing from
/// outside the pinned files may have been loaded. NCCL asks the loader for the CUDA runtime,
/// the driver and NVML by name when a communicator is made, and gets the closure's. NVML is one
/// of the driver's files for NCCL on the list of builds, loaded here right before NCCL
/// (`CudaClosure::open_for_nccl`).
///
/// To move to another NCCL version, read again what `ncclCommGetAsyncError` records for a
/// blocking communicator on one node, and the default of the variable that assumption
/// `std/drivers/cuda` names for it.
pub fn require_pinned(
    code: &[u8],
    sha256: &[u8; 32],
    applied: &[(&str, &str)],
) -> Result<CollLibrary, FfiErr> {
    require_where(code, sha256, applied, "")
}

/// [`require_pinned`] on a machine whose system files lie under `root`
/// ([`CudaClosure::require_under`]).
#[cfg(coral_fake_driver)]
pub fn require_under(
    code: &[u8],
    sha256: &[u8; 32],
    applied: &[(&str, &str)],
    root: &str,
) -> Result<CollLibrary, FfiErr> {
    require_where(code, sha256, applied, root)
}

/// [`require_pinned`] on a machine whose system files lie under `root`.
fn require_where(
    code: &[u8],
    sha256: &[u8; 32],
    applied: &[(&str, &str)],
    root: &str,
) -> Result<CollLibrary, FfiErr> {
    let checked = PinnedBytes::check(code, sha256).map_err(|got| FfiErr::PinMismatch {
        expected: *sha256,
        got,
    })?;
    let env = nccl_environment(applied)?;
    env.check_process()?;
    let closure = CudaClosure::opened()?;
    crate::closure::check_env()?;
    refuse_settings(&format!("{root}{SYSTEM_CONF}"))?;
    let (cache, dirs) = (
        format!("{root}{}", SYSTEM_PLACES.cache),
        SYSTEM_PLACES.dirs.iter(),
    );
    let dirs: Vec<String> = dirs.map(|d| format!("{root}{d}")).collect();
    let dirs: Vec<&str> = dirs.iter().map(String::as_str).collect();
    refuse_found(
        LOOKS_FOR,
        &LoaderPlaces {
            cache: &cache,
            dirs: &dirs,
        },
        "NCCL",
        "start the server where the system's loader does not find it",
    )?;
    closure.check_needed("NCCL", &checked)?;
    // Asked before the load, so that a second NCCL's symbols never resolve the pinned library's
    // (constructors run at load).
    if let Some(other) = second_nccl(&loaded_objects()) {
        return Err(FfiErr::ClosureOutside(format!(
            "another NCCL is loaded: {other}"
        )));
    }
    closure.open_for_nccl()?;
    let lib = PinnedLibrary::open(&checked)?;
    closure.check_later_loads()?;
    CollLibrary::open(&NCCL, lib, env)
}

/// **Lets the plug-in `tuner` make the sums of a group of four GPUs, and their halves by rows.**
/// Its file holds NCCL's tuner and our own sums (`nccl/tuner/sum_four` of
/// `std/kernels/h100/kernels`). The plug-in is given NCCL's join, abort, all-reduce,
/// reduce-scatter and all-gather, and its own five functions are called in their place from then
/// on. They pass on to NCCL whatever is not a sum of four or a half of one. The plug-in then
/// stays loaded for as long as NCCL does, since every communicator made here ends by its abort.
///
/// # Safety
/// `own` gives of each name a function of the C type that is stated beside it, as the file at the
/// tuner's pin defines it (`sum_four.c`), which lives as long as `keep`; the abort ends what the
/// join makes.
unsafe fn sums_from(
    lib: &mut CollLibrary,
    own: impl Fn(&str) -> Result<P, FfiErr>,
    keep: KeepsLoaded,
) -> Result<(), FfiErr> {
    type Take =
        unsafe extern "C" fn(CommInitRank, CommAbortFn, AllReduce, ReduceScatter, AllGather);
    let [take, join, abort, reduce, scatter, gather] = [
        "coral_sum_take",
        "coral_sum_join",
        "coral_sum_abort",
        "coral_sum_reduce",
        "coral_sum_scatter",
        "coral_sum_gather",
    ]
    .map(own);
    let mut s = lib.symbols();
    // SAFETY: the caller's contract: each has the type that it is given here, and `lib` holds `keep` from here on, so neither file is closed while the other calls it.
    unsafe {
        let take = std::mem::transmute::<P, Take>(take?);
        let c = &s.calls;
        take(
            s.comm_init_rank,
            s.comm_abort,
            c.all_reduce,
            c.reduce_scatter,
            c.all_gather,
        );
        s.comm_init_rank = std::mem::transmute::<P, CommInitRank>(join?);
        s.comm_abort = std::mem::transmute::<P, CommAbortFn>(abort?);
        s.calls.all_reduce = std::mem::transmute::<P, AllReduce>(reduce?);
        s.calls.reduce_scatter = std::mem::transmute::<P, ReduceScatter>(scatter?);
        s.calls.all_gather = std::mem::transmute::<P, AllGather>(gather?);
        lib.give_way(s, keep);
    }
    Ok(())
}

/// The reviewed plug-in of a group: NCCL's tuner alone, or with our own sums in the same file.
pub enum PlugIn {
    /// The tuner alone.
    Plain(Arc<PinnedTuner<tuner::NcclTuner>>),
    /// The tuner and our own sums.
    Sums(Arc<PinnedTuner<tuner::SumsTuner>>),
}

/// **NCCL with its plug-in**, whose own sums are called from now on, where it has some.
pub fn with_plug_in(nccl: CollLibrary, plug_in: PlugIn) -> Result<CollSet, FfiErr> {
    match plug_in {
        PlugIn::Plain(t) => CollSet::of(nccl, t, |_, _| Ok(())),
        // SAFETY: the file at `SumsTuner`'s pin has these functions, and the set keeps it loaded beside NCCL.
        PlugIn::Sums(t) => CollSet::of(nccl, t, |lib, t| unsafe {
            sums_from(
                lib,
                |name| t.plugin_function(name),
                Arc::clone(t) as KeepsLoaded,
            )
        }),
    }
}

#[cfg(test)]
mod tests;
