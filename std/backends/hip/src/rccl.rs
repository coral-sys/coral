//! **RCCL on AMD's GPUs**: the band tables that choose how a group's collectives run, the settings
//! that the group runs under, and the calls that open RCCL under them. The settings are data: one
//! list ([`rccl_env`]) is set for the process, checked by RCCL's binding and named by every launch
//! digest of a collective ([`settings`]). The shared backend asks the open library for them
//! ([`CollSettings`]) and knows no variable by name.
//!
//! A group is prepared before any GPU opens ([`PreparedGroup`]), and RCCL opens for a prepared
//! group ([`open_rccl`]).
use crate::{HipCollectives, HipGpu};
use coral_driver_hip::rccl::{
    loaded, rccl_environment, require_pinned, set_environment, with_plug_in, TYPES,
};
use coral_driver_hip::RcclTuner;
use coral_backend_gpu::backend::comms::bands::{banded, measured, Unmeasured};
use coral_backend_gpu::device::comm::{words, CollSettings, FirstCalls, Variables};
#[cfg(coral_fake_driver)]
use coral_driver_ffi::coll_lib::{CollLibrary, CollSet};
use coral_driver_ffi::{file_list_digest, CollEnv, FfiErr, PinnedTuner, ReviewedTuner};
use std::sync::Arc;
use vstd::prelude::*;

pub use coral_driver_hip::rccl::{IB_DISABLE, TUNER_ENV};
/// The one type of a band table: here `with` is the number of channels of each communicator,
/// neither fewer nor more, that it was measured with.
pub use coral_backend_gpu::backend::comms::bands::BandTable;
/// The element type codes, for a caller that does not depend on the binding's crate, such as the
/// table of launch digests (`tools/contract-scaffold`).
pub use coral_driver_hip::{RCCL_BFLOAT16, RCCL_INT32};

#[cfg(test)]
mod tests;

/// What stands at the place `field` of each band of `bands`, each once and in order, as RCCL's
/// variables list it.
fn named(bands: &str, field: usize) -> String {
    let named: std::collections::BTreeSet<&str> = bands
        .split(';')
        .filter_map(|band| band.split(':').nth(field))
        .collect();
    named.into_iter().collect::<Vec<_>>().join(",")
}

/// The places of the algorithm and of the protocol in a band.
const ALGORITHM: usize = 3;
const PROTOCOL: usize = 4;

/// **The process environment that RCCL runs under in a group of `world` ranks under `table`**:
/// every variable of its scope (`coral_driver_hip::rccl::ENV_SCOPE`) that is set, sorted by name,
/// with its value. RCCL's open refuses any other. The list has the band table and the tuner plugin
/// that reads it (`tuner_path`, a sealed copy); the table's channels for each communicator; the
/// algorithms and protocols that its bands name; InfiniBand off; and both of RCCL's replacement
/// algorithm sets (MSCCL, MSCCL++) off, since they run for some sizes without asking the tuner.
///
/// This is the only such list: [`PreparedGroup::for_world`] sets exactly these variables, and a
/// collective's key names them ([`settings`]). `None` for a group size that the table does
/// not name: RCCL would then choose by itself.
#[must_use]
pub fn rccl_env(
    world: u32,
    table: &BandTable<u32>,
    tuner_path: &str,
) -> Option<[(&'static str, String); 9]> {
    let BandTable {
        bands,
        with: channels,
    } = *table;
    let channels = channels.to_string();
    let fixed = |name, value: &str| (name, value.to_string());
    banded(world, bands).then(|| {
        [
            fixed("CORAL_COLL_BANDS", bands),
            fixed("NCCL_ALGO", &named(bands, ALGORITHM)),
            fixed(IB_DISABLE.0, IB_DISABLE.1),
            fixed("NCCL_MAX_CTAS", &channels),
            fixed("NCCL_MIN_CTAS", &channels),
            fixed("NCCL_PROTO", &named(bands, PROTOCOL)),
            fixed(TUNER_ENV, tuner_path),
            fixed("RCCL_MSCCLPP_ENABLE", "0"),
            fixed("RCCL_MSCCL_ENABLE", "0"),
        ]
    })
}

verus! {

/// The file names of the collective library set, in load order: RCCL, then the tuner plugin that it
/// loads. The set's digest is taken over these names. A test compares them with the binding's own
/// list.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub exec const LIBRARY_SET: [&'static str; 2]
    ensures
        LIBRARY_SET@.len() == 2,
{
    ["librccl.so.1", "coral_tuner.so"]
}

} // verus!
/// **The digest of the collective library set** with these pins: the file-list digest
/// ([`file_list_digest`], one `<name> <sha256>` line per file) of [`LIBRARY_SET`], RCCL's pin
/// first. An open library gives its own (`Collectives::library_set_digest`).
#[must_use]
pub fn library_set_digest(rccl: [u8; 32], tuner: [u8; 32]) -> [u8; 32] {
    file_list_digest([(LIBRARY_SET[0], rccl), (LIBRARY_SET[1], tuner)])
}

/// **The reviewed tuner plugin's pin**: the SHA-256 that the binding's `RcclTuner` names, for a
/// caller that computes the collective library set's digest and does not depend on the binding's
/// crate, such as the table of launch digests.
pub const TUNER_SHA256: [u8; 32] = RcclTuner::SHA256;

/// **The settings of a group of `world` ranks under `table`**, for a caller that has no open
/// library, such as the table of launch digests or a test. An open library has its own
/// (`Collectives::settings`), from the list that it was opened under. `None` for a group size that
/// the table does not name.
#[must_use]
pub fn settings(world: u32, table: &BandTable<u32>) -> Option<CollSettings> {
    let env = rccl_environment(&words(&rccl_env(world, table, "")?)).ok()?;
    Some(CollSettings::of(
        world,
        env.said(TUNER_ENV, &TUNER_SHA256),
        TYPES.to_vec(),
    ))
}

/// Why no group was prepared, or RCCL did not open.
#[derive(Debug)]
pub enum CommRefused {
    /// The pinned ROCm closure of the GPU given is not open.
    NoClosure,
    /// The tuner plugin or RCCL did not open (its bytes are not their pin, or the pinned open
    /// refused).
    Ffi(FfiErr),
    /// No collective tuning is measured for this group size, so RCCL would choose its algorithms by
    /// itself.
    NoTuning {
        /// The size asked for.
        world: u32,
    },
    /// The band table asked for is none of the reviewed ones.
    NoTable {
        /// The table asked for.
        bands: String,
    },
    /// The process already loaded RCCL (the driver's `rccl::loaded`). There is one for each
    /// process, since the variables that RCCL reads belong to the process.
    AlreadyOpen,
}

/// **A group's plugin and its variables**: the table is the reviewed one of the text `bands`
/// ([`measured`]), `open` opens the plugin and says its path, and the variables ([`rccl_env`]) are
/// those of the table found. A served group, a pretend one and the early look all come from here.
fn grouped<T>(
    world: u32,
    tuned: &[u32],
    reviewed: &[BandTable<u32>],
    bands: &str,
    open: impl FnOnce() -> Result<(String, T), FfiErr>,
) -> Result<(T, Variables), CommRefused> {
    let table = measured(world, tuned, reviewed, bands).map_err(|why| match why {
        Unmeasured::NoTable => CommRefused::NoTable {
            bands: bands.to_string(),
        },
        Unmeasured::NoTuning => CommRefused::NoTuning { world },
    })?;
    let (path, tuner) = open().map_err(CommRefused::Ffi)?;
    let list = rccl_env(world, &table, &path).ok_or(CommRefused::NoTuning { world })?;
    Ok((tuner, Vec::from(list)))
}

/// **The environment of a group of `world` ranks under the table `bands` before its tuner plugin is
/// loaded**: [`rccl_env`]'s list without the plugin's variable, so a process that has that variable
/// set is refused by its name. It is only for checks before anything is opened, and is never set.
///
/// # Errors
/// A table that is none of `reviewed`; a group size that is not among the sizes `tuned` that the
/// plugin was measured for, or that the table does not name.
pub fn environment_ahead(
    world: u32,
    tuned: &[u32],
    reviewed: &[BandTable<u32>],
    bands: &str,
) -> Result<CollEnv, CommRefused> {
    let ((), mut list) = grouped(world, tuned, reviewed, bands, || Ok((String::new(), ())))?;
    list.retain(|(name, _)| *name != TUNER_ENV);
    rccl_environment(&words(&list)).map_err(CommRefused::Ffi)
}

/// **Checks, before the process opens or reads anything, whether it may be a group of `world` ranks
/// under the table `bands`.** It sets nothing, and nothing rests on it: the checks that decide are
/// those of [`PreparedGroup::for_world`], with the whole list, and of [`open_rccl`] after it.
///
/// # Errors
/// - Those of [`environment_ahead`].
/// - A variable of RCCL's scope that is set, now or when the process began, and is not on the list
///   with that value. The refusal names it.
/// - Any tuner that is set. That includes a path with the file descriptor number that the plugin's
///   sealed copy would get.
pub fn look_first(
    world: u32,
    tuned: &[u32],
    reviewed: &[BandTable<u32>],
    bands: &str,
) -> Result<(), CommRefused> {
    environment_ahead(world, tuned, reviewed, bands)?
        .check_before_set()
        .map_err(CommRefused::Ffi)
}

/// **What RCCL needs before any GPU opens**: the reviewed tuner plugin, loaded from its sealed
/// copy, and the variables that RCCL reads, set ([`rccl_env`]: all constants, except the plugin's
/// sealed path). They are set while the process has one thread, so before ROCm has threads that
/// read the environment. [`open_rccl`] takes this value, so RCCL does not open without it.
pub struct PreparedGroup {
    tuner: Arc<PinnedTuner<RcclTuner>>,
    world: u32,
    list: Variables,
}

impl PreparedGroup {
    /// **Prepares the group of `world` ranks**, one of the sizes `tuned` that the tuner plugin was
    /// measured for, under the band table `bands`, one of `reviewed` (a device's pins hold the
    /// sizes and the reviewed tables, a target's name the one), with the plugin `tuner`, whose
    /// bytes must match the reviewed pin.
    ///
    /// # Errors
    /// - A table that is none of `reviewed`.
    /// - A group size with no measured tuning.
    /// - Bytes that do not match the pin.
    /// - A variable of RCCL's scope that is already set, or was when the process began, and is not
    ///   on the list with that value. It is refused by name, never replaced. So a second group
    ///   beside a living one is refused too, by the name of the plugin's variable: its plugin is
    ///   another open file.
    /// - More than one thread in the process.
    pub fn for_world(
        world: u32,
        tuned: &[u32],
        reviewed: &[BandTable<u32>],
        bands: &str,
        tuner: &[u8],
    ) -> Result<PreparedGroup, CommRefused> {
        let open = || PinnedTuner::open(tuner).map(|t| (t.path().to_owned(), t));
        let (tuner, list) = grouped(world, tuned, reviewed, bands, open)?;
        set_environment(&words(&list)).map_err(CommRefused::Ffi)?;
        Ok(PreparedGroup {
            tuner: Arc::new(tuner),
            world,
            list,
        })
    }
}

/// **Opens RCCL for the process**, for the group that `prepared` is for, from a GPU whose pinned
/// ROCm closure is open. RCCL's bytes `rccl` are checked against its pin `rccl_sha256`, and it
/// opens under the environment that `prepared` set. This function sets no variable itself.
///
/// # Errors
/// A GPU without its closure; a second RCCL in the process; and any refusal of the pinned open,
/// which checks the environment again.
pub fn open_rccl(
    dev: &HipGpu,
    prepared: PreparedGroup,
    rccl: &[u8],
    rccl_sha256: &[u8; 32],
) -> Result<HipCollectives, CommRefused> {
    if dev.libraries_digest().is_none() {
        return Err(CommRefused::NoClosure);
    }
    if loaded() {
        return Err(CommRefused::AlreadyOpen);
    }
    let PreparedGroup { tuner, world, list } = prepared;
    let rccl = require_pinned(rccl, rccl_sha256, &words(&list)).map_err(CommRefused::Ffi)?;
    Ok(HipCollectives::opened_library(
        with_plug_in(rccl, tuner).map_err(CommRefused::Ffi)?,
        world,
        FirstCalls::none(),
    ))
}

/// **Opens a fake RCCL for a test on CPUs.** The list is checked and set as [`PreparedGroup`]'s is,
/// with two exceptions: the process may have more than one thread, as a test's process does, and
/// `tuner_path` stands in for the tuner's sealed file, which nothing loads. Then `rccl` opens a
/// fake RCCL under that list (`rccl::with_entries`).
///
/// No tuner plugin runs, so a join does not check the tuner's count of communicators. The tuner's
/// digest is the reviewed pin, so the library set's digest is the served one when `rccl` gives
/// RCCL's. A process may open a fake RCCL more than once: nothing is loaded, so there is no single
/// load to guard. Only in a build with `--cfg coral_fake_driver`, which no served build sets.
///
/// # Errors
/// A table that is none of `reviewed`, a group size that it does not name, a variable of RCCL's
/// scope that is already set and is not on the list with that value, or `rccl`'s refusal.
#[cfg(coral_fake_driver)]
pub fn open_fake_rccl(
    world: u32,
    reviewed: &[BandTable<u32>],
    bands: &str,
    tuner_path: &str,
    rccl: impl FnOnce(&[(&str, &str)]) -> Result<CollLibrary, FfiErr>,
) -> Result<HipCollectives, CommRefused> {
    let open = || Ok((tuner_path.to_owned(), ()));
    let ((), list) = grouped(world, &[world], reviewed, bands, open)?;
    rccl_environment(&words(&list))
        .and_then(|env| env.check_before_set())
        .map_err(CommRefused::Ffi)?;
    for (name, value) in &list {
        std::env::set_var(name, value);
    }
    let rccl = rccl(&words(&list)).map_err(CommRefused::Ffi)?;
    Ok(HipCollectives::opened_library(
        CollSet::pretended(rccl, TUNER_SHA256, None),
        world,
        FirstCalls::none(),
    ))
}
