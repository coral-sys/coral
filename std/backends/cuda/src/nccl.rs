//! **NCCL on NVIDIA's GPUs**: the band table that chooses how a group's collectives run, the
//! settings that the group runs under, and the calls that open NCCL under them. The settings are
//! data: one list ([`nccl_env`]) is set for the process, checked by NCCL's binding and named by
//! every launch digest of a collective ([`settings`]). The shared backend asks the open library for
//! them ([`CollSettings`]) and knows no variable by name.
//!
//! A group is prepared before any GPU opens ([`NcclGroup`]), and NCCL opens for a prepared group
//! ([`open_nccl`]). The tuner plug-in (`std/kernels/h100/kernels/nccl/tuner`) reads the band table,
//! and NCCL runs each call with the algorithm and protocol that the table names.
use crate::{CudaCollectives, CudaGpu};
use coral_driver_cuda::nccl::env::{
    set_environment, CAPTURED, ENV_SCOPE, IB_DISABLE, NO_CONF, NO_PLUGINS, TUNER,
};
use coral_driver_cuda::nccl::tuner::{NcclTuner, SumsTuner};
use coral_driver_cuda::nccl::{require_pinned, with_plug_in, PlugIn};
use coral_backend_gpu::backend::comms::bands::{banded, measured, Unmeasured};
use coral_backend_gpu::device::comm::{words, CollSettings, FirstCalls, FirstCallBand, Variables};
use coral_driver_ffi::gpu::CollOp;
#[cfg(coral_fake_driver)]
use coral_driver_ffi::coll_lib::{CollLibrary, CollSet};
use coral_driver_ffi::{file_list_digest, CollEnv, FfiErr, PinnedTuner, ReviewedTuner};
use std::sync::Arc;
use vstd::prelude::*;

#[cfg(test)]
mod tests;

/// NCCL's codes of the element types that its binding takes (`ncclInt32`, `ncclFloat32`,
/// `ncclBfloat16`).
pub use coral_driver_cuda::nccl::TYPES;
const INT32: i32 = 2;
const FLOAT32: i32 = 7;
const BFLOAT16: i32 = 9;
/// The bytes of an element of each of [`TYPES`].
const WIDTHS: [(i32, u64); 3] = [(INT32, 4), (FLOAT32, 4), (BFLOAT16, 2)];

/// The variable that the tuner plug-in reads the band table from.
pub const BANDS_ENV: &str = "CORAL_COLL_BANDS";

/// The plug-ins, in a module of their own: Verus generates an accessor without words for a variant
/// that carries data, and only this module allows it.
mod tuner_file {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// The reviewed plug-ins, by what they do beside reading the band table.
#[derive(Clone, Copy)]
pub enum TunerFile {
    /// Nothing ([`NcclTuner`](super::NcclTuner)).
    Plain,
    /// It computes small sums itself ([`SumsTuner`](super::SumsTuner)).
    Sums {
        /// The fewest and the most bytes of a sum's half by rows, a scatter, that it makes by a
        /// kernel of its own. It takes no other size.
        own_halves: [u64; 2],
    },
}

} // verus!
}
pub use tuner_file::TunerFile;
/// The one type of a band table, here with the plug-in that a group opens with it.
pub use coral_backend_gpu::backend::comms::bands::BandTable;

/// **One entry of a band table, and so one call that must run on a new communicator before a graph
/// is captured on it.** A communicator's first call of a kind voids the capture that it is made in
/// (measured for 6 of 6 kinds). Which calls count as one kind was not measured for each entry, so
/// each entry gets a call of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FirstCall {
    /// `ar`, `ag` or `bc`.
    pub op: &'static str,
    /// The fewest bytes of the call, as NCCL counts them.
    pub from: u64,
    /// The most bytes, or `None` for no bound.
    pub to: Option<u64>,
    /// The algorithm that runs it.
    pub algorithm: &'static str,
    /// Its protocol.
    pub protocol: &'static str,
}

/// **The first calls of a group whose table is `bands`**: one for each entry, in the table's order.
/// They are read from the table, so no second list can disagree with it. `None` for text that is
/// not a band table.
#[must_use]
pub fn first_calls(bands: &'static str) -> Option<Vec<FirstCall>> {
    let line = |text: &'static str| {
        let words: Vec<_> = text.split(':').collect();
        let [op, from, to, algorithm, protocol] = words[..] else {
            return None;
        };
        let to = if to == "max" {
            None
        } else {
            Some(to.parse().ok()?)
        };
        Some(FirstCall {
            op,
            from: from.parse().ok()?,
            to,
            algorithm,
            protocol,
        })
    };
    let (_, lines) = bands.split_once(';')?;
    lines.split(';').map(line).collect()
}

/// **The calls that each new communicator of a group under the table `bands` makes, outside any
/// capture, before a graph is captured on it**: one for each entry of the table ([`first_calls`])
/// and each element type that a target's plans use with the operation, in that order. A sum is of
/// bfloat16. A gather is of bfloat16, and of the int32 indices and float32 weights by which experts
/// are chosen. A broadcast is of int32, from rank 0.
///
/// The shared backend's rule goes by the element type too ([`FirstCallBand::dtype`]). NCCL does
/// not: by its source (2.30.7, `src/enqueue.cc`) it connects once for each algorithm, and by then
/// gathers and broadcasts are counted in bytes. A plug-in that makes the halves of a sum by rows
/// itself has a call for those too, with the bytes that the table says. `None` for text that is not
/// a band table.
fn plain_calls(table: &BandTable<TunerFile>) -> Option<FirstCalls> {
    let mut lines = Vec::new();
    for c in first_calls(table.bands)? {
        let (op, types): (_, &[i32]) = match c.op {
            "ar" => (CollOp::AllReduceSum, &[BFLOAT16]),
            "ag" => (CollOp::AllGather, &[BFLOAT16, INT32, FLOAT32]),
            "bc" => (CollOp::Broadcast { root: 0 }, &[INT32]),
            _ => return None,
        };
        lines.extend(types.iter().map(|&dtype| FirstCallBand {
            op,
            dtype,
            from: c.from,
            to: c.to,
        }));
    }
    // NCCL's own scatter is in no band.
    let own = match table.with {
        TunerFile::Sums {
            own_halves: [from, to],
        } => vec![FirstCallBand {
            op: CollOp::ReduceScatterSum,
            dtype: BFLOAT16,
            from,
            to: Some(to),
        }],
        TunerFile::Plain => vec![],
    };
    Some(FirstCalls {
        lines,
        widths: WIDTHS.to_vec(),
        own,
    })
}

/// **The process environment that NCCL runs under in a group of `world` ranks under the table
/// `bands`**: every variable of its scope (`nccl::env::ENV_SCOPE`) that is set, sorted by name,
/// with its value. NCCL's open refuses any other. The list has the band table, the tuner plug-in
/// that reads it (`tuner_path`, a sealed copy), and the variables that NCCL's binding requires.
/// NCCL chooses the number of channels by itself, as it did when the bands were measured.
///
/// This is the only such list: [`NcclGroup::for_world`] sets exactly these variables, and a
/// collective's key names them ([`settings`]). `None` for a table that names another size.
#[must_use]
pub fn nccl_env(world: u32, bands: &str, tuner_path: &str) -> Option<Variables> {
    if !banded(world, bands) {
        return None;
    }
    let ours = [(BANDS_ENV, bands), (TUNER, tuner_path)];
    let fixed = [IB_DISABLE, NO_CONF].into_iter().chain(NO_PLUGINS);
    let all = fixed.chain(CAPTURED).chain(ours);
    let mut list: Variables = all.map(|(name, value)| (name, value.to_string())).collect();
    list.sort_unstable();
    Some(list)
}

verus! {

/// The file names of the collective library set, in load order: NCCL, then the tuner plug-in that
/// it loads. A test compares them with the binding's own list.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub exec const LIBRARY_SET: [&'static str; 2]
    ensures
        LIBRARY_SET@.len() == 2,
{
    ["libnccl.so.2", "coral_tuner.so"]
}

} // verus!
/// **The digest of the collective library set** with these pins: the file-list digest
/// ([`file_list_digest`]) of [`LIBRARY_SET`], NCCL's pin first. An open library gives its own
/// (`Collectives::library_set_digest`).
#[must_use]
pub fn library_set_digest(nccl: [u8; 32], tuner: [u8; 32]) -> [u8; 32] {
    file_list_digest([(LIBRARY_SET[0], nccl), (LIBRARY_SET[1], tuner)])
}

/// **The pin of a reviewed tuner plug-in**, for a caller that does not depend on the driver's
/// crate.
#[must_use]
pub fn tuner_sha256(file: TunerFile) -> [u8; 32] {
    match file {
        TunerFile::Plain => NcclTuner::SHA256,
        TunerFile::Sums { .. } => SumsTuner::SHA256,
    }
}

/// **The settings of a group of `world` ranks under `table`**, for a caller that has no open
/// library, such as the table of launch digests (`tools/contract-scaffold`) or a test. An open
/// library has its own (`Collectives::settings`), from the list that it was opened under. `None`
/// for a table that names another size.
#[must_use]
pub fn settings(world: u32, table: &BandTable<TunerFile>) -> Option<CollSettings> {
    let env = CollEnv::new(ENV_SCOPE, &words(&nccl_env(world, table.bands, "")?)).ok()?;
    Some(CollSettings::of(
        world,
        env.said(TUNER, &tuner_sha256(table.with)),
        TYPES.to_vec(),
    ))
}

/// Why no group was prepared, or NCCL did not open.
#[derive(Debug)]
pub enum NcclRefused {
    /// The pinned CUDA closure of the GPU given is not open.
    NoClosure,
    /// The tuner plug-in or NCCL did not open (its bytes are not their pin, or the pinned open
    /// refused).
    Ffi(FfiErr),
    /// No band table is measured for this group size, so NCCL would choose its algorithms by
    /// itself.
    NoTuning {
        /// The size asked for.
        world: u32,
    },
    /// The band table asked for is not a reviewed one.
    NoTable {
        /// The table asked for.
        bands: String,
    },
}

/// **A group's table, its plug-in and its variables**: the table is the reviewed one of the text
/// `bands` ([`measured`]), `open` opens the plug-in that this table names and says its path, and
/// the variables ([`nccl_env`]) name the same table. A served group and a pretend one both come
/// from here.
fn grouped<T>(
    world: u32,
    tuned: &[u32],
    reviewed: &[BandTable<TunerFile>],
    bands: &str,
    open: impl FnOnce(TunerFile) -> Result<(String, T), FfiErr>,
) -> Result<(BandTable<TunerFile>, T, Variables), NcclRefused> {
    let table = measured(world, tuned, reviewed, bands).map_err(|why| match why {
        Unmeasured::NoTable => NcclRefused::NoTable {
            bands: bands.to_string(),
        },
        Unmeasured::NoTuning => NcclRefused::NoTuning { world },
    })?;
    let (path, tuner) = open(table.with).map_err(NcclRefused::Ffi)?;
    let list = nccl_env(world, table.bands, &path).ok_or(NcclRefused::NoTuning { world })?;
    Ok((table, tuner, list))
}

/// **What NCCL needs before any GPU opens**: the reviewed tuner plug-in, loaded from its sealed
/// copy, and the variables that NCCL reads, set ([`nccl_env`]: all constants, except the plug-in's
/// sealed path). They are set while the process has one thread, so before CUDA has threads that
/// read the environment. [`open_nccl`] takes this value, so NCCL does not open without it.
pub struct NcclGroup {
    tuner: PlugIn,
    table: BandTable<TunerFile>,
    world: u32,
    list: Variables,
}

impl NcclGroup {
    /// **Prepares the group of `world` ranks**, one of the sizes `tuned`, under the band table
    /// `bands`, one of `reviewed` (a device's pins hold the sizes and the reviewed tables, a
    /// target's name the one), with the plug-in `tuner`, whose bytes must match the reviewed pin of
    /// that table's plug-in ([`tuner_sha256`]).
    ///
    /// # Errors
    /// - A table that is none of `reviewed`.
    /// - A size that is not among `tuned` or that the table does not name.
    /// - Bytes that do not match the pin.
    /// - A variable of NCCL's scope that is already set, or was when the process began, and is not
    ///   on the list with that value. It is refused by name, never replaced. So a second group
    ///   beside a living one is refused too, by the name of the plug-in's variable: its plug-in is
    ///   another open file.
    /// - More than one thread in the process.
    pub fn for_world(
        world: u32,
        tuned: &[u32],
        reviewed: &[BandTable<TunerFile>],
        bands: &str,
        tuner: &[u8],
    ) -> Result<NcclGroup, NcclRefused> {
        let (table, tuner, list) =
            grouped(world, tuned, reviewed, bands, |file| match file {
                TunerFile::Sums { .. } => PinnedTuner::open(tuner)
                    .map(|t| (t.path().to_owned(), PlugIn::Sums(Arc::new(t)))),
                TunerFile::Plain => PinnedTuner::open(tuner)
                    .map(|t| (t.path().to_owned(), PlugIn::Plain(Arc::new(t)))),
            })?;
        set_environment(&words(&list)).map_err(NcclRefused::Ffi)?;
        Ok(NcclGroup {
            tuner,
            table,
            world,
            list,
        })
    }
}

/// **Opens NCCL for the process**, for the group that `prepared` is for, from a GPU whose pinned
/// CUDA closure is open. NCCL's bytes `nccl` are checked against its pin `nccl_sha256`, and it
/// opens under the environment that `prepared` set. This function sets no variable itself.
///
/// # Errors
/// A GPU without its closure, and any refusal of the pinned open, which checks the environment
/// again and refuses a second NCCL in the process.
pub fn open_nccl(
    dev: &CudaGpu,
    prepared: NcclGroup,
    nccl: &[u8],
    nccl_sha256: &[u8; 32],
) -> Result<CudaCollectives, NcclRefused> {
    if dev.libraries_digest().is_none() {
        return Err(NcclRefused::NoClosure);
    }
    let NcclGroup {
        tuner,
        table,
        world,
        list,
    } = prepared;
    let first = plain_calls(&table).ok_or(NcclRefused::NoTuning { world })?;
    let nccl = require_pinned(nccl, nccl_sha256, &words(&list)).map_err(NcclRefused::Ffi)?;
    Ok(CudaCollectives::opened_library(
        with_plug_in(nccl, tuner).map_err(NcclRefused::Ffi)?,
        world,
        first,
    ))
}

/// **Opens a fake NCCL for a test on CPUs.** The list is checked and set as [`NcclGroup`]'s is,
/// with two exceptions: the process may have more than one thread, as a test's process does, and
/// `tuner_path` stands in for the tuner's sealed file, which nothing loads. Then `nccl` opens a
/// fake NCCL under that list.
///
/// No plug-in runs. `counts` is the count of communicators that one would report, which each join
/// checks; with `None` no join checks it. The tuner's digest is the reviewed pin, so the library
/// set's digest is the served one when `nccl` gives NCCL's. Only in a build with
/// `--cfg coral_fake_driver`, which no served build sets.
///
/// # Errors
/// A table that is none of `reviewed` or that names another size, a variable of NCCL's scope that
/// is already set and is not on the list with that value, or `nccl`'s refusal.
#[cfg(coral_fake_driver)]
pub fn open_fake_nccl(
    world: u32,
    reviewed: &[BandTable<TunerFile>],
    bands: &str,
    tuner_path: &str,
    counts: Option<u64>,
    nccl: impl FnOnce(&[(&str, &str)]) -> Result<CollLibrary, FfiErr>,
) -> Result<CudaCollectives, NcclRefused> {
    let open = |_| Ok((tuner_path.to_owned(), ()));
    let (table, (), list) = grouped(world, &[world], reviewed, bands, open)?;
    let first = plain_calls(&table).ok_or(NcclRefused::NoTuning { world })?;
    let pin = tuner_sha256(table.with);
    let env = CollEnv::new(ENV_SCOPE, &words(&list)).map_err(NcclRefused::Ffi)?;
    env.check_before_set().map_err(NcclRefused::Ffi)?;
    for (name, value) in &list {
        std::env::set_var(name, value);
    }
    let nccl = nccl(&words(&list)).map_err(NcclRefused::Ffi)?;
    Ok(CudaCollectives::opened_library(
        CollSet::pretended(nccl, pin, counts),
        world,
        first,
    ))
}
