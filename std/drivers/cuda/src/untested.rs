//! **A driver build that is not on the caller's list**, for a caller that asks for one by name
//! ([`crate::CudaClosure::require_with_untested_driver`]). Coral was not tested on it, and nothing
//! is claimed of it (assumption `std/drivers/cuda`, cuda-closure). [`UnlistedBuild`] says which
//! build it is, by the SHA-256 of each of its files. A build whose version is on the list is never
//! taken here: it is held to the list as without the word.
//!
//! What must hold of the build: its version can be read and is not below the least that the vendor
//! promises for our programs; every file that a listed build has is there and is of that version;
//! and its `libcuda` names those files, and no other library of the driver but the ones of
//! [`NOT_LOADED`] and [`NAMED_LATER`]. The files are then loaded as those of a listed build are, by
//! [`crate::driver`].
//!
//! A library that this `libcuda` loads all the same, under a name that its bytes do not hold whole
//! or that is in one of those lists, is refused by the look at what the process has loaded
//! ([`crate::CudaClosure::check_later_loads`]). By then its code has run.
use std::collections::BTreeSet;
use std::path::Path;

use coral_driver_ffi::{FfiErr, FileId};

use crate::driver::{
    candidates, digest, find, folder_of, hex, not_found, refused, running_version, with_others,
    DriverBuild, Found, Seen, LIBCUDA,
};

/// The driver's file that has its version neither in its name nor in its bytes. It is the same file
/// in all nine packages that were read, from 580.65.06 to 620.70.10.
pub const SAYS_NO_VERSION: &str = "libnvidia-nvvm70.so.4";

/// The driver's libraries that the tested build's `libcuda` names though the opening does not load
/// them, each without its `.so`. A trace of a GPU's start showed no load of them.
pub const NOT_LOADED: [&str; 3] = [
    "libnvidia-nvvm",
    "libnvidia-pkcs11",
    "libnvidia-pkcs11-openssl3",
];

/// **The libraries that a later build's `libcuda` may name beside them**, each without its `.so`
/// and with the reason. The operator is told which one it is ([`UnlistedBuild::unchecked`]). A name
/// that is in neither list and is no file of a listed build is refused before anything loads.
pub const NAMED_LATER: &[(&str, &str)] = &[(
    "libnvidia-tileiras",
    "the packages of 590, 595 and 620 that were read name it. Judged by its name and not run: the \
     compiler for CUDA's tile kernels, of which Coral has none",
)];

/// **The build that was opened though it is not on the list.** Only this module makes one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnlistedBuild {
    version: String,
    files: Vec<(String, [u8; 32])>,
    unchecked: Vec<String>,
}

impl UnlistedBuild {
    /// Its version, as the kernel module says it.
    pub fn version(&self) -> &str {
        &self.version
    }

    /// The path and the SHA-256 of each of its files, `libcuda.so.1` first.
    pub fn files(&self) -> &[(String, [u8; 32])] {
        &self.files
    }

    /// The names of [`NAMED_LATER`] that its `libcuda` holds: libraries that no tested build names
    /// and that nobody checks.
    pub fn unchecked(&self) -> &[String] {
        &self.unchecked
    }
}

/// **The version of the running driver if no build of `builds` has it**, `None` if one has. It
/// loads nothing. Refused: no version can be read, and one below `least`, the first number of the
/// oldest version that is allowed.
pub fn unlisted_version(builds: &[DriverBuild], least: u32) -> Result<Option<String>, FfiErr> {
    unlisted_under(builds, least, "")
}

/// [`unlisted_version`] on a machine whose system files lie under `root`.
pub(crate) fn unlisted_under(
    builds: &[DriverBuild],
    least: u32,
    root: &str,
) -> Result<Option<String>, FfiErr> {
    let version = running_version(root)?;
    if builds.iter().any(|b| b.version == version) {
        return Ok(None);
    }
    let first = version.split('.').next().unwrap_or_default();
    match first.parse::<u32>() {
        Ok(n) if n >= least => Ok(Some(version)),
        Ok(_) => Err(refused(format!(
            "driver {version} is below {least}, the least that NVIDIA supports for these programs"
        ))),
        Err(e) => Err(refused(format!(
            "driver {version}: its first number cannot be read: {e}"
        ))),
    }
}

/// **Finds this machine's driver and loads nothing.** A version of `builds` is held to its line by
/// [`find`], as for a caller that allows no other. A build of another version is read and named
/// ([`UnlistedBuild`]).
pub(crate) fn find_with_untested(
    builds: &[DriverBuild],
    least: u32,
    root: &str,
) -> Result<(Found, Option<UnlistedBuild>), FfiErr> {
    match unlisted_under(builds, least, root)? {
        None => Ok((find(builds, root)?, None)),
        Some(version) => read_untested(builds, version, root).map(|(f, u)| (f, Some(u))),
    }
}

/// The name of the file that `path` leads to.
fn file_name_behind(path: &str) -> Result<String, FfiErr> {
    let real = std::fs::canonicalize(path).map_err(FfiErr::Io)?;
    let name = real.file_name().unwrap_or_default();
    Ok(name.to_string_lossy().into_owned())
}

/// The name that the driver's package of `version` gives the file that is asked for as `name`:
/// `libcuda.so.595.45.04` for `libcuda.so.1`.
fn release_name(name: &str, version: &str) -> String {
    let stem = String::from_utf8_lossy(stem(name.as_bytes()));
    format!("{stem}.so.{version}")
}

/// The unlisted build `version`: its `libcuda.so.1`, and beside it the files that the last line of
/// `builds` names, under that line's names with this version in the place of its own.
fn read_untested(
    builds: &[DriverBuild],
    version: String,
    root: &str,
) -> Result<(Found, UnlistedBuild), FfiErr> {
    let known = builds
        .last()
        .ok_or_else(|| refused("the list of driver builds is empty".into()))?;
    let (libcuda, code) = libcuda_of(&version, root)?;
    let folder = folder_of(&libcuda.path);
    let mut named = named_by(&code);
    let mut files = vec![(libcuda.path.clone(), digest(&code))];
    let mut beside = |list: &[(&'static str, [u8; 32])], libcuda_asks: bool| {
        list.iter()
            .map(|(listed, _)| {
                let name = listed.replace(known.version, &version);
                if libcuda_asks && !named.remove(name.as_bytes()) {
                    return Err(refused(format!(
                        "driver {version}: {} does not name {name}, as that of a tested build does",
                        libcuda.path
                    )));
                }
                let path = format!("{folder}{name}");
                let got = companion(builds, listed, &version, &path)?;
                files.push((path, got));
                Ok((&*name.leak(), got))
            })
            .collect::<Result<Vec<_>, FfiErr>>()
    };
    let (others, for_nccl) = (beside(known.others, true)?, beside(known.for_nccl, false)?);
    let mut unchecked = Vec::new();
    for name in named {
        let (stem, name) = (stem(name), String::from_utf8_lossy(name));
        if NAMED_LATER.iter().any(|(n, _)| n.as_bytes() == stem) {
            unchecked.push(name.into_owned());
        } else if !NOT_LOADED.iter().any(|n| n.as_bytes() == stem) {
            return Err(refused(format!(
                "driver {version}: {} names {name}, a library of the driver that no tested build has",
                files[0].0
            )));
        }
    }
    // The loader takes the build as it takes one of the list, so each file is read once more and
    // has to have the SHA-256 that is told here. A process opens one driver, so the few bytes that
    // are never given back are taken once.
    let build = DriverBuild {
        version: version.clone().leak(),
        sha256: files[0].1,
        others: others.leak(),
        for_nccl: for_nccl.leak(),
    };
    Ok((
        with_others(&build, libcuda, &code)?,
        UnlistedBuild {
            version,
            files,
            unchecked,
        },
    ))
}

/// The first `libcuda.so.1` of the machine that is of `version`, and its bytes.
fn libcuda_of(version: &str, root: &str) -> Result<(Seen, Vec<u8>), FfiErr> {
    let want = release_name(LIBCUDA, version);
    let mut met: Vec<(FileId, String)> = Vec::new();
    for (path, id) in candidates(root) {
        if met.iter().any(|(m, _)| *m == id) {
            continue;
        }
        let real = file_name_behind(&path)?;
        if real == want {
            return Seen::read(&path);
        }
        met.push((id, format!("{path} is {real}")));
    }
    let met: Vec<String> = met.into_iter().map(|(_, m)| m).collect();
    Err(if met.is_empty() {
        not_found(version)
    } else {
        refused(format!(
            "driver {version}: no {LIBCUDA} here is of that version: {}",
            met.join(", ")
        ))
    })
}

/// The names of the driver's libraries that `code` holds: each text that begins with `libnvidia-`,
/// up to its zero byte.
fn named_by(code: &[u8]) -> BTreeSet<&[u8]> {
    const BEGINS: &[u8] = b"libnvidia-";
    let at = code.windows(BEGINS.len()).enumerate();
    at.filter(|(_, w)| *w == BEGINS)
        .filter_map(|(i, _)| code[i..].split(|b| *b == 0).next())
        .collect()
}

/// A library's name without its `.so` and what follows.
fn stem(name: &[u8]) -> &[u8] {
    let end = name.windows(3).position(|w| w == b".so");
    &name[..end.unwrap_or(name.len())]
}

/// **The SHA-256 of the file at `path`, which a listed build has under the name `listed`.** It must
/// be of the driver's `version`: the path leads to a file that has the version in its name. The one
/// file that says no version ([`SAYS_NO_VERSION`]) must have the bytes of that file in a build of
/// the list instead.
fn companion(
    builds: &[DriverBuild],
    listed: &str,
    version: &str,
    path: &str,
) -> Result<[u8; 32], FfiErr> {
    let at = |e: &dyn std::fmt::Display| refused(format!("driver {version}: {path}: {e}"));
    let got = digest(&std::fs::read(path).map_err(|e| at(&e))?);
    if listed == SAYS_NO_VERSION {
        let mut files = builds.iter().flat_map(|b| b.others);
        return if files.any(|file| *file == (SAYS_NO_VERSION, got)) {
            Ok(got)
        } else {
            Err(refused(format!(
                "driver {version}: {path} says no version, and is not the file of a tested build: its SHA-256 is {}",
                hex(&got)
            )))
        };
    }
    let real = file_name_behind(path).map_err(|e| at(&e))?;
    let asked = Path::new(path).file_name().unwrap_or_default();
    if real == release_name(&asked.to_string_lossy(), version) {
        Ok(got)
    } else {
        Err(refused(format!(
            "driver {version}: {path} is {real}, which is not of that version"
        )))
    }
}
