//! **What NCCL finds in its surroundings: its variables, its settings files and its plug-ins.**
//! NCCL reads its variables from the process's environment and from two settings files, and loads
//! six libraries by a bare name when the loader finds them. So three things are checked before NCCL
//! loads (assumption `std/drivers/cuda`): a list names each variable that NCCL runs under, with its
//! value ([`nccl_environment`]); no settings file exists (`refuse_settings`); and none of the six
//! libraries is where the system's loader looks ([`LOOKS_FOR`]).
use std::os::unix::fs::MetadataExt;
use std::path::Path;

use coral_driver_ffi::{sealed_ids, CollEnv, CollEnvScope, FfiErr};

/// The variable that turns NCCL's InfiniBand transport off, with the only value that an open
/// accepts. Without it NCCL loads the system's `libibverbs.so.1` and `libmlx5.so.1` with `dlopen`
/// when a communicator is made, and no pin covers them.
pub const IB_DISABLE: (&str, &str) = ("NCCL_IB_DISABLE", "1");

/// **A path at which no settings file exists, given to NCCL as its settings file**: NCCL then does
/// not read `~/.nccl.conf` (seen with NCCL 2.30.7). Nobody can create a file in `/proc`.
pub const NO_CONF: (&str, &str) = ("NCCL_CONF_FILE", "/proc/self/no-nccl-conf");

/// The settings file that NCCL reads in every case.
pub const SYSTEM_CONF: &str = "/etc/nccl.conf";

/// **The plug-ins that NCCL is told not to load.** That the value `none` keeps one out is taken
/// from NCCL's documentation and was not traced, so [`LOOKS_FOR`] is checked too.
pub const NO_PLUGINS: [(&str, &str); 5] = [
    ("NCCL_ENV_PLUGIN", "none"),
    ("NCCL_NET_PLUGIN", "none"),
    ("NCCL_GIN_PLUGIN", "none"),
    ("NCCL_RMA_PLUGIN", "none"),
    ("NCCL_PROFILER_PLUGIN", "none"),
];

/// **The settings that captured collectives rely on**, each with the only value that an open
/// accepts.
///
/// `NCCL_GRAPH_MIXING_SUPPORT=0`: NCCL adds no events of its own to a capture. They are for
/// programs that mix captured and plain calls, which ours does not, and the plan's check refuses
/// such nodes. `NCCL_NET_DISABLE_INTRA=1`: two GPUs of one machine never use NCCL's network
/// transport, which can record an error that nothing here asks for.
pub const CAPTURED: [(&str, &str); 2] = [
    ("NCCL_GRAPH_MIXING_SUPPORT", "0"),
    ("NCCL_NET_DISABLE_INTRA", "1"),
];

/// The variable that names the tuner: the path of a sealed pinned file, or `none`. When it is
/// unset, NCCL loads a `libnccl-tuner.so` if the loader finds one (seen).
pub const TUNER: &str = "NCCL_TUNER_PLUGIN";

/// **The libraries that NCCL was seen to look for by a bare name**, in a file trace of a
/// communicator of one rank with NCCL 2.30.7 (none was there). No pin covers what it would find.
pub const LOOKS_FOR: &[&str] = &[
    "libnccl-env.so",
    "libnccl-net.so",
    "libnccl-rma.so",
    "libnccl-gin.so",
    "libnccl-profiler.so",
    "libnccl-tuner.so",
];

/// **The variables that can change what a collective runs**: NCCL's own names (`NCCL_`) and a tuner
/// plug-in's (`CORAL_COLL_`). The CUDA runtime's variables are refused by the closure that NCCL
/// opens against ([`crate::name_refused`]).
pub const ENV_SCOPE: CollEnvScope = CollEnvScope {
    prefixes: &["NCCL_", "CORAL_COLL_"],
    runtime: &[],
};

/// **The environment that `applied` gives NCCL**: exactly these variables of [`ENV_SCOPE`], with
/// these values.
///
/// # Errors
/// A list without [`IB_DISABLE`], [`NO_CONF`], or a line of [`NO_PLUGINS`] or [`CAPTURED`]: the
/// error names the missing line. A [`TUNER`] that is missing or is neither `none` nor the path of a
/// sealed pinned file. And what [`CollEnv::new`] refuses: a name outside the scope, or one given
/// twice.
pub fn nccl_environment(applied: &[(&str, &str)]) -> Result<CollEnv, FfiErr> {
    let asked = [IB_DISABLE, NO_CONF]
        .into_iter()
        .chain(NO_PLUGINS)
        .chain(CAPTURED);
    if let Some((name, value)) = asked.into_iter().find(|line| !applied.contains(line)) {
        return Err(FfiErr::EnvRefused(format!(
            "{name}={value} is not on NCCL's list, and it opens only with that line"
        )));
    }
    let tuner = applied
        .iter()
        .find(|(name, _)| *name == TUNER)
        .map(|(_, value)| *value);
    let sealed = |path: &str| {
        let file = std::fs::metadata(path).map(|m| (m.dev(), m.ino()));
        file.is_ok_and(|id| sealed_ids().is_ok_and(|all| all.contains(&id)))
    };
    match tuner {
        Some("none") => {}
        Some(path) if sealed(path) => {}
        other => {
            return Err(FfiErr::EnvRefused(format!(
                "{TUNER} is {other:?} on NCCL's list: it opens only with a sealed pinned tuner's path or none"
            )))
        }
    }
    CollEnv::new(ENV_SCOPE, applied)
}

/// **Sets the variables that NCCL reads** to exactly `applied` ([`nccl_environment`]). The process
/// must have one thread, and this must run before a GPU opens (common-ffi's `CollEnv::set_alone`).
pub fn set_environment(applied: &[(&str, &str)]) -> Result<(), FfiErr> {
    nccl_environment(applied)?.set_alone()
}

/// **Refuse this machine while NCCL would read a settings file**: `system` ([`SYSTEM_CONF`]), or
/// one at [`NO_CONF`]'s path. A path that cannot be examined is refused too.
pub(super) fn refuse_settings(system: &str) -> Result<(), FfiErr> {
    let there = |p: &&str| match std::fs::symlink_metadata(Path::new(*p)) {
        Err(e) => !matches!(
            e.kind(),
            std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
        ),
        Ok(_) => true,
    };
    match [system, NO_CONF.1].into_iter().find(there) {
        Some(p) => Err(FfiErr::ClosureOutside(format!(
            "NCCL would read its settings from {p}: take it away first"
        ))),
        None => Ok(()),
    }
}
