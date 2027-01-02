//! **What surrounds the plugin's library when it is opened**: the variables of the process, and its
//! shared objects.
//!
//! The digest names the library's file. It says nothing of a second library that the loader puts
//! before it, nor of a variable that makes the library compute or load otherwise. So the process
//! has to have one thread, and then every variable is taken out of it but those of a short list
//! (`clear_variables`). Nobody has to know which variables the library reads.
use crate::PjrtError;
use coral_driver_ffi::checks::loaded::{first_outside, MayLoad};
use coral_driver_ffi::{
    loaded_ids, process_threads, refuse_override, sealed_ids, FfiErr, FileId, LoadedObject,
    PINNED_FD_DIR, report,
};
use std::ffi::OsStr;

/// The variable by which jax's own Python takes another libtpu. Nothing here reads it, and it is
/// refused, so that nobody believes that it was followed.
const LIBRARY_PATH: &str = "TPU_LIBRARY_PATH";

/// **The variables that stay, with any value, each with its reason.** That none of them changes
/// what the library computes is believed.
pub const KEPT: &[(&str, &str)] = &[
    ("PATH", "where the programs are that this process starts"),
    ("HOME", "the user's folder"),
    ("USER", "the user's name"),
    ("HOSTNAME", "the machine's name"),
    ("TMPDIR", "where temporary files go"),
    ("LANG", "the language of messages"),
    ("LC_ALL", "the same"),
    ("TZ", "the time zone of messages"),
    (
        "RUST_BACKTRACE",
        "whether a panic tells where it came from; Rust's own library reads it",
    ),
    (
        "TPU_WORKER_HOSTNAMES",
        "the names of the hosts, set by the machine's container; TPU_HOST_BOUNDS holds it to one host, so it names this one",
    ),
];

/// **The variables that have to be set, each to this one value, on a host with 8 chips of TPU
/// v5e**: what the container of the machine set on which this was run. One that is absent would
/// leave its answer to somebody else. An opening without any of them did not come back, and its one
/// connection was to the cloud's metadata server. That the want of `TPU_SKIP_MDS_QUERY` was the
/// cause is likely, and was not shown.
pub const HELD_ON_V5E: &[(&str, &str)] = &[
    ("TPU_ACCELERATOR_TYPE", "v5litepod-8"),
    ("TPU_CHIPS_PER_HOST_BOUNDS", "2,4,1"),
    ("TPU_HOST_BOUNDS", "1,1,1"),
    ("TPU_SKIP_MDS_QUERY", "true"),
    ("TPU_TOPOLOGY_ALT", "false"),
    ("TPU_TOPOLOGY_WRAP", "false,false,false"),
    ("TPU_WORKER_ID", "0"),
    (
        "VBAR_CONTROL_SERVICE_URL",
        "unix:///var/run/tpu-plugin/vbar.sock",
    ),
];

/// **The same on a host with 8 chips of TPU v6e**: what its container set. No opening without one
/// of them was tried there.
pub const HELD_ON_V6E: &[(&str, &str)] = &[
    ("TPU_ACCELERATOR_TYPE", "v6e-8"),
    ("TPU_CHIPS_PER_HOST_BOUNDS", "2,4,1"),
    ("TPU_HOST_BOUNDS", "1,1,1"),
    ("TPU_SKIP_MDS_QUERY", "true"),
    ("TPU_TOPOLOGY_ALT", "false"),
    ("TPU_TOPOLOGY_WRAP", "false,false,false"),
    ("TPU_WORKER_ID", "0"),
    (
        "VBAR_CONTROL_SERVICE_URL",
        "unix:///var/run/tpu-plugin/vbar.sock",
    ),
];

/// What has to be set for an opening with the chips of `target`. Refused: a target whose machine
/// nobody has read.
fn held_on(target: &str) -> Result<&'static [(&'static str, &'static str)], PjrtError> {
    match target {
        "tpu:v5e" => Ok(HELD_ON_V5E),
        "tpu:v6e" => Ok(HELD_ON_V6E),
        _ => Err(PjrtError::refused(format!(
            "nobody has read which variables a machine with chips of {target} sets"
        ))),
    }
}

/// The folders of the system's C library, on Debian and on Red Hat.
const SYSTEM_FOLDERS: &[&str] = &[
    "/lib/x86_64-linux-gnu",
    "/usr/lib/x86_64-linux-gnu",
    "/lib64",
    "/usr/lib64",
];

/// **The system's shared objects that may be in the process**, by their names in those folders: the
/// C library's own, and the compiler's run-time part, which this program is linked with.
const SYSTEM_OBJECTS: &[&str] = &[
    "ld-linux-x86-64.so.2",
    "libc.so.6",
    "libm.so.6",
    "libdl.so.2",
    "libpthread.so.0",
    "librt.so.1",
    "libgcc_s.so.1",
];

/// The part of the kernel that every process maps.
const KERNELS: &str = "linux-vdso.so.1";

fn refused(why: FfiErr) -> PjrtError {
    PjrtError::refused(why.to_string())
}

/// How many threads the process has where the library is opened.
pub(crate) const ALONE: usize = 1;

/// Whether the variable stays.
fn stays(name: &OsStr, held: &[(&str, &str)]) -> bool {
    KEPT.iter().chain(held).any(|(kept, _)| name == *kept)
}

/// **Takes every variable out of this process but those of [`KEPT`] and those that the machine with
/// chips of `target` sets.** Asked before anything of the library is mapped. It is for good: the
/// whole program is without them from here on, and so is every program that it starts.
///
/// **Refused, and then nothing was taken out:** a variable that makes the loader take another
/// shared object, which did its work when the process began; one that the machine sets and that is
/// not set, or has another value; and a process with more than `threads` threads. C code on another
/// thread could read a variable while it is taken out. With one thread, only the caller's own could
/// start another.
///
/// The names that it took out go to stderr in one line, without their values, so that somebody
/// whose program misses one can see where it went.
///
/// What the process began with can still be read in `/proc/self/environ`. That the library does not
/// do so is believed.
pub(crate) fn clear_variables(target: &str, threads: usize) -> Result<(), PjrtError> {
    let held = held_on(target)?;
    refuse_override(LIBRARY_PATH).map_err(refused)?;
    for (name, value) in held {
        let why = match std::env::var_os(name) {
            Some(own) if own == *value => continue,
            Some(_) => "set to another value, and the library would follow it",
            None => "not set, and the library would ask elsewhere for what it says",
        };
        return Err(PjrtError::refused(format!(
            "{name} is {why}: set it to {value}"
        )));
    }
    let running = process_threads().map_err(refused)?;
    if running > threads {
        return Err(refused(FfiErr::EnvThreads(running)));
    }
    let gone = || std::env::vars_os().filter(|(name, _)| !stays(name, held));
    // Rust's library stops the process when it is to take out such a name.
    if gone().any(|(name, _)| name.as_encoded_bytes().contains(&b'=')) {
        return Err(PjrtError::refused(
            "a variable's name begins with an equals sign, and cannot be taken out",
        ));
    }
    let names: Vec<_> = gone().map(|(name, _)| name).collect();
    for name in &names {
        std::env::remove_var(name);
    }
    if let Some((name, _)) = gone().next() {
        return Err(PjrtError::refused(format!("{name:?} cannot be taken out")));
    }
    if !names.is_empty() {
        report(format_args!(
            "before the plugin's library: taken out of this process's variables: {names:?}"
        ));
    }
    Ok(())
}

/// The first of `now` that no list names. The program itself has no name there.
fn stranger<'a>(now: &'a [LoadedObject], sealed: &[FileId]) -> Option<&'a str> {
    let mut named = Vec::new();
    for folder in SYSTEM_FOLDERS {
        named.extend(SYSTEM_OBJECTS.iter().map(|o| format!("{folder}/{o}")));
    }
    let system: Vec<&str> = named.iter().map(String::as_str).chain([KERNELS]).collect();
    let may = MayLoad {
        at_open: &[],
        trees: &[],
        sealed,
        fds: PINNED_FD_DIR,
        system: &system,
    };
    first_outside(now, &may).map(|at| now[at].0.as_str())
}

/// **Refuses this process when it has a shared object that no list names**, by its path: anything
/// but a sealed file, which the digested library is, and the system's own. Asked twice: when the
/// client is made, and once the first program is loaded. A library that was loaded and closed again
/// is not seen, nor is code that came into the process in another way.
pub(crate) fn refuse_strangers() -> Result<(), PjrtError> {
    match stranger(&loaded_ids(), &sealed_ids().map_err(refused)?) {
        None => Ok(()),
        Some(path) => Err(PjrtError::refused(format!(
            "{path} is loaded in this process, and it is neither the plugin nor one of the system's own"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_name_that_stays_has_its_reason_and_one_list() {
        for (name, why) in KEPT {
            assert!(!why.is_empty(), "{name}");
            for held in [HELD_ON_V5E, HELD_ON_V6E] {
                assert!(held.iter().all(|(other, _)| other != name), "{name}");
            }
        }
    }

    #[test]
    fn an_object_passes_by_its_list_or_as_a_sealed_file() {
        let sealed = [(1, 2)];
        let object = |path: &str, id| (path.to_string(), Some(id));
        let own = [
            object("", (9, 1)),
            object(KERNELS, (9, 2)),
            object("/lib64/ld-linux-x86-64.so.2", (9, 3)),
            object("/lib/x86_64-linux-gnu/libc.so.6", (9, 4)),
            object("/proc/self/fd/7", (1, 2)),
        ];
        assert_eq!(stranger(&own, &sealed), None);
        for (path, id) in [
            // Another file under a descriptor, the sealed file by another path, and names of the
            // system elsewhere.
            ("/proc/self/fd/8", (1, 3)),
            ("/b/libtpu.so", (1, 2)),
            ("/a/libc.so.6", (9, 4)),
            ("libc.so.6", (9, 4)),
            ("/lib/x86_64-linux-gnu/libc.so.6.evil", (9, 4)),
            ("/lib/x86_64-linux-gnu/libjemalloc.so.2", (9, 5)),
        ] {
            let mut with = own.to_vec();
            with.push(object(path, id));
            assert_eq!(stranger(&with, &sealed), Some(path));
        }
    }
}
