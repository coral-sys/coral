//! **What surrounds the plugin's library when it is opened**, asked as the GPUs' openings ask it:
//! the variables of the loader, the variables that the library reads, and the shared objects of the
//! process.
//!
//! The digest names the library's file. It says nothing of a second library that the loader puts
//! before it, nor of a variable that makes the library compute or load otherwise.
use crate::PjrtError;
use coral_driver_ffi::checks::loaded::{first_outside, MayLoad};
use coral_driver_ffi::{
    loaded_ids, refuse_override, sealed_ids, FfiErr, FileId, LoadedObject, OpeningEnv,
    PINNED_FD_DIR,
};

/// The variable by which jax's own Python takes another libtpu. Nothing here reads it, and it is
/// refused, so that nobody believes that it was followed.
const LIBRARY_PATH: &str = "TPU_LIBRARY_PATH";

/// **The beginnings of the variable names that change how libtpu works.** They cover every name
/// that libtpu 0.0.55 asked the environment for in a trace of one start on the chips, except those
/// of [`NOT_WATCHED`], and names of the same kind found in its bytes: its own options, those of its
/// compiler, of its allocator and of its connections, and what it reads of the machine. Some take a
/// file or a component of the caller's choice (`HWLOC_XMLFILE`, `TPU_LOAD_LIBRARY`). Matching by
/// the beginning also refuses names that the trace did not show. A whole name counts as a
/// beginning.
pub const REFUSED_PREFIXES: &[&str] = &[
    "TPU_",
    "LIBTPU_",
    "XLA_",
    "PJRT_",
    "TF_",
    "TFXLA_",
    "MLIR_",
    "LLVM_",
    "MEGASCALE_",
    "SKIP_MEGASCALE_PJRT_CLIENT",
    "CLOUD_TPU_",
    "VBAR_",
    "GOOGLE_",
    "GCS_",
    "GRPC_",
    "TLS_",
    "OPENSSL_",
    "TCMALLOC_",
    "CPUPROFILE",
    "HWLOC_",
    "PERCPU_VCPU_MODE",
    "VCCX_NUM_CPUS",
    "WORKLOAD_NIC_PREFERRED_NUMA",
    "ALLOW_MULTIPLE_LIBTPU_LOAD",
    "DISABLE_HOST_SEND_RECV_REGISTRATION",
    "DISABLE_XLA_JIT_EXEC_MAPPING",
    "ENABLE_ICI_RESILIENCY",
    "ENABLE_RSEQ_IN_CORP",
    "ENABLE_RUNTIME_UPTIME_TELEMETRY",
    "ENABLE_TFRT_TPU_RUNTIME",
    "ENABLE_TPUNETD_CLIENT",
    "TURN_OFF_LR_LOOP_ENTRY_BRANCH_OPT",
    "AUTOLOWAT",
    "RX_ZCOPY",
    "BABYSITTER_",
    "BARE_METAL_MODE",
    "BORG",
    "XBORG_",
    "NETMON_",
    "PRODKERNEL_",
    "PROTOC_CODEGEN_TRACE",
    "RPC_PROXY_",
    "RUNNING_UNDER_GMIGRATE",
    "RUN_WITH_XOS",
    "SANDBOX1_",
    "SANDBOX2_",
    "SDE_COMMAND_LINE",
    "SECURITY_DISABLE_SANDBOX_DETECTION",
    "SIMULATE_NO_IPV4",
    "STREAMZ_",
    "TEST_",
    "UNITTEST_ON_",
    "3911d45fcc5_LOCALITY",
];

/// **The names with such a beginning that may hold any value, each with its reason.**
pub const ALLOWED: &[(&str, &str)] = &[
    (
        "TPU_NAME",
        "a label that the machine's container sets; no string of the library",
    ),
    ("TPU_TOPOLOGY", "as TPU_NAME"),
    (
        "TPU_WORKER_HOSTNAMES",
        "the names of a slice's hosts, set by the machine's container; TPU_HOST_BOUNDS holds it to one host, so it names this one",
    ),
    (
        "GOOGLE_APPLICATION_CREDENTIALS",
        "a key for cloud services, for the programs beside the server; it changes no computation",
    ),
    (
        "GOOGLE_CLOUD_PROJECT",
        "the name of a project of cloud services, for the programs beside the server; no string of the library",
    ),
];

/// **The names with such a beginning that have to be set, to this one value, on a host with 8 chips
/// of TPU v5e**: what the container of the machine set on which this was run. A name that is absent
/// would leave its answer to somebody else. An opening without any of them did not come back, and
/// its one connection was to the cloud's metadata server. That the want of `TPU_SKIP_MDS_QUERY` was
/// the cause is likely, and was not shown.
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

/// **The names that libtpu asked for in that trace and that nothing here looks at**: everyday ones,
/// which a shell or a terminal sets for its own sake. What libtpu does with them is not known here.
pub const NOT_WATCHED: &[&str] = &[
    "FREQUENCY",
    "LOCALTIME",
    "NPROC",
    "PLATFORM_FAMILY",
    "PLATFORM_GENUS",
    "PLATFORM_SPECIES",
    "PLATFORM_SUBSPECIES",
    "TERM_PROGRAM",
    "TZ",
];

/// The variables of the opening. It sets none itself.
fn watched(held: &'static [(&'static str, &'static str)]) -> OpeningEnv {
    OpeningEnv::new(&[REFUSED_PREFIXES], ALLOWED, held)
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

/// **Refuses this process, by the variable's name**, when a variable is set that makes the loader
/// take another shared object (common-ffi's `open_refusal`, with the system's preload list), or one
/// that changes the library, and when one that the machine with chips of `target` sets is not set,
/// or has another value: so the variables of another kind of chip are refused here, by name. Asked
/// before anything of the library runs.
pub(crate) fn refuse_variables(target: &str) -> Result<(), PjrtError> {
    let held = held_on(target)?;
    refuse_override(LIBRARY_PATH).map_err(refused)?;
    watched(held).refuse().map_err(refused)?;
    // One that is set has its value, or it was refused above.
    match held.iter().find(|(name, _)| std::env::var_os(name).is_none()) {
        None => Ok(()),
        Some((name, value)) => Err(PjrtError::refused(format!(
            "{name} is not set, and the library would ask elsewhere for what it says: set it to {value}"
        ))),
    }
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
    fn a_name_is_refused_by_its_beginning() {
        let vars = watched(HELD_ON_V5E);
        for name in [
            "TPU_VISIBLE_CHIPS",
            "LIBTPU_INIT_ARGS",
            "XLA_FLAGS",
            "PJRT_DEVICE",
            "TPU_",
        ] {
            assert!(vars.covers(name), "{name}");
        }
        for name in [
            "PATH",
            "HOME",
            "CORAL_TPU_X",
            "JAX_PLATFORMS",
            "MY_XLA_FLAGS",
        ] {
            assert!(!vars.covers(name), "{name}");
        }
        for (name, why) in ALLOWED {
            assert!(!vars.covers(name) && !why.is_empty(), "{name}");
        }
        for name in NOT_WATCHED {
            assert!(!vars.covers(name), "{name}");
        }
        // Each entry of either list has a watched beginning, or it would allow nothing.
        for (name, _) in ALLOWED.iter().chain(HELD_ON_V5E).chain(HELD_ON_V6E) {
            let begins = REFUSED_PREFIXES.iter().any(|p| name.starts_with(p));
            assert!(begins, "{name}");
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
