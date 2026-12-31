//! **Small C libraries that stand in for a vendor's, for a device initialization from pinned
//! bytes**: the HIP runtime, hipBLASLt and RCCL, or the CUDA runtime, NVIDIA's driver, cuBLASLt and
//! NCCL, with their entry points, each opened as the real one is. Told to by a variable, one loads
//! another library while it starts, as ROCm does with a library that a system folder holds. They
//! show nothing about ROCm or CUDA.
use std::path::Path;
use std::process::Command;

/// The variables whose value is the library to load: at a GPU's start, at a kernel's load, at
/// hipBLASLt's own load, and at a join.
pub const AT_START: &str = "CORAL_TEST_LOADS_AT_START";
/// See [`AT_START`].
pub const AT_KERNEL: &str = "CORAL_TEST_LOADS_AT_KERNEL";
/// See [`AT_START`].
pub const AT_BLASLT: &str = "CORAL_TEST_LOADS_AT_BLASLT";
/// See [`AT_START`]: at the collective library's own load.
pub const AT_COLLECTIVES: &str = "CORAL_TEST_LOADS_AT_COLLECTIVES";
/// See [`AT_START`].
pub const AT_JOIN: &str = "CORAL_TEST_LOADS_AT_JOIN";

/// The variable whose value is a name that RCCL's stand-in puts into the environment at a join, as
/// RCCL does with what its settings file says.
pub const JOIN_SETS: &str = "CORAL_TEST_JOIN_SETS";

/// The system's C and C++ runtime, which ROCm's files need too: what a trace of the server shows
/// from outside the pins.
pub const SYSTEM: [&str; 7] = [
    "libc.so.6",
    "libdl.so.2",
    "libpthread.so.0",
    "librt.so.1",
    "libm.so.6",
    "libgcc_s.so.1",
    "libstdc++.so.6",
];

/// hipBLASLt's nine entry points that the binding resolves, the C++ one by its mangled name.
pub const BLASLT_ENTRIES: [&str; 9] = [
    "hipblasLtCreate",
    "hipblasLtDestroy",
    "hipblasLtMatmul",
    "hipblasLtMatmulDescCreate",
    "hipblasLtMatmulDescSetAttribute",
    "hipblasLtMatrixLayoutCreate",
    "hipblasLtMatmulDescDestroy",
    "hipblasLtMatrixLayoutDestroy",
    "_ZN13hipblaslt_ext21matmulIsAlgoSupportedEPvP27hipblasLtMatmulDescOpaque_tPKvP29hipblasLtMatrixLayoutOpaque_tS6_S4_S6_S6_R22_hipblasLtMatmulAlgo_tRm",
];

/// What every one of them starts with: `loads(variable)` is 0 unless the library it names did not
/// load.
const LOADS: &str = r#"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
static int loads(const char *variable) {
  const char *other = getenv(variable);
  return other && !dlopen(other, RTLD_NOW);
}
"#;

/// The runtime's entry points that a device initialization or a kernel's load reads an answer from.
const RUNTIME: &str = r#"
int getpid(void);
int hipDeviceGetPCIBusId(char *id, int len, int d) { return snprintf(id, len, "%04x:%02x:00.0", getpid() & 0xffff, 0xe0 + d) < 0; }
static int current;
int hipSetDevice(int d) { current = d; return 0; }
int hipGetDevice(int *d) { *d = current; return 0; }
int hipDeviceGetAttribute(int *v, int code, int d) { *v = 1; return 0; }
int hipGetDevicePropertiesR0600(char *p, int d) { snprintf(p + 1160, 256, "gfx90a:sramecc+:xnack-"); return 0; }
int hipStreamCreateWithFlags(void **s, unsigned flags) {
  static int streams[64], n;
  *s = &streams[n++ % 64];
  return loads("CORAL_TEST_LOADS_AT_START");
}
int hipModuleLoadData(void **m, const void *code) {
  static int module;
  *m = &module;
  return loads("CORAL_TEST_LOADS_AT_KERNEL");
}
int hipModuleGetFunction(void **f, void *m, const char *name) { static int function; *f = &function; return 0; }
"#;

const BLASLT: &str = r#"
__attribute__((constructor)) static void start(void) { loads("CORAL_TEST_LOADS_AT_BLASLT"); }
int hipblasLtCreate(void **h) { static int handle; *h = &handle; return 0; }
"#;

const RCCL: &str = r#"
__attribute__((constructor)) static void start(void) { loads("CORAL_TEST_LOADS_AT_COLLECTIVES"); }
typedef struct { char bytes[128]; } Id;
int ncclCommInitRank(void **comm, int ranks, Id id, int rank) {
  static int comms[8];
  const char *name = getenv("CORAL_TEST_JOIN_SETS");
  if (name) setenv(name, "1", 1);
  *comm = &comms[rank];
  return loads("CORAL_TEST_LOADS_AT_JOIN");
}
"#;

/// The entry points of a collective library, the same for both vendors. `tests/coll_symbols.rs`
/// holds them to the names that the binding asks for.
pub const COLLECTIVES: [&str; 11] = [
    "ncclAllGather",
    "ncclAllReduce",
    "ncclBroadcast",
    "ncclCommAbort",
    "ncclCommInitRank",
    "ncclGetUniqueId",
    "ncclGroupEnd",
    "ncclGroupStart",
    "ncclRecv",
    "ncclReduceScatter",
    "ncclSend",
];

/// The library `soname` in `dir`, of the C code `code`, with every other of `names` as a function
/// that returns 0.
fn build(dir: &Path, soname: &str, code: &str, names: &[String]) -> Result<Vec<u8>, String> {
    let rest = names
        .iter()
        .filter(|n| !code.contains(&format!("int {n}(")));
    let rest: String = rest
        .map(|n| format!("int {n}(void) {{ return 0; }}\n"))
        .collect();
    let (src, so) = (dir.join(format!("{soname}.c")), dir.join(soname));
    std::fs::write(&src, [LOADS, code, &rest].concat())
        .map_err(|e| format!("{}: {e}", src.display()))?;
    let _child = crate::stub_library::starts_a_child();
    let out = Command::new("cc")
        .args([
            "-shared",
            "-fPIC",
            "-w",
            &format!("-Wl,-soname,{soname}"),
            "-o",
        ])
        .args([&so, &src])
        .arg("-Wl,--no-as-needed")
        .args(SYSTEM.map(|s| format!("-l:{s}")))
        .output()
        .map_err(|e| format!("cc: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "cc failed for {soname}: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    std::fs::read(&so).map_err(|e| format!("{}: {e}", so.display()))
}

/// **Builds the libraries in `dir`**: `libamdhip64.so.7`, `libhipblaslt.so.1` and `librccl.so.1`
/// with their entry points (`names`: the runtime's that the binding resolves), and `liboutside.so`,
/// the library from outside.
///
/// # Errors
/// What the C compiler or the file system says.
pub fn stand_ins(dir: &Path, names: Vec<String>) -> Result<(), String> {
    build(dir, "libamdhip64.so.7", RUNTIME, &names)?;
    build(
        dir,
        "libhipblaslt.so.1",
        BLASLT,
        &BLASLT_ENTRIES.map(str::to_string),
    )?;
    build(dir, "librccl.so.1", RCCL, &COLLECTIVES.map(str::to_string))?;
    build(dir, "liboutside.so", "int outside(void) { return 0; }", &[]).map(drop)
}

/// The variable whose value is the library that the NVIDIA driver's stand-in loads while it is
/// itself loaded.
pub const AT_DRIVER: &str = "CORAL_TEST_LOADS_AT_DRIVER";
/// The variable whose value is the library that cuBLASLt's stand-in loads when a second handle is
/// made.
pub const AT_SECOND_HANDLE: &str = "CORAL_TEST_LOADS_AT_SECOND_HANDLE";
/// The variable whose value is a file that the driver's stand-in makes as soon as any of its code
/// runs.
pub const DRIVER_RAN: &str = "CORAL_TEST_DRIVER_RAN";
/// The driver's other file, which the CUDA runtime's stand-in loads by this name when a GPU opens.
pub const DRIVER_OTHER: &str = "libnvidia-other.so.1";
/// The driver's file that only NCCL asks for, as the real one asks for NVML.
pub const DRIVER_FOR_NCCL: &str = "libnvidia-for-nccl.so.1";
/// The driver's file that says its version nowhere, by the real one's name.
pub const DRIVER_UNVERSIONED: &str = "libnvidia-nvvm70.so.4";
/// The name that the driver's stand-in gives a GPU.
pub const GPU_NAME: &str = "Stand-in GPU";

/// The CUDA runtime's entry points that a device initialization reads an answer from. It asks the
/// loader for the driver by its name, as the real one does. Its GPUs are other ones in each
/// process, so that two tests at a time claim none twice.
const CUDA_RUNTIME: &str = r#"
int getpid(void);
int cudaDeviceGetPCIBusId(char *id, int len, int d) { return snprintf(id, len, "%04x:%02x:00.0", getpid() & 0xffff, 0xd0 + d) < 0; }
static int current;
int cudaSetDevice(int d) { current = d; return dlopen("libcuda.so.1", RTLD_NOW) ? 0 : 999; }
int cudaGetDevice(int *d) { *d = current; return 0; }
int cudaDeviceGetAttribute(int *v, int code, int d) { *v = code == 75 ? 9 : code != 76; return 0; }
int cudaStreamCreateWithFlags(void **s, unsigned flags) {
  static int streams[64], n;
  *s = &streams[n++ % 64];
  return !dlopen("libnvidia-other.so.1", RTLD_NOW) || loads("CORAL_TEST_LOADS_AT_START");
}
"#;

const DRIVER: &str = r#"
const char asks_for[] = "libnvidia-other.so.1";
__attribute__((constructor)) static void start(void) {
  const char *ran = getenv("CORAL_TEST_DRIVER_RAN");
  if (ran) fclose(fopen(ran, "w"));
  loads("CORAL_TEST_LOADS_AT_DRIVER");
}
int cuDeviceGet(int *gpu, int d) { *gpu = d; return 0; }
int cuModuleLoadData(void **m, const void *code) {
  static int module;
  *m = &module;
  return loads("CORAL_TEST_LOADS_AT_KERNEL");
}
int cuModuleGetFunction(void **f, void *m, const char *name) { static int function; *f = &function; return 0; }
int cuFuncGetParamInfo(void *f, size_t i, size_t *offset, size_t *size) { *offset = 0; *size = 8; return i != 0; }
int cuDeviceGetName(char *name, int len, int gpu) { return snprintf(name, len, "Stand-in GPU") < 0; }
"#;

const CUBLASLT: &str = r#"
__attribute__((constructor)) static void start(void) { loads("CORAL_TEST_LOADS_AT_BLASLT"); }
int cublasLtCreate(void **h) {
  static int handles[8], n;
  *h = &handles[n % 8];
  return n++ && loads("CORAL_TEST_LOADS_AT_SECOND_HANDLE");
}
"#;

/// **Builds the libraries of CUDA in `dir`**: `libcudart.so.13`, the driver's `libcuda.so.1`,
/// [`DRIVER_OTHER`], [`DRIVER_UNVERSIONED`] and [`DRIVER_FOR_NCCL`], and `libcublasLt.so.13` and
/// `libnccl.so.2` with their entry points (`names`: all that the binding resolves but NCCL's), and
/// `liboutside.so`, the library from outside.
///
/// # Errors
/// What the C compiler or the file system says.
pub fn fake_cuda_libraries(dir: &Path, names: Vec<String>) -> Result<(), String> {
    let (cuda, rest): (Vec<_>, Vec<_>) = names.into_iter().partition(|n| n.starts_with("cuda"));
    let (blaslt, driver): (Vec<_>, Vec<_>) =
        rest.into_iter().partition(|n| n.starts_with("cublasLt"));
    build(dir, "libcudart.so.13", CUDA_RUNTIME, &cuda)?;
    build(dir, "libcuda.so.1", DRIVER, &driver)?;
    build(dir, DRIVER_OTHER, "int other(void) { return 0; }", &[])?;
    build(
        dir,
        DRIVER_UNVERSIONED,
        "int unversioned(void) { return 0; }",
        &[],
    )?;
    build(
        dir,
        DRIVER_FOR_NCCL,
        "int for_nccl(void) { return 0; }",
        &[],
    )?;
    build(dir, "libcublasLt.so.13", CUBLASLT, &blaslt)?;
    build(dir, "libnccl.so.2", RCCL, &COLLECTIVES.map(str::to_string))?;
    build(dir, "liboutside.so", "int outside(void) { return 0; }", &[]).map(drop)
}

/// Links a library at `out` whose own name is `soname` and that needs the stand-ins'
/// `liboutside.so`.
///
/// # Errors
/// What the C compiler says.
pub fn needs_outside(libs: &Path, soname: &str, out: &Path) -> Result<(), String> {
    let made = Command::new("cc")
        .args([
            "-shared",
            &format!("-Wl,-soname,{soname}"),
            "-Wl,--no-as-needed",
            "-l:liboutside.so",
            "-L",
        ])
        .args([libs, Path::new("-o"), out])
        .output()
        .map_err(|e| format!("cc: {e}"))?;
    if made.status.success() {
        return Ok(());
    }
    Err(String::from_utf8_lossy(&made.stderr).into_owned())
}
