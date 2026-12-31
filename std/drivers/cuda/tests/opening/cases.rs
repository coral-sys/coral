//! The cases of tests/opening.rs, compiled in a fake-driver build only: the opening takes a made-up
//! machine there.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use coral_driver_cuda::closure::{name_refused, ALLOWED, NO_COMPILING};
use coral_driver_cuda::driver::{NOT_IN_HOME, NOT_THERE};
use coral_driver_cuda::nccl::env::{
    set_environment, CAPTURED, IB_DISABLE, LOOKS_FOR, NO_CONF, NO_PLUGINS, SYSTEM_CONF, TUNER,
};
use coral_driver_cuda::{
    CublasLt, CudaClosure, DriverBuild, LiveCudaFfi, TensorMapEncoder, CUDART_LIB_ENV, CUDA_LIB_ENV,
};
use coral_driver_ffi::gpu::RankOf;
use coral_driver_ffi::LoadedLibrary;
use coral_ffi_fakes::stand_ins::{
    fake_cuda_libraries, needs_outside, AT_BLASLT, AT_COLLECTIVES, AT_DRIVER, AT_JOIN, AT_START,
    DRIVER_FOR_NCCL, DRIVER_OTHER, DRIVER_RAN, DRIVER_UNVERSIONED, GPU_NAME, JOIN_SETS, SYSTEM,
};
use coral_ffi_fakes::stub_library::bound_symbols;
use coral_tcb::digest::sha256;

use super::NAME;

/// In a child: the machine's folder. Its folder `home` is the user's home.
const ROOT: &str = "CORAL_TEST_CUDA_ROOT";
/// In a child: the library that the test itself loads after a GPU is open.
const BETWEEN: &str = "CORAL_TEST_LOADS_BETWEEN";
/// In a child: the variable that it removes from its environment before it opens.
const GONE: &str = "CORAL_TEST_TAKES_OUT";
/// In a child: the variable it sets after a GPU is open.
const SETS: &str = "CORAL_TEST_SETS_LATER";
/// In a child: the variable it sets before it opens cuBLASLt.
const SETS_LAST: &str = "CORAL_TEST_SETS_BEFORE_BLASLT";
/// A library that needs `liboutside.so`, in the folder of the stand-ins.
const NEEDS: &str = "libneeds.so";
/// In a child: set when the pinned files are to have no runtime among them.
const NO_RUNTIME: &str = "CORAL_TEST_NO_RUNTIME";
/// In a child: the library that the test itself loads before anything of CUDA.
const LOADS_FIRST: &str = "CORAL_TEST_LOADS_FIRST";
/// In a child: the variable it sets before it opens NCCL.
const SETS_BEFORE_NCCL: &str = "CORAL_TEST_SETS_BEFORE_NCCL";
/// In a child: the library that the test itself loads before it opens NCCL.
const LOADS_BEFORE_NCCL: &str = "CORAL_TEST_LOADS_BEFORE_NCCL";
/// In a child: set when a second thread runs beside the opening.
const BESIDE: &str = "CORAL_TEST_BESIDE";
/// In a child: set when one byte of the runtime differs from the pinned bytes.
const WRONG_BYTE: &str = "CORAL_TEST_WRONG_BYTE";
/// In a child: set when the list of builds has the machine's own `libcuda.so.1`, whatever it is,
/// and no other file beside it.
const AS_FOUND: &str = "CORAL_TEST_LISTED_AS_FOUND";
/// In a child: set when the list of builds names no file for NCCL.
const NONE_FOR_NCCL: &str = "CORAL_TEST_NONE_FOR_NCCL";
/// NCCL's list for collectives without a tuner.
const NCCL: [(&str, &str); 10] = [
    IB_DISABLE,
    NO_CONF,
    NO_PLUGINS[0],
    NO_PLUGINS[1],
    NO_PLUGINS[2],
    NO_PLUGINS[3],
    NO_PLUGINS[4],
    CAPTURED[0],
    CAPTURED[1],
    (TUNER, "none"),
];
/// The names that a file trace showed NCCL looking for, written out: the code's list must be these.
const PLUGINS: [&str; 6] = [
    "libnccl-env.so",
    "libnccl-net.so",
    "libnccl-rma.so",
    "libnccl-gin.so",
    "libnccl-profiler.so",
    "libnccl-tuner.so",
];
/// The driver's version on the made-up machine, as the list has it.
const VERSION: &str = "580.196.07";
/// The driver's folder on it.
const FOLDER: &str = "usr/lib64";

fn read(path: impl AsRef<Path>) -> Vec<u8> {
    let path = path.as_ref();
    std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// What this process has mapped.
fn read_maps() -> String {
    std::fs::read_to_string("/proc/self/maps").expect("the process's maps")
}

fn write(path: impl AsRef<Path>, bytes: &[u8]) {
    let path = path.as_ref();
    std::fs::create_dir_all(path.parent().expect("a folder")).expect("the folder");
    std::fs::write(path, bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

/// The one entry of the list of builds: the stand-ins of `libs`.
fn listed(libs: &Path) -> DriverBuild {
    let of = |name: &'static str| {
        &*Box::leak(vec![(name, sha256(&read(libs.join(name))))].into_boxed_slice())
    };
    DriverBuild {
        version: VERSION,
        sha256: sha256(&read(libs.join("libcuda.so.1"))),
        others: of(DRIVER_OTHER),
        for_nccl: of(DRIVER_FOR_NCCL),
    }
}

/// Opens everything on the machine `root` from the files of the folder beside it: it sets NCCL's
/// list, then opens the closure, two GPUs, cuBLASLt, the encoder, NCCL and a communicator of one
/// rank.
fn open_all(root: &Path) -> Result<(), String> {
    let libs = root.with_file_name("libs");
    let (mut code, blaslt) = (
        read(libs.join("libcudart.so.13")),
        read(libs.join("libcublasLt.so.13")),
    );
    let pin = sha256(&code);
    if std::env::var_os(WRONG_BYTE).is_some() {
        *code.last_mut().expect("bytes") ^= 1;
    }
    let mut files = [("libcudart.so.13", &code[..], pin)];
    let other = read(libs.join(DRIVER_OTHER));
    if std::env::var_os(NO_RUNTIME).is_some() {
        files = [(DRIVER_OTHER, &other[..], sha256(&other))];
    }
    let (mut build, at) = (listed(&libs), root.to_str().expect("a path"));
    if std::env::var_os(AS_FOUND).is_some() {
        build = DriverBuild {
            sha256: sha256(&read(root.join(FOLDER).join("libcuda.so.1"))),
            others: &[],
            ..build
        };
    }
    if std::env::var_os(NONE_FOR_NCCL).is_some() {
        build = DriverBuild {
            for_nccl: &[],
            ..build
        };
    }
    let beside = std::env::var_os(BESIDE).map(|_| {
        let (end, wait) = std::sync::mpsc::channel::<()>();
        (std::thread::spawn(move || wait.recv().is_err()), end)
    });
    let list = set_environment(&NCCL).map_err(|e| format!("NCCL's list: {e}"));
    if beside.is_none() {
        list?;
    } else {
        assert!(
            list.is_err_and(|e| e.contains("2 threads")),
            "the list was set beside a thread"
        );
        assert!(std::env::var_os(NO_CONF.0).is_none());
    }
    let none = LiveCudaFfi::open_on_device(0)
        .err()
        .map(|e| e.to_string())
        .unwrap_or_default();
    // No closure is open yet. A set library override is refused before that is checked.
    assert!(
        none.contains("no CUDA library is open") || none.contains(" is set: "),
        "{none}"
    );
    assert!(TensorMapEncoder::open().is_err());
    let _first = std::env::var(LOADS_FIRST)
        .ok()
        .map(|l| LoadedLibrary::open(&l).expect("it loads"));
    let closure = CudaClosure::require_under(&files, &[build], at)
        .map_err(|e| format!("the closure: {e}"))?;
    assert_eq!(closure.driver(), (VERSION, build.sha256));
    for (name, value) in NO_COMPILING {
        assert_eq!(std::env::var(name).as_deref(), Ok(*value));
    }
    closure
        .check_later_loads()
        .expect("nothing was loaded since");

    // The driver's file is replaced now: the loaded one stays, and it is the one that was read.
    let driver = root.join(FOLDER).join("libcuda.so.1");
    write(root.join("new"), b"another driver");
    std::fs::rename(root.join("new"), &driver).expect("replaced");
    let again = CudaClosure::require_under(&files, &[build], at).expect("the open one");
    assert!(Arc::ptr_eq(&again, &closure) && again.driver().1 == build.sha256);
    let other = [("libcudart.so.13", &code[..], [1; 32])];
    assert!(
        CudaClosure::require_under(&other, &[build], at).is_err(),
        "other files"
    );
    let another = DriverBuild {
        version: "1.2",
        ..build
    };
    assert!(
        CudaClosure::require_under(&files, &[another], at).is_err(),
        "a list without the open driver"
    );

    let gpus: Result<Vec<_>, _> = (0..2).map(LiveCudaFfi::open_on_device).collect();
    let gpus = gpus.map_err(|e| format!("a GPU: {e}"))?;
    assert_eq!(
        (gpus[1].device_name(), gpus[1].device_target()),
        (Some(GPU_NAME), [9, 0, 0])
    );
    let _between = std::env::var(BETWEEN)
        .ok()
        .map(|l| LoadedLibrary::open(&l).expect("it loads"));
    let loaded = |name: &str| {
        coral_driver_ffi::loaded_objects()
            .iter()
            .any(|o| o.ends_with(name))
    };
    if let Ok(name) = std::env::var(SETS) {
        std::env::set_var(&name, "0");
        if name_refused(&name) {
            // If the vendor's start-up code ran now, it would load this library.
            std::env::set_var(AT_START, libs.join("liboutside.so"));
        }
        let later = LiveCudaFfi::open_on_device(2)
            .map(drop)
            .map_err(|e| format!("a GPU later: {e}"));
        assert!(
            !loaded("liboutside.so"),
            "the GPU started before the environment was looked at"
        );
        later?;
    }
    let needs = read(libs.join(NEEDS));
    let why = CublasLt::require_pinned(&needs, &sha256(&needs))
        .err()
        .expect("refused")
        .to_string();
    assert!(
        why.contains("cuBLASLt needs liboutside.so, which no closure file")
            || loaded("liboutside.so"),
        "{why}"
    );
    if let Ok(name) = std::env::var(SETS_LAST) {
        std::env::set_var(name, "0");
        let why = CublasLt::require_pinned(&blaslt, &sha256(&blaslt))
            .err()
            .expect("refused")
            .to_string();
        assert!(
            !loaded("liboutside.so"),
            "cuBLASLt ran before the environment was looked at"
        );
        return Err(format!("cuBLASLt: {why}"));
    }
    CublasLt::require_pinned(&blaslt, &sha256(&blaslt))
        .map(drop)
        .map_err(|e| format!("cuBLASLt: {e}"))?;
    TensorMapEncoder::open()
        .map(drop)
        .map_err(|e| format!("the encoder: {e}"))?;
    let mapped = |name: &str| read_maps().lines().any(|l| l.ends_with(name));
    assert!(
        mapped(DRIVER_OTHER) && !mapped(DRIVER_FOR_NCCL),
        "GPUs and cuBLASLt open without the file for NCCL"
    );
    let why = coral_driver_cuda::nccl::require_under(&needs, &sha256(&needs), &NCCL, at)
        .err()
        .expect("refused")
        .to_string();
    assert!(
        why.contains("NCCL needs liboutside.so, which no closure file")
            || why.contains("NCCL would "),
        "{why}"
    );
    if let Ok(name) = std::env::var(SETS_BEFORE_NCCL) {
        std::env::set_var(name, "1");
    }
    let before_nccl = std::env::var(LOADS_BEFORE_NCCL)
        .ok()
        .map(|l| LoadedLibrary::open(&l).expect("it loads"));
    let nccl = read(libs.join("libnccl.so.2"));
    let nccl = coral_driver_cuda::nccl::require_under(&nccl, &sha256(&nccl), &NCCL, at)
        .map_err(|e| format!("NCCL: {e}"));
    if std::env::var_os(SETS_BEFORE_NCCL).is_some() {
        assert!(
            !loaded("liboutside.so"),
            "NCCL ran before the environment was looked at"
        );
    }
    assert!(
        before_nccl.is_none() || !mapped(DRIVER_FOR_NCCL),
        "the driver's file for NCCL was loaded beside a library from outside"
    );
    let nccl = nccl?;
    assert_eq!(
        mapped(DRIVER_FOR_NCCL),
        !build.for_nccl.is_empty(),
        "NCCL opens with it"
    );
    let id = nccl.unique_id().expect("an id");
    nccl.join(gpus[0].device_bind(), &id, RankOf { rank: 0, nranks: 1 })
        .and_then(|gave| gave.checked(&nccl))
        .map(drop)
        .map_err(|e| format!("the join: {e}"))?;
    closure
        .check_later_loads()
        .map_err(|e| format!("the last look: {e}"))
}

/// In a child: which call opens the machine with an untested driver allowed (`allowed`), or without
/// that (`default`), up to NCCL. It then says what it opened.
const BY: &str = "CORAL_TEST_UNTESTED_DRIVER";
/// The version of the machine whose driver is on no line of the list.
const UNLISTED: &str = "595.45.04";
/// The least first number of a version that the tests allow.
const LEAST: u32 = 580;

/// The machine `root`, opened by the call that `by` names, from the list with the stand-ins of
/// [`VERSION`]: the closure, a GPU, cuBLASLt, NCCL and a communicator.
fn open_untested(root: &Path, by: &str) -> Result<(), String> {
    let libs = root.with_file_name("libs");
    let runtime = read(libs.join("libcudart.so.13"));
    let files = [("libcudart.so.13", &runtime[..], sha256(&runtime))];
    // The listed build has the file that says no version where the machine is not the listed one.
    let (mut list, at) = ([listed(&libs)], root.to_str().expect("a path"));
    if root.join(FOLDER).join(DRIVER_UNVERSIONED).exists() {
        let sha256 = sha256(&read(libs.join(DRIVER_UNVERSIONED)));
        list[0].others = [list[0].others, &[(DRIVER_UNVERSIONED, sha256)]]
            .concat()
            .leak();
    }
    set_environment(&NCCL).map_err(|e| format!("NCCL's list: {e}"))?;
    let allowed = || CudaClosure::require_with_untested_driver_under(&files, &list, LEAST, at);
    let closure = match by {
        "allowed" => allowed(),
        _ => CudaClosure::require_under(&files, &list, at),
    }
    .map_err(|e| format!("the closure: {e}"))?;
    let of = |name: &str| root.join(FOLDER).join(name);
    let on_the_list = closure.driver().0 == VERSION;
    // The other call gives the same closure for a listed driver, and refuses an untested one.
    let other = CudaClosure::require_under(&files, &list, at);
    assert_eq!((other.is_ok(), allowed().is_ok()), (on_the_list, true));
    match closure.untested_driver() {
        None => assert!(on_the_list),
        Some(d) => {
            let told: Vec<_> = [
                "libcuda.so.1",
                DRIVER_OTHER,
                DRIVER_UNVERSIONED,
                DRIVER_FOR_NCCL,
            ]
            .map(|n| (of(n).display().to_string(), sha256(&read(of(n)))))
            .into();
            assert_eq!((d.version(), d.files()), (UNLISTED, &told[..]));
        }
    }
    let gpu = LiveCudaFfi::open_on_device(0).map_err(|e| format!("a GPU: {e}"))?;
    let blaslt = read(libs.join("libcublasLt.so.13"));
    CublasLt::require_pinned(&blaslt, &sha256(&blaslt)).map_err(|e| format!("cuBLASLt: {e}"))?;
    let nccl = read(libs.join("libnccl.so.2"));
    let nccl = coral_driver_cuda::nccl::require_under(&nccl, &sha256(&nccl), &NCCL, at)
        .map_err(|e| format!("NCCL: {e}"))?;
    let id = nccl.unique_id().expect("an id");
    nccl.join(gpu.device_bind(), &id, RankOf { rank: 0, nranks: 1 })
        .and_then(|gave| gave.checked(&nccl))
        .map(drop)
        .map_err(|e| format!("the join: {e}"))?;
    closure
        .check_later_loads()
        .map_err(|e| format!("the last look: {e}"))?;
    Err(match closure.untested_driver() {
        Some(d) => [&[d.version().to_string()][..], d.unchecked()]
            .concat()
            .join(" beside "),
        None => format!("listed {}", closure.driver().0),
    })
}

/// A folder with the stand-ins in `libs` and the machine in `root`.
struct Bench {
    dir: PathBuf,
}

impl Drop for Bench {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

impl Bench {
    fn new(test: &str) -> Bench {
        let dir = std::env::temp_dir().join(format!("coral-cuda-{test}-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("libs")).expect("a folder");
        let names =
            bound_symbols(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src")).expect("read src");
        fake_cuda_libraries(&dir.join("libs"), names).expect("the libraries");
        needs_outside(
            &dir.join("libs"),
            "libcublasLt.so.13",
            &dir.join("libs").join(NEEDS),
        )
        .expect("it links");
        Bench { dir }
    }

    fn libs(&self, name: &str) -> PathBuf {
        self.dir.join("libs").join(name)
    }

    /// A machine on which everything opens: its driver of [`VERSION`] lies in [`FOLDER`], with
    /// `libcuda.so.1` a link to the file of that version.
    fn machine(&self) -> PathBuf {
        let root = self.dir.join("root");
        std::fs::remove_dir_all(&root).ok();
        let (folder, release) = (root.join(FOLDER), format!("libcuda.so.{VERSION}"));
        for name in [DRIVER_OTHER, DRIVER_FOR_NCCL] {
            write(folder.join(name), &read(self.libs(name)));
        }
        write(folder.join(&release), &read(self.libs("libcuda.so.1")));
        std::os::unix::fs::symlink(release, folder.join("libcuda.so.1")).expect("the link");
        let line = format!(
            "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  {VERSION}  Release Build\nGCC version: 9.4\n"
        );
        write(root.join("proc/driver/nvidia/version"), line.as_bytes());
        std::fs::create_dir_all(root.join("home")).expect("a home");
        root
    }

    /// What a process reports that opens everything on the machine `root`, with exactly the
    /// variables `set` besides the test's own, and whether any of the driver's code ran.
    fn opening(&self, root: &Path, set: &[(&str, &str)]) -> (String, bool) {
        let ran = self.dir.join("ran");
        std::fs::remove_file(&ran).ok();
        let mut child = Command::new(std::env::current_exe().expect("this test binary"));
        child
            .args(["--exact", NAME, "--nocapture"])
            .env_clear()
            .env("TMPDIR", &self.dir);
        child
            .env("HOME", root.join("home"))
            .env(ROOT, root)
            .env(DRIVER_RAN, &ran)
            .envs(set.iter().copied());
        let out = child.output().expect("the child runs");
        let said = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(
            out.status.success(),
            "{said}\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let line = said.lines().find_map(|l| l.split_once("opening: "));
        let line = line
            .unwrap_or_else(|| panic!("the child opened nothing: {said}"))
            .1
            .to_string();
        // Each GPU that opened reports whether it reaches pageable host memory (the stand-in
        // runtime says yes).
        for gpu in 0..2 {
            let told = format!("coral-cuda-ffi: GPU {gpu} reaches pageable host memory");
            assert!(
                line != ALL_OPEN || String::from_utf8_lossy(&out.stderr).contains(&told),
                "{told}: not on stderr"
            );
        }
        (line, ran.exists())
    }

    /// The opening on the machine `root` is refused with `why`, before any code of the driver ran.
    fn refused(&self, root: &Path, set: &[(&str, &str)], why: &str) {
        let (said, ran) = self.opening(root, set);
        assert!(
            said.starts_with("the closure: ") && said.contains(why) && !ran,
            "{why}: ran {ran}: {said}"
        );
    }
}

const ALL_OPEN: &str = "all open";

fn each_look_stops_the_opening() {
    let b = Bench::new("looks");
    let open = |set: &[(&str, &str)]| b.opening(&b.machine(), set);
    assert_eq!(open(&[]), (ALL_OPEN.into(), true));
    let outside = b.libs("liboutside.so");
    let outside = outside.to_str().expect("a path");

    // A library from outside is loaded: with the driver, as a GPU starts, after that, and as
    // cuBLASLt loads.
    let later = format!("{outside} was loaded after the open");
    let with_driver = format!("{outside} was loaded with the NVIDIA driver");
    for (at, who, why) in [
        (AT_DRIVER, "the closure: ", &with_driver),
        (AT_START, "a GPU: ", &later),
        (BETWEEN, "cuBLASLt: ", &later),
        (AT_BLASLT, "cuBLASLt: ", &later),
    ] {
        let (said, _) = open(&[(at, outside)]);
        assert!(said.starts_with(who) && said.contains(why), "{at}: {said}");
    }
    // What the driver asks for by name is already loaded, and so is the system's C runtime.
    for name in SYSTEM.into_iter().chain(["libcuda.so.1", DRIVER_OTHER]) {
        assert_eq!(open(&[(AT_START, name)]).0, ALL_OPEN, "{name}");
    }
    // A variable that is set after the opening and before a GPU opens: a name that may not be set,
    // and another value for one that the opening set.
    for name in ["CUDA_INJECTION64_PATH", "CUDA_CACHE_DISABLE"] {
        let (said, _) = open(&[(SETS, name)]);
        assert!(
            said.starts_with(&format!("a GPU later: {name} is set")),
            "{said}"
        );
    }
    assert_eq!(open(&[(SETS, "CORAL_TEST_ANY_OTHER_NAME")]).0, ALL_OPEN);
    let (said, _) = open(&[(SETS_LAST, "CUBLASLT_LOG_LEVEL"), (AT_BLASLT, outside)]);
    assert!(
        said.starts_with("cuBLASLt: CUBLASLT_LOG_LEVEL is set"),
        "{said}"
    );

    b.refused(
        &b.machine(),
        &[(NO_RUNTIME, "1")],
        "the CUDA closure holds no libcudart.so",
    );
    b.refused(&b.machine(), &[(WRONG_BYTE, "1")], "library bytes hash to ");
    b.refused(&b.machine(), &[(BESIDE, "1")], "2 threads");

    // What must not exist: each path alone, as a file. An empty folder there is allowed, one with a
    // file in it is not.
    for p in NOT_THERE
        .iter()
        .map(|p| p.trim_start_matches('/').to_string())
        .chain(NOT_IN_HOME.map(|p| format!("home/{p}")))
    {
        let root = b.machine();
        write(root.join(&p), b"");
        b.refused(
            &root,
            &[],
            &format!("would read {}", root.join(&p).display()),
        );
        std::fs::remove_file(root.join(&p)).expect("it goes");
        std::fs::create_dir(root.join(&p)).expect("a folder");
        assert_eq!(b.opening(&root, &[]).0, ALL_OPEN, "{p}: an empty folder");
        write(b.machine().join(&p).join("x"), b"");
        b.refused(
            &root,
            &[],
            &format!("would read {}", root.join(&p).display()),
        );
    }
}

/// **A driver that is not on the list runs none of its code**: another version, another `libcuda`,
/// another file beside it, a missing one, or one that needs a library from outside. The refusal
/// names it.
fn a_driver_off_the_list_is_not_loaded() {
    let b = Bench::new("driver");
    let hex = |d: [u8; 32]| d.iter().map(|x| format!("{x:02x}")).collect::<String>();
    let changed = |p: &Path| {
        let mut code = read(p);
        code.push(0);
        write(p, &code);
        hex(sha256(&code))
    };
    let root = b.machine();
    write(
        root.join("proc/driver/nvidia/version"),
        b"NVRM version: NVIDIA UNIX x86_64 Kernel Module  590.48.01  Thu\n",
    );
    let file = root.join(FOLDER).join("libcuda.so.1");
    let right = hex(sha256(&read(&file)));
    b.refused(
        &root,
        &[],
        &format!(
            "no line for driver 590.48.01 and {} with SHA-256 {right}",
            file.display()
        ),
    );
    std::fs::remove_file(root.join("proc/driver/nvidia/version")).expect("no driver runs");
    b.refused(&root, &[], "no NVIDIA driver runs here");

    let root = b.machine();
    let got = changed(&file);
    b.refused(
        &root,
        &[],
        &format!(
            "no line for driver {VERSION} and {} with SHA-256 {got}",
            file.display()
        ),
    );
    // The right one, which only the loader's cache lists, is found after the wrong one was passed
    // over.
    let far = root.join("opt/nv");
    for name in ["libcuda.so.1", DRIVER_OTHER, DRIVER_FOR_NCCL] {
        write(far.join(name), &read(b.libs(name)));
    }
    let entry = format!(
        "glibc-ld.so.cache1.1\0libcuda.so.1\0{}/libcuda.so.1\0",
        far.display()
    );
    write(root.join("etc/ld.so.cache"), entry.as_bytes());
    // `open_all` replaces the file of the first folder, which is not the loaded one here.
    assert_eq!(b.opening(&root, &[]), (ALL_OPEN.into(), true));
    // The folder itself may be a link, as `/lib64` is on many systems.
    let root = b.machine();
    std::fs::rename(root.join(FOLDER), root.join("usr/real")).expect("moved");
    std::os::unix::fs::symlink(root.join("usr/real"), root.join(FOLDER)).expect("a link");
    assert_eq!(b.opening(&root, &[]), (ALL_OPEN.into(), true));
    let root = b.machine();
    std::fs::remove_file(&file).expect("it goes");
    b.refused(
        &root,
        &[],
        "\"/usr/local/nvidia/lib64\"] and not in the loader's list",
    );

    let (root, other) = (b.machine(), root.join(FOLDER).join(DRIVER_OTHER));
    let got = changed(&other);
    b.refused(&root, &[], &format!("not {got}, for {}", other.display()));
    let root = b.machine();
    std::fs::remove_file(&other).expect("it goes");
    b.refused(&root, &[], &format!("{}: No such file", other.display()));

    // Its bytes are on the list, but it needs a library that is neither one of the driver's files
    // nor the system's.
    let root = b.machine();
    needs_outside(&b.dir.join("libs"), "libcuda.so.1", &file).expect("it links");
    b.refused(&root, &[(AS_FOUND, "1")], "needs liboutside.so");
}

/// **An untested driver opens where the caller allows one, and nowhere else.** Without the word the
/// refusal is that of a driver off the list. With it a version of the list is still held to its
/// digests, and a driver is refused before any of its code runs: below the least version, of a
/// version that cannot be read, without one of its files, with a file of another version, or whose
/// `libcuda` names other libraries than are known.
fn an_untested_driver_opens_by_the_word_alone() {
    let b = Bench::new("untested");
    let (allowed, default) = ([(BY, "allowed")], [(BY, "default")]);
    let folder = |root: &Path, name: &str| root.join(FOLDER).join(name);
    let release = |name: &str, version: &str| name.replace(".so.1", &format!(".so.{version}"));
    let says = |root: &Path, version: &str| {
        let line = format!("NVRM version: NVIDIA UNIX Open Kernel Module  {version}  Release\n");
        write(root.join("proc/driver/nvidia/version"), line.as_bytes());
    };
    // Each file is a link to one with the driver's version in its name, as in NVIDIA's packages.
    let machine = |version: &str| {
        let root = b.machine();
        for name in ["libcuda.so.1", DRIVER_OTHER, DRIVER_FOR_NCCL] {
            let (link, real) = (folder(&root, name), release(name, version));
            std::fs::remove_file(&link).expect("the listed one goes");
            let mut code = read(b.libs(name));
            code.extend_from_slice(b"another build");
            if name == "libcuda.so.1" {
                code.extend_from_slice(format!("\0{DRIVER_UNVERSIONED}\0").as_bytes());
            }
            write(folder(&root, &real), &code);
            std::os::unix::fs::symlink(real, link).expect("the link");
        }
        let same = read(b.libs(DRIVER_UNVERSIONED));
        write(folder(&root, DRIVER_UNVERSIONED), &same);
        says(&root, version);
        root
    };
    let refused = |root: &Path, why: &str| b.refused(root, &allowed, why);
    let hex = |d: [u8; 32]| d.iter().map(|x| format!("{x:02x}")).collect::<String>();

    let root = machine(UNLISTED);
    let (said, ran) = b.opening(&root, &allowed);
    assert_eq!((said.as_str(), ran), (UNLISTED, true));
    let libcuda = folder(&root, "libcuda.so.1");
    let off = format!(
        "the list of driver builds has no line for driver {UNLISTED} and {} with SHA-256 {}",
        libcuda.display(),
        hex(sha256(&read(&libcuda)))
    );
    b.refused(&root, &default, &off);
    // What must not be set or be there is refused as for any other driver.
    b.refused(&root, &[allowed[0], (BAD[0], "")], "is set");
    write(root.join(NOT_THERE[0].trim_start_matches('/')), b"");
    refused(&root, "would read ");

    // A version of the list opens as without the word, and is held to its digests.
    for by in [allowed, default] {
        let said = b.opening(&b.machine(), &by).0;
        assert_eq!(said, format!("listed {VERSION}"));
        b.refused(
            &machine(VERSION),
            &by,
            &format!("no line for driver {VERSION} and "),
        );
    }

    refused(&machine("570.211.01"), "driver 570.211.01 is below 580");
    refused(&machine("99999999999.1"), "its first number cannot be read");
    let root = machine(UNLISTED);
    write(
        root.join("proc/driver/nvidia/version"),
        b"NVRM version: custom\n",
    );
    refused(&root, "says no version");
    std::fs::remove_file(root.join("proc/driver/nvidia/version")).expect("no driver runs");
    refused(&root, "no NVIDIA driver runs here");

    // Of each file of a tested build: none, and one of another version.
    for name in ["libcuda.so.1", DRIVER_OTHER, DRIVER_FOR_NCCL] {
        let root = machine(UNLISTED);
        let link = folder(&root, name);
        std::fs::remove_file(&link).expect("it goes");
        let none = match name {
            "libcuda.so.1" => "and not in the loader's list".to_string(),
            _ => format!("{}: ", link.display()),
        };
        refused(&root, &none);
        let real = release(name, "590.48.01");
        write(
            folder(&root, &real),
            &read(folder(&root, &release(name, UNLISTED))),
        );
        std::os::unix::fs::symlink(&real, &link).expect("the link");
        refused(&root, &format!("{} is {real}", link.display()));
    }
    // The tested build's own file is of another version too, whether its name says so or not.
    for real in [release(DRIVER_OTHER, VERSION), DRIVER_OTHER.to_string()] {
        let root = machine(UNLISTED);
        let link = folder(&root, DRIVER_OTHER);
        std::fs::remove_file(&link).expect("the link goes");
        write(folder(&root, &real), &read(b.libs(DRIVER_OTHER)));
        if real != DRIVER_OTHER {
            std::os::unix::fs::symlink(&real, &link).expect("the link");
        }
        refused(&root, &format!("is {real}, which is not of that version"));
    }
    // The file that says no version has to be the tested build's.
    let root = machine(UNLISTED);
    let same = folder(&root, DRIVER_UNVERSIONED);
    let mut code = read(&same);
    code.push(0);
    write(&same, &code);
    let why = "says no version, and is not the file of a tested build";
    refused(&root, why);

    // The names of libraries in the bytes of `libcuda`.
    for (from, to, why) in [
        (
            DRIVER_OTHER,
            "libnvidia-anew1.so.1",
            "does not name libnvidia-other.so.1",
        ),
        (
            "another build",
            "\0libnvidia-later.so.9\0",
            "names libnvidia-later.so.9",
        ),
    ] {
        let root = machine(UNLISTED);
        let real = folder(&root, &release("libcuda.so.1", UNLISTED));
        let code = replaced(&read(&real), from, to);
        write(&real, &code);
        refused(&root, why);
    }
    let root = machine(UNLISTED);
    let real = folder(&root, &release("libcuda.so.1", UNLISTED));
    let code = replaced(&read(&real), "another build", "\0libnvidia-tileiras.so.1\0");
    write(&real, &code);
    assert_eq!(
        b.opening(&root, &allowed).0,
        format!("{UNLISTED} beside libnvidia-tileiras.so.1")
    );
    // A library that it loads all the same is refused by the look after a GPU opens.
    let outside = b.libs("liboutside.so");
    let set = [allowed[0], (AT_START, outside.to_str().expect("a path"))];
    let (said, _) = b.opening(&root, &set);
    assert!(
        said.starts_with("a GPU: ") && said.contains("was loaded after the open"),
        "{said}"
    );
}

/// `code` with each `from` in it replaced by `to`. There is one at least.
fn replaced(code: &[u8], from: &str, to: &str) -> Vec<u8> {
    let (mut out, mut rest, mut met) = (Vec::new(), code, 0);
    while let Some(first) = rest.first() {
        if rest.starts_with(from.as_bytes()) {
            out.extend_from_slice(to.as_bytes());
            rest = &rest[from.len()..];
            met += 1;
        } else {
            out.push(*first);
            rest = &rest[1..];
        }
    }
    assert!(met > 0, "no {from}");
    out
}

/// One name for each prefix, and more names that the libraries read or that no trace showed.
const BAD: [&str; 28] = [
    "CUDA_INJECTION64_PATH",
    "__CUDA_DISABLE_FORWARD_COMPATIBILITY",
    "CUDBG_INJECTION_PATH",
    "CUBLAS_FORCE_HEURISTIC",
    "CUBLASLT_HEURISTICS_LUT_FILE",
    "NVIDIA_TF32_OVERRIDE",
    "__NVIDIA_NVML_3373",
    "NVTX_INJECTION64_PATH",
    "NVCL_USE_SUST_B",
    "NV_OPENCL_DISABLE_UVM",
    "NV_PROFILE_TIMEOUT",
    "__NVML_DBG_FILE",
    "__RM_NO_VERSION_CHECK",
    "LIBNVVM_DISABLE_CONCURRENT_API",
    "NVVM_SOME_FUTURE_NAME",
    "LLVM_OVERRIDE_PRODUCER",
    "AS_SECURE_LOG_FILE",
    "CAN_FINALIZE_DEBUG",
    "FORCE_ENABLE_COOPERATIVE_LAUNCH_PATCH",
    "DEBUG_SEGMENTK",
    "DEBUG_SPLITK_BUFFERS",
    "CUDA_FORCE_PRELOAD_LIBRARIES",
    "CUDA_CACHE_PATH",
    "CUDA_DEVICE_MAX_CONNECTIONS",
    "CUDA_MODULE_LOADING",
    "CUDA_LAUNCH_BLOCKING",
    "CUDA_e0c6d9c5",
    "CUDA_VISIBLE_DEVICES_X",
];

/// **A variable that changes how CUDA works stops the opening by its name**, whether it is set now
/// or was when the process began, empty or not, before the driver runs. The allowed names, and
/// names that only look alike, do not stop it.
fn a_variable_stops_the_opening() {
    let b = Bench::new("names");
    let root = b.machine();
    for name in BAD {
        assert!(name_refused(name), "{name}");
        b.refused(&root, &[(name, "")], &format!("{name} is set"));
    }
    b.refused(
        &root,
        &[(BAD[0], "/x.so"), (GONE, BAD[0])],
        &format!("{} is set", BAD[0]),
    );
    // A variable that names a path for libraries: ours, or the loader's.
    for name in [CUDART_LIB_ENV, CUDA_LIB_ENV, "LD_LIBRARY_PATH"] {
        b.refused(&root, &[(name, "/not/there")], &format!("{name} is set"));
    }
    let fine = ["MY_CUDA_X", "NV_CUDA_LIB_VERSION", "PATH"];
    let mut set: Vec<(&str, &str)> = ALLOWED
        .iter()
        .map(|(n, _)| *n)
        .chain(fine)
        .map(|n| (n, "0,1"))
        .collect();
    assert_eq!(b.opening(&b.machine(), &set).0, ALL_OPEN);
    // The opening sets these itself. The same value set by somebody else passes; another value is
    // refused and not replaced.
    set.extend(NO_COMPILING);
    assert_eq!(b.opening(&b.machine(), &set).0, ALL_OPEN);
    for (name, _) in NO_COMPILING {
        for other in ["0", ""] {
            b.refused(&root, &[(*name, other)], &format!("{name} is set"));
        }
    }
}

/// **What NCCL would find stops its opening, by name and before it loads**: a settings file, and
/// each library that it looks for by a bare name, in a folder of the loader or in its cache. What a
/// communicator's setup loads or sets stops the join. A variable of NCCL's that a caller set to
/// another value than the list's, or that is not on the list, stops the list from being set.
fn what_nccl_finds_stops_it() {
    let b = Bench::new("nccl");
    let refused = |root: &Path, set: &[(&str, &str)], who: &str, why: &str| {
        let (said, _) = b.opening(root, set);
        assert!(said.starts_with(who) && said.contains(why), "{why}: {said}");
    };
    let root = b.machine();
    write(root.join(SYSTEM_CONF.trim_start_matches('/')), b"");
    refused(&root, &[], "NCCL: ", "would read its settings from ");
    assert_eq!(LOOKS_FOR, PLUGINS);
    for name in PLUGINS {
        let root = b.machine();
        write(root.join(FOLDER).join(name), b"a library");
        refused(
            &root,
            &[],
            "NCCL: ",
            &format!(
                "NCCL would find and load {}",
                root.join(FOLDER).join(name).display()
            ),
        );
        let root = b.machine();
        write(
            root.join("etc/ld.so.cache"),
            format!("/opt/{name}\0").as_bytes(),
        );
        refused(
            &root,
            &[],
            "NCCL: ",
            &format!("NCCL would find and load /opt/{name}"),
        );
    }
    let outside = b.libs("liboutside.so");
    let outside = outside.to_str().expect("a path");
    // Another NCCL that was loaded before CUDA opened.
    let another = b.libs("libnccl.so.2");
    let another = another.to_str().expect("a path");
    refused(
        &b.machine(),
        &[(LOADS_FIRST, another)],
        "NCCL: ",
        &format!("another NCCL is loaded: {another}"),
    );
    // A library from outside is there before NCCL opens: nothing more of the driver is loaded.
    refused(
        &b.machine(),
        &[(LOADS_BEFORE_NCCL, outside)],
        "NCCL: ",
        "was loaded after the open",
    );
    // NCCL's own load brings in a library from outside.
    refused(
        &b.machine(),
        &[(AT_COLLECTIVES, outside)],
        "NCCL: ",
        "was loaded after the open",
    );
    // A variable that was set after the list was, before NCCL loads.
    for name in ["NCCL_ALGO", "CUDA_LAUNCH_BLOCKING"] {
        refused(
            &b.machine(),
            &[(SETS_BEFORE_NCCL, name), (AT_COLLECTIVES, outside)],
            "NCCL: ",
            name,
        );
    }
    let root = b.machine();
    refused(&root, &[(AT_JOIN, outside)], "the join: ", "");
    // The driver's own files by their names, as NCCL asks for NVML: they are on the list of builds,
    // so they are loaded already.
    for name in [DRIVER_OTHER, DRIVER_FOR_NCCL] {
        assert_eq!(
            b.opening(&b.machine(), &[(AT_JOIN, name)]).0,
            ALL_OPEN,
            "{name}"
        );
    }
    // The driver's file for NCCL is loaded before any of NCCL's code runs.
    assert_eq!(
        b.opening(&b.machine(), &[(AT_COLLECTIVES, DRIVER_FOR_NCCL)])
            .0,
        ALL_OPEN
    );
    // A list of builds that does not name that file: the join, which loads it, is refused.
    let root = b.machine();
    let file = root.join(FOLDER).join(DRIVER_FOR_NCCL);
    let brings = [
        (NONE_FOR_NCCL, "1"),
        (AT_JOIN, file.to_str().expect("a path")),
    ];
    refused(&root, &brings, "the join: ", "");
    // The driver's file for NCCL is changed or missing: the GPUs and cuBLASLt open, and NCCL does
    // not.
    let root = b.machine();
    write(&file, &[read(&file), vec![0]].concat());
    refused(&root, &[], "NCCL: ", &format!(", for {}", file.display()));
    let root = b.machine();
    std::fs::remove_file(&file).expect("it goes");
    refused(
        &root,
        &[],
        "NCCL: ",
        &format!("{}: No such file", file.display()),
    );
    for name in [
        "NCCL_ALGO",
        "NCCL_NET_PLUGIN",
        "CUDA_INJECTION64_PATH",
        "CUDA_CACHE_PATH",
    ] {
        refused(&b.machine(), &[(JOIN_SETS, name)], "the join: ", "");
    }
    assert_eq!(
        b.opening(&b.machine(), &[(JOIN_SETS, "CORAL_TEST_ANY_OTHER_NAME")])
            .0,
        ALL_OPEN
    );
    for (name, value) in [
        ("NCCL_NET_PLUGIN", "x"),
        (NO_CONF.0, "/etc/mine.conf"),
        ("NCCL_ALGO", "ring"),
        ("CORAL_COLL_X", ""),
    ] {
        refused(&b.machine(), &[(name, value)], "NCCL's list: ", name);
    }
    assert_eq!(
        b.opening(&b.machine(), &NCCL).0,
        ALL_OPEN,
        "the same values from a caller"
    );
}

/// The whole test: a child process opens everything once; the parent starts a child for each case.
pub fn all() {
    if let Some(root) = std::env::var_os(ROOT) {
        if let Ok(gone) = std::env::var(GONE) {
            std::env::remove_var(gone);
        }
        println!(
            "\nopening: {}",
            match std::env::var(BY) {
                Ok(by) => open_untested(Path::new(&root), &by),
                Err(_) => open_all(Path::new(&root)),
            }
            .map_or_else(|e| e, |()| ALL_OPEN.into())
        );
        return;
    }
    // The parts run at the same time: each has a machine of its own, and each case is a process.
    std::thread::scope(|s| {
        for part in [
            each_look_stops_the_opening,
            a_driver_off_the_list_is_not_loaded,
            a_variable_stops_the_opening,
            what_nccl_finds_stops_it,
            an_untested_driver_opens_by_the_word_alone,
        ] {
            s.spawn(part);
        }
    });
}
