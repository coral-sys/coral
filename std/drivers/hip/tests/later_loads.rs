//! **A library that ROCm loads from outside the pinned files stops the opening**, with one GPU as
//! with two (assumption std/drivers/hip, rocm-closure). The runtime, hipBLASLt and RCCL here are
//! small C libraries (`stand_ins` of tests/ffi-fakes), opened from their own bytes as the real ones
//! are.
//!
//! The outside library is loaded when a GPU starts, when hipBLASLt loads, between the opening of
//! the closure and that of RCCL, or at the join. The opening is also stopped when RCCL's
//! configuration file sets a name that may not be set. Each case is a process of its own. The test
//! shows nothing about ROCm.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_driver_hip::hipblaslt::HipblasLt;
use coral_driver_hip::rccl::{require_pinned, set_environment, IB_DISABLE};
use coral_driver_hip::{LiveHipFfi, RocmClosure};
use coral_driver_ffi::gpu::RankOf;
use coral_driver_ffi::LoadedLibrary;
use coral_ffi_fakes::stand_ins::{
    needs_outside, stand_ins, AT_BLASLT, AT_JOIN, AT_START, JOIN_SETS, SYSTEM,
};
use coral_ffi_fakes::stub_library::bound_symbols;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;

const NAME: &str = "a_library_from_outside_stops_the_opening";
/// Set in a child: the folder of the libraries.
const DIR: &str = "CORAL_TEST_LATER_LOADS";
/// Set in a child: the library that the test itself loads between the openings.
const BETWEEN: &str = "CORAL_TEST_LOADS_BETWEEN";

/// Set in a child: the variable that it sets before it opens RCCL.
const SETS_BEFORE_RCCL: &str = "CORAL_TEST_SETS_BEFORE_RCCL";
/// Set in a child that opens RCCL a second time.
const RCCL_TWICE: &str = "CORAL_TEST_RCCL_TWICE";
/// Set in a child: the file that RCCL is opened from, if not the stand-in.
const RCCL_FILE: &str = "CORAL_TEST_RCCL_FILE";

/// Set in a child: what stands beside hipBLASLt in its tree. `other bytes`: the closure's own
/// runtime with one byte more; `never loaded`: a shared object that hipBLASLt does not load.
const BESIDE: &str = "CORAL_TEST_BESIDE_HIPBLASLT";

/// Set in a child: the value that RCCL's one variable has before its environment is set, or
/// `beside` to start a second thread first, or `twice` to set the environment a second time with a
/// tuner plugin that is another open file.
const BEFORE: &str = "CORAL_TEST_BEFORE_THE_GROUP";

/// Set in a child: the library that the test loads before anything of ROCm.
const LOADS_FIRST: &str = "CORAL_TEST_LOADS_FIRST";
/// Set in a child: the variable that it sets before it opens hipBLASLt.
const SETS_BEFORE_BLASLT: &str = "CORAL_TEST_SETS_BEFORE_BLASLT";
/// Set in a child when the closure is to have a file that is no library, as the runtime's kernel
/// archives are.
const ARCHIVE: &str = "CORAL_TEST_WITH_AN_ARCHIVE";

/// Sets RCCL's environment, then opens the closure, two GPUs, hipBLASLt, RCCL and a communicator of
/// one rank from the files of `dir`.
fn open_all(dir: &Path) -> Result<(), String> {
    let file = |name: &str| {
        let code = std::fs::read(dir.join(name)).expect("the library");
        let pin = coral_tcb::digest::sha256(&code);
        (code, pin)
    };
    match std::env::var(BEFORE).as_deref() {
        // This thread lives until the process ends.
        Ok("beside") => drop(std::thread::spawn(std::thread::park)),
        Ok("twice") => {
            let group = |plugin| set_environment(&[IB_DISABLE, ("NCCL_TUNER_PLUGIN", plugin)]);
            group("/proc/self/fd/90").expect("the first group");
            return group("/proc/self/fd/91").map_err(|e| format!("the group: {e:?}"));
        }
        Ok(value) => std::env::set_var(IB_DISABLE.0, value),
        Err(_) => {}
    }
    let before = std::env::var_os(IB_DISABLE.0);
    if let Err(e) = set_environment(&[IB_DISABLE]) {
        assert_eq!(
            std::env::var_os(IB_DISABLE.0),
            before,
            "a refused group sets nothing"
        );
        return Err(format!("the group: {e:?}"));
    }
    let _first = std::env::var(LOADS_FIRST)
        .ok()
        .map(|l| LoadedLibrary::open(&l).expect("it loads"));
    let (code, pin) = file("libamdhip64.so.7");
    let mut files = vec![("libamdhip64.so.7", &code[..], pin)];
    let archive = b"an archive of kernels";
    if std::env::var_os(ARCHIVE).is_some() {
        let pin = coral_tcb::digest::sha256(archive);
        files.push((".kpack/any.kpack", &archive[..], pin));
    }
    let closure = RocmClosure::require_pinned(&files).expect("the closure opens");
    closure
        .check_later_loads()
        .expect("nothing was loaded since");
    // The compiler's working folders go into a folder that only this account may enter.
    let tmp = std::env::temp_dir();
    let mode = std::fs::metadata(&tmp)
        .expect("it is there")
        .permissions()
        .mode();
    assert!(
        tmp.starts_with(dir) && tmp != dir && mode & 0o777 == 0o700,
        "{tmp:?} {mode:o}"
    );
    // The variables that name ROCm's folder point to an empty one, whatever the caller set.
    let empty = |name: &str| {
        std::fs::read_dir(std::env::var_os(name).expect("set"))
            .expect("a folder")
            .count()
            == 0
    };
    assert!(["ROCM_PATH", "HIP_PATH"]
        .iter()
        .all(|n| empty(n) && std::env::var_os(n) == Some(tmp.join("no-rocm").into())));
    let gpus: Result<Vec<_>, _> = (0..2).map(LiveHipFfi::open_on_device).collect();
    let gpus = gpus.map_err(|e| format!("a GPU: {e}"))?;
    if let Ok(name) = std::env::var(SETS_BEFORE_BLASLT) {
        std::env::set_var(name, "0");
    }
    let (code, pin) = file("libhipblaslt.so.1");
    let mut tree = vec![("libhipblaslt.so.1", &code[..], pin)];
    let beside = match std::env::var(BESIDE).as_deref() {
        Ok("other bytes") => Some(("libamdhip64.so.7", "libamdhip64.so.7")),
        Ok("never loaded") => Some(("liboutside.so", "libbeside.so.1")),
        _ => None,
    };
    let more = beside.map(|(from, name)| {
        let mut code = file(from).0;
        code.push(0);
        let pin = coral_tcb::digest::sha256(&code);
        (name, code, pin)
    });
    tree.extend(
        more.iter()
            .map(|(name, code, pin)| (*name, &code[..], *pin)),
    );
    let blaslt = HipblasLt::require_pinned(&tree, "libhipblaslt.so.1")
        .map_err(|e| format!("hipBLASLt: {e}"))?;
    closure
        .check_later_loads()
        .expect("hipBLASLt's own file is known");
    let _between = std::env::var(BETWEEN)
        .ok()
        .map(|l| LoadedLibrary::open(&l).expect("it loads"));
    let rccl = std::env::var(RCCL_FILE).unwrap_or_else(|_| "librccl.so.1".into());
    let (code, pin) = file(&rccl);
    if let Ok(name) = std::env::var(SETS_BEFORE_RCCL) {
        std::env::set_var(name, "0");
    }
    let open = || require_pinned(&code, &pin, &[IB_DISABLE]).map_err(|e| format!("RCCL: {e}"));
    let rccl = open()?;
    if std::env::var_os(RCCL_TWICE).is_some() {
        return open().map(drop);
    }
    let id = rccl.unique_id().expect("an id");
    let joined = rccl
        .join(gpus[0].device_bind(), &id, RankOf { rank: 0, nranks: 1 })
        .expect("the join returns");
    let joined = joined
        .checked(&rccl)
        .map(drop)
        .map_err(|e| format!("the join: {e:?}"));
    drop(blaslt);
    joined
}

/// The outcome of a process that opens all of it, with the variable and value `loads` set.
fn opening(dir: &Path, loads: Option<(&str, &str)>) -> String {
    let mut child = Command::new(std::env::current_exe().expect("this test binary"));
    child
        .args(["--exact", NAME, "--nocapture"])
        .env_clear()
        .env("TMPDIR", dir)
        .env(DIR, dir)
        .envs(loads);
    let out = child.output().expect("the child runs");
    let said = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(
        out.status.success(),
        "{said}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let line = said.lines().find_map(|l| l.split_once("opening: "));
    line.unwrap_or_else(|| panic!("the child opened nothing: {said}"))
        .1
        .to_string()
}

fn a_library_from_outside_stops_the_opening() {
    if let Some(dir) = std::env::var_os(DIR) {
        println!(
            "\nopening: {}",
            open_all(Path::new(&dir)).map_or_else(|e| e, |()| "all open".into())
        );
        return;
    }
    let dir = std::env::temp_dir().join(format!("coral-later-loads-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a folder");
    let names =
        bound_symbols(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src")).expect("read src");
    stand_ins(&dir, names).expect("the libraries");
    let outside = dir.join("liboutside.so");
    let outside = outside.to_str().expect("a path");

    assert_eq!(opening(&dir, None), "all open");
    for name in ["ROCM_PATH", "HIP_PATH"] {
        assert_eq!(
            opening(&dir, Some((name, "/not/there"))),
            "all open",
            "the caller's {name} is written over"
        );
    }
    assert_eq!(
        opening(&dir, Some((BEFORE, "beside"))),
        "the group: EnvThreads(2)"
    );
    assert_eq!(
        opening(&dir, Some((BEFORE, IB_DISABLE.1))),
        "all open",
        "the caller may have set the same value"
    );
    for (before, name) in [("another", IB_DISABLE.0), ("twice", "NCCL_TUNER_PLUGIN")] {
        let other = opening(&dir, Some((BEFORE, before)));
        assert!(
            other.starts_with("the group: ") && other.contains(name),
            "{other}"
        );
    }
    // The opening sets the variable that names the archives, and holds it as its own.
    assert_eq!(opening(&dir, Some((ARCHIVE, "1"))), "all open");
    // A variable that changes how hipBLASLt works, set after the closure opened.
    let said = opening(&dir, Some((SETS_BEFORE_BLASLT, "TENSILE_DB")));
    assert!(
        said.starts_with("hipBLASLt: ") && said.contains("TENSILE_DB"),
        "{said}"
    );
    // Another hipBLASLt that was there before the closure opened.
    let another = dir.join("libhipblaslt.so.1");
    let another = another.to_str().expect("a path");
    let said = opening(&dir, Some((LOADS_FIRST, another)));
    assert!(
        said.starts_with("hipBLASLt: ") && said.contains(another) && said.contains("second copy"),
        "{said}"
    );
    // These are loaded with the closure, so loading one of them later adds no object.
    for system in SYSTEM {
        assert_eq!(
            opening(&dir, Some((AT_START, system))),
            "all open",
            "{system}"
        );
    }
    for (at, who) in [
        (AT_START, "a GPU: "),
        (AT_BLASLT, "hipBLASLt: "),
        (BETWEEN, "RCCL: "),
    ] {
        let said = opening(&dir, Some((at, outside)));
        assert!(
            said.starts_with(who) && said.contains(&format!("{outside} was loaded after the open")),
            "{said}"
        );
    }
    assert!(opening(&dir, Some((AT_JOIN, outside))).starts_with("the join: "));
    // A variable of RCCL's that is not on its list, set after the environment was made, is refused
    // before the load. So is a second RCCL.
    let said = opening(&dir, Some((SETS_BEFORE_RCCL, "NCCL_ALGO")));
    assert!(
        said.starts_with("RCCL: ") && said.contains("NCCL_ALGO"),
        "{said}"
    );
    let said = opening(&dir, Some((RCCL_TWICE, "1")));
    assert!(
        said.starts_with("RCCL: ") && said.contains("loads once per process"),
        "{said}"
    );
    // An RCCL that needs a library that is neither one of the closure's nor the system's is refused
    // before it loads.
    needs_outside(&dir, "librccl.so.1", &dir.join("librccl-needs.so")).expect("it links");
    let said = opening(&dir, Some((RCCL_FILE, "librccl-needs.so")));
    assert!(
        said.starts_with("RCCL: ") && said.contains("needs liboutside.so"),
        "{said}"
    );
    // What stands in hipBLASLt's tree: a library of the closure has the closure's bytes, and each
    // shared object of the list is loaded from the tree.
    for (beside, why) in [
        ("other bytes", "pins other bytes than the ROCm closure's"),
        ("never loaded", "not loaded"),
    ] {
        let said = opening(&dir, Some((BESIDE, beside)));
        assert!(
            said.starts_with("hipBLASLt: ") && said.contains(why),
            "{beside}: {said}"
        );
    }
    // The names that RCCL's configuration file may set: any name on none of the lists, but none
    // that is on one, and no other value of a variable that the opening set.
    assert_eq!(
        opening(&dir, Some((JOIN_SETS, "CORAL_TEST_ANY_OTHER_NAME"))),
        "all open"
    );
    for name in [
        "TENSILE_DB",
        "HIPBLASLT_TUNING_MODE",
        "ROCM_KPACK_PATH",
        "HSA_XNACK",
        "AMD_COMGR_CACHE",
        "TMPDIR",
        "ROCM_PATH",
    ] {
        assert!(
            opening(&dir, Some((JOIN_SETS, name))).starts_with("the join: "),
            "{name}"
        );
    }
    let left = std::fs::read_dir(&dir)
        .expect("the folder")
        .map(|f| f.expect("an entry").file_name());
    let left: Vec<_> = left
        .filter(|f| !f.to_string_lossy().starts_with("lib"))
        .collect();
    assert!(
        left.is_empty(),
        "a process that ends removes its compiler's folder: {left:?}"
    );
    std::fs::remove_dir_all(&dir).expect("the folder goes");
}

fn main() -> std::process::ExitCode {
    coral_ffi_fakes::alone::alone(NAME, None, a_library_from_outside_stops_the_opening)
}
