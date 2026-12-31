//! **A variable that changes how ROCm works stops the opening of the closure**, by its name and
//! before any closure file is checked (assumption std/drivers/hip, rocm-closure). Each case is a
//! process of its own, so no test changes another's environment. The child opens a closure whose
//! one file does not match its pin, so an opening that accepts the environment fails with
//! `PinMismatch`.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_driver_hip::{FfiErr, RocmClosure};

const NAME: &str = "a_runtime_variable_refuses_the_closure_open";
/// Set in a child: the variable that it removes from its environment before it opens, or nothing.
const CHILD: &str = "CORAL_TEST_ENV_REFUSED";

/// Set in a child to start a second thread before it opens.
const BESIDE: &str = "CORAL_TEST_ENV_REFUSED_BESIDE";

/// The outcome of the opening in a process started with exactly `set`, which first removes `gone`.
fn opening(set: &[(&str, &str)], gone: &str) -> String {
    let me = std::env::current_exe().expect("this test binary");
    // The opening makes the compiler's folder in here, so it goes with this folder.
    let tmp = std::env::temp_dir().join(format!("coral-env-refused-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("a folder");
    let mut child = std::process::Command::new(me);
    child
        .args(["--exact", NAME, "--nocapture"])
        .env_clear()
        .env("TMPDIR", &tmp)
        .env(CHILD, gone)
        .envs(set.iter().copied());
    let out = child.output().expect("the child runs");
    std::fs::remove_dir_all(&tmp).expect("the folder goes");
    let said = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "{said}");
    let line = said.lines().find_map(|l| l.split_once("opening: "));
    line.unwrap_or_else(|| panic!("the child opened nothing: {said}"))
        .1
        .to_string()
}

fn a_runtime_variable_refuses_the_closure_open() {
    if let Ok(gone) = std::env::var(CHILD) {
        if !gone.is_empty() {
            std::env::remove_var(gone);
        }
        // This thread lives until the process ends.
        if std::env::var_os(BESIDE).is_some() {
            std::thread::spawn(std::thread::park);
        }
        match RocmClosure::require_pinned(&[("libamdhip64.so.7", b"not the pinned bytes", [0; 32])])
        {
            Err(FfiErr::EnvRefused(name)) => println!("\nopening: refused {name}"),
            // The closure's libraries would load next, so the cache of `libamd_comgr` must be off
            // by now.
            Err(FfiErr::PinMismatch { .. })
                if std::env::var("AMD_COMGR_CACHE").as_deref() == Ok("0") =>
            {
                println!("\nopening: the environment passed")
            }
            Err(FfiErr::EnvThreads(n)) if std::env::var_os("AMD_COMGR_CACHE").is_none() => {
                println!("\nopening: {n} threads, nothing set")
            }
            other => println!("\nopening: {:?}", other.map(|_| "opened")),
        }
        return;
    }
    let passed = "the environment passed";
    assert_eq!(opening(&[], ""), passed);
    assert_eq!(opening(&[(BESIDE, "1")], ""), "2 threads, nothing set");
    // The variables that choose the visible GPUs, RCCL's own list, the paths of ROCm, and names
    // that only look alike.
    let fine = [
        ("HIP_VISIBLE_DEVICES", "0,1"),
        ("GPU_DEVICE_ORDINAL", "0,1"),
        ("ROCR_VISIBLE_DEVICES", "0,1"),
        ("CUDA_VISIBLE_DEVICES", ""),
        ("NCCL_IB_DISABLE", "1"),
        ("ROCM_PATH", "/opt/rocm"),
        ("HIP_PATH", "/opt/rocm"),
        ("MY_HSA_XNACK", "1"),
    ];
    assert_eq!(opening(&fine, ""), passed);
    let graph = "DEBUG_HIP_GRAPH_CLASSIC_PATH";
    assert_eq!(opening(&[(graph, "1")], ""), format!("refused {graph}"));
    assert_eq!(
        opening(&[(graph, "")], ""),
        format!("refused {graph}"),
        "an empty value counts as set"
    );
    assert_eq!(
        opening(&[(graph, "1")], graph),
        format!("refused {graph}"),
        "set at the start and removed since"
    );
    for name in ["ROCM_KPACK_PATH", "TENSILE_DB"] {
        assert_eq!(opening(&[(name, "/x")], ""), format!("refused {name}"));
    }
    // The opening sets this one to 0 itself. Any other value that was set before is refused, not
    // replaced.
    let cache = "AMD_COMGR_CACHE";
    assert_eq!(opening(&[(cache, "0")], ""), passed);
    for other in ["1", ""] {
        assert_eq!(
            opening(&[(cache, other)], ""),
            format!("refused {cache}"),
            "{other:?}"
        );
    }
    assert_eq!(opening(&[(cache, "1")], cache), format!("refused {cache}"));
    assert_eq!(
        opening(&[("AMD_COMGR_CACHE_DIR", "/x")], ""),
        "refused AMD_COMGR_CACHE_DIR"
    );
}

fn main() -> std::process::ExitCode {
    coral_ffi_fakes::alone::alone(NAME, None, a_runtime_variable_refuses_the_closure_open)
}
