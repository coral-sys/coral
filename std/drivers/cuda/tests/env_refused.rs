//! **The public opening checks the process before it looks at the machine**: it refuses a variable
//! that changes how CUDA works, by its name, and a process with a second thread (assumption
//! std/drivers/cuda, cuda-closure). Each case is a process of its own. One that passes both checks
//! is then refused because of the machine's driver, or because of the files. The other cases are in
//! tests/opening.rs.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
use std::process::{Command, ExitCode};

use coral_driver_cuda::{CudaClosure, FfiErr};

const NAME: &str = "the_public_opening_asks_the_process_first";
/// Set in a child: `alone`, or `beside` a second thread.
const CHILD: &str = "CORAL_TEST_CUDA_ENV";

/// What the opening says in a process that starts with exactly `set`.
fn opening(how: &str, set: &[(&str, &str)]) -> String {
    let mut child = Command::new(std::env::current_exe().expect("this test binary"));
    child
        .args(["--exact", NAME, "--nocapture"])
        .env_clear()
        .env(CHILD, how)
        .envs(set.iter().copied());
    let out = child.output().expect("the child runs");
    let said = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "{said}");
    let line = said.lines().find_map(|l| l.split_once("opening: "));
    line.unwrap_or_else(|| panic!("the child opened nothing: {said}"))
        .1
        .to_string()
}

fn the_public_opening_asks_the_process_first() {
    if let Ok(how) = std::env::var(CHILD) {
        let beside = (how == "beside").then(|| {
            let (end, wait) = std::sync::mpsc::channel::<()>();
            (std::thread::spawn(move || wait.recv().is_err()), end)
        });
        match CudaClosure::require_pinned(
            &[("libcudart.so.13", b"not the pinned bytes", [0; 32])],
            &[],
        ) {
            Err(FfiErr::EnvRefused(name)) => println!("\nopening: refused {name}"),
            Err(FfiErr::EnvThreads(n)) => println!("\nopening: {n} threads"),
            Err(_) => println!("\nopening: asks the machine"),
            Ok(_) => println!("\nopening: opened"),
        }
        drop(beside);
        return;
    }
    assert_eq!(opening("alone", &[]), "asks the machine");
    assert_eq!(
        opening(
            "alone",
            &[("CUDA_VISIBLE_DEVICES", "0"), ("CUDA_CACHE_DISABLE", "1")]
        ),
        "asks the machine"
    );
    assert_eq!(opening("beside", &[]), "2 threads");
    for name in [
        "CUDA_INJECTION64_PATH",
        "NVTX_INJECTION64_PATH",
        "CUDA_DEVICE_MAX_CONNECTIONS",
        "CUDA_MODULE_LOADING",
    ] {
        assert_eq!(opening("alone", &[(name, "")]), format!("refused {name}"));
    }
}

fn main() -> ExitCode {
    coral_ffi_fakes::alone::alone(NAME, None, the_public_opening_asks_the_process_first)
}
