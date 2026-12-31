//! **A set library override stops the CUDA runtime from starting, in every build** (assumption
//! std/drivers/ffi, code-pin): with `CORAL_CUDART_LIB` or `CORAL_CUDA_LIB` set, or with a variable
//! of the system's loader set, `LiveCudaFfi::open_on_device` refuses before any library loads and
//! names the variable. Control: with none of them set, no variable is named (the opening is refused
//! because no closure is open).
//!
//! Each case is a process of its own with exactly its variables: `cargo test` gives a test
//! `LD_LIBRARY_PATH`, which is refused first and hid the other refusals here.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_driver_cuda::{FfiErr, LiveCudaFfi, CUDART_LIB_ENV, CUDA_LIB_ENV};

/// Set in a child.
const CHILD: &str = "CORAL_TEST_OVERRIDE_REFUSED";

/// The variable that the opening names, in a process with exactly the variable `set`.
fn named(set: Option<(&str, &str)>) -> String {
    let mut child = std::process::Command::new(std::env::current_exe().expect("this test binary"));
    child
        .args(["--exact", "a_set_override_refuses_the_runtime_open"])
        .arg("--nocapture")
        .env_clear()
        .env(CHILD, "1")
        .envs(set);
    let out = child.output().expect("the child runs");
    let said = String::from_utf8_lossy(&out.stdout).into_owned();
    let line = said.lines().find_map(|l| l.split_once("opening names: "));
    line.unwrap_or_else(|| panic!("the child opened nothing: {said}"))
        .1
        .to_string()
}

#[test]
fn a_set_override_refuses_the_runtime_open() {
    if std::env::var_os(CHILD).is_some() {
        let named = match LiveCudaFfi::open_on_device(0) {
            Err(FfiErr::EnvRefused(name)) => name,
            _ => "none".into(),
        };
        println!("\nopening names: {named}");
        return;
    }
    assert_eq!(named(None), "none");
    for name in [CUDART_LIB_ENV, CUDA_LIB_ENV, "LD_LIBRARY_PATH"] {
        assert_eq!(named(Some((name, "/tmp/libplanted.so"))), name);
    }
}
