//! **What stops the HIP runtime from starting with no closure open, in every build** (assumption
//! std/drivers/ffi, code-pin): with `CORAL_HIP_LIB` set, with a variable of the system's loader
//! set, or with one that changes how ROCm works, `LiveHipFfi::open_on_device` refuses before any
//! library loads and names the variable. Control: with none of them set, no variable is named (a
//! test has more than one thread, and that is refused next).
//!
//! Each case is a process of its own with exactly its variables: `cargo test` gives a test
//! `LD_LIBRARY_PATH`, which is refused first and hid the other refusals here.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_driver_hip::{FfiErr, LiveHipFfi, HIP_LIB_ENV};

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
        let named = match LiveHipFfi::open_on_device(0) {
            Err(FfiErr::EnvRefused(name)) => name,
            _ => "none".into(),
        };
        println!("\nopening names: {named}");
        return;
    }
    assert_eq!(named(None), "none");
    for name in [HIP_LIB_ENV, "LD_LIBRARY_PATH", "LD_PRELOAD", "HSA_XNACK"] {
        // The loader only warns of a preload that is not there.
        assert_eq!(named(Some((name, "/tmp/libplanted.so"))), name);
    }
}
