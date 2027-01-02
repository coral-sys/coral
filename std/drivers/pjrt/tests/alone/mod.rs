//! Tests that open a library, each in a process of its own with one thread and with an environment
//! that the test names. Rust's harness runs a test on a second thread, and `cargo test` sets
//! `LD_LIBRARY_PATH`; an opening refuses either. So these files have a `main`, which starts itself
//! again for each test.
use coral_driver_pjrt::client::surroundings::HELD_ON_V5E;
use std::ffi::OsStr;
use std::process::{Command, Output};

/// Set in the child: how it was started.
const CHILD: &str = "CORAL_TEST_ALONE";

/// Runs each of `tests` in a child, or the one for which this process is the child. Given words
/// after the program's name, it runs the tests whose names have one of them.
#[allow(
    dead_code,
    reason = "one of the test programs starts its children by itself"
)]
pub fn run(tests: &[(&str, fn())]) {
    if let Some(name) = child() {
        let (_, test) = tests.iter().find(|(n, _)| *n == name).expect("a test");
        return test();
    }
    let asked: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| !a.starts_with('-'))
        .collect();
    for (name, _) in tests {
        if asked.is_empty() || asked.iter().any(|a| name.contains(a.as_str())) {
            let out = start_on(HELD_ON_V5E, name, None, &[]);
            let said = String::from_utf8_lossy(&out.stdout).into_owned();
            let why = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success(), "{name}: {said}{why}");
            println!("test {name} ... ok");
        }
    }
}

/// How this process was started, if it is a child.
pub fn child() -> Option<String> {
    std::env::var(CHILD).ok()
}

/// Runs this program again, as `how`, in an environment that holds what the machine sets that
/// `held` is of, but `without`, then `set`, and what the C compiler needs.
pub fn start_on(
    held: &[(&str, &str)],
    how: &str,
    without: Option<&str>,
    set: &[(&str, &OsStr)],
) -> Output {
    let mut again = Command::new(std::env::current_exe().expect("this test program"));
    again.env_clear();
    for kept in ["PATH", "TMPDIR"] {
        if let Some(value) = std::env::var_os(kept) {
            again.env(kept, value);
        }
    }
    let held = held.iter().filter(|(name, _)| Some(*name) != without);
    again
        .env(CHILD, how)
        .envs(held.copied())
        .envs(set.iter().copied());
    again.output().expect("the child runs")
}
