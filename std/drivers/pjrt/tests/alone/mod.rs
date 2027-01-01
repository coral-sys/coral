//! A test in a process of its own, with an environment that the test names. `cargo test` sets
//! `LD_LIBRARY_PATH`, with which no plugin opens, so a test that opens one starts itself again
//! without it.
use coral_driver_pjrt::client::surroundings::HELD_ON_V5E;
use std::process::{Command, Output};

/// Set in the child: how it was started.
const CHILD: &str = "CORAL_TEST_ALONE";

/// How this process was started, if it is a child of [`start`].
pub fn child() -> Option<String> {
    std::env::var(CHILD).ok()
}

/// Runs the test `name` of this binary again, as `how`, in an environment that holds what an
/// opening on a machine with v5e chips asks for but `without`, then `set`, and what the C compiler
/// needs.
pub fn start(name: &str, how: &str, without: Option<&str>, set: &[(&str, &str)]) -> Output {
    start_on(HELD_ON_V5E, name, how, without, set)
}

/// The same on the machine that sets `held`.
#[allow(
    dead_code,
    reason = "one of the test binaries alone asks for the other machine"
)]
pub fn start_on(
    held: &[(&str, &str)],
    name: &str,
    how: &str,
    without: Option<&str>,
    set: &[(&str, &str)],
) -> Output {
    let mut again = Command::new(std::env::current_exe().expect("this test binary"));
    again.args(["--exact", name, "--nocapture"]).env_clear();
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

/// Whether the body of the test `name` is to run here: in a child, that has no variable of the
/// loader. The parent waits for it and fails with it.
#[allow(
    dead_code,
    reason = "one of the test binaries starts its children by itself"
)]
pub fn here(name: &str) -> bool {
    if child().is_some() {
        return true;
    }
    let out = start(name, "alone", None, &[]);
    let said = String::from_utf8_lossy(&out.stdout);
    let went = out.status.success() && said.contains("1 passed");
    let why = String::from_utf8_lossy(&out.stderr);
    assert!(went, "{said}{why}");
    false
}
