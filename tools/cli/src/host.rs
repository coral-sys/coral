//! **Running tools**: every command runs its programs through a [`Host`], so the tests check it
//! without starting one.

use crate::Invocation;

/// What a tool run returned.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RunOutput {
    /// The exit code (`-1` when killed by a signal).
    pub code: i32,
    /// Its standard output, when captured.
    pub stdout: String,
    /// Its standard error, when captured.
    pub stderr: String,
}

/// Runs the tools the commands need.
pub trait Host {
    /// Runs `inv` (cwd unchanged) and returns its exit code and, when `capture`, its stdout and
    /// stderr; otherwise the output goes to the terminal. `Err` when the program cannot be started.
    fn run(&mut self, inv: &Invocation, capture: bool) -> Result<RunOutput, String>;
}
