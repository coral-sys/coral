//! **What stops the opening of the CUDA libraries and of NCCL, and that nothing else does**
//! (assumption std/drivers/cuda, cuda-closure). The runtime, the driver, cuBLASLt and NCCL here are
//! small C libraries (ffi-fakes's `stand_ins`). They are opened as the real ones are, on a made-up
//! machine: a folder that holds the system's files. Each case is a process of its own with one
//! thread, since a process opens CUDA once and only while it has one thread. The test shows nothing
//! about CUDA itself. A build without `--cfg coral_fake_driver` cannot open another machine than
//! the real one, so nothing runs here; tests/env_refused.rs tests the public function there.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
use std::process::ExitCode;

const NAME: &str = "what_stops_the_opening";

#[cfg(coral_fake_driver)]
#[path = "opening/cases.rs"]
mod cases;

#[cfg(coral_fake_driver)]
fn main() -> ExitCode {
    coral_ffi_fakes::alone::alone(NAME, None, cases::all)
}

#[cfg(not(coral_fake_driver))]
fn main() -> ExitCode {
    coral_ffi_fakes::alone::alone(NAME, Some("only with --cfg coral_fake_driver"), || {})
}
