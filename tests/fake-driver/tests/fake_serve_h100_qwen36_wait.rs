//! **The work of the server of Qwen3.6-35B-A3B on its 16-bit weights after the wait for a step, on
//! the fake NVIDIA driver** (compiled only with `--cfg coral_fake_driver`): records are written
//! before the wait, and no more is done after it than `MOST_AFTER_WAIT` allows
//! (`support/served_h100_qwen36.rs`). Three of the 40 layers. A program of its own beside
//! `fake_serve_h100_qwen36.rs`, so that the two run side by side: most of its seconds are the
//! server's starts.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a program that is read by its lines"
)]

#[cfg(coral_fake_driver)]
extern crate coral_device_h100 as real_h100;
#[cfg(coral_fake_driver)]
extern crate self as coral_device_h100;

#[cfg(coral_fake_driver)]
#[path = "support/served_h100_qwen36.rs"]
#[allow(dead_code, reason = "what the other program of this server asks for")]
mod served;
#[cfg(coral_fake_driver)]
pub use served::*;

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    own_server::main(
        &[
            ("steady_records_are_written_before_the_wait", || {
                chats_again::steady(&[])
            }),
            ("nothing_more_is_done_after_the_wait", || {
                after_the_wait::no_more_than(&[], &MOST_AFTER_WAIT)
            }),
        ],
        serve,
    )
}

#[cfg(not(coral_fake_driver))]
fn main() {}
