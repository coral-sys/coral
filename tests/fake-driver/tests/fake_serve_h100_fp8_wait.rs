//! **The server of Qwen3.6-35B-A3B on its FP8 weights with 32 clients, and its work after the wait
//! for a step, on the fake NVIDIA driver** (compiled only with `--cfg coral_fake_driver`): each
//! chat goes on from its own state, and no more is done after the wait than `MOST_AFTER_WAIT`
//! allows (`support/served_h100_fp8.rs`). Two of the 40 layers. A program of its own beside
//! `fake_serve_h100_fp8.rs`, so that the two run side by side: most of its seconds are the server's
//! starts.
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
#[path = "support/served_h100_fp8.rs"]
#[allow(dead_code, reason = "what the other program of this server asks for")]
mod served;
#[cfg(coral_fake_driver)]
pub use served::*;

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    own_server::main(
        &[
            ("states_are_their_own_chats_with_32_clients", || {
                states_followed::states_are_their_own_chats(&[], 32, 1, false)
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
