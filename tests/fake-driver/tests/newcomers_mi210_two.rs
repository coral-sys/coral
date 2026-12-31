//! **Who comes while others write long answers is read soon, on the servers for two MI210s**
//! (`support/long_writer.rs`), on the fake GPU (compiled only with `--cfg coral_fake_driver`):
//! Gemma 3 27B, the same with pictures, and Llama 3.1 8B on two GPUs. Two layers of each with few
//! tokens, as `fake_serve_mi210_two.rs` says, which asks the same servers for chats.
//!
//! What it does not show: how long a step takes on a card, that a kernel computes a token, or
//! anything of the real RCCL.
//!
//! It is its own server (`support/own_server.rs`): `RUSTFLAGS="--cfg coral_fake_driver" cargo test
//! --features only-by-run-sh --test newcomers_mi210_two [part of a name]`.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a program that is read by its lines"
)]

#[cfg(coral_fake_driver)]
extern crate coral_device_mi210 as real_mi210;
#[cfg(coral_fake_driver)]
extern crate self as coral_device_mi210;

#[cfg(coral_fake_driver)]
#[path = "support/served_mi210_two.rs"]
#[allow(dead_code, reason = "what the other programs of these servers ask for")]
mod served;
#[cfg(coral_fake_driver)]
pub use served::*;
#[cfg(coral_fake_driver)]
#[path = "support/long_writer.rs"]
mod long_writer;

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    use mi210_server::{serve, GEMMA3, LLAMA, MODEL, PICTURES};
    own_server::main(
        &[
            (
                "newcomers_beside_long_answers_of_gemma3_are_read_soon",
                || long_writer::newcomers_are_read(&[MODEL, GEMMA3, "--pages", "3500"]),
            ),
            (
                "newcomers_beside_long_answers_of_llama_are_read_soon",
                || long_writer::newcomers_are_read(&[MODEL, LLAMA, "--pages", "3500"]),
            ),
            (
                "newcomers_beside_long_answers_with_pictures_are_read_soon",
                || long_writer::newcomers_are_read(&[MODEL, PICTURES, "--pages", "3500"]),
            ),
        ],
        serve,
    )
}

#[cfg(not(coral_fake_driver))]
fn main() {}
