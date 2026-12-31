//! **The server of Qwen3.6-35B-A3B on its 16-bit weights, on the fake NVIDIA driver** (compiled
//! only with `--cfg coral_fake_driver`): whole starts of its target over the source of its root,
//! chats whose later questions go on from kept pages and a kept state (`support/chats_again.rs`),
//! and the close. Three of the 40 layers, two recurrent and one that attends, at the published
//! widths.
//!
//! It is its own server (`support/own_server.rs`). Most of a start is to write, hash, check and
//! load the weights. So `RUSTFLAGS="--cfg coral_fake_driver" cargo test --features only-by-run-sh
//! --test fake_serve_h100_qwen36` runs the first two tests alone, and `-- --all` all of them, one
//! by one: `-- <part of a name>`. The same server's work after the wait has a program beside this
//! one, `fake_serve_h100_qwen36_wait.rs`, so that the starts share out their seconds.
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
#[path = "support/long_writer.rs"]
mod long_writer;
#[cfg(coral_fake_driver)]
#[path = "support/served_h100_qwen36.rs"]
#[allow(dead_code, reason = "what the other program of this server asks for")]
mod served;
#[cfg(coral_fake_driver)]
pub use served::*;

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    use chats_again::{
        go_on, ALIKE_50_MS_APART, ALIKE_5_MS_APART, ALIKE_AT_ONCE, ALIKE_IN_TURNS, EACH_ITS_OWN,
        WITHOUT_A_CACHE,
    };
    use states_followed::states_are_their_own_chats;
    const ALL: [(&str, own_server::Test); 10] = [
        ("it_starts_as_a_served_build_does", || {
            chats_again::as_served(&[])
        }),
        ("states_are_their_own_chats_with_forty_clients", || {
            states_are_their_own_chats(&[], 40, 2, false)
        }),
        ("states_are_their_own_chats", || {
            states_are_their_own_chats(&[], 8, 2, false)
        }),
        ("chats_go_on", || go_on(ALIKE_AT_ONCE, &[])),
        ("newcomers_beside_long_answers_are_read_soon", || {
            long_writer::newcomers_are_read(&[])
        }),
        ("chats_with_nothing_in_common_go_on", || {
            go_on(EACH_ITS_OWN, &[])
        }),
        ("chats_that_begin_5_ms_apart_go_on", || {
            go_on(ALIKE_5_MS_APART, &[])
        }),
        ("chats_that_begin_50_ms_apart_go_on", || {
            go_on(ALIKE_50_MS_APART, &[])
        }),
        ("chats_that_begin_in_turns_go_on", || {
            go_on(ALIKE_IN_TURNS, &[])
        }),
        ("chats_without_a_cache_begin_anew", || {
            go_on(ALIKE_AT_ONCE, &WITHOUT_A_CACHE)
        }),
    ];
    let more = std::env::args()
        .skip(1)
        .any(|a| a == "--all" || !a.starts_with("--"));
    own_server::main(if more { &ALL } else { &ALL[..2] }, serve)
}

#[cfg(not(coral_fake_driver))]
fn main() {}
