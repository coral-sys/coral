//! **Draft tokens beside a long prompt, on the server of Qwen3.6-35B-A3B on its FP8 weights on the
//! fake NVIDIA driver** (compiled only with `--cfg coral_fake_driver`):
//! `support/drafts_beside_prompt.rs` says what is asked. Two of the 40 layers and the small network
//! behind them, as `fake_serve_h100_fp8_speculative.rs` says, which has the same server without a
//! prompt beside those who write.
//!
//! It is its own server (`support/own_server.rs`): `RUSTFLAGS="--cfg coral_fake_driver" cargo test
//! --features only-by-run-sh --test drafts_beside_h100_fp8` runs the first test alone, `-- --all`
//! runs all of them one behind the other, and `-- <part of a name>` those whose names have it.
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
#[path = "support/served_h100_fp8_speculative.rs"]
#[allow(dead_code, reason = "what the other program of this server asks for")]
mod served;
#[cfg(coral_fake_driver)]
pub use served::*;

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    const ALL: [(&str, own_server::Test); 9] = [
        ("beside_a_prompt_some_drafts_are_accepted", || {
            drafts_beside_prompt::beside(1, None)
        }),
        (
            "beside_a_prompt_the_judge_hears_each_fault",
            drafts_beside_prompt::the_judge_hears_each_fault,
        ),
        ("beside_a_prompt_all_drafts_are_accepted", || {
            drafts_beside_prompt::beside(0, None)
        }),
        ("beside_a_prompt_with_a_bound_of_4096_rows", || {
            drafts_beside_prompt::beside(1, Some(4_096))
        }),
        (
            "beside_a_prompt_one_client_leaves",
            drafts_beside_prompt::one_leaves,
        ),
        (
            "beside_a_prompt_chats_come_back_from_the_host",
            drafts_beside_prompt::from_the_host,
        ),
        (
            "keeps_first_behind_every_step_size",
            drafts_beside_prompt::keeps_first::behind_every_step_size,
        ),
        (
            "keeps_first_each_fault_is_heard",
            drafts_beside_prompt::keeps_first::each_fault_is_heard,
        ),
        (
            "nine_rows_beside_a_prompt_with_a_bound_of_4096_rows",
            || drafts_beside_prompt::beside_with_nine_rows(Some(4_096)),
        ),
    ];
    let more = std::env::args()
        .skip(1)
        .any(|a| a == "--all" || !a.starts_with("--"));
    own_server::one_behind_the_other(if more { &ALL } else { &ALL[..1] }, serve)
}

#[cfg(not(coral_fake_driver))]
fn main() {}
