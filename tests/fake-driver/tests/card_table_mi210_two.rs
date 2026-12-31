//! **Llama 3.1 8B on two MI210s, whose kernels the card's own table declares**, on the fake GPU
//! (compiled only with `--cfg coral_fake_driver`): a whole start of the target over the source of
//! its root, chats whose later questions go on from kept pages, and the close. One layer at the
//! published widths, for a card has no kernel for others; the other programs of this server cut the
//! widths, and there the plans themselves say what a kernel is (`coral_test_plans::made_up`). So
//! this one alone holds the plans for two MI210s against what a real start asks, and serves by
//! them.
//!
//! What it does not show: a kernel's code, which is a stand-in, a token that a kernel computes, or
//! anything of the real RCCL.
//!
//! It is its own server (`support/own_server.rs`): `RUSTFLAGS="--cfg coral_fake_driver" cargo test
//! --features only-by-run-sh --test card_table_mi210_two`.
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
#[path = "support/card_table.rs"]
mod card_table;
#[cfg(coral_fake_driver)]
#[path = "support/served_mi210_two.rs"]
#[allow(dead_code, reason = "what the other programs of these servers ask for")]
mod served;
#[cfg(coral_fake_driver)]
pub use served::*;
/// The kernels that the root names, in the place of the made-up ones of the other programs.
#[cfg(coral_fake_driver)]
pub type Mi210Kernels = coral_test_plans::card_kernels::OfCard<real_mi210::Mi210Kernels>;

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    use mi210_server::{serve, LLAMA_WIDE, MODEL};
    own_server::main(
        &[("llama_is_served_and_the_cards_own_table_is_asked", || {
            card_table::chats(&[MODEL, LLAMA_WIDE, "--pages", "512"])
        })],
        |words| card_table::told(serve(words)),
    )
}

#[cfg(not(coral_fake_driver))]
fn main() {}
