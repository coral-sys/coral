//! **The servers of the targets for two MI210s, on the fake GPU** (compiled only with
//! `--cfg coral_fake_driver`): Gemma 3 27B, which `coral serve` lists for two GPUs alone, and Llama
//! 3.1 8B on `--gpus 0,1`. Each is a whole start over the source of its root, chats whose later
//! questions go on from kept pages (`support/chats_again.rs`), and the close. Two layers of each
//! model, of Gemma one behind its window of 1,024 words and one that sees all, with few tokens;
//! Gemma comes as served, with a store of its own for the sliding-window layers, whose pages the
//! two GPUs keep by halves; Gemma's other widths are the published ones.
//!
//! What it does not show: that a kernel computes a token, that a collective adds the halves of two
//! GPUs, or anything of the real RCCL.
//!
//! It is its own server (`support/own_server.rs`): `RUSTFLAGS="--cfg coral_fake_driver" cargo test
//! --features only-by-run-sh --test fake_serve_mi210_two [part of a name]`. What a chat with
//! pictures is answered is asked in `pictures_mi210_two.rs`, and who comes while others write long
//! answers in `newcomers_mi210_two.rs`, so that the starts share out their seconds.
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
#[path = "support/short_questions.rs"]
mod short_questions;
#[cfg(coral_fake_driver)]
#[path = "support/kept_in_line.rs"]
mod kept_in_line;

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    use chats_again::{go_on, ALIKE_AT_ONCE};
    use mi210_server::{serve, GEMMA3, GEMMA3_BY_ARRIVAL, LLAMA, MODEL, PICTURES};
    const GEMMA3S: [&str; 4] = [MODEL, GEMMA3, "--pages", "512"];
    /// Room for a prompt of 40,000 tokens, 2,500 pages, and for 31 short ones beside it with 256
    /// words, 16 pages, to spare for each of the 32.
    const fn roomy(model: &'static str) -> [&'static str; 4] {
        [MODEL, model, "--pages", "3500"]
    }
    const PICTURED: [&str; 4] = [MODEL, PICTURES, "--pages", "512"];
    const LLAMAS: [&str; 4] = [MODEL, LLAMA, "--pages", "512"];
    /// A request that names no length has the model's whole context on each of the three servers,
    /// and one of just that length is taken.
    fn requests_without_a_length() -> Result<(), std::io::Error> {
        for args in [&GEMMA3S, &PICTURED, &LLAMAS] {
            let running = own_server::start(args)?;
            fake_server::takes_the_longest(&running)?;
            let (last, code, _) = running.stop()?;
            assert_eq!(code, Some(0), "{args:?}: {last}");
        }
        Ok(())
    }
    own_server::main(
        &[
            ("gemma3_is_served_on_two_mi210s", || {
                go_on(ALIKE_AT_ONCE, &GEMMA3S)
            }),
            ("llama_is_served_on_two_mi210s", || {
                go_on(ALIKE_AT_ONCE, &LLAMAS)
            }),
            (
                "a_request_without_a_length_is_taken",
                requests_without_a_length,
            ),
            ("a_conversation_that_waits_keeps_its_text", || {
                const DETAILS: &str = "--enable-prompt-tokens-details";
                kept_in_line::keeps_its_text(&[MODEL, LLAMA, "--pages", "1024", DETAILS, "on"])
            }),
            ("short_questions_pass_a_long_prompt", || {
                short_questions::pass(&roomy(GEMMA3), &roomy(GEMMA3_BY_ARRIVAL))
            }),
        ],
        serve,
    )
}

#[cfg(not(coral_fake_driver))]
fn main() {}
