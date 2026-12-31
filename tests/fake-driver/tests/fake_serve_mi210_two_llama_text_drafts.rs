//! **The server of Llama 3.1 on two MI210s with draft tokens from each request's own text, on the
//! fake GPU** (compiled only with `--cfg coral_fake_driver`): a whole start of `coral serve mi210`
//! with what its root picks, requests, and the close. One layer and few tokens; the steps and the
//! plans are the target's. It is `fake_serve_mi210_text_drafts.rs` on two GPUs.
//!
//! No kernel runs but the sampler, which has a body here (`support/repeating_text.rs`): the token
//! after a row follows from the token that the row took in and its place. A request's text stays in
//! a block of tokens of its own, and the block says how the text repeats: so in each case it is
//! known whether the look-up finds the right draft tokens, wrong ones, some of both or none. The
//! fake GPU says of each step whose row took in how many draft tokens, and how many of them were
//! right.
//!
//! What is asked, and of which servers: `support/text_draft_cases.rs`. Each case has a test of its
//! own name.
//!
//! What it does not show: that a kernel computes a token, that a collective adds the halves of two
//! GPUs, how often a real text repeats itself, or anything of a time.
//!
//! It is its own server (`support/own_server.rs`): `RUSTFLAGS="--cfg coral_fake_driver" cargo test
//! --features only-by-run-sh --test fake_serve_mi210_two_llama_text_drafts [part of a name]`.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a program that is read by its lines"
)]

#[cfg(coral_fake_driver)]
extern crate coral_device_mi210 as real_mi210;
#[cfg(coral_fake_driver)]
extern crate self as coral_device_mi210;

// What the roots name of their startup, and take from this program.
#[cfg(coral_fake_driver)]
pub use mi210_server::Mi210Target;
#[cfg(coral_fake_driver)]
pub use real_mi210::{a_step_is_late, constants, look_first, pins};
/// The kernels that the roots name: made up from their plans, whose stand-ins no card declares.
pub use coral_test_plans::made_up::Kernels as Mi210Kernels;

/// The root, by its own source.
#[cfg(coral_fake_driver)]
#[path = "support/root_mi210_lm.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "a root's calls and names that this program does not use"
)]
mod root;

#[cfg(coral_fake_driver)]
#[path = "support/fake_server.rs"]
mod fake_server;
#[cfg(coral_fake_driver)]
#[path = "support/mi210_server.rs"]
#[allow(dead_code, reason = "the servers on two GPUs")]
mod mi210_server;
#[cfg(coral_fake_driver)]
#[path = "support/own_server.rs"]
#[allow(dead_code, reason = "the starts that are refused")]
mod own_server;
#[cfg(coral_fake_driver)]
#[path = "support/repeating_text.rs"]
mod story;
#[cfg(coral_fake_driver)]
#[path = "support/text_draft_cases.rs"]
mod cases;
#[cfg(coral_fake_driver)]
#[path = "support/two_gpus/widths.rs"]
#[allow(dead_code, reason = "the small models of other programs")]
mod widths;

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    own_server::main(&cases::ALL, |words| {
        cases::serve(words, &mi210_server::IN_FRONT, |more| {
            mi210_server::serve_small(mi210_server::llama(1, SERVED.gpus)?, false, more)
        })
    })
}

#[cfg(not(coral_fake_driver))]
fn main() {}

/// What the cases ask. A page has 16 places.
#[cfg(coral_fake_driver)]
const SERVED: cases::Served = cases::Served {
    target: &coral_llama31_mi210::MI210_TWO,
    gpus: 2,
    options: &["--pages", "128"],
    places: 128 * 16,
    drafts: 5,
    all: &["--draft-tokens", "5,1"],
};
