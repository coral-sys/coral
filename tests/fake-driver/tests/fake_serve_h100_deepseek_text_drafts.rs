//! **The server of DeepSeek-V2-Lite on one H100 with draft tokens from each request's own text, on
//! the fake NVIDIA driver** (compiled only with `--cfg coral_fake_driver`): whole starts of
//! `coral serve h100-deepseek-v2` over the source of its root, requests, and the close. Three of
//! the 27 layers, one dense and two with experts, at the published widths; the steps and the plans
//! are the target's.
//!
//! No kernel runs but the sampler, which has a body here (`support/repeating_text.rs`). What is
//! asked, and of which servers: `support/text_draft_cases.rs`.
//!
//! What it does not show: that a kernel computes a token, how often a real text repeats itself, or
//! anything of a time.
//!
//! It is its own server (`support/own_server.rs`): `RUSTFLAGS="--cfg coral_fake_driver" cargo test
//! --features only-by-run-sh --test fake_serve_h100_deepseek_text_drafts [part of a name]`.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a program that is read by its lines"
)]

#[cfg(coral_fake_driver)]
extern crate coral_device_h100 as real_h100;
#[cfg(coral_fake_driver)]
extern crate self as coral_device_h100;

// What the root names of its startup, and takes from this program.
#[cfg(coral_fake_driver)]
pub use h100_server::H100Target;
#[cfg(coral_fake_driver)]
pub use real_h100::{a_step_is_late, constants, pins, unlisted_driver, untested_driver};
/// The kernels that the root names: made up from its plans, whose stand-ins no card declares.
pub use coral_test_plans::made_up::Kernels as H100Kernels;

/// The root that this program's server runs, by its own source.
#[cfg(coral_fake_driver)]
#[path = "support/root_h100_lm.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "a root's calls and names that this program does not use"
)]
mod root;
#[cfg(coral_fake_driver)]
use coral_fake_driver::h100::deepseek as small;

#[cfg(coral_fake_driver)]
#[path = "support/text_draft_cases.rs"]
mod cases;
#[cfg(coral_fake_driver)]
#[path = "support/fake_server.rs"]
mod fake_server;
#[cfg(coral_fake_driver)]
#[path = "support/h100_server.rs"]
#[allow(dead_code, reason = "the faults that starts_h100.rs alone asks for")]
mod h100_server;
#[cfg(coral_fake_driver)]
#[path = "support/own_server.rs"]
#[allow(dead_code, reason = "the starts that are refused")]
mod own_server;
#[cfg(coral_fake_driver)]
#[path = "support/repeating_text.rs"]
mod story;

/// What `story` asks of a model: the tokens of its vocabulary, which tell the embedding from the
/// table of a step's rows.
#[cfg(coral_fake_driver)]
mod widths {
    pub const VOCAB: u64 = 102_400;
}

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    own_server::main(&cases::ALL, |words| {
        cases::serve(words, &h100_server::IN_FRONT, |more| {
            story::install();
            h100_server::serve(more)
        })
    })
}

#[cfg(not(coral_fake_driver))]
fn main() {}

/// What the cases ask. A page has 16 places.
#[cfg(coral_fake_driver)]
const SERVED: cases::Served = cases::Served {
    target: &coral_deepseek2_h100::H100_DEEPSEEK,
    gpus: 1,
    options: &["--pages", "128"],
    places: 128 * 16,
    drafts: 7,
    all: &["--draft-tokens", "7,1"],
};
