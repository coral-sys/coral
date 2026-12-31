//! **The server of DeepSeek-V2-Lite on one H100 with its trained draft head, on the fake NVIDIA
//! driver** (compiled only with `--cfg coral_fake_driver`): whole starts of the target over the
//! source of its root, requests, and the close. Three of the 27 layers, one dense and two with
//! experts, and the head, all at the published widths; the steps, the passes and the plans are the
//! target's.
//!
//! The model's tokens are those of `support/repeating_text.rs`, and the head's kernels are in
//! `support/trained_head.rs`: what a pass proposes follows from the tokens and places that the plan
//! gives it. A client gets the model's own tokens whatever the head proposes, and by the model's
//! steps the tests count how many draft tokens were accepted.
//!
//! The faults of a start are not asked here: `starts_h100.rs` plants them in the same root, by the
//! same source.
//!
//! What it does not show: that a kernel computes a token, that the head's rows of numbers are the
//! right ones, how often a real head is right, or anything of a time.
//!
//! It is its own server (`support/own_server.rs`): `RUSTFLAGS="--cfg coral_fake_driver" cargo test
//! --features only-by-run-sh --test fake_serve_h100_deepseek_head [part of a name]`.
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
use coral_fake_driver::h100::deepseek_head as small;

#[cfg(coral_fake_driver)]
#[path = "support/fake_server.rs"]
mod fake_server;
#[cfg(coral_fake_driver)]
#[path = "support/h100_server.rs"]
#[allow(dead_code, reason = "the faults that starts_h100.rs alone asks for")]
mod h100_server;
#[cfg(coral_fake_driver)]
#[path = "support/own_server.rs"]
#[allow(dead_code, reason = "the other ways to run a program's tests")]
mod own_server;
#[cfg(coral_fake_driver)]
#[path = "support/repeating_text.rs"]
mod story;
#[cfg(coral_fake_driver)]
#[path = "support/trained_head.rs"]
mod trained_head;

#[cfg(coral_fake_driver)]
#[path = "support/trained_head_cases.rs"]
mod cases;

/// What `story` asks of a model: the tokens of its vocabulary, which tell the embedding from the
/// table of a step's rows.
#[cfg(coral_fake_driver)]
mod widths {
    pub const VOCAB: u64 = 102_400;
}

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    own_server::main(&cases::ALL, |words| {
        story::install();
        h100_server::serve(trained_head::install(&trained_head::H100, words)?)
    })
}

#[cfg(not(coral_fake_driver))]
fn main() {}

/// The requests, those of a line at once: as many as the smallest and the largest steps with a
/// draft token are for, and some between, each with a text of its own that has no token twice; then
/// texts with draft tokens of their own alone, both together with prompts of more tokens than the
/// head attends to, of which two end where a page ends, so that nobody drafts for them beside
/// requests that do, and chats that go on.
#[cfg(coral_fake_driver)]
fn asked() -> Vec<Vec<cases::Asked>> {
    let mut block = 7;
    let mut new = |n: u64| -> Vec<cases::Asked> {
        let one = |i: u64| {
            let of = (block, 5 + i % 7, 40 - i % 3);
            block += 8;
            of
        };
        (0..n).map(one).collect()
    };
    let mut all: Vec<_> = [1, 2, 3, 7, 8, 15, 23, 31, 32].map(&mut new).into();
    let mut both = new(4);
    both.extend([(0, 100, 61), (6, 1_296, 60), (5, 1_283, 60), (14, 704, 50)]);
    all.push(vec![(0, 20, 61), (1, 24, 60), (2, 30, 50), (3, 21, 40)]);
    all.push(both);
    all.push(vec![(6, 1_400, 40)]);
    all.push(vec![(8, 1_500, 40)]);
    all.push(vec![(9, 300, 30), (10, 600, 30)]);
    // A prompt alone for each large step, as long as the step and of a text that no other has:
    // which rows the lines above bring together hangs on the order in which their requests come.
    let alone = sizes().into_iter().filter(|n| (96..=4_096).contains(n));
    all.extend(
        alone
            .zip((160..).step_by(8))
            .map(|(n, block)| vec![(block, n, 20)]),
    );
    all
}

/// The step sizes of the target that these requests need whatever the draft tokens are: one of
/// fewer rows hangs on how those of a text fall, and one of more needs a longer prompt than the
/// pages here have.
#[cfg(coral_fake_driver)]
fn sizes() -> std::collections::BTreeSet<u64> {
    let of = (coral_deepseek2_h100::drafter::H100_DEEPSEEK_DRAFTER.catalog)();
    let classes = of.classes_on(1).unwrap_or_default();
    classes
        .iter()
        .map(|c| c.tokens)
        .filter(|n| (8..=4_096).contains(n))
        .collect()
}

#[cfg(coral_fake_driver)]
const SERVED: cases::Served = cases::Served {
    options: &["--pages", "320"],
    asked,
    most: coral_deepseek2_h100::drafter::DRAFTS_BEHIND,
    passes: &[3, 7, 15, 23, 31, 32],
    sizes,
};
