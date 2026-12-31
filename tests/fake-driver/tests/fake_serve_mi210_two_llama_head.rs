//! **The server of Llama 3.1 on two MI210s with its trained draft head, on the fake GPU** (compiled
//! only with `--cfg coral_fake_driver`): whole starts of the target over the source of its root,
//! requests, and the close. Six layers, few tokens and the head; the steps, the passes and the
//! plans are the target's.
//!
//! What is asked: `support/trained_head_cases.rs`. The model's tokens are those of
//! `support/repeating_text.rs`, and the head's kernels are in `support/trained_head.rs`: what a
//! pass proposes follows from the tokens and places that the plan gives it. The first GPU makes the
//! draft tokens and the second gets them by the all-gather, which moves its bytes here.
//!
//! What it does not show: that a kernel computes a token, that the head's rows of numbers are the
//! right ones, that a collective adds the halves of two GPUs, how often a real head is right, or
//! anything of a time.
//!
//! It is its own server (`support/own_server.rs`): `RUSTFLAGS="--cfg coral_fake_driver" cargo test
//! --features only-by-run-sh --test fake_serve_mi210_two_llama_head [part of a name]`.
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
#[path = "support/trained_head_cases.rs"]
mod cases;
#[cfg(coral_fake_driver)]
#[path = "support/trained_head.rs"]
mod trained_head;
#[cfg(coral_fake_driver)]
#[path = "support/held_steps.rs"]
mod held_steps;
#[cfg(coral_fake_driver)]
#[path = "support/two_gpus/widths.rs"]
#[allow(dead_code, reason = "the small models of other programs")]
mod small_widths;
/// The small widths, where the model's tokens are those of the one with a draft head.
#[cfg(coral_fake_driver)]
mod widths {
    pub use crate::small_widths::*;
    pub const VOCAB: u64 = HEAD_VOCAB;
}

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    own_server::main(&cases::ALL, |words| {
        let [name, hold, more @ ..] = trained_head::install(&trained_head::MI210, words)? else {
            return Err("--hold and a file".into());
        };
        if name != "--hold" {
            return Err(format!("{name}: --hold comes behind the head"));
        }
        held_steps::by(hold, &mi210_server::IN_FRONT)?;
        // One GPU sends the draft tokens to the other as numbers of this type.
        coral_ffi_fakes::rccl::move_gathers(coral_backend_hip::rccl::RCCL_INT32);
        // The next pass reads them in the same step.
        coral_ffi_fakes::rccl::behind::work_waits_for_gathers();
        mi210_server::serve_small(mi210_server::llama_with_head()?, false, more)
    })
}

#[cfg(not(coral_fake_driver))]
fn main() {}

/// The requests. They take six of the small model's blocks whose texts have no repeat: so requests
/// share such a text, and few that run together have the same place in it. As many run at once as
/// the smallest and the largest steps with a draft token are for, and some between; then chats go
/// on, texts with draft tokens of their own alone, both together, and prompts of more tokens than
/// the head attends to.
#[cfg(coral_fake_driver)]
fn asked() -> Vec<Vec<cases::Asked>> {
    let new = [7, 15, 23, 31, 39, 47];
    let one = |i: usize| (new[i % 6], 5 + i as u64 % 7, 40 - i as u64 % 3);
    let mut all: Vec<Vec<cases::Asked>> = [1, 2, 3, 7, 8, 15, 16, 31, 32]
        .map(|n| (0..n).map(one).collect())
        .into();
    all.push(new.map(|block| (block, 50, 13)).into());
    all.push(vec![(0, 20, 61), (1, 24, 60), (2, 30, 50), (3, 21, 40)]);
    let mut both: Vec<_> = (0..4).map(one).collect();
    both.extend([(0, 100, 61), (6, 1_290, 60), (5, 1_283, 60), (14, 700, 50)]);
    all.push(both);
    // A prompt longer than what the head attends to, read whole in one step and ending where a page
    // ends, beside two that want draft tokens: no pass of one row a request has a row for it, and
    // its window lies at its end.
    all.push(vec![one(0), one(1), (22, 2_304, 40)]);
    all.push(vec![(8, 2_430, 40)]);
    // A prompt alone for each large step, as long as the step and of a text that no other has:
    // which rows the lines above bring together hangs on the order in which their requests come.
    let alone = sizes().into_iter().filter(|n| (96..=2_048).contains(n));
    all.extend(
        alone
            .zip((160..).step_by(8))
            .map(|(n, block)| vec![(block, n, 20)]),
    );
    all.push(vec![(8, 2_600, 40), (9, 300, 30), (10, 600, 30)]);
    all
}

/// The step sizes of the target on two GPUs that these requests need, whatever the draft tokens
/// are: not those of one row a request, which no step with a draft token takes, and not the one of
/// two rows.
#[cfg(coral_fake_driver)]
fn sizes() -> std::collections::BTreeSet<u64> {
    let of = (coral_llama31_mi210::drafter::MI210_DRAFTER.catalog)();
    let classes = of.classes_on(2).unwrap_or_default();
    classes
        .iter()
        .filter(|c| c.tokens >= 4 && c.requests < c.tokens)
        .map(|c| c.tokens)
        .collect()
}

/// A page has 16 places.
#[cfg(coral_fake_driver)]
const SERVED: cases::Served = cases::Served {
    options: &["--pages", "1024"],
    asked,
    most: 3,
    // A pass is made for one of these numbers, the next one up from those who want it.
    passes: &[3, 7, 15, 31, 32],
    sizes,
};
