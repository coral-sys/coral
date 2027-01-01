//! A row whose numbers are no numbers ends its own request alone, with the small DeepSeek over
//! eight ranks and one program a step: the tests of `both/sick.rs`, in a process of their own. Here
//! a sick row leaves a sick latent and a sick key in the pool, and scores that are no numbers
//! choose experts.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_backend_compiled_driver::arrays::Element;
use coral_tpu_sim::deepseek::WholeDeepSeek as Model;
use coral_tpu_sim::model::prompt;
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::telling::SeenResults;

#[path = "both/sick.rs"]
mod both;

/// The embedding as a program takes it, and its width.
const EMBEDDING: (Element, u64) = (Element::Bf16, 32);

/// Prompts that may be asked, of the lengths `lengths`, each by the first seed from `first` on that
/// gives one, with `n` words.
fn sures(first: u64, lengths: &[usize], n: usize) -> Vec<Sure> {
    let mut seeds = first..first + 5_000;
    let one = |long: &usize| {
        let found = seeds.find_map(|s| Sure::by::<Model>(prompt(s, *long), n).ok());
        found.expect("a prompt that may be asked")
    };
    lengths.iter().map(one).collect()
}

fn well() -> Vec<Sure> {
    sures(60_000, &[3, 8, 7], 8)
}

/// New prompts, some of whose pages were a sick request's.
fn later() -> Vec<Sure> {
    sures(70_000, &[4, 5, 3, 6], 4)
}

/// This model has no states.
fn looked(seen: &SeenResults) {
    assert_eq!(seen.taken_again, 0);
}

/// Whether every chip has the words that were picked, or the first one alone.
const PICKS_ON_EVERY_CHIP: bool = true;
