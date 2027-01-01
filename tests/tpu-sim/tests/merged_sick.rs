//! A row whose numbers are no numbers ends its own request alone, with plans of eight ranks whose
//! units are merged: the tests of `both/sick.rs`, in a process of their own.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_backend_compiled_driver::arrays::Element;
use coral_tpu_sim::small::MergedInRanks as Model;
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::telling::SeenResults;

#[path = "both/sick.rs"]
mod both;

/// The embedding as a program takes it, and its width.
const EMBEDDING: (Element, u64) = (Element::U16, 128);

/// Whether every chip has the words that were picked, or the first one alone.
const PICKS_ON_EVERY_CHIP: bool = true;

fn well() -> Vec<Sure> {
    Sure::all([(3_014, 3), (4_010, 8), (6_011, 17)], 8).to_vec()
}

/// One of the well ones once more.
fn later() -> Vec<Sure> {
    well()[..1].to_vec()
}

/// This model has no states and no choices.
fn looked(seen: &SeenResults) {
    assert!(seen.taken_again == 0 && seen.lists.is_empty());
}
