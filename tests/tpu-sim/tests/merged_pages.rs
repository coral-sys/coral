//! Pages that change hands, with plans of eight ranks whose units are merged: the tests of
//! `both/pages.rs`, in a process of their own.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tpu_sim::small::MergedInRanks as Model;
use coral_tpu_sim::sure::Sure;

#[path = "both/pages.rs"]
mod both;

/// A seed and a length of each prompt.
const PROMPTS: [(u64, usize); 10] = [
    (40_004, 44),
    (41_013, 41),
    (42_017, 38),
    (43_013, 35),
    (44_135, 43),
    (45_067, 37),
    (46_005, 42),
    (47_106, 39),
    (48_025, 36),
    (49_047, 44),
];

/// The prompts, each with the 8 words behind it.
fn prompts() -> Vec<Sure> {
    Sure::all(PROMPTS, 8).to_vec()
}
