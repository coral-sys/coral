//! **Every served plan of an MI210 passes the check of its card's tables, and a wrong row that a
//! plan reaches is refused by its build's name.** `card_tables_h100.rs` asks the same of the
//! H100's.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
#[path = "../support/served_plans.rs"]
#[allow(dead_code, reason = "the plans as their builder wrote them")]
mod served_plans;
#[path = "judge/tables.rs"]
#[allow(dead_code, reason = "one case is of the H100's collectives alone")]
mod tables;
use coral_backend_gpu_init::VendorOpener;
use tables::Card;

fn mi210() -> Card {
    Card {
        card: coral_kernel_mi210_declarations::card(),
        kernels: concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../std/kernels/mi210/kernels"
        ),
        takes: [1; 6],
    }
}

/// A start of an MI210 judges the card's tables: a vendor that gave none would open without a word.
#[test]
fn the_start_has_its_card() {
    let card = coral_device_mi210::Mi210Vendor::card().expect("the card that a start judges");
    assert_eq!(card.builds.len(), mi210().card.builds.len());
}

/// The targets that a test below asks, each by a test of its own, so that none waits for the plans
/// of the others.
const ASKED: &[&str] = &[
    "mi210",
    "mi210-drafter",
    "mi210-gemma3",
    "mi210-gemma3-pictures",
];

#[test]
fn mi210_passes() {
    tables::passes(&mi210(), "mi210");
}

#[test]
fn mi210_drafter_passes() {
    tables::passes(&mi210(), "mi210-drafter");
}

#[test]
fn mi210_gemma3_passes() {
    tables::passes(&mi210(), "mi210-gemma3");
}

#[test]
fn mi210_gemma3_pictures_passes() {
    tables::passes(&mi210(), "mi210-gemma3-pictures");
}

#[test]
fn every_listed_target_is_asked() {
    tables::every_listed_target_is_asked("mi210", ASKED);
}

#[test]
fn a_wrong_word_is_refused_where_a_plan_reaches_it() {
    tables::a_wrong_word_is_refused(&mi210(), "mi210");
}

#[test]
fn a_wrong_row_is_refused_where_a_plan_reaches_it() {
    tables::refuses_what_is_wrong(&mi210(), "mi210");
}

#[test]
fn a_wrong_row_is_refused_where_a_plan_of_mi210_drafter_reaches_it() {
    tables::refuses_what_is_wrong(&mi210(), "mi210-drafter");
}

#[test]
fn a_wrong_row_is_refused_where_a_plan_of_mi210_gemma3_reaches_it() {
    tables::refuses_what_is_wrong(&mi210(), "mi210-gemma3");
}

#[test]
fn a_wrong_row_is_refused_where_a_plan_of_mi210_gemma3_pictures_reaches_it() {
    tables::refuses_what_is_wrong(&mi210(), "mi210-gemma3-pictures");
}
