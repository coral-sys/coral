//! **Every served plan of an H100 passes the check of its card's tables, and a wrong row that a
//! plan reaches is refused by its build's name.**
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
#[path = "../support/served_plans.rs"]
#[allow(dead_code, reason = "the plans as their builder wrote them")]
mod served_plans;
#[path = "judge/tables.rs"]
mod tables;
use coral_backend_gpu_init::VendorOpener;
use tables::Card;

fn h100() -> Card {
    Card {
        card: coral_kernel_h100_declarations::card(),
        kernels: concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../std/kernels/h100/kernels"
        ),
        // cuBLASLt takes a matrix at 16 bytes and its workspace at 256.
        takes: [16, 16, 16, 1, 256, 1],
    }
}

/// A start of an H100 judges the card's tables: a vendor that gave none would open without a word.
#[test]
fn the_start_has_its_card() {
    let card = coral_device_h100::H100Vendor::card().expect("the card that a start judges");
    assert_eq!(card.builds.len(), h100().card.builds.len());
}

/// The targets that a test below asks, each by a test of its own, so that none waits for the plans
/// of the others.
const ASKED: &[&str] = &[
    "h100",
    "h100-deepseek-v2",
    "h100-deepseek-v2-drafter",
    "h100-deepseek4-drafts",
    "h100-qwen36",
    "h100-qwen36-fp8",
    "h100-qwen36-fp8-mtp",
];

#[test]
fn h100_passes() {
    tables::passes(&h100(), "h100");
}

#[test]
fn h100_deepseek_v2_passes() {
    tables::passes(&h100(), "h100-deepseek-v2");
}

#[test]
fn h100_deepseek_v2_drafter_passes() {
    tables::passes(&h100(), "h100-deepseek-v2-drafter");
}

#[test]
fn h100_deepseek4_drafts_passes() {
    tables::passes(&h100(), "h100-deepseek4-drafts");
}

#[test]
fn h100_qwen36_passes() {
    tables::passes(&h100(), "h100-qwen36");
}

#[test]
fn h100_qwen36_fp8_passes() {
    tables::passes(&h100(), "h100-qwen36-fp8");
}

#[test]
fn h100_qwen36_fp8_mtp_passes() {
    tables::passes(&h100(), "h100-qwen36-fp8-mtp");
}

#[test]
fn every_listed_target_is_asked() {
    tables::every_listed_target_is_asked("h100", ASKED);
}

#[test]
fn a_wrong_word_is_refused_where_a_plan_reaches_it() {
    tables::a_wrong_word_is_refused(&h100(), "h100-qwen36-fp8");
}

#[test]
fn a_wrong_row_is_refused_where_a_plan_reaches_it() {
    tables::refuses_what_is_wrong(&h100(), "h100");
}

#[test]
fn a_wrong_row_is_refused_where_a_plan_of_h100_deepseek_v2_reaches_it() {
    tables::refuses_what_is_wrong(&h100(), "h100-deepseek-v2");
}

#[test]
fn a_wrong_row_is_refused_where_a_plan_of_h100_deepseek_v2_drafter_reaches_it() {
    tables::refuses_what_is_wrong(&h100(), "h100-deepseek-v2-drafter");
}

#[test]
fn a_wrong_row_is_refused_where_a_plan_of_h100_deepseek4_drafts_reaches_it() {
    tables::refuses_what_is_wrong(&h100(), "h100-deepseek4-drafts");
}

#[test]
fn a_wrong_row_is_refused_where_a_plan_of_h100_qwen36_reaches_it() {
    tables::refuses_what_is_wrong(&h100(), "h100-qwen36");
}

#[test]
fn a_wrong_row_is_refused_where_a_plan_of_h100_qwen36_fp8_reaches_it() {
    tables::refuses_what_is_wrong(&h100(), "h100-qwen36-fp8");
}

#[test]
fn a_wrong_row_is_refused_where_a_plan_of_h100_qwen36_fp8_mtp_reaches_it() {
    tables::refuses_what_is_wrong(&h100(), "h100-qwen36-fp8-mtp");
}

#[test]
fn a_collective_that_shares_its_code_with_one_that_no_contract_names_is_taken() {
    tables::takes_a_collective_that_shares_its_code(
        &h100(),
        "h100-deepseek4-drafts",
        "nccl_all_reduce_sum_h4096_bf16",
        "nccl_all_reduce_sum_h5376_bf16",
    );
}
