//! **What a server's start asks of the plans of eight ranks on one device** (`check_uses`,
//! `check_placement` of `coral-server-startup`), on Llama 3.1 8B with whole arrays: what the
//! builder says of its plans fits them, each lasting buffer has one place in all of them, and the
//! device holds the pages of all ranks. No session opens here and nothing runs.
use crate::Of;
use crate::plans::{PLANS, RANKS};
use coral_llama31_tpu::Form;
use coral_server_startup::check_uses;
use coral_test_plans::start::check_placement;

#[test]
fn a_start_takes_eight_ranks_on_one_device() {
    let p = &*PLANS;
    assert!(p.deployment.plans.iter().all(|p| p.captured.is_none()));
    assert_eq!(
        p.deployment.devices.len(),
        3,
        "a host, the device, the reading host"
    );
    let said = p.uses().unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(check_uses(&p.deployment, &said), Ok(()));
    // The parts of a page on the device are the page: its positions of 32 layers, each the keys and
    // the values of 8 heads of 128 numbers of 16 bits.
    assert_eq!(
        said.stores[0].unit_bytes,
        Of::PAGE_ROWS * 32 * 2 * 8 * 128 * 2
    );
    let sizing = [Of::PAGES as i64, 0, 0, 0, Of::REQUESTS as i64];
    let held = check_placement(p, &sizing, 1, u64::MAX).unwrap_or_else(|e| panic!("{e}"));
    println!("START eight ranks: {}", held.report[0]);
    assert!(held.bytes >= said.stores[0].unit_bytes * Of::PAGES);
}

/// Planted: a page's bytes of one rank alone. A start that believed it would promise eight times
/// the pages that fit.
#[test]
fn a_page_of_one_rank_alone_is_refused() {
    let p = &*PLANS;
    let mut said = p.uses().unwrap_or_else(|e| panic!("{e}"));
    said.stores[0].unit_bytes /= RANKS as u64;
    let why = check_uses(&p.deployment, &said).expect_err("a refusal");
    assert!(
        why.contains("bytes on a GPU by the builder's word"),
        "{why}"
    );
}
