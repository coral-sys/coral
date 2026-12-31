//! What a recording of a server's steps lacks is named, size by size: the rule of
//! `record_h100_deepseek4`, asked here without a server.
#[path = "support/recorded_sizes.rs"]
mod recorded_sizes;
use recorded_sizes::lacking;

fn sizes() -> Vec<String> {
    ["6 rows", "48 rows", "192 rows"].map(String::from).to_vec()
}

/// Every size is there, in any order, one of them in two graphs; and a drafter's plan behind them.
const WHOLE: &str = "ALLOC 4096 8192\nSTEP 0 plan 2 calls 211\nK 0 0 embed 1,1,1\nSTEP 1 plan 2 calls 4\nSTEP 2 plan 1 calls 215\nSTEP 3 plan 27 calls 167\nSTEP 4 plan 0 calls 215\n";

#[test]
fn a_whole_recording_lacks_nothing() {
    assert!(lacking(WHOLE, &sizes()).is_empty());
}

/// Planted: the steps of one size are left out, as in a recording whose last request ended too
/// soon. The number of steps does not show it: four are left, and three sizes were asked for.
#[test]
fn a_size_without_a_step_is_named() {
    let short = WHOLE.replace("STEP 4 plan 0 calls 215\n", "");
    assert_eq!(short.lines().filter(|l| l.starts_with("STEP ")).count(), 4);
    assert_eq!(lacking(&short, &sizes()), ["6 rows"]);
}

/// Plan 27 is not plan 2, and a call's line names no plan.
#[test]
fn a_plan_is_told_by_its_whole_number() {
    let steps = "STEP 0 plan 27 calls 167\nK 1 0 plan 2,1,1\n";
    assert_eq!(lacking(steps, &sizes()), sizes());
    assert_eq!(lacking("", &sizes()), sizes());
}
