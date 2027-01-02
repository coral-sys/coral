//! **Which checks `verify_plan` makes, by name.** `coral/tests/plans/tests/support/copy_plans.rs`
//! asks them one by one over plans that are too many for one run, so a check that comes here has to
//! come into its list too: this test is red until somebody has looked there.
#![allow(
    clippy::expect_used,
    reason = "integration test target: helpers fail the test loudly"
)]
use std::collections::BTreeSet;

const TEXT: &str = include_str!("../src/verify.rs");

/// The checks of `verify_plan`. `check_all` is that of the library's stores.
const CHECKS: &[&str] = &[
    "check_accesses_in_frame",
    "check_admissible",
    "check_aligned",
    "check_all",
    "check_cache_writes",
    "check_capture",
    "check_closed_blocks",
    "check_comms_whole",
    "check_conflicts",
    "check_copied_lists",
    "check_copies",
    "check_devices",
    "check_entries_carried",
    "check_entry_kinds",
    "check_entry_params_fixed",
    "check_exact_lens",
    "check_formats",
    "check_host_copies_meet",
    "check_host_launch_once",
    "check_host_one_writer",
    "check_host_reads",
    "check_host_static",
    "check_host_uses",
    "check_host_writes_fixed",
    "check_input_bounds",
    "check_joints_ordered",
    "check_joints_plain",
    "check_kept_buffer_parts",
    "check_kept_cells",
    "check_kept_named",
    "check_kept_picks",
    "check_kept_stated",
    "check_kept_whole",
    "check_key_forms",
    "check_model",
    "check_order_rule",
    "check_outputs",
    "check_pad_slices",
    "check_param_parts",
    "check_posts",
    "check_proposals",
    "check_reaching_int",
    "check_reaching_src",
    "check_reads_filled",
    "check_staged_tables",
    "check_static_bindings",
    "check_value_cells",
    "check_values",
];

#[test]
fn a_new_check_is_asked_check_by_check_too() {
    let from = TEXT
        .split_once("pub fn verify_plan_by<")
        .expect("verify_plan_by")
        .1;
    let body = from.split_once("\n}\n").expect("its end").0;
    let code = body.lines().filter(|l| !l.trim_start().starts_with("//"));
    assert_eq!(
        code.clone().filter(|l| l.contains("::check(")).count(),
        1,
        "the library's own check, `L::check`, alone has no name here"
    );
    let word = |c: char| !(c.is_alphanumeric() || c == '_');
    let made: BTreeSet<&str> = code
        .flat_map(|l| l.split(word))
        .filter(|w| w.starts_with("check_"))
        .collect();
    let named: BTreeSet<&str> = CHECKS.iter().copied().collect();
    assert_eq!(
        made, named,
        "add it to the lists of coral/tests/plans/tests/support/copy_plans.rs as well"
    );
}
