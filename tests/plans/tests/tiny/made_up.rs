//! The made-up kernels hold a plan to the operators and number formats that they were declared
//! with, and the test builders refuse a homes table without a row for each plan.
use coral_runtime_execution::session::homes::kept::Ragged;
use coral_plan_ir::data::DeploymentData;
use coral_plan_devices::declared::other_meaning;
use coral_test_plans::homes::{allocation_range_list, shared_allocation_ranges};
use coral_test_plans::made_up;
use coral_test_plans::tiny::paged::{build_paged, state_ranges, Linked};

/// Why the paged plans changed by `change` are not what their kernels were declared to be before
/// it.
fn refusal(change: impl FnOnce(&mut DeploymentData)) -> Option<&'static str> {
    let mut d = build_paged().expect("plans").deployment;
    state_ranges(&mut d);
    let origins = made_up::origins(&d).expect("origins");
    change(&mut d);
    made_up::undeclared::<Linked>(&d, origins)
}

#[test]
fn an_operator_or_a_format_of_another_name_is_not_the_declared_one() {
    assert_eq!(refusal(|_| {}), None);
    let op = refusal(|d| {
        d.policy
            .ops
            .iter_mut()
            .for_each(|r| r.id = format!("other/{}", r.id))
    });
    assert_eq!(op, Some(other_meaning()));
    let codec = refusal(|d| {
        d.policy
            .codecs
            .iter_mut()
            .for_each(|r| r.id = format!("other/{}", r.id))
    });
    assert_eq!(codec, Some(other_meaning()));
}

#[test]
#[should_panic(expected = "the homes table has one row for each plan")]
fn a_homes_table_without_a_row_for_each_plan_is_refused() {
    let d = build_paged().expect("plans").deployment;
    let of = shared_allocation_ranges(&d);
    let short: Ragged<usize> = of.iter().skip(1).collect();
    let _ = allocation_range_list(&d, &short);
}
