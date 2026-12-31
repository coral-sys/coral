//! A graph that reads a value so many steps back and not its own step's, and what the plan verifier
//! says of it. A test run of a proved check.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_units::key_forms::PORT_KEY;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_schema::load::LOAD_EDGE;
use coral_test_plans::made_up;
use external_state_plan::read_back;
use mamba2_run::Mamba;
use rwkv7_run::plans_with;
use rwkv7_run::served::Tiny;

/// What the check says of the plans where each kept value is read from `at.0` steps back to the one
/// before `at.1`. The model and the plans say the same, so it is not refused for another model; and
/// the kernels are declared from the plans, so they are not what refuses it.
fn checked(at: (u64, u64)) -> Option<Refusal> {
    let m = Mamba::model().expect("a model");
    let mut d = plans_with(&m, Mamba::catalog, 3)
        .unwrap_or_else(|e| panic!("the plans: {e}"))
        .deployment;
    let mut model = model_of(m.reference.data);
    let moved = (
        read_back(&mut model.graph, LOAD_EDGE, at),
        read_back(&mut d.reference_graph, LOAD_EDGE, at),
    );
    assert!(moved.0 > 0 && moved.0 == moved.1, "{moved:?}");
    made_up::refusal::<<Mamba as Tiny>::Library>(&model, &d)
        .unwrap_or_else(|e| panic!("the made-up kernels: {e}"))
}

#[test]
fn a_value_of_the_step_before_is_accepted() {
    assert_eq!(checked((1, 2)), None);
}

/// Two back alone, three back alone, and the last three without the step's own, which a value that
/// is made of its own older ones needs. The plan keeps its keys, which name the step before: this
/// plan is refused, and other keys are not tried.
#[test]
fn a_plan_that_keeps_its_keys_is_refused_further_back() {
    for at in [(2, 3), (3, 4), (1, 4)] {
        let refused = checked(at);
        let by = matches!(
            &refused,
            Some(Refusal::Failed {
                rule: Rule::KeyForms,
                cause: PORT_KEY,
                ..
            })
        );
        assert!(by, "{at:?}: {refused:?}");
    }
}
