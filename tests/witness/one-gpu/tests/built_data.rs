//! **The plan data of `coral_witness_one_gpu::built` is what the servers' plan builder makes of the
//! same model**, compared field by field. And the plan verifier accepts it.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test: a broken setup must stop it"
)]
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::read::checked;
use coral_test_plans::tiny::embed;
use coral_witness_one_gpu::built::data::{deployment, model};
use coral_witness_one_gpu::built::linked::OneLinked;

#[path = "support/fields.rs"]
mod fields;
use fields::differences;

/// The tokens of the model.
const TOKENS: u64 = 2;

#[test]
fn the_builder_makes_this_plan() {
    let plans = embed::built(TOKENS).expect("the builder takes the model");
    let other = differences(&deployment(), &checked(&plans.deployment));
    assert!(
        other.is_empty(),
        "this crate's data, then the builder's: {other:#?}"
    );
}

#[test]
fn the_model_is_that_one() {
    let reference = embed::model(TOKENS).expect("the model");
    let other = differences(&model(), &model_of(reference.data));
    assert!(
        other.is_empty(),
        "this crate's model, then the builder's: {other:#?}"
    );
}

#[test]
fn the_plan_verifier_accepts_it() {
    assert_eq!(
        verify_plan::<OneLinked>(&model(), &deployment()).err(),
        None
    );
}

/// The comparison sees one field more or less: a kernel without its launch, a byte of a digest, a
/// hint, the order of two plans.
#[test]
fn a_changed_plan_is_another_one() {
    let changed = |change: fn(&mut coral_plan_ir::data::DeploymentData)| {
        let mut d = deployment();
        change(&mut d);
        !differences(&deployment(), &d).is_empty()
    };
    assert!(!changed(|_| {}));
    assert!(changed(|d| {
        d.contracts[1].events[0].launches.pop();
    }));
    assert!(changed(
        |d| d.contracts[0].events[0].launches[0].digest[31] ^= 1
    ));
    assert!(changed(|d| {
        d.plans[0].hints.pop();
    }));
    assert!(changed(|d| d.plans.swap(0, 1)));
}
