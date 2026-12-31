//! **The shared experts in two halves on one device**, each as wide as a routed expert, for a
//! kernel that takes them as two experts more: the plan check takes both parts of a split on one
//! rank, refuses halves that are exchanged, and the plans give the published tokens.
use crate::published::cases;
use crate::session::{as_is, right, side_by_side, with_plans};
use coral_test_plans::libraries::LmLibrary;
use coral_plan_ir::data::DeploymentData;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::deepseek::{
    config, plans, plans_in_halves, published_sizes, reference, reference_at, CLASSES, ONE,
};

fn refusal(d: &DeploymentData) -> Option<String> {
    let model = model_of(reference(1).expect("the model").data);
    verify_plan::<LmLibrary>(&model, d)
        .err()
        .map(|e| format!("{e:?}"))
}

#[test]
fn verify_plan_accepts_both_halves_on_one_device() {
    let halves = plans_in_halves(config(1).expect("a configuration"), &CLASSES)
        .unwrap_or_else(|e| panic!("no plans: {e}"));
    let whole = plans(1, &CLASSES).unwrap_or_else(|e| panic!("no plans: {e}"));
    assert!(
        halves.deployment.plans[0].units.len() > whole.deployment.plans[0].units.len(),
        "nothing was split"
    );
    assert_eq!(refusal(&halves.deployment), None);
}

/// The two halves of one weight exchanged, and of no other: a row of the activation would be the
/// gate's of one half times the up's of the other.
#[test]
fn verify_plan_refuses_halves_that_are_exchanged() {
    let halves = plans_in_halves(config(1).expect("a configuration"), &ONE)
        .unwrap_or_else(|e| panic!("no plans: {e}"));
    let d = &halves.deployment;
    let weights = &model_of(reference(1).expect("the model").data).weights;
    let node = weights
        .iter()
        .find(|w| {
            w.tensors
                .iter()
                .any(|t| t.name.ends_with("1.mlp.shared_experts.up_proj.weight"))
        })
        .expect("a weight")
        .node;
    let mut wrong = d.clone();
    let mut seen = vec![];
    for u in &mut wrong.plans[0].units {
        for t in u.binding.inputs.iter_mut().filter(|t| t.node.base == node) {
            seen.push(t.node.sub);
        }
    }
    seen.sort_unstable();
    seen.dedup();
    let [a, b] = seen[..] else {
        panic!("the weight is read as {seen:?}")
    };
    for u in &mut wrong.plans[0].units {
        for t in u.binding.inputs.iter_mut().filter(|t| t.node.base == node) {
            t.node.sub = if t.node.sub == a { b } else { a };
        }
    }
    let why = refusal(&wrong).expect("a refusal");
    assert!(why.contains("the contract's op and inputs"), "{why}");
}

#[test]
fn verify_plan_accepts_the_halves_at_the_published_sizes() {
    let config = published_sizes().expect("the configuration");
    let plans = plans_in_halves(config.clone(), &ONE).unwrap_or_else(|e| panic!("no plans: {e}"));
    let model = model_of(reference_at(config).expect("the model").data);
    assert_eq!(
        verify_plan::<LmLibrary>(&model, &plans.deployment)
            .err()
            .map(|e| format!("{e:?}")),
        None
    );
}

#[test]
fn a_session_serves_the_published_tokens_from_the_halves() {
    let cases = cases(1);
    let model = model_of(reference(1).expect("a model").data);
    let plans = plans_in_halves(config(1).expect("a configuration"), &CLASSES)
        .unwrap_or_else(|e| panic!("no plans: {e}"));
    with_plans(model, plans, 1, &as_is, |mut live| {
        assert_eq!(side_by_side(&mut live, &cases, 8), right(&cases));
        assert_eq!(side_by_side(&mut live, &cases, 1), right(&cases));
        live.close();
    });
}
