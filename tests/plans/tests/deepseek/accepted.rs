//! `verify_plan` on the plans of the tiny model: with dense layers alone, and with experts after
//! the first.
use coral_test_plans::libraries::LmLibrary;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_test_plans::deepseek::{
    plans, plans_of, published_sizes, reference, reference_at, CLASSES, LAYERS, ONE, TWO,
};

/// Why the plans are refused, if they are.
fn refusal(dense: u64, classes: &[BatchBucketWire]) -> Option<String> {
    let plans = plans(dense, classes).unwrap_or_else(|e| panic!("no plans: {e}"));
    let model = model_of(reference(dense).expect("the model").data);
    verify_plan::<LmLibrary>(&model, &plans.deployment)
        .err()
        .map(|e| format!("{e:?}"))
}

#[test]
fn verify_plan_accepts_latent_attention_in_dense_layers() {
    assert_eq!(refusal(LAYERS, &CLASSES), None);
}

#[test]
fn verify_plan_accepts_the_model_with_experts() {
    assert_eq!(refusal(1, &CLASSES), None);
}

/// The deployment of one class alone, of one row or of two.
#[test]
fn verify_plan_accepts_one_small_class() {
    for class in [&ONE, &TWO] {
        assert_eq!(
            (refusal(LAYERS, class), refusal(1, class)),
            (None, None),
            "{class:?}"
        );
    }
}

/// **The published sizes**: 27 layers, 64 experts, and in each layer with experts two halves of a
/// weight, 184,549,376 numbers each, that a kernel's contract speaks of and no buffer has. No
/// kernel runs.
#[test]
fn verify_plan_accepts_the_published_sizes() {
    let config = published_sizes().expect("the configuration");
    let plans = plans_of(config.clone(), &ONE).unwrap_or_else(|e| panic!("no plans: {e}"));
    let model = model_of(reference_at(config).expect("the model").data);
    let halves = model
        .graph
        .lens
        .iter()
        .filter(|len| **len == 64 * 1408 * 2048)
        .count();
    // Beside them the downs' weight has as many numbers.
    assert_eq!(halves, 26 * 3);
    let start = std::time::Instant::now();
    let refused = verify_plan::<LmLibrary>(&model, &plans.deployment)
        .err()
        .map(|e| format!("{e:?}"));
    println!(
        "{} plans of the published sizes in {:?}",
        plans.deployment.plans.len(),
        start.elapsed()
    );
    assert_eq!(refused, None);
}
