//! The small forms of the other models on the CPU's kernels, and Llama 3.1 8B with an MI210's: how
//! far each merges, and that `verify_plan` takes the result.
use crate::stand_in::{joins, merged, not_joins, told};
use coral_plan_ir::model::ModelData;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::libraries::LmLibrary;
use coral_test_plans::read::{checked, ReadPlans};
use coral_test_plans::{deepseek, gemma3, llama, qwen36};

fn taken(name: &str, model: &ModelData, plans: ReadPlans) {
    let old = plans.built.deployment.clone();
    let m = merged(plans.built);
    let units = told(name, &old, &m);
    assert!(units.iter().all(|(before, now)| now < before), "{name}");
    let said = verify_plan::<LmLibrary>(model, &checked(&m.plans.deployment)).err();
    assert_eq!(said, None, "{name}");
    let all = joins(&old, &m);
    println!(
        "JOINS {name}: {} units, not the join of their parts: {:?}",
        all.len(),
        not_joins(&all)
    );
}

#[test]
fn gemma3_with_a_window() {
    let model = gemma3::token_model().expect("a model");
    taken(
        "small Gemma 3",
        &model_of(model.reference.data),
        gemma3::build_paged().expect("plans"),
    );
}

#[test]
fn qwen36_with_states_and_experts() {
    let m = qwen36::model(qwen36::TinyPart::Whole).expect("a model");
    let plans = qwen36::build_plans(&m, &qwen36::classes(8)).expect("plans");
    taken("small Qwen3.6", &model_of(m.reference.data), plans);
}

#[test]
fn deepseek_with_experts() {
    let m = deepseek::reference(1).expect("a model");
    let plans = deepseek::plans(1, &deepseek::CLASSES).expect("plans");
    taken("small DeepSeek-V2", &model_of(m.data), plans);
}

#[test]
fn llama_with_the_kernels_of_an_mi210() {
    let plans = llama::plans_of(&llama::catalog(), 1).expect("plans");
    let m = coral_test_plans::read::model(
        &coral_model_llama31::Llama31,
        coral_test_plans::config(llama::EIGHT_B).expect("a config"),
    );
    taken("Llama 3.1 8B, MI210", &m.expect("a model"), plans);
}
