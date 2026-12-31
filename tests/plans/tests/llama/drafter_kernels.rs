//! **Every step of Llama with its drafter has a kernel of the MI210's catalog**, at each step size
//! of the target: those of the model's plans, in which the row is made that the drafter starts
//! from, and those of the drafter's passes.
use coral_llama31_mi210::drafter::{with_drafter, BOTH, MI210_DRAFTER};
use coral_plan_schema::select::SelectError;
use coral_planner_lm::plan::halves::survey_with_drafter;
use coral_test_plans::config;
use coral_test_plans::llama::{placement, EIGHT_B_EAGLE3};
use std::collections::{BTreeMap, BTreeSet};

#[test]
fn every_step_of_the_model_and_of_the_drafter_has_a_kernel() {
    let source = config(EIGHT_B_EAGLE3).expect("a config");
    let (model, _) = BOTH.both(&source).expect("the model and its drafter");
    let kernels = (MI210_DRAFTER.catalog)();
    let answers = with_drafter(&source, &kernels, |on, kept, drafter| {
        survey_with_drafter(&model, on, &kernels, &placement(2), kept, drafter)
            .map_err(|e| format!("plan builder: {e:?}"))
    })
    .expect("the drafter's steps");
    // Each step without a kernel, with the sizes at which it wants one: those of the plan for the
    // first pass, a row a request for the others.
    let (mut lacking, mut covered) = (BTreeMap::<String, BTreeSet<(u64, u64)>>::new(), 0);
    for (step, answer) in answers.iter().flat_map(|(_, survey)| survey) {
        match answer {
            Ok((_, steps)) => covered += steps,
            Err(SelectError::Uncovered(u)) => {
                let step = format!("{} {:?}, {:?}, {:?}", u.op, u.words, u.part, u.mode);
                lacking
                    .entry(step)
                    .or_default()
                    .insert((u.bucket.requests, u.bucket.tokens));
            }
            Err(other) => panic!("step {step}: {other:?}"),
        }
    }
    let lines: Vec<_> = lacking
        .iter()
        .map(|(step, sizes)| format!("{step}: {sizes:?}"))
        .collect();
    assert!(
        lines.is_empty(),
        "{covered} steps have a kernel, these have none:\n{}",
        lines.join("\n")
    );
    assert!(
        answers.len() > 10 && covered > 0,
        "{} step sizes",
        answers.len()
    );
}
