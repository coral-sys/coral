//! **Every step of DeepSeek-V2-Lite with its drafter has a kernel of the H100's catalog**, at each
//! step size of the target: those of the model's plans and those of the drafter's passes behind
//! them. On a CPU; nothing runs on a GPU.
use coral_deepseek2_h100::drafter::{catalog_of_passes, with_drafter, BOTH, H100_DEEPSEEK_DRAFTER};
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::select::SelectError;
use coral_planner_lm::plan::halves::survey_with_drafter;
use coral_test_plans::config;
use coral_test_plans::deepseek::LITE;
use coral_test_plans::deepseek_h100::PAGES;
use coral_test_plans::h100::placement;
use std::collections::{BTreeMap, BTreeSet};

/// The published settings of the drafter, as a served checkpoint has them: under a key of the
/// model's `config.json`.
const DRAFTER: &str =
    include_str!("../../../std/models/configs/eagle_deepseek_v2_lite.config.json");

fn served() -> Result<ConfigReader, String> {
    config(&LITE.replacen('{', &format!("{{\"drafter\": {DRAFTER},"), 1))
}

#[test]
fn every_step_of_the_drafter_has_a_kernel() -> Result<(), String> {
    let source = served()?;
    let (model, _) = BOTH.both(&source).map_err(|e| format!("{e:?}"))?;
    let kernels = (H100_DEEPSEEK_DRAFTER.catalog)();
    let answers = with_drafter(&source, &catalog_of_passes(), |on, kept, drafter| {
        survey_with_drafter(&model, on, &kernels, &placement(PAGES), kept, drafter)
            .map_err(|e| format!("{e:?}"))
    })?;
    // Each step without a kernel, with the sizes at which it wants one: those of the step for the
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
            Err(other) => return Err(format!("step {step}: {other:?}")),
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
        answers.len() >= 48 && covered > 0,
        "{} step sizes",
        answers.len()
    );
    Ok(())
}
