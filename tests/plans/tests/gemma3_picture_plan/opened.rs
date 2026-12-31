//! **Verified startup of a session takes the plans of a model with pictures** (`support/opens.rs`:
//! each of its checks by itself, and all that refuse are printed).
use crate::opens::refusals;
use coral_test_plans::libraries::{LmLibrary, LmRule};
use coral_test_plans::gemma3_27b::{PAGES, TWENTY_SEVEN_B};
use coral_test_plans::picture_plan::{model, plans, with_layers, LeafNamed, TextBeside};
use std::time::Instant;

/// What verified startup refuses in the plans of the configuration in `text`.
fn refused(what: &str, text: &str) -> Result<Vec<String>, String> {
    let start = Instant::now();
    let p = plans(
        &model(text, TextBeside::ReadsPictures, LeafNamed::Named)?,
        PAGES,
    )?;
    let built = start.elapsed();
    let all = refusals::<LmLibrary, LmRule, _>(&p, &p.deployment)?;
    for why in &all {
        println!("{what}: REFUSED at startup: {why}");
    }
    println!(
        "{what}: {} refusals of {} plans; built in {built:?}, all in {:?}",
        all.len(),
        p.plans.len(),
        start.elapsed()
    );
    Ok(all)
}

/// Two layers of the text and two of the encoder. A text that does not read the pictures is not
/// asked: verified startup knows a plan that computes a value by the plans that read it, and no
/// server has such a model.
#[test]
fn startup_takes_the_plans_of_two_layers() -> Result<(), String> {
    assert_eq!(
        refused("two layers", &with_layers(2, 2)?)?,
        Vec::<String>::new()
    );
    Ok(())
}

/// The published model: 62 layers of the text, 27 of the encoder.
#[test]
fn startup_takes_the_whole_models_plans() -> Result<(), String> {
    assert_eq!(
        refused("the whole model", TWENTY_SEVEN_B)?,
        Vec::<String>::new()
    );
    Ok(())
}
