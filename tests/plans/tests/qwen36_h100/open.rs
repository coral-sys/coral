//! **The checks of a session's startup take the plans** (`support/opens.rs`, which says what is
//! left out).
use super::*;
use crate::opens::refusals;
use coral_test_plans::libraries::LmRule;

#[test]
fn startup_checks_take_the_class_of_two() -> Result<(), String> {
    let p = plans(&TWO)?;
    assert_eq!(
        refusals::<LmLibrary, LmRule, _>(p, &p.deployment)?,
        Vec::<String>::new()
    );
    Ok(())
}

#[test]
fn startup_checks_take_the_classes_up_to_eight() -> Result<(), String> {
    let p = plans(&EIGHT)?;
    assert_eq!(
        refusals::<LmLibrary, LmRule, _>(p, &p.deployment)?,
        Vec::<String>::new()
    );
    Ok(())
}
