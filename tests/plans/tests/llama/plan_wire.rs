//! What the builders write through the conversion (`coral_plan_verifier::from_wire`): the real
//! Llama 3.1 8B plans on one and on two GPUs are the same field for field on the other side, by the
//! list of fields of `coral_test_plans::plain`.
use crate::plans;
use coral_plan_verifier::from_wire::deployment_of;
use coral_test_plans::plain::Plain;

#[test]
fn the_plan_through_the_plain_copy_is_the_plan() -> Result<(), String> {
    for gpus in [1, 2] {
        let written = &plans(gpus)?.built.deployment;
        assert!(!written.plans.is_empty());
        assert!(
            deployment_of(written.clone()).plain() == *written,
            "{gpus} GPUs: the plan changed on the way"
        );
    }
    Ok(())
}

/// The comparison sees one number deep in the last plan.
#[test]
fn a_changed_number_is_seen() -> Result<(), String> {
    let written = &plans(2)?.built.deployment;
    let mut other = written.clone();
    let units = &mut other.plans.last_mut().ok_or("no plan")?.units;
    units.last_mut().ok_or("no unit")?.stream.0 += 1;
    assert!(deployment_of(other).plain() != *written);
    Ok(())
}
