//! **A recurrent state's store and a page pool are two places**: put on one in every plan, a
//! layer's new rows go over a state that a later unit reads.
use super::*;
use coral_plan_ir::data::{AssertData, DeploymentData};
use coral_plan_dataflow::kept_covers::paged_x;
use coral_plan_dataflow::kept_states::about_state_x;
use coral_plan_dataflow::values_src::CAUSE_WRITER_BETWEEN;

/// The buffer of the first entry fact that `is` one of a store.
fn store(d: &DeploymentData, is: impl Fn(&AssertData) -> bool) -> Option<usize> {
    let mut facts = d.plans.iter().flat_map(|p| &p.entry);
    match facts.find(|a| is(a))? {
        AssertData::Stores { view, .. } => Some(view.cells[0].buffer.0 as usize),
        _ => None,
    }
}

/// The plans as they are pass (`main.rs`).
#[test]
fn a_states_store_on_a_page_pool_is_refused() -> Result<(), String> {
    let p = plans(&TWO)?;
    let mut d = p.deployment.clone();
    let pages = store(&d, paged_x).ok_or("no page pool")?;
    let states = store(&d, |a| about_state_x(a, false)).ok_or("no state")?;
    assert_ne!(pages, states);
    for q in &mut d.plans {
        q.frame.buffers[states] = q.frame.buffers[pages].clone();
    }
    let model = read::model(&Qwen36, config(PUBLISHED)?)?;
    let why = verify_plan::<LmLibrary>(&model, &d).err();
    assert!(
        matches!(
            why,
            Some(Refusal::Failed {
                rule: Rule::ReachingDefs,
                cause: CAUSE_WRITER_BETWEEN,
                ..
            })
        ),
        "{why:?}"
    );
    Ok(())
}
