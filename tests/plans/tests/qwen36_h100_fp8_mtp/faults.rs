//! Faults planted into the plans or into the kernel lists, each refused by name.
use super::*;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_units::value_cells::CAUSE_CELLS_MEET;
use coral_plan_verifier::verify::verify_plan;

/// What the plan verifier says of the plans with one change, which has to have a place to go.
fn why(plant: impl FnOnce(&mut DeploymentData) -> bool) -> Result<Option<Refusal>, String> {
    let (p, m) = built()?;
    let mut d = p.deployment.clone();
    assert!(plant(&mut d), "the fault has no place");
    Ok(verify_plan::<Fp8Library>(m, &d).err())
}

/// **A state that a later record would go on from wrongly**: the second state of a request is said
/// to be the one after the row after it, or to lie in the unit of another row, or to be there for a
/// request that had no draft token. Each is refused by the rule for what a plan reaches at its end,
/// with a cause of its own.
#[test]
fn a_wrong_word_about_a_kept_state_is_refused() -> Result<(), String> {
    type Change = fn(&mut ViewData, &mut TargetData);
    let plants: [(&str, Change, &str); 3] = [
        (
            "the row behind",
            |_, t| t.index.linear.constant += 1,
            "does not name the source's member and element",
        ),
        (
            "another row's unit",
            |v, _| v.cells[0].offset.words[0].1.index.constant += 1,
            "reads no slice word",
        ),
        ("no guard", |v, _| v.guards.clear(), "meets its guards"),
    ];
    let q = find_plan(built()?.0, |r| *r == PlanRole::Serving(CLASSES[0].0));
    for (what, change, named) in plants {
        let refused = why(|d| {
            let second = d.plans[q].exit.iter_mut().filter(|a| is_state(a)).nth(1);
            let Some(AssertData::Stores { view, target }) = second else {
                return false;
            };
            change(view, target);
            true
        })?;
        println!(
            "PLANTED {what}: {}",
            format!("{refused:?}").chars().take(300).collect::<String>()
        );
        let named = |cause: &str| cause.contains(named);
        assert!(
            matches!(refused, Some(Refusal::Failed { rule: Rule::ReachingDefs, cause, .. }) if named(cause)),
            "{what}"
        );
    }
    Ok(())
}

/// **A drafter's weight is said to have its scales on the bytes of its codes**, in the load plan,
/// which names every weight. The drafter's leaves are the last of the model's.
#[test]
fn scales_on_the_codes_of_a_drafters_weight_are_refused() -> Result<(), String> {
    let q = find_plan(built()?.0, |r| *r == PlanRole::Load);
    let refused = why(|d| {
        let mut last: Option<(u64, &mut ViewData)> = None;
        for fact in &mut d.plans[q].entry {
            let AssertData::Stores { view, target } = fact else {
                continue;
            };
            let node = target.node.base.0;
            if view.cells.len() == 2 && last.as_ref().is_none_or(|(n, _)| *n < node) {
                last = Some((node, view));
            }
        }
        let Some((_, view)) = last else { return false };
        view.cells[1].offset.linear.constant = view.cells[0].offset.linear.constant;
        true
    })?;
    println!(
        "PLANTED scales on codes: {}",
        format!("{refused:?}").chars().take(300).collect::<String>()
    );
    let met = |cause| cause == CAUSE_CELLS_MEET;
    assert!(
        matches!(refused, Some(Refusal::Failed { rule: Rule::Contract, cause, .. }) if met(cause)),
        "{refused:?}"
    );
    Ok(())
}

/// Without the kernels for the drafter's experts there are no plans: a start says what is missing,
/// and no server runs with fewer draft tokens than it says.
#[test]
fn a_kernel_that_the_passes_lack_is_named_by_the_builder() -> Result<(), String> {
    let mut without = catalog_of_passes();
    let all = without.entries.len();
    // An entry goes by its first build: that of the experts chooses 9 a row, the shared one among
    // them.
    without.entries.retain(|e| !e.id.contains("moe_pick9"));
    assert!(without.entries.len() < all, "no entry goes by that name");
    let (m, at) = model()?;
    let kernels = (&(H100_QWEN36_FP8_SPECULATIVE.catalog)(), &without);
    let refused = plans_with(config(PUBLISHED_FP8)?, &m, kernels, &at)
        .map(|_| ())
        .expect_err("no kernel for the experts");
    println!(
        "PLANTED no experts: {}",
        refused.chars().take(300).collect::<String>()
    );
    assert!(
        refused.starts_with("plan builder: Select") && refused.contains("Uncovered"),
        "{refused}"
    );
    Ok(())
}
