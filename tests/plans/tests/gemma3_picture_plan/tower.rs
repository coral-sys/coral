//! **The start of the encoder and each half of its layers have a contract of their own**, though
//! one kernel computes them all and an entry of the catalog is chosen by the operations alone.
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::OperandData;
use coral_test_plans::gemma3_27b::PAGES;
use coral_test_plans::picture_plan::{model, plans, with_layers, LeafNamed, TextBeside, ONE};

/// The encoder's layers here, and the cards, each of which computes its half of the patches.
const LAYERS: u64 = 2;
const CARDS: usize = 2;

/// At the start the sum is of the product with its bias and the table of positions, so the
/// contract's first operand is its own first sum; in a layer that sum stands second, after the
/// residual.
#[test]
fn the_towers_start_and_its_layers_have_their_own_contracts() -> Result<(), String> {
    let p = plans(
        &model(
            &with_layers(2, LAYERS)?,
            TextBeside::ReadsPictures,
            LeafNamed::Named,
        )?,
        PAGES,
    )?;
    let at = p
        .plans
        .iter()
        .position(|o| o.role == PlanRole::Value(ONE))
        .ok_or("no plan")?;
    let d = &p.deployment;
    let of_table = |u: usize| {
        let body = &d.contracts[usize::try_from(d.plans[at].units[u].contract.0).ok()?].body;
        let ids: Vec<&str> = body
            .iter()
            .map(|b| d.policy.ops[b.op as usize].id.as_str())
            .collect();
        (ids == [
            "coral/repeat-slice",
            "coral/add",
            "coral/add",
            "coral/layer-norm",
        ])
        .then(|| matches!(body[2].args.first(), Some(OperandData::Body(1))))
    };
    let sums: Vec<bool> = (0..d.plans[at].units.len()).filter_map(of_table).collect();
    let starts = sums.iter().filter(|table| **table).count();
    // Each layer has two halves.
    assert_eq!(
        (starts, sums.len() - starts),
        (CARDS, CARDS * 2 * LAYERS as usize),
        "{sums:?}"
    );
    assert_eq!(sums.first(), Some(&true), "the start is the first of them");
    Ok(())
}
