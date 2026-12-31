//! **The tiny Gemma 3 as its family gives it to a server**: its plans, with a store for the
//! sliding-window layers, through the plan verifier; and three models with one mistake each, whose
//! plans nobody gets. `slid_session.rs` runs the same plans in the engine's session.
use coral_test_plans::libraries::LmLibrary;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::graph::Reach;
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::token_step::TokenModel;
use coral_test_plans::authors::gemma3::model;
use coral_test_plans::gemma3::{build_model, token_model, PAGES, WHOLE, WINDOW};

/// The pages of the two stores: all that a request may fill, and a few behind the window.
const POOLS: [u64; 2] = [PAGES, 24];
/// The steps that a layer with a window reads.
const STEPS: u64 = 3;

fn refusal(model: ReferenceModelWire, d: &DeploymentData) -> Option<Refusal> {
    verify_plan::<LmLibrary>(&model_of(model.data), d).err()
}

/// **Its plans are plans of its model**, whose layers with a window lie in a store of their own.
#[test]
fn the_plans_of_the_family_are_taken_for_its_model() {
    let own = token_model().expect("a model");
    assert_eq!(
        own.regions.iter().map(|r| r.store).collect::<Vec<_>>(),
        [WINDOW, WHOLE, WINDOW, WHOLE]
    );
    assert_eq!(own.stores[WINDOW as usize].steps_read, Some(STEPS));
    let plans = build_model(&own, &POOLS, |_| ()).expect("plans").deployment;
    assert_eq!(refusal(model().expect("a reference"), &plans), None);
}

/// `m` with its first layer reading one step more than its store keeps for it, in the graph and in
/// the reference model.
fn one_step_more(m: &mut TokenModel) {
    let mut changed = [0; 2];
    for (_, reach) in m
        .graph
        .nodes
        .iter_mut()
        .flat_map(|n| &mut n.inputs)
        .filter(|(_, r)| *r == Reach::Last(STEPS))
        .take(2)
    {
        *reach = Reach::Last(STEPS + 1);
        changed[0] += 1;
    }
    let inputs = m
        .reference
        .data
        .graph
        .nodes
        .iter_mut()
        .flat_map(|n| &mut n.inputs);
    for input in inputs.filter(|i| (i.lo, i.hi) == (0, Some(STEPS))).take(2) {
        input.hi = Some(STEPS + 1);
        changed[1] += 1;
    }
    assert_eq!(changed, [2; 2], "the keys and the values of one layer");
}

/// **Planted, a mistake a model**: the builder has plans for each, and the verifier refuses them by
/// the rule that says so.
/// - A layer that reads one step more than the window: the attention's contract has the window of
///   the op's words, and so no key for the step more.
/// - A layer with a window in the store that keeps all: the write there tells of no page that left,
///   and the attention with a sliding window asks for those facts.
/// - A layer that sees every place in the store whose pages leave: the write tells of the pages
///   that left, and its attention asks for every page.
#[test]
fn a_layer_in_the_wrong_store_or_with_another_reach_is_refused() {
    type Change = fn(&mut TokenModel);
    let changes: [(&str, Change, Rule); 3] = [
        (
            "one step more than the window",
            one_step_more,
            Rule::KeyForms,
        ),
        (
            "a layer with a window in the store that keeps all",
            |m| m.regions[0].store = WHOLE,
            Rule::ReachingDefs,
        ),
        (
            "a layer that sees every place in the store whose pages leave",
            |m| m.regions[1].store = WINDOW,
            Rule::ReachingDefs,
        ),
    ];
    for (what, change, by) in changes {
        let mut model = token_model().expect("a model");
        change(&mut model);
        let plans = build_model(&model, &POOLS, |_| ()).expect(what);
        let refused = refusal(model.reference, &plans.deployment);
        println!("PLANTED {what}: {refused:?}");
        assert!(
            matches!(&refused, Some(Refusal::Failed { rule, .. }) if *rule == by),
            "{what}: {refused:?}"
        );
    }
}
