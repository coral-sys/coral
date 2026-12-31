//! **The served list of operators** (`coral_test_plans::libraries::LmLibrary`): a plan with an
//! operator that the list lacks is refused by that operator's name. That an operator is in the list
//! does not say that it is served: a contract that names it needs a declared kernel too.
use coral_test_plans::libraries::LmLibrary;
use coral_plan_verifier::model_wire::model_of;
use coral_graph_ir::plugin::specs::{LibraryRefusal, SpecKind};
use coral_graph_ir::plugin::list::IdList;
use coral_plan_ir::refusal::Refusal;
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::tiny::model;
use coral_test_plans::tiny::paged::{build_paged, Operators};

/// What the served library says of the tiny model's plan whose operator `row` has another id, in
/// the model as in the plan.
fn renamed(row: usize, id: &str) -> Option<Refusal> {
    let mut plan = build_paged().expect("plans").deployment;
    let mut model = model_of(model().expect("model").data);
    plan.policy.ops[row].id = id.into();
    // The plan's rows after the model's are its own.
    if let Some(r) = model.ops.get_mut(row) {
        r.id = id.into();
    }
    verify_plan::<LmLibrary>(&model, &plan).err()
}

/// Every row of the plan, given an operator that no crate has. The plan as built is accepted
/// (`accepted.rs`).
#[test]
fn an_operator_that_the_list_lacks_is_refused_by_its_name() {
    let rows = build_paged().expect("plans").deployment.policy.ops.len();
    assert!(rows > 10, "{rows} operators");
    for row in 0..rows {
        let want = LibraryRefusal::UnknownId(SpecKind::Op, row, "coral/of-nobody".into());
        assert_eq!(
            renamed(row, "coral/of-nobody"),
            Some(Refusal::Library(want)),
            "row {row}"
        );
    }
}

/// The operators that the models beside Llama add are in the list, each under its own id. An
/// operator in the list that gets another's words is refused for the words, not for its name.
#[test]
fn the_operators_after_llamas_are_in_the_list() {
    let model = model_of(model().expect("model").data);
    let input = model
        .ops
        .iter()
        .position(|r| r.id == "coral/input")
        .expect("the client's word");
    for id in [
        "coral/rms-norm-plus-one",
        "coral/gated-gelu-tanh",
        "coral/attention-scaled",
        "coral/scale",
        "coral/mla-attend-latent",
        "coral/rotate-pairs",
        "coral/turn-cos",
        "coral/turn-sin",
        "coral/expert-choice",
        "coral/expert-weights",
        "coral/expert-product",
        "coral/expert-sum",
        "coral/conv-step",
        "coral/conv-shift",
        "coral/gated-delta",
        "coral/gated-delta-read",
        "coral/gated-sigmoid",
        "coral/affine",
        "coral/swap-axes",
        "coral/layer-norm",
        "coral/gelu-tanh",
        "coral/mean-rows",
        "coral/lookup-or-auxiliary",
        "coral/attention-rows",
    ] {
        assert!(Operators::find(id).is_some(), "{id}");
        let want = LibraryRefusal::WordsRefused(SpecKind::Op, input, id.into());
        assert_eq!(renamed(input, id), Some(Refusal::Library(want)), "{id}");
    }
    // `coral/feed-word` would take the words of the client's input too, so no refusal shows it: its
    // name is looked for.
    assert!(Operators::find("coral/feed-word").is_some());
}
