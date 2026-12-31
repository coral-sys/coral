//! **A layer's state at a plan's end is no output.** In the tiny Qwen3.6's plans a pick table names
//! the sampled word and the batched requests themselves name the states: verified startup finds the
//! pick table (`open_picks`, `open_count`), and asks the library's list who leaves each state
//! (`check_left`). These are three of verified startup's steps, and not the whole of it.
use coral_runtime_execution::session::opened_plans::left::check_left;
use coral_runtime_table_checks::staged_facts::record_exits::{open_count, open_picks};
use coral_test_plans::libraries::LmLibrary;
use coral_plan_ir::data::*;
use coral_graph_ir::list;
use coral_graph_ir::plugin::list::Named;
use coral_plan_ir::refusal::Refusal;
use coral_plan_units::key_forms::KeyParts;
use coral_plan_dataflow::kept_states::KeptStates;
use coral_plan_dataflow::std_stores::StdStores;
use coral_plan_dataflow::stores::{KeepsStores, StoreList, StoreSpec};
use coral_test_plans::qwen36::{build_plans, classes, model, TinyPart};

const PARTS: [TinyPart; 2] = [TinyPart::TwoLayersNoExperts, TinyPart::Whole];

/// The kinds of the served library.
type Served = <LmLibrary as KeepsStores>::Stores;

/// A kind that says of every fact that it leaves it, outputs too.
struct Greedy;

impl Named for Greedy {
    fn id_exec() -> &'static str {
        "test/greedy"
    }
}

impl StoreSpec for Greedy {
    fn check_is_about(_: &AssertData, _: &mut u64) -> bool {
        false
    }

    fn check_is_left(_: &AssertData, _: &mut u64) -> bool {
        true
    }

    fn check(_: &DeploymentData, _: &KeyParts, _: &mut u64) -> Result<(), Refusal> {
        Ok(())
    }
}

fn deployment(part: TinyPart, most: u64) -> DeploymentData {
    build_plans(&model(part).expect("a model"), &classes(most))
        .unwrap_or_else(|e| panic!("the builder: {e}"))
        .deployment
}

/// The exit facts of plan `q` about its record's own token rows: those that a word finds
/// (`by_word`), or the others.
fn own(d: &DeploymentData, q: usize, by_word: bool) -> Vec<usize> {
    let of = |a: &AssertData| matches!(a, AssertData::Stores { view, target } if target.group.linear.constant == -2 && view.cells[0].offset.words.is_empty() != by_word);
    d.plans[q]
        .exit
        .iter()
        .enumerate()
        .filter(|(_, a)| of(a))
        .map(|(y, _)| y)
        .collect()
}

/// Whether plan `plan` names its outputs by a pick table, and whether every row gives one. `None`:
/// refused.
fn outputs(d: &DeploymentData, plan: usize) -> Option<(bool, bool)> {
    let (picks, every_step) = open_picks(d, plan, &mut 0)?;
    let count = open_count(d, plan, &picks)?;
    assert_eq!(
        count.is_some(),
        picks.is_some(),
        "plan {plan}: a parameter counts the picks"
    );
    Some((picks.is_some(), every_step))
}

fn left<S: StoreList>(d: &DeploymentData, plan: usize) -> Result<(), usize> {
    check_left::<S>(d, plan, &mut 0)
}

/// The first plan that leaves a state and hands on outputs by a pick table.
fn picking(d: &DeploymentData) -> usize {
    let picked = |a: &AssertData| matches!(a, AssertData::Stores { target, .. } if !target.index.words.is_empty());
    let of = |q: usize| {
        !own(d, q, true).is_empty()
            && own(d, q, false)
                .iter()
                .any(|y| picked(&d.plans[q].exit[*y]))
    };
    (0..d.plans.len())
        .find(|q| of(*q))
        .expect("a plan with a pick table and a state")
}

#[test]
fn every_plan_names_its_outputs_beside_the_states_that_it_leaves() {
    for part in PARTS {
        for most in [2, 8] {
            let d = deployment(part, most);
            for q in 0..d.plans.len() {
                let (picks, every_step) =
                    outputs(&d, q).unwrap_or_else(|| panic!("{part:?}, plan {q}: refused"));
                let handed = own(&d, q, false).len();
                assert_eq!(
                    picks || every_step,
                    handed > 0,
                    "{part:?}, plan {q}: {handed} outputs"
                );
                assert_eq!(left::<Served>(&d, q), Ok(()), "{part:?}, plan {q}");
            }
            assert_eq!(
                outputs(&d, picking(&d)),
                Some((true, false)),
                "{part:?}: a pick table and states in one plan"
            );
        }
    }
}

/// Coral's own three kinds leave no state, and of two kinds that both leave one, neither answers
/// for it.
#[test]
fn a_state_that_no_kind_leaves_or_two_do_is_refused() {
    let d = deployment(TinyPart::Whole, 4);
    let plan = picking(&d);
    let first = Err(own(&d, plan, true)[0]);
    assert_eq!(left::<StdStores>(&d, plan), first);
    assert_eq!(left::<list![KeptStates, KeptStates]>(&d, plan), first);
    assert_eq!(left::<list![KeptStates, Greedy]>(&d, plan), first);
    assert_eq!(left::<list![KeptStates]>(&d, plan), Ok(()));
}

/// **A kind cannot take an output out of the check**: the list alone, with a kind that claims every
/// fact, would let an output pass that names another row; the check of the outputs asks no list.
#[test]
fn a_kind_that_claims_an_output_changes_nothing() {
    let mut d = deployment(TinyPart::Whole, 4);
    let plan = picking(&d);
    assert_eq!(
        (outputs(&d, plan), left::<list![Greedy]>(&d, plan)),
        (Some((true, false)), Ok(()))
    );
    let handed = own(&d, plan, false)[0];
    let AssertData::Stores { target, .. } = &mut d.plans[plan].exit[handed] else {
        panic!("no stored value")
    };
    target.index.words[0].0 = 2;
    assert_eq!(
        (outputs(&d, plan), left::<list![Greedy]>(&d, plan)),
        (None, Ok(()))
    );
}
