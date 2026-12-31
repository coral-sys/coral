//! What the plan verifier says of the model's plans, at each distance. A test run of a proved
//! check.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_ir::data::{AffineData, AssertData, DeploymentData};
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_analysis::contract_check::LEAVES_BUFFER;
use coral_plan_units::key_forms::PORT_KEY;
use coral_plan_dataflow::reach_reindex::CAUSE_REINDEX_TARGET;
use coral_plan_dataflow::reindex_words_x::CAUSE_WORDS_UNMATCHED;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_schema::token_step::TokenModel;
use coral_test_plans::made_up;
use external_state_session::cost::{readers, BEFORE};
use external_state_session::{model_at, Three};
use rwkv7_run::plans_with;
use rwkv7_run::served::Tiny;

fn plans(m: &TokenModel) -> DeploymentData {
    plans_with(m, Three::catalog, 3)
        .unwrap_or_else(|e| panic!("the plans: {e}"))
        .deployment
}

/// What the check says of `d`, whose kernels are declared from the plans, so that they are not what
/// is refused.
fn said(m: TokenModel, d: &DeploymentData) -> Option<Refusal> {
    let refusal = made_up::refusal::<<Three as Tiny>::Library>(&model_of(m.reference.data), d);
    refusal.unwrap_or_else(|e| panic!("the made-up kernels: {e}"))
}

/// What the check says after `change` of every unit that reads the state. There is one in each of
/// the two plans.
fn checked(change: impl Fn(&mut DeploymentData, usize, usize)) -> Option<Refusal> {
    let m = model_at(3).expect("a model");
    let mut d = plans(&m);
    let at = readers(&d);
    assert_eq!(at.len(), 2);
    at.into_iter().for_each(|(p, u)| change(&mut d, p, u));
    said(m, &d)
}

/// It is refused by this rule, for this cause.
fn by(refused: &Option<Refusal>, of: Rule, why: &str) {
    let right = matches!(refused, Some(Refusal::Failed { rule, cause, .. }) if *rule == of && *cause == why);
    assert!(right, "not by {of:?}, {why}: {refused:?}");
}

/// The unit's key of the state that it reads is that of the next row's request.
fn next_rows(d: &mut DeploymentData, p: usize, u: usize) {
    d.plans[p].units[u].binding.inputs[0].index.linear.constant += 1;
}

#[test]
fn the_plans_as_they_are_pass() {
    assert_eq!(checked(|_, _, _| ()), None);
}

/// Another request's state, by its key. Where the unit alone says so, it disagrees with what its
/// plan starts from. Where the plan's entry says the same, the two agree on the wrong state, and
/// the rule on keys refuses the key: a row reads the step before its own and no other row's.
#[test]
fn the_state_of_the_next_rows_request_is_refused() {
    by(
        &checked(next_rows),
        Rule::ReachingDefs,
        CAUSE_REINDEX_TARGET,
    );
    let agreed = checked(|d, p, u| {
        next_rows(d, p, u);
        let mut changed = 0;
        for fact in &mut d.plans[p].entry {
            if let AssertData::Stores { target, .. } = fact {
                if target.group.words.is_empty() && target.group.linear.constant == BEFORE {
                    target.index.linear.constant += 1;
                    changed += 1;
                }
            }
        }
        assert!(changed > 0, "the plan starts from the state");
    });
    by(&agreed, Rule::KeyForms, PORT_KEY);
}

/// Changes where the kernel of the unit reads the state: what its contract says of the port, and of
/// the event's read.
fn reads_at(d: &mut DeploymentData, p: usize, u: usize, change: impl Fn(&mut AffineData)) {
    let c = &mut d.contracts[d.plans[p].units[u].contract.0 as usize];
    for view in [&mut c.inputs[0].view, &mut c.events[0].reads[0]] {
        change(&mut view.cells[0].offset);
    }
}

/// Another unit's state, by its place: each row reads unit 0, whatever its word says. That is
/// inside the store. The plan's entry finds the row's state by the word that names its unit, and
/// the kernel's read has no such word: that is the cause.
#[test]
fn a_kernel_that_reads_another_unit_is_refused() {
    let refused = checked(|d, p, u| reads_at(d, p, u, |at| at.words.clear()));
    by(&refused, Rule::ReachingDefs, CAUSE_WORDS_UNMATCHED);
}

/// One value in front of its unit: for unit 0 that is in front of the store, and that is what it is
/// refused for.
#[test]
fn a_read_in_front_of_the_store_is_refused() {
    let refused = checked(|d, p, u| reads_at(d, p, u, |at| at.linear.constant = -32));
    by(&refused, Rule::Contract, LEAVES_BUFFER);
}

/// The plans at each distance whose costs are told pass too.
#[test]
fn the_plans_of_every_distance_pass() {
    for back in [1, 3, 8, 32] {
        let m = model_at(back).expect("a model");
        let d = plans(&m);
        assert_eq!(said(m, &d), None, "{back} steps back");
    }
}
