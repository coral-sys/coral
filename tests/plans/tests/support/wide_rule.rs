//! **The served library with up to three draft tokens a record**, for tests: the token rule's row
//! has one word more. The operators, laws, formats and the rule are the served ones; the kernels
//! are made up.
use crate::cpu_session::Small;
use coral_test_plans::libraries::{LmLibrary, LmRule};
use coral_test_plans::made_up::Kernels;
use coral_graph_ir::list;
use coral_plan_ir::plugin::{Library, Plugins};
use coral_plan_dataflow::stores::KeepsStores;

/// The token rule.
pub type WideRule = LmRule;

/// The most steps of a record: the last token and three draft tokens.
pub const STEPS: u64 = 4;

/// The library with the stores `S`.
pub type Wide<S = <LmLibrary as KeepsStores>::Stores> = Plugins<
    <LmLibrary as Library>::Ops,
    <LmLibrary as Library>::Laws,
    <LmLibrary as Library>::Codecs,
    list![WideRule],
    S,
    Kernels,
>;

/// The words of a token rule for one step a record, with [`STEPS`] steps in place of it.
pub fn with_steps(words: &mut Vec<u64>) {
    words.push(STEPS);
}

/// `small` with draft tokens.
pub fn widened(mut small: Small<'_>) -> Small<'_> {
    for specs in [
        &mut small.plans.deployment.policy.decode,
        &mut small.model.decode,
    ] {
        assert_eq!(specs.len(), 1, "one decode rule");
        with_steps(&mut specs[0].attributes);
    }
    small
}
