//! **Whether the decode rule has a token whose ID needs more than 16 bits**
//! ([`check_has_wide_token`]), asked once at startup. If it has, a 16-bit number that a drafter's
//! kernel reads beside its token table is not a token ID
//! (`coral_plan_dataflow::token_tables::takes_held`).
use coral_graph_ir::plugin::op::OpList;
use coral_runtime_plugin::plugin::tensor::TensorData;
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// The rule accepts an output that is the single number 65,536, the first that needs more than 16
/// bits.
pub closed spec fn has_wide_token<O: OpList, R: StepRule<O>>(rule: R) -> bool {
    exists|t: TensorDataV| #[trigger] rule.valid_set().contains(t) && t.words() == seq![65_536int]
}

/// Asks the rule for `has_wide_token`. `false` for a rule whose outputs are more than one number.
pub fn check_has_wide_token<O: OpList, R: StepRule<O>>(rule: &R) -> (b: bool)
    ensures
        b ==> has_wide_token::<O, R>(*rule),
{
    let t = TensorData::of_u32s(&[65_536]);
    proof {
        assert(t@.words() =~= seq![65_536int]);
    }
    rule.valid(&t.as_ref())
}

} // verus!
