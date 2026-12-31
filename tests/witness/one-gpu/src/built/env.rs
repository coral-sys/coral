//! **What the operators of the builder's plan mean**: the same as the token example's, since their
//! rows are the same.
#[cfg(verus_keep_ghost)]
pub use {
    super::meaning::*,
    crate::env::{one_exact, one_policy, one_rel},
};
#[cfg(verus_keep_ghost)]
use {
    super::linked::OneOps, super::policy::rows_right,
    coral_graph_ir::plugin::law::operator_semantics_of,
};
use coral_plan_ir::data::DeploymentData;
use vstd::prelude::*;

verus! {

/// The policy that the op rows give is `one_policy`.
pub(crate) proof fn lemma_policy(d: DeploymentData)
    requires
        rows_right(d.policy),
    ensures
        operator_semantics_of::<OneOps>(d.policy.ops@) == one_policy(),
{
    crate::env::lemma_policy(d);
}

} // verus!
