//! **What the deployment's operations and formats mean, taken together**: the operations are
//! `env`'s and the formats are `formats`'. One text for each example.
#[cfg(verus_keep_ghost)]
pub use super::formats::*;
#[cfg(verus_keep_ghost)]
use {
    coral_graph_ir::data::{laws_den, GraphData},
    coral_plan_ir::plugin::library::*,
    super::{data::*, deploy::*, env::*, linked::*},
};
use coral_plan_ir::data::DeploymentData;
use coral_spec::execution::plan_verifier::SemanticsEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use vstd::prelude::*;

verus! {

/// **The deployment's policy environment.**
pub open spec fn one_env() -> SemanticsEnv {
    SemanticsEnv { policy: one_policy(), laws: one_graph().laws, codecs: one_codecs() }
}

/// **The meaning that the claim is stated at**: `sem_of(one_env())`.
pub open spec fn one_semantics() -> Sem {
    Sem { policy: one_policy(), codecs: one_codecs() }
}

/// **The environment that the plan verifier gives plan data with these rows and this graph is
/// `one_env()`.**
pub proof fn lemma_env(d: DeploymentData)
    requires
        rows_right(d.policy),
        d.den() == one_d(),
    ensures
        OneLinked::env(d) == one_env(),
{
    reveal(GraphData::den);
    lemma_policy(d);
    lemma_codecs(d.policy.codecs@);
    assert(d.reference_graph.den() == one_graph());
    assert(d.reference_graph.den().laws == laws_den(
        d.reference_graph.laws@,
        d.reference_graph.parts@,
        d.reference_graph.nodes@,
    ));
}

} // verus!
