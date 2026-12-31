//! A client of the plan verifier from outside: it asks for a check, and proves something from the
//! result alone. It names what it needs at the root of `coral_plan_verifier`. The predicates of its
//! proofs stand in the crates that define them.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{lemma_plan_rule_facts, library_facts, plan_rule_facts, verified};
use coral_plan_verifier::{
    verify_deployment, DeploymentData, ModelData, OriginData, Refusal, ServedLibrary,
    VerifiedDeployment, VerifiedPlan,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::lemma_rewrites_keep_reference;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{Deployment, SemanticsEnv};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::rewrites_keep_reference;
use vstd::prelude::*;

verus! {

/// Asks for the whole check. Of what `verify_deployment` promises it passes three facts on, and
/// this crate's proofs know no others of the result.
pub fn accept<'a, L: ServedLibrary>(
    model: &'a ModelData,
    plan: &'a DeploymentData,
    origins: &[Option<OriginData>],
) -> (r: Result<VerifiedDeployment<'a, L>, Refusal>)
    ensures
        r matches Ok(v) ==> v.d() == plan.den() && v.model() == *model && verified(v.d(), v.pe()),
{
    verify_deployment::<L>(model, plan, origins)
}

/// **The optimized graph of a checked deployment keeps the reference model's values**, by the
/// result's own facts and the core's theorem.
pub fn keeps_the_model<L: ServedLibrary>(v: &VerifiedDeployment<'_, L>)
    ensures
        rewrites_keep_reference(v.pe().policy, v.d().reference_graph, v.d().cert),
{
    v.sealed_facts();
    proof {
        lemma_kept(v.d(), v.pe());
    }
}

/// The same from the predicate alone: whoever holds `verified` of a deployment has it.
pub proof fn lemma_kept(d: Deployment, pe: SemanticsEnv)
    requires
        verified(d, pe),
    ensures
        rewrites_keep_reference(pe.policy, d.reference_graph, d.cert),
{
    lemma_rewrites_keep_reference(pe.policy, d.reference_graph, d.cert);
}

/// `plan_rule_facts` is closed: a client opens it by its lemma, and in no other way.
pub proof fn lemma_library_facts<L: ServedLibrary>(plan: DeploymentData, v: VerifiedPlan<'_, L>)
    requires
        plan_rule_facts::<L>(plan, v.keys()),
    ensures
        library_facts::<L>(plan),
{
    lemma_plan_rule_facts::<L>(plan, v.keys());
}

} // verus!
/// The name at the root and the one in `verify` are one type: a value of the one is a value of the
/// other.
pub fn by_the_older_path<L: ServedLibrary>(
    v: coral_plan_verifier::verify::VerifiedPlan<'_, L>,
) -> VerifiedPlan<'_, L> {
    v
}
