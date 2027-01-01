//! The static premises of `theorem_serve` on the miniature: `seal_data(b1_deployment(),
//! b1_pe(eps))` and `policy_env_ok`, and `seal_physical` (`theorem_e2e`'s), all with no premise but
//! the tolerance `eps >= 0` where the policy needs it.
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::*;
use coral_spec::execution::run::*;
use crate::admissible::*;
use crate::bindings::*;
use crate::conflicts::*;
use crate::deployment::*;
use crate::devices::*;
use crate::optimized_graph_seal::*;
use crate::slots::*;
use crate::model::*;
use crate::policy::*;
use crate::reach_int::*;
use crate::src_ok::*;
use crate::values_kv::*;
use crate::seal::*;
use vstd::prelude::*;

verus! {

/// The semantic environment the miniature's runs are judged in: the policy at tolerance `eps` and
/// the miniature's codecs.
pub open spec fn b1_sem(eps: real) -> Sem {
    Sem { policy: b1_policy_eps(eps), codecs: b1_codecs() }
}

/// The run's semantic environment is the sealed one.
pub proof fn lemma_b1_env_matches(eps: real)
    ensures
        env_matches(b1_pe(eps), b1_sem(eps)),
{
}

/// **`seal_data` holds on the miniature at `b1_pe(eps)`**, with no premise.
pub proof fn lemma_b1_seal_data(eps: real)
    ensures
        seal_data(b1_deployment(), b1_pe(eps)),
{
    lemma_b1_deployment();
    lemma_b1_admissible();
    lemma_b1_laws_match(eps);
    lemma_b1_units_wf();
    lemma_b1_plans_have_contracts();
    lemma_b1_bodies_not_leaves();
    lemma_b1_plans_forward();
    lemma_b1_plans_closed();
    lemma_b1_devices_ok();
    lemma_b1_launches_on_device();
    lemma_b1_bindings_static_ok();
    lemma_b1_reaching_src_ok();
    lemma_b1_reaching_defs_int_ok();
    lemma_b1_reaching_values_ok();
    lemma_b1_conflicts_ok();
    lemma_b1_operands_within();
    lemma_b1_joints_plain();
    lemma_b1_comms_whole();
}

/// **The static premises of `theorem_serve` hold together on the miniature**, at every tolerance
/// `eps >= 0`.
pub proof fn lemma_b1_static_premises(eps: real)
    requires
        eps >= 0real,
    ensures
        seal_data(b1_deployment(), b1_pe(eps)),
        policy_env_ok(b1_pe(eps)),
{
    lemma_b1_seal_data(eps);
    lemma_b1_policy_env_ok(eps);
}

/// **`seal_physical` holds on the miniature** (`theorem_e2e`'s physical seal): each of its clauses
/// is a `seal_data` clause.
pub proof fn lemma_b1_seal_physical()
    ensures
        seal_physical(b1_deployment()),
{
    lemma_b1_seal_data(0real);
}

} // verus!
