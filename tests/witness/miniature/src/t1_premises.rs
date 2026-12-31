//! Every premise of `theorem_serve` holds together on the miniature's deployment, on the overflow
//! run (`b1_run()`, request 0 overflowing) and on the clean one (`b1_run_with(true)`).
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::run::*;
use crate::deployment::*;
use crate::model::*;
use crate::reach_run::*;
use crate::run_with::*;
use crate::seal_t1::*;
use vstd::prelude::*;

verus! {

/// **The premises of `theorem_serve` hold on the miniature** at tolerance `eps >= 0`, on either
/// run.
pub proof fn lemma_b1_serve_premises(eps: real, clean: bool)
    requires
        eps >= 0real,
    ensures
        seal_data(b1_deployment(), b1_pe(eps)),
        policy_env_ok(b1_pe(eps)),
        env_matches(b1_pe(eps), b1_sem(eps)),
        reachable(b1_sem(eps), b1_deployment(), b1_run_with(clean)),
{
    lemma_b1_static_premises(eps);
    lemma_b1_env_matches(eps);
    lemma_b1_reachable(eps, clean);
}

} // verus!
