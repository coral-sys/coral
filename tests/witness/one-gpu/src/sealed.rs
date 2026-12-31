//! **What the claim's conditions take from the deployment alone**, for a startup `o` that the real
//! checks accepted (`opens::startup_is`): its plans are sealed (`seal_physical`) and accepted
//! (`plans_accepted`), no host buffer has two uses, and the first record's plan starts from stored
//! values alone.
#[cfg(verus_keep_ghost)]
use super::deploy::*;
#[cfg(verus_keep_ghost)]
use super::env::one_env;
#[cfg(verus_keep_ghost)]
use super::opens::startup_is;
use super::opens::Opens;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{opened::first_entry_stored, producer::plans_accepted};
use coral_plan_ir::data::DeploymentData;
use coral_runtime_plugin::plugin::backend::Backend;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::seal_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::host_buffers_have_one_use;
use coral_spec::execution::run::Run;
use vstd::prelude::*;

verus! {

/// **The plans are sealed**: each line of `seal_physical` is one of what the plan verifier found
/// (`verified`).
pub proof fn lemma_sealed<'a, F: CheckpointFormat, B: Backend>(o: Opens<'a, F, B>)
    requires
        startup_is(o),
    ensures
        seal_physical(one_d()),
{
    hide(one_d);
}

/// **The first record starts from stored values**: it runs the load plan, whose one entry fact says
/// what the host's source holds.
pub proof fn lemma_first_stored(r: Run)
    requires
        r.invocations.len() > 0 && r.invocations[0].plan == load_no(),
    ensures
        first_entry_stored(one_d(), r),
{
    reveal(first_entry_stored);
    lemma_load_entry();
}

/// **All of it at once**, of plan data `raw` and a run `r` that are verified startup's: `raw` is
/// what it was made from.
pub proof fn lemma_startup_gives<'a, F: CheckpointFormat, B: Backend>(
    o: Opens<'a, F, B>,
    raw: DeploymentData,
    r: Run,
)
    requires
        startup_is(o),
        raw == o.served().raw(),
        r.invocations.len() > 0 && r.invocations[0].plan == load_no(),
    ensures
        plans_accepted(raw, one_env()),
        seal_physical(one_d()) && host_buffers_have_one_use(one_d()),
        first_entry_stored(one_d(), r),
{
    hide(one_d);
    lemma_sealed(o);
    lemma_first_stored(r);
    reveal(plans_accepted);
}

} // verus!
