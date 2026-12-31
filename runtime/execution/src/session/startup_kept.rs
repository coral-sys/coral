//! **What startup fixes for a session** (`FixedAtStartup`): the devices of its handles, the plan
//! that record 0 runs (`CheckedLoadPlan::plan`), the run's weights (`CheckedLoadPlan::weights`) and
//! the claim's semantics (`sem_of`). The session's state holds it
//! (`SessionParts::fixed_at_startup`), and says that its run keeps it (`startup_stays`,
//! `meaning_stays`). It does not include that each handle's device is one of the deployment's: the
//! handle's own check at startup gives that (`Backend::opened`), and the session's state has it in
//! `holds_run`.
#[cfg(verus_keep_ghost)]
use super::opened::CheckedLoadPlan;
#[cfg(verus_keep_ghost)]
use super::startup_gives::sem_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::Backend;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::SemanticsEnv;
use coral_spec::model::eval::{Sem, Tensor};
use coral_spec::model::graph::GraphNodeId;
use coral_spec::execution::memory::DeviceId;
use vstd::prelude::*;

verus! {

/// What startup fixed: the devices, the plan that record 0 runs, the run's weights, and the claim's
/// semantics.
pub ghost struct FixedAtStartup {
    /// The devices the session runs on, in the order of `Sides::devices`.
    pub devices: Seq<DeviceId>,
    /// The checked plan, which record 0 runs.
    pub plan: nat,
    /// The weights `check_startup` gave.
    pub weights: IMap<GraphNodeId, Tensor>,
    /// The semantics at which the claim is stated.
    pub sem: Sem,
}

/// The devices of the handles `bs`, in order.
// verus-lint: allow(no-new-open-spec): the handles' devices, read as stated
pub open spec fn devices_of<B: Backend>(bs: Seq<B>) -> Seq<DeviceId> {
    bs.map_values(|b: B| b.view().device)
}

/// What startup fixes for a session opened with `o`, over policy environment `pe`, on the handles
/// `bs` (`Sides::devices`).
// verus-lint: allow(no-new-open-spec): the record of what startup fixed, read as stated
pub open spec fn fixed_at_startup<B: Backend>(
    o: CheckedLoadPlan,
    pe: SemanticsEnv,
    bs: Seq<B>,
) -> FixedAtStartup {
    FixedAtStartup {
        devices: devices_of(bs),
        plan: o.plan(),
        weights: o.weights(),
        sem: sem_of(pe),
    }
}

} // verus!
