//! Builds an `OpenedPlans` as a ghost value from its parts. Only the check that a session's open
//! premises do not contradict each other uses it. No code can run with such a value.
use super::*;

verus! {

/// The opened plans with these fields.
pub proof fn lemma_opened_plans_of<U>(
    startup: CheckedLoadPlan,
    hosts: Vec<u64>,
    plans: Vec<PlanOpened<U>>,
) -> (x: OpenedPlans<U>)
    ensures
        x.spec_checked_checkpoint() == startup,
        x.spec_hosts() == hosts@,
        x.spec_plans() == plans@ && !x.spec_uses_copy_stream(),
{
    OpenedPlans {
        checked_checkpoint: startup,
        hosts,
        plans,
        copy_stream: Err(CopyStreamRefusal::NoCopy),
        host_rows: OpenPending { _not_filled: () },
    }
}

} // verus!
