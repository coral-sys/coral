//! **The seam fits**: the session, unchanged, over any device with memory, streams and records
//! claims what it claims over a GPU. No second session, and no statement of its own.
use coral_runtime_execution::session::control::PageReusePolicy;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_session::execution_state::checked_execution::CheckedExecution;
use coral_runtime_plugin::plugin::backend::{DeviceMemory, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::eager::{EagerBackend, MarkUnusable};
use coral_runtime_plugin::plugin::records::DeviceRecords;
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::PinnedFiles;
use vstd::prelude::*;

verus! {

/// **A session over the device `X`, which has no graphs and no communicators, serves the release
/// claim** of its own trace. It is `CheckedExecution::serves`, word for word: what is left to show
/// of a device that runs compiled programs is that it keeps the contracts of the three traits, and
/// that the assumptions about devices can hold of what it did (`history`).
pub fn eager_session_serves<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    X: DeviceMemory + DeviceRecords + MarkUnusable,
    K: HostKernel<EagerBackend<X>>,
    W: Send + Sync,
>(session: &CheckedExecution<'a, P, L, R, F, EagerBackend<X>, K, W>)
    ensures
        forall|pins: PinnedFiles| release_claim(#[trigger] session.execution_state().trace(pins)),
{
    session.serves();
}

} // verus!
