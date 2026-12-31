//! **The devices really hold what the trace says** (`CheckedExecution::world`): the seen world of a
//! session, which the server's gate asks for beside the release claim, equals the one that its
//! trace names.
//!
//! Each call that changes a session consumes the `CheckedExecution` and returns another one. So
//! this look, the claim (`CheckedExecution::serves`) and the release of a token are of one state as
//! long as the server holds the same value.
#[cfg(verus_keep_ghost)]
use super::released::trace_from;
use super::checked_execution::CheckedExecution;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::{groups::lemma_state, world_seen::lemma_world_fields};
use coral_runtime_plugin::plugin::serving::seen::DeviceRecordsSeen;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::PinnedFiles;

verus! {

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> CheckedExecution<'a, P, L, R, F, B, K, W> {
    /// **What the devices and hosts of the session hold is the world of its trace.** Nothing is
    /// asked of the caller. The call asks each handle for its records (`records()`) and changes
    /// nothing.
    pub fn world(&self) -> (r: Tracked<DeviceRecordsSeen>)
        ensures
            forall|pins: PinnedFiles|
                DeviceRecordsSeen::says(&r@) == (#[trigger] self.execution_state().trace(
                    pins,
                )).world,
    {
        let state = self.state_ref();
        proof {
            assert(path_state(state.path.view(), state.path.startup().served().d())) by {
                reveal(ExecutionState::state_holds);
            }
            lemma_state(state.path.view(), state.path.startup().served().d());
        }
        let r = state.path.look_world();
        proof {
            lemma_world_fields(state.path.view().sides);
            assert forall|pins: PinnedFiles|
                DeviceRecordsSeen::says(&r@) == (#[trigger] state.trace(pins)).world by {
                state.lemma_trace_from(pins);
                reveal(trace_from);
            }
        }
        r
    }
}

} // verus!
