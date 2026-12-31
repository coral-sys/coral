//! **Offload to the host cache and restore** ([`CheckedExecution::submit_offload`] and the others),
//! as the serving loop asks for them.
use super::RunningSession;
use coral_runtime_execution::session::control::PageReusePolicy;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_executor::{CopiesInFlight, TransferCounts};
use coral_runtime_session::execution_state::checked_execution::host_offload::ExecutionTransferCounts;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::checked_execution::go::{copies_went, steps_let_go};
use coral_runtime_session::execution_state::checked_execution::active_requests::ServedActiveRequests;
use coral_runtime_plugin::plugin::backend::HostKernel;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::target::ServedTarget;
use coral_runtime_plugin::plugin::StepRule;
use coral_runtime_requests::{RequestSlot, WaitingClient};
use vstd::prelude::*;

mod out;

verus! {

fn went(n: ExecutionTransferCounts) -> TransferCounts {
    TransferCounts { pages: n.pages, recurrent_states: n.recurrent_states }
}

impl<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
> RunningSession<L, R, F, T, K, P> {
    /// **Begins to restore the request in request slot `request_slot` from the host cache**
    /// (`CheckedExecution::begin_restore`): after how many tokens it resumes then. `None`: nothing
    /// was allocated.
    pub(crate) fn owner_begin_restore(
        &mut self,
        active_requests: &mut ServedActiveRequests<WaitingClient>,
        request_slot: RequestSlot,
    ) -> (r: Option<u32>)
        ensures
            final(self).only_step_names_released(old(self)),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
            reveal(steps_let_go);
        }
        let s = self.execution.take()?;
        let (s, r) = s.begin_restore(active_requests, request_slot.0);
        self.put_back(s, Ghost(*old(self)));
        r
    }

    /// Submits one copy of a restore (`CheckedExecution::submit_restore`).
    pub(crate) fn submit_restore(
        &mut self,
        active_requests: &mut ServedActiveRequests<WaitingClient>,
    ) -> (r: TransferCounts)
        ensures
            final(self).copies_says(old(self)),
    {
        proof {
            reveal(RunningSession::copies_says);
            reveal(copies_went);
        }
        let Some(s) = self.execution.take() else {
            return TransferCounts { pages: 0, recurrent_states: 0 };
        };
        let (s, r) = s.submit_restore(active_requests);
        self.put_back(s, Ghost(*old(self)));
        went(r)
    }

    /// Takes in each copy whose end the host sees by now (`CheckedExecution::poll_transfers`).
    pub(crate) fn poll_transfers(
        &mut self,
        active_requests: &mut ServedActiveRequests<WaitingClient>,
        came: &mut Vec<(RequestSlot, bool)>,
    ) -> (r: CopiesInFlight)
        ensures
            final(self).copies_says(old(self)),
    {
        proof {
            reveal(RunningSession::copies_says);
            reveal(copies_went);
        }
        let Some(s) = self.execution.take() else {
            return CopiesInFlight { offloads: 0, restores: 0 };
        };
        let mut at: Vec<(u16, bool)> = Vec::new();
        let (s, (offloads, restores)) = s.poll_transfers(active_requests, &mut at);
        self.put_back(s, Ghost(*old(self)));
        let mut i: usize = 0;
        while i < at.len()
            decreases at@.len() - i,
        {
            came.push((RequestSlot(at[i].0), at[i].1));
            i += 1;
        }
        CopiesInFlight { offloads, restores }
    }

    /// So many pages may be on their way there at once, and as many back
    /// (`CheckedExecution::max_copies`). 0: there are no places in the host's memory.
    pub fn max_copies(&self) -> u32 {
        match self.execution.get() {
            Some(s) => s.max_copies(),
            None => 0,
        }
    }
}

} // verus!
