//! **The way out, and room on the card, as the serving loop asks for them.**
use super::*;
use crate::names::step;
use coral_runtime_requests::{StepIdWire, WaitingClient};

verus! {

impl<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
> RunningSession<L, R, F, T, K, P> {
    /// Room for what the request at `root` would restore
    /// (`CheckedExecution::make_room_for_restore`).
    pub(crate) fn make_room_for_restore(
        &mut self,
        active_requests: &mut ServedActiveRequests<WaitingClient>,
        root: StepIdWire,
        want: usize,
    ) -> (n: (usize, usize))
        ensures
            final(self).only_step_names_released(old(self)),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
            reveal(steps_let_go);
        }
        let Some(s) = self.execution.take() else {
            return (0, 0);
        };
        let (s, n) = s.make_room_for_restore(active_requests, step(root), want);
        self.put_back(s, Ghost(*old(self)));
        n
    }

    /// Submits one offload (`CheckedExecution::submit_offload`).
    pub(crate) fn submit_offload(
        &mut self,
        active_requests: &mut ServedActiveRequests<WaitingClient>,
        most: u32,
        enough: u32,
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
        let (s, n) = s.submit_offload(active_requests, most, enough);
        self.put_back(s, Ghost(*old(self)));
        went(n)
    }
}

} // verus!
