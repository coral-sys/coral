//! **The prefix cache by request slots, over the wire** (`CheckedExecution::enable_prefix_reuse`
//! and the others of `execution_state/checked_execution/marks.rs`). A server that is gone keeps no
//! prefixes.
use crate::names::step;
use super::RunningSession;
use coral_runtime_execution::session::control::{marks::states::LookBack, PageReusePolicy};
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_session::execution_state::marks::PrefixMade;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::checked_execution::go::steps_let_go;
use coral_runtime_session::execution_state::checked_execution::marks::{
    ExecutionPrefixReuse, PrefixFound,
};
use coral_runtime_session::execution_state::checked_execution::active_requests::ServedActiveRequests;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::ExecutionState;
use coral_runtime_plugin::plugin::backend::HostKernel;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::target::ServedTarget;
use coral_runtime_plugin::plugin::StepRule;
use coral_runtime_requests::{StoreIdWire, RequestSlot, StatesKept, StepIdWire, WaitingClient};
use vstd::prelude::*;

verus! {

/// How far `how` lets a later state be looked for, each number in its own place.
fn look_back(how: &StatesKept) -> (b: LookBack)
    ensures
        b.max_pages_back as int == how.lookback as int && b.max_pages_per_call as int
            == how.max_pages_searched as int && b.prompt_ends_offloaded
            == how.prompt_ends_offloaded,
{
    LookBack {
        max_pages_back: how.lookback as usize,
        max_pages_per_call: how.max_pages_searched as usize,
        prompt_ends_offloaded: how.prompt_ends_offloaded,
    }
}

impl<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
> RunningSession<L, R, F, T, K, P> {
    /// **The session gets its cache**, or says why it can have none
    /// (`CheckedExecution::enable_prefix_reuse`): asked before the first request. `how` it keeps
    /// the states of texts is advice.
    pub(crate) fn cache_made(
        &mut self,
        active_requests: &mut ServedActiveRequests<WaitingClient>,
        how: StatesKept,
    ) -> (r: PrefixMade)
        ensures
            final(self).only_step_names_released(old(self)),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
            reveal(steps_let_go);
        }
        let Some(s) = self.execution.take() else {
            return PrefixMade::NoPages;
        };
        let (s, r) = s.enable_prefix_reuse(
            active_requests,
            how.tokens_between_states,
            look_back(&how),
        );
        self.put_back(s, Ghost(*old(self)));
        r
    }

    /// **What the cache has of the input of the request at `root`**
    /// (`CheckedExecution::lookup_prefix`). `None`: this session has no prefix cache, or no such
    /// request.
    pub(crate) fn owner_lookup_prefix(&mut self, root: StepIdWire, now: u64) -> (r: Option<
        PrefixFound,
    >)
        ensures
            final(self).only_step_names_released(old(self)),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
            reveal(steps_let_go);
        }
        let s = self.execution.take()?;
        let (s, r) = s.lookup_prefix(step(root), now);
        self.put_back(s, Ghost(*old(self)));
        r
    }

    /// How many pages the request at `root` lacks behind a window of all that would come back from
    /// the host's memory (`CheckedExecution::missing_window_pages`). `None`: the session does not
    /// say.
    pub fn missing_window_pages(&mut self, root: StepIdWire, now: u64) -> (n: Option<usize>)
        ensures
            final(self).only_step_names_released(old(self)),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
            reveal(steps_let_go);
        }
        let s = self.execution.take()?;
        let (s, n) = s.missing_window_pages(step(root), now);
        self.put_back(s, Ghost(*old(self)));
        n
    }

    /// **The request in request slot `request_slot`, which ran nothing yet, resumes after the
    /// cached prefix that was found for it** (`CheckedExecution::resume_from_prefix`).
    pub(crate) fn owner_resume_from_prefix(
        &mut self,
        active_requests: &mut ServedActiveRequests<WaitingClient>,
        request_slot: RequestSlot,
    ) -> (r: ExecutionPrefixReuse)
        ensures
            final(self).only_step_names_released(old(self)),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
            reveal(steps_let_go);
        }
        let Some(s) = self.execution.take() else {
            return ExecutionPrefixReuse::NotReused;
        };
        let (s, r) = s.resume_from_prefix(active_requests, request_slot.0);
        self.put_back(s, Ghost(*old(self)));
        r
    }

    /// **Places for the states of `n` rows that stop in the next record, of `way` that leave one on
    /// their way, and for `proposed` steps that may not count**
    /// (`CheckedExecution::recurrent_state_places_for`). How many there are.
    pub(crate) fn recurrent_state_places_for(
        &mut self,
        active_requests: &mut ServedActiveRequests<WaitingClient>,
        n: u32,
        way: u32,
        proposed: u32,
    ) -> (r: u32)
        ensures
            final(self).only_step_names_released(old(self)),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
            reveal(steps_let_go);
        }
        let Some(s) = self.execution.take() else {
            return 0;
        };
        let (s, r) = s.recurrent_state_places_for(active_requests, n, way, proposed);
        self.put_back(s, Ghost(*old(self)));
        r
    }

    /// **The state that the request at `request_slot` stands on stays for others**
    /// (`CheckedExecution::keep_recurrent_state`). `false`: no place for one more, or none is kept.
    pub(crate) fn keep_recurrent_state(
        &mut self,
        active_requests: &mut ServedActiveRequests<WaitingClient>,
        request_slot: RequestSlot,
    ) -> (r: bool)
        ensures
            final(self).only_step_names_released(old(self)),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
            reveal(steps_let_go);
        }
        let Some(s) = self.execution.take() else {
            return false;
        };
        let (s, r) = s.keep_recurrent_state(active_requests, request_slot.0);
        self.put_back(s, Ghost(*old(self)));
        r
    }

    /// **No lookup finds the pages of the request in request slot `request_slot` any more**, and
    /// the request itself goes on (`CheckedExecution::invalidate_cached_prefix`).
    pub(crate) fn invalidate_cached_prefix(
        &mut self,
        active_requests: &mut ServedActiveRequests<WaitingClient>,
        request_slot: RequestSlot,
    )
        ensures
            final(self).only_step_names_released(old(self)),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
            reveal(steps_let_go);
        }
        let Some(s) = self.execution.take() else {
            return;
        };
        let s = s.invalidate_cached_prefix(active_requests, request_slot.0);
        self.put_back(s, Ghost(*old(self)));
    }

    /// **The cache gets each full page whose tokens are judged**
    /// (`CheckedExecution::cache_full_pages`). How many came in.
    pub(crate) fn cache_full_pages(
        &mut self,
        active_requests: &mut ServedActiveRequests<WaitingClient>,
        now: u64,
    ) -> (r: usize)
        ensures
            final(self).only_step_names_released(old(self)),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
            reveal(steps_let_go);
        }
        let Some(s) = self.execution.take() else {
            return 0;
        };
        let (s, r) = s.cache_full_pages(active_requests, now);
        self.put_back(s, Ghost(*old(self)));
        r
    }

    /// **The cache lets go pages that nobody reads** until `want` of the first store are free, and
    /// `windowed_pages` of each one behind a window (`CheckedExecution::evict_for_room`). How many
    /// went, and how many there are.
    pub(crate) fn evict_for_room(
        &mut self,
        active_requests: &mut ServedActiveRequests<WaitingClient>,
        want: usize,
        windowed_pages: usize,
    ) -> (n: (usize, (Option<usize>, Option<usize>)))
        ensures
            final(self).only_step_names_released(old(self)),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
            reveal(steps_let_go);
        }
        let Some(s) = self.execution.take() else {
            return (0, (None, None));
        };
        let (s, n) = s.evict_for_room(active_requests, want, windowed_pages);
        self.put_back(s, Ghost(*old(self)));
        n
    }

    /// **The request in `request_slot` leaves it, and its pages go back**
    /// (`CheckedExecution::remove_request`). `false`: there is none, or the state is lost.
    pub(crate) fn remove_request(
        &mut self,
        active_requests: &mut ServedActiveRequests<WaitingClient>,
        request_slot: RequestSlot,
    ) -> (r: bool)
        ensures
            final(self).only_step_names_released(old(self)),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
            reveal(steps_let_go);
        }
        let Some(s) = self.execution.take() else {
            return false;
        };
        let (s, r) = s.remove_request(active_requests, request_slot.0);
        self.put_back(s, Ghost(*old(self)));
        r
    }

    /// With how many equal tokens the inputs of the requests at `a` and `b` begin
    /// (`CheckedExecution::common_prefix_len`).
    pub fn common_prefix_len(&self, a: StepIdWire, b: StepIdWire) -> (n: u32) {
        match self.execution.get() {
            Some(s) => s.common_prefix_len(step(a), step(b)),
            None => 0,
        }
    }

    /// The pages of `request_slot` in store `store` (`CheckedExecution::request_pages`).
    pub fn request_pages(&self, store: StoreIdWire, request_slot: RequestSlot) -> (l: &[u32]) {
        match self.execution.get() {
            Some(s) => s.request_pages(store.0 as usize, request_slot.0),
            None => &[],
        }
    }
}

} // verus!
