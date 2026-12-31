//! **The pages of the request slots follow the request slots**, in a session whose request slots
//! have pages. A request slot gets pages as its request grows
//! ([`CheckedExecution::try_allocate_pages`]). When a record is back, its steps are judged. A
//! request slot whose request has left gives its pages back. In any other session each of these
//! calls does nothing.
//!
//! The pages learn which request has a request slot when the slot gets its first page. The pages of
//! requests that left are given back before that, so a new request never meets them.
use super::super::request_slots::RequestSlotUpdate;
use super::completed::{stays, BatchedRequestResult};
use super::active_requests::{least, ServedActiveRequests};
use super::*;
#[cfg(verus_keep_ghost)]
use super::go::steps_let_go;
#[cfg(verus_keep_ghost)]
use super::super::grown::lemma_grew_same;
use coral_runtime_session_tables::request_slots::flights::LaunchedBatchedRequest;

verus! {

/// What the pages of the request slot of `w` are told once its tokens are in `back`: of a batched
/// request with proposed tokens how many of its steps stay, of any other that all are judged. **Of
/// one with a fault nothing**: no page of its request is full of judged steps, so none of them is
/// ever offered to the cache. Nothing either of one whose request was over before, for a step
/// before it may have been the fault.
///
/// `apart`: the rule's rounds follow the prompt's last step on the edge along which the pages count
/// steps. There each round is one step after the prompt, whichever it is, and none of it stays.
fn verdict<W>(
    w: LaunchedBatchedRequest,
    back: Option<&BatchedRequestResult<W>>,
    apart: bool,
) -> (ask: Option<RequestSlotUpdate>)
    ensures
        back matches Some(t) && (t.gone || !t.pages_reusable) ==> ask is None,
        apart && w.gives == 1 && !(back matches Some(t) && (t.gone || !t.pages_reusable)) ==> ask
            == Some(RequestSlotUpdate::Stays(0)),
        // A batched request of the prompt that gives no output, by any rule.
        w.gives == 0 && !(back matches Some(t) && (t.gone || !t.pages_reusable)) && w.old + w.steps
            <= usize::MAX ==> ask == Some(RequestSlotUpdate::Judged((w.old + w.steps) as usize)),
{
    if let Some(t) = back {
        if t.gone || !t.pages_reusable {
            return None;
        }
    }
    if apart && w.gives == 1 {
        return Some(RequestSlotUpdate::Stays(0));
    }
    if w.gives <= 1 {
        let n = (w.old as usize).checked_add(w.steps as usize)?;
        return Some(RequestSlotUpdate::Judged(n));
    }
    match &back?.delivered {
        Some(Ok(x)) => Some(
            RequestSlotUpdate::Stays(least(stays(x.next.as_slice()), w.steps as usize)),
        ),
        _ => None,
    }
}

/// Two such changes one after the other are one such change.
pub(super) proof fn lemma_let_go_twice<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    a: ExecutionState<'a, P, L, R, F, B, K, W>,
    b: ExecutionState<'a, P, L, R, F, B, K, W>,
    c: ExecutionState<'a, P, L, R, F, B, K, W>,
)
    requires
        steps_let_go(a, b) && steps_let_go(b, c),
    ensures
        steps_let_go(a, c),
{
    reveal(steps_let_go);
    lemma_grew_trans(a, b, c);
    assert(c.same_clients(&a)) by {
        assert forall|q: ReqId| #[trigger] c.live(q) == a.live(q) by {
            assert(b.live(q) == a.live(q));
        }
    }
}

/// No change at all is such a change too.
pub(super) proof fn lemma_let_go_none<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(a: ExecutionState<'a, P, L, R, F, B, K, W>)
    requires
        a.holds(),
    ensures
        steps_let_go(a, a),
{
    reveal(steps_let_go);
    lemma_grew_same(a);
}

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
    /// **Updates request slot `q`** as `ask` says (`ExecutionState::update_request_slot`). The
    /// server's loop asks through its [`ServedActiveRequests`]; a caller that names the batched
    /// requests of a record itself ([`CheckedExecution::submit_plan`]) asks here. `false`: the
    /// update is not allowed, and nothing changed.
    pub fn update_request_slot(self, q: usize, ask: RequestSlotUpdate) -> (o: (Self, bool))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && o.0.gate()
                == self.gate(),
    {
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let ok = state.update_request_slot(q, ask);
        proof {
            state.lemma_clients_kept(&before);
            state.lemma_only_engine(&before);
            reveal(steps_let_go);
        }
        (CheckedExecution::again(state, gate, Ghost(before)), ok)
    }

    /// **The steps of a record that is back are judged.** A batched request keeps its steps up to
    /// its last one; one with proposed tokens keeps those that its tokens allow (`back`, one entry
    /// for each batched request). What the batched requests say of requests that ended does no
    /// harm, since these leave.
    pub(super) fn settle_batched_requests(
        self,
        requests: &[LaunchedBatchedRequest],
        back: &[BatchedRequestResult<W>],
    ) -> (o: Self)
        ensures
            steps_let_go(self.execution_state(), o.execution_state()) && o.gate() == self.gate(),
    {
        let ghost a = self.execution_state();
        proof {
            use_type_invariant(&self);
            lemma_let_go_none(a);
        }
        let links = self.state.path.startup_ref().links();
        let apart = links.input_edge != links.across;
        let mut owner = self;
        let mut i: usize = 0;
        while i < requests.len()
            invariant
                i <= requests@.len() && steps_let_go(a, owner.execution_state()) && owner.gate()
                    == self.gate(),
            decreases requests@.len() - i,
        {
            let ghost before = owner.execution_state();
            let w = requests[i];
            // Nobody may read what a faulted request wrote into its pages: none of its steps is
            // judged, and the cache gives up what it has of them.
            let good = i >= back.len() || back[i].pages_reusable;
            if !good {
                owner = owner.invalidate_request_slot_pages(w.request_slot as usize);
                proof {
                    lemma_let_go_twice(a, before, owner.execution_state());
                }
            }
            let ask = verdict(
                w,
                if i < back.len() {
                    Some(&back[i])
                } else {
                    None
                },
                apart,
            );
            let ghost before = owner.execution_state();
            if let Some(ask) = ask {
                let (next, ok) = owner.update_request_slot(w.request_slot as usize, ask);
                owner = next;
                proof {
                    lemma_let_go_twice(a, before, owner.execution_state());
                }
                // Under a plan that keeps a state after each step, a batched request without a
                // proposed token left its states in units of the stock too, and the request slot
                // waits for their verdict: all of them stay. Of a round none does, so it gets no
                // second call.
                if !ok && w.gives <= 1 && !(apart && w.gives == 1) {
                    let ghost before = owner.execution_state();
                    let (next, _ok) = owner.update_request_slot(
                        w.request_slot as usize,
                        RequestSlotUpdate::Stays(w.steps as usize),
                    );
                    owner = next;
                    proof {
                        lemma_let_go_twice(a, before, owner.execution_state());
                    }
                }
            }
            i += 1;
        }
        owner
    }

    /// **The old pages of the request slots `slots` leave**, those before each store's window. This
    /// runs after the offers to the prefix cache: a page of any request slot that still waits for
    /// the cache holds all of them back. So a caller that offers the last waiting page asks for all
    /// requests that run, also for one that has no batched request in this record
    /// ([`Self::cache_full_pages`]).
    pub(super) fn release_window_pages(self, slots: &[u16]) -> (o: Self)
        ensures
            steps_let_go(self.execution_state(), o.execution_state()) && o.gate() == self.gate(),
    {
        let ghost a = self.execution_state();
        proof {
            use_type_invariant(&self);
            lemma_let_go_none(a);
        }
        let mut owner = self;
        let mut i: usize = 0;
        while i < slots.len()
            invariant
                i <= slots@.len() && steps_let_go(a, owner.execution_state()) && owner.gate()
                    == self.gate(),
            decreases slots@.len() - i,
        {
            let ghost before = owner.execution_state();
            let (next, _ok) = owner.update_request_slot(slots[i] as usize, RequestSlotUpdate::Pass);
            owner = next;
            proof {
                lemma_let_go_twice(a, before, owner.execution_state());
            }
            i += 1;
        }
        owner
    }

    /// **The request slots `left` give their pages back.** One whose request had no pages is passed
    /// over.
    pub(super) fn release_request_slots(self, left: &[u16]) -> (o: Self)
        ensures
            steps_let_go(self.execution_state(), o.execution_state()) && o.gate() == self.gate(),
    {
        let ghost a = self.execution_state();
        proof {
            use_type_invariant(&self);
            lemma_let_go_none(a);
        }
        let mut owner = self;
        let mut i: usize = 0;
        while i < left.len()
            invariant
                i <= left@.len() && steps_let_go(a, owner.execution_state()) && owner.gate()
                    == self.gate(),
            decreases left@.len() - i,
        {
            let ghost before = owner.execution_state();
            let (next, _ok) = owner.update_request_slot(left[i] as usize, RequestSlotUpdate::Leave);
            owner = next;
            proof {
                lemma_let_go_twice(a, before, owner.execution_state());
            }
            i += 1;
        }
        owner
    }

    /// `ExecutionState::try_allocate_pages`.
    #[allow(clippy::manual_map, reason = "Verus reads a plain match; Option::map takes a closure it does not specify")]
    fn allocate_pages_for_slot(self, request_slot: u16, stores: &[u32], pages: (u32, u32)) -> (o: (
        Self,
        Option<u32>,
    ))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && o.0.gate()
                == self.gate(),
    {
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let n = state.try_allocate_pages(
            request_slot as usize,
            stores,
            pages.0 as usize,
            pages.1 as usize,
        );
        proof {
            state.lemma_clients_kept(&before);
            state.lemma_only_engine(&before);
            reveal(steps_let_go);
        }
        let n = match n {
            Some(n) => Some(n as u32),
            None => None,
        };
        (CheckedExecution::again(state, gate, Ghost(before)), n)
    }

    /// **Allocates pages for the request in slot `request_slot`: equally many from each of
    /// `stores`, at least `pages.0` and at most `pages.1`, or none**
    /// (`EngineHandle::try_allocate_pages`). A request that has nothing there yet takes the slot
    /// with them. `Some(n)`: it has its slot, and `n` pages more from each store. `None`: nothing
    /// was taken.
    pub fn try_allocate_pages(
        self,
        active_requests: &mut ServedActiveRequests<W>,
        request_slot: u16,
        stores: &[u32],
        pages: (u32, u32),
    ) -> (o: (Self, Option<u32>))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && o.0.gate()
                == self.gate(),
            final(active_requests).there() == old(active_requests).there(),
    {
        let ghost a = self.execution_state();
        let left = active_requests.take_left();
        let owner = self.release_request_slots(left.as_slice());
        let ghost b = owner.execution_state();
        proof {
            use_type_invariant(&owner);
        }
        let (owner, n) = owner.allocate_pages_for_slot(request_slot, stores, pages);
        let ghost c = owner.execution_state();
        proof {
            use_type_invariant(&owner);
            lemma_let_go_twice(a, b, c);
        }
        // A request that takes a request slot needs a unit for its state. If only that unit is
        // missing, a kept state is evicted. A refusal for any other reason evicts nothing.
        if n.is_some() || pages.0 > pages.1 || owner.state.request_slot_in_use(
            request_slot as usize,
        ) || !owner.state.has_spare(stores, pages.0 as usize) {
            return (owner, n);
        }
        let owner = owner.evict_state_for_new_request();
        let ghost d = owner.execution_state();
        let (owner, n) = owner.allocate_pages_for_slot(request_slot, stores, pages);
        proof {
            lemma_let_go_twice(a, c, d);
            lemma_let_go_twice(a, d, owner.execution_state());
        }
        (owner, n)
    }

    /// **The request in slot `s` leaves it**, and gives its pages back, as each slot that
    /// came free before does. A slot that a record in flight names, or that a copy holds, is not
    /// free yet and keeps its pages. Returns whether there was a request.
    pub fn remove_request(self, active_requests: &mut ServedActiveRequests<W>, s: u16) -> (o: (
        Self,
        bool,
    ))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && o.0.gate()
                == self.gate(),
            final(active_requests).there() == old(active_requests).there(),
    {
        let was_there = active_requests.leaves(s);
        let left = active_requests.take_left();
        (self.release_request_slots(left.as_slice()), was_there)
    }

    /// How many pages of store `store` are free. `None`: the model has no such store.
    pub fn free_page_count(&self, store: usize) -> (n: Option<usize>) {
        proof {
            use_type_invariant(self);
        }
        self.state.free_page_count(store)
    }

    /// Whether a prompt can leave the state after its last whole page as a mid-prompt state, in the
    /// record that takes the prompt's last part. Then no record has to end there.
    pub fn keeps_mid_prompt_state(&self) -> (b: bool) {
        proof {
            use_type_invariant(self);
        }
        self.state.keeps_mid_prompt_state()
    }

    /// How many batched requests of the submitted records were to leave a mid-prompt state and
    /// found no unit for it.
    pub fn ways_unplaced(&self) -> (n: u64) {
        proof {
            use_type_invariant(self);
        }
        self.state.ways_unplaced()
    }

    /// How many kept states were evicted while the host's memory had no copy of them.
    pub fn states_evicted_without_offload(&self) -> (n: u64) {
        self.state.states_evicted_without_offload()
    }
}

} // verus!
