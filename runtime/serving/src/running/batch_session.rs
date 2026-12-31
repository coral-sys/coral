//! **A turn by request slots, over the wire**
//! ([`RunningSession::wait_and_maybe_submit_batched_requests`],
//! [`RunningSession::deliver_completed_tokens`], [`RunningSession::submit_batched_requests`]): the
//! engine's calls (`CheckedExecution::wait_and_maybe_submit`,
//! `CheckedExecution::deliver_completed_tokens`, `CheckedExecution::submit_batch`). The caller says
//! how many steps each batched request makes. The request slots say whose the tokens are and what a
//! batched request takes in.
use crate::names::{err_out, execution_out, fault_out, step, step_out};
#[cfg(verus_keep_ghost)]
use crate::names::{err_as, execution_of, fault_as};
use crate::seam::request_results_out;
#[cfg(verus_keep_ghost)]
use crate::seam::{end_is_reported, lemma_end_is_reported, request_results_as};
use super::RunningSession;
#[cfg(verus_keep_ghost)]
use super::done_result_as;
use coral_runtime_execution::session::control::{CallErr, CallRefusal, PageReusePolicy, SessionFault};
use coral_runtime_table_checks::session_library::SessionLibrary;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::session_gate::released_extends;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::checked_execution::go::steps_let_go;
use coral_runtime_session::execution_state::checked_execution::go::{SubmitRefusal, BatchRefusal};
use coral_runtime_session::execution_state::checked_execution::active_requests::{
    wait_and_submit::NextSubmitResult, ServedActiveRequests,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::checked_execution::active_requests::{
    wait_and_submit::{
        gives::lemma_delivered_batched_requests_have_ends, oldest_record_read_ensures,
    },
    batched_requests_asked, submit_batch_ensures,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::{names::NamedBatchedRequest, ExecutionState};
use coral_runtime_session::execution_state::names::{InvocationId, BlockOrigin};
use coral_runtime_executor::{HowMade, FollowingSubmission};
use coral_runtime_plugin::plugin::backend::HostKernel;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::target::ServedTarget;
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqId;
use coral_runtime_requests::{
    StoreIdWire, CallErrWire, InvocationIdWire, FaultWire, BatchRefusedWire, RequestSlot,
    BatchedRequestResultWire, StepIdWire, WaitingClient, CallRefusalWire,
};
use vstd::prelude::*;

verus! {

/// The wire's answer to a turn says what the engine's says. `waits`: a record in
/// flight can still be waited for. `kept`: why the session has stopped, if it has.
spec fn submission_as(
    w: Result<InvocationIdWire, BatchRefusedWire>,
    r: Result<InvocationId, BatchRefusal>,
    waits: bool,
    kept: Option<SessionFault>,
) -> bool {
    match (w, r) {
        (Ok(a), Ok(b)) => execution_of(a) == b,
        (Err(BatchRefusedWire::Stopped(FaultWire::Panicked)), Err(BatchRefusal::Gone)) => true,
        (Err(BatchRefusedWire::Busy), Err(BatchRefusal::Row(SubmitRefusal::Full))) => waits,
        (
            Err(BatchRefusedWire::Busy),
            Err(BatchRefusal::Row(SubmitRefusal::Engine(CallErr::Refused(why)))),
        ) => waits && lifted_by_a_wait(why),
        (
            Err(BatchRefusedWire::Refused(CallRefusalWire::OutOfRange)),
            Err(BatchRefusal::Row(SubmitRefusal::Full)),
        ) => !waits,
        (
            Err(BatchRefusedWire::InvalidStepCounts),
            Err(BatchRefusal::Row(SubmitRefusal::Takes)),
        ) => true,
        (
            Err(BatchRefusedWire::RequestCannotStep(p)),
            Err(BatchRefusal::Row(SubmitRefusal::Row(q))),
        ) => p == q,
        (
            Err(BatchRefusedWire::Refused(a)),
            Err(BatchRefusal::Row(SubmitRefusal::Engine(CallErr::Refused(why)))),
        ) => err_as(CallErrWire::Refused(a), CallErr::Refused(why)) && !(a is Faulted) && !(waits
            && lifted_by_a_wait(why)),
        (
            Err(BatchRefusedWire::Stopped(a)),
            Err(BatchRefusal::Row(SubmitRefusal::Engine(b))),
        ) => stop_as(a, b, kept) && a != FaultWire::Panicked,
        _ => false,
    }
}

/// `w` says why the session has stopped: in this call, by its answer `e`, or before it, which the
/// engine refuses as `Faulted`. `kept`: the reason that the session keeps.
pub closed spec fn stop_as(w: FaultWire, e: CallErr, kept: Option<SessionFault>) -> bool {
    err_as(CallErrWire::Stopped(w), e) || e == CallErr::Refused(CallRefusal::Faulted) && (
    kept matches Some(f) && fault_as(w, f))
}

/// The engine refused a record since the session had stopped before.
spec fn is_stopped_before(r: Result<InvocationId, BatchRefusal>) -> bool {
    r == Err::<InvocationId, _>(
        BatchRefusal::Row(SubmitRefusal::Engine(CallErr::Refused(CallRefusal::Faulted))),
    )
}

/// How a record was made, over the wire. It is for a count, and says nothing of the record.
fn made_out(how: BlockOrigin) -> HowMade {
    match how {
        BlockOrigin::Closed => HowMade::Closed,
        BlockOrigin::AnewPlan => HowMade::AnewPlan,
        BlockOrigin::AnewValue => HowMade::AnewValue,
        BlockOrigin::AnewBlock => HowMade::AnewBlock,
        BlockOrigin::Looked => HowMade::Looked,
        BlockOrigin::Never => HowMade::Never,
    }
}

/// **The refusals that the end of a record in flight can lift.** Each may have a cause too that no
/// wait lifts, so it is told as a wait only while a record is in flight.
pub closed spec fn lifted_by_a_wait(why: CallRefusal) -> bool {
    why is NotCompleted || why is NoFreeBufferPart || why is RecordInFlight
}

/// `lifted_by_a_wait`, computed.
fn is_lifted_by_a_wait(why: &CallRefusal) -> (b: bool)
    ensures
        b == lifted_by_a_wait(*why),
{
    matches!(
        why,
        CallRefusal::NotCompleted | CallRefusal::NoFreeBufferPart | CallRefusal::RecordInFlight
    )
}

/// The engine's answer to a turn, over the wire. **What a wait can help is told as a wait here,
/// and nowhere else** (`Busy`). `waits`: a record in flight can still be waited for; without one
/// the engine's own reason is told. `kept`: why the session has stopped. One that had stopped
/// before says so by that reason: after a refusal the session goes on.
fn went_out(r: Result<InvocationId, BatchRefusal>, waits: bool, kept: Option<SessionFault>) -> (w:
    Result<InvocationIdWire, BatchRefusedWire>)
    requires
        is_stopped_before(r) ==> kept is Some,
    ensures
        submission_as(w, r, waits, kept),
{
    match r {
        Ok(x) => Ok(execution_out(x)),
        Err(BatchRefusal::Gone) => Err(BatchRefusedWire::Stopped(FaultWire::Panicked)),
        Err(BatchRefusal::Row(SubmitRefusal::Full)) => Err(
            if waits {
                BatchRefusedWire::Busy
            } else {
                // No wait makes room: the tokens that were read have to be delivered first, or
                // the records' numbers have run out. `Full` would say that a client's list is full,
                // which a server waits for.
                BatchRefusedWire::Refused(CallRefusalWire::OutOfRange)
            },
        ),
        Err(BatchRefusal::Row(SubmitRefusal::Takes)) => Err(BatchRefusedWire::InvalidStepCounts),
        Err(BatchRefusal::Row(SubmitRefusal::Row(p))) => Err(
            BatchRefusedWire::RequestCannotStep(p),
        ),
        Err(BatchRefusal::Row(SubmitRefusal::Engine(CallErr::Refused(CallRefusal::Faulted)))) => {
            match kept {
                Some(why) => Err(BatchRefusedWire::Stopped(fault_out(why))),
                None => {
                    assert(false);
                    Err(BatchRefusedWire::Stopped(FaultWire::GivenUp))
                },
            }
        },
        Err(BatchRefusal::Row(SubmitRefusal::Engine(e))) => {
            let busy = match &e {
                CallErr::Refused(why) => waits && is_lifted_by_a_wait(why),
                CallErr::Stopped(_) => false,
            };
            if busy {
                return Err(BatchRefusedWire::Busy);
            }
            Err(
                match err_out(e) {
                    CallErrWire::Refused(why) => BatchRefusedWire::Refused(why),
                    CallErrWire::Stopped(why) => BatchRefusedWire::Stopped(why),
                },
            )
        },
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
    /// The request of `root` takes a request slot (`CheckedExecution::try_admit_request`). `room`:
    /// the tokens that its client can take.
    pub(crate) fn try_admit_request(
        &self,
        active_requests: &mut ServedActiveRequests<WaitingClient>,
        root: StepIdWire,
        room: u32,
    ) -> (s: Option<RequestSlot>) {
        let request_slot = self.execution.get()?.try_admit_request(
            active_requests,
            step(root),
            room,
        )?;
        Some(RequestSlot(request_slot))
    }

    /// **The request in `request_slot` is preempted** (`CheckedExecution::preempt`): it goes on
    /// later, by the root that this gives.
    pub(crate) fn set_aside(
        &mut self,
        active_requests: &ServedActiveRequests<WaitingClient>,
        request_slot: RequestSlot,
    ) -> (r: Option<StepIdWire>)
        ensures
            final(self).set_aside_says(old(self), *active_requests, request_slot, r),
    {
        proof {
            reveal(RunningSession::set_aside_says);
        }
        let s = self.execution.take()?;
        let ghost s0 = s.execution_state();
        let sits = match active_requests.look() {
            Some(all) => all.of(request_slot.0),
            None => None,
        };
        let Some(x) = sits else {
            s.claimed();
            self.execution.put(s);
            return None;
        };
        let (s, r) = s.preempt(x.who, x.root);
        proof {
            s.execution_state().lemma_clients_kept(&s0);
        }
        self.put_back(s, Ghost(*old(self)));
        match r {
            Some(root) => Some(step_out(root)),
            None => None,
        }
    }

    /// How many tokens the client of the run at `root` was given before that run
    /// (`CheckedExecution::delivered_token_count`).
    pub fn emitted_token_count(&self, root: StepIdWire) -> (r: Option<u64>)
        ensures
            self.said_rows_says(root, r),
    {
        proof {
            reveal(RunningSession::said_rows_says);
        }
        match self.execution.get() {
            Some(s) => s.delivered_token_count(step(root)),
            None => None,
        }
    }

    /// **The oldest record is back, its tokens are read, and the next one goes on from them**
    /// (`CheckedExecution::wait_and_maybe_submit`). `next`: its plan, and the steps of each batched
    /// request. `joins`: a request slot is free, so nothing is submitted if somebody waits for one.
    /// No client is told of the tokens before [`Self::deliver_completed_tokens`].
    pub(crate) fn wait_and_maybe_submit_batched_requests(
        &mut self,
        active_requests: &mut ServedActiveRequests<WaitingClient>,
        next: Option<(u32, &[u32])>,
        joins: bool,
    ) -> (r: Result<FollowingSubmission, CallErrWire>)
        ensures
            final(self).wait_and_maybe_submit_says(
                old(self),
                *old(active_requests),
                *final(active_requests),
                next,
                r,
            ),
    {
        proof {
            reveal(RunningSession::wait_and_maybe_submit_says);
        }
        let Some(s) = self.execution.take() else {
            return Err(CallErrWire::Stopped(FaultWire::Panicked));
        };
        let ghost s0 = s.execution_state();
        // One of them is the record that this call waits for.
        let unread = active_requests.unread_record_count();
        let (s, r) = s.wait_and_maybe_submit(active_requests, next, joins);
        let kept = s.broken();
        self.put_back(s, Ghost(*old(self)));
        let ghost s1 = self.execution_state();
        match r {
            Ok(NextSubmitResult::No) => Ok(FollowingSubmission::NotSubmitted),
            Ok(NextSubmitResult::Asked(x, how)) => {
                let ghost e = x;
                proof {
                    let n = next->0;
                    Self::lemma_stopped_behind_the_wait(
                        s0,
                        s1,
                        *old(active_requests),
                        (n.0, n.1@),
                        x,
                    );
                }
                let w = went_out(x, unread > 1, kept);
                proof {
                    let n = next->0;
                    Self::lemma_went(
                        s0,
                        s1,
                        *old(active_requests),
                        *active_requests,
                        (n.0, n.1@),
                        e,
                        w,
                    );
                }
                Ok(FollowingSubmission::Attempted(w, made_out(how)))
            },
            Err(e) => {
                let ghost was = e;
                let w = err_out(e);
                assert(done_result_as(Err(w), Err(was)));
                Err(w)
            },
        }
    }

    /// A session that refuses the record behind a wait since it had stopped keeps the reason
    /// (`ServedActiveRequests::lemma_stopped_before`). From session `a` to `b`, and from the
    /// request slots `s`; `next`: the record's plan, and the steps of each batched request.
    proof fn lemma_stopped_behind_the_wait(
        a: ExecutionState<'static, P, L, R, F, T::B, K, WaitingClient>,
        b: ExecutionState<'static, P, L, R, F, T::B, K, WaitingClient>,
        s: ServedActiveRequests<WaitingClient>,
        next: (u32, Seq<u32>),
        r: Result<InvocationId, BatchRefusal>,
    )
        requires
            exists|
                mid: ExecutionState<'static, P, L, R, F, T::B, K, WaitingClient>,
                x: ServedActiveRequests<WaitingClient>,
            | #[trigger]
                oldest_record_read_ensures(a, mid, s, x) && submit_batch_ensures(
                    mid,
                    b,
                    x,
                    next.0,
                    next.1,
                    r,
                ),
        ensures
            is_stopped_before(r) ==> b.stopped_for() is Some,
    {
        let (mid, x) = choose|
            mid: ExecutionState<'static, P, L, R, F, T::B, K, WaitingClient>,
            x: ServedActiveRequests<WaitingClient>,
        | #[trigger]
            oldest_record_read_ensures(a, mid, s, x) && submit_batch_ensures(
                mid,
                b,
                x,
                next.0,
                next.1,
                r,
            );
        if is_stopped_before(r) {
            x.lemma_stopped_before(mid, b, next.0, next.1, r);
        }
    }

    /// What the engine says of a record that was asked for after a wait, over the wire. From
    /// session `a` to `b` and from the request slots `s` to `t`; `next`: the record's plan, and the
    /// steps of each batched request.
    proof fn lemma_went(
        a: ExecutionState<'static, P, L, R, F, T::B, K, WaitingClient>,
        b: ExecutionState<'static, P, L, R, F, T::B, K, WaitingClient>,
        s: ServedActiveRequests<WaitingClient>,
        t: ServedActiveRequests<WaitingClient>,
        next: (u32, Seq<u32>),
        r: Result<InvocationId, BatchRefusal>,
        w: Result<InvocationIdWire, BatchRefusedWire>,
    )
        requires
            submission_as(
                w,
                r,
                s.there() && s.ghost_slot_table().unread_records() > 1,
                b.stopped_for(),
            ),
            exists|
                mid: ExecutionState<'static, P, L, R, F, T::B, K, WaitingClient>,
                x: ServedActiveRequests<WaitingClient>,
            | #[trigger]
                oldest_record_read_ensures(a, mid, s, x) && s.there()
                    && x.ghost_slot_table().unread_records()
                    == s.ghost_slot_table().unread_records() - 1
                    && t.ghost_slot_table().returned_requests()
                    == x.ghost_slot_table().returned_requests() && t.ghost_slot_table().has_read()
                    && submit_batch_ensures(mid, b, x, next.0, next.1, r),
        ensures
            exists|
                mid: ExecutionState<'static, P, L, R, F, T::B, K, WaitingClient>,
                x: ServedActiveRequests<WaitingClient>,
            | #[trigger]
                oldest_record_read_ensures(a, mid, s, x) && t.ghost_slot_table().returned_requests()
                    == x.ghost_slot_table().returned_requests() && t.ghost_slot_table().has_read()
                    && Self::went_says(mid, b, x, next, w),
    {
        reveal(submit_batch_ensures);
        reveal(RunningSession::went_says);
        let (mid, x) = choose|
            mid: ExecutionState<'static, P, L, R, F, T::B, K, WaitingClient>,
            x: ServedActiveRequests<WaitingClient>,
        | #[trigger]
            oldest_record_read_ensures(a, mid, s, x) && s.there()
                && x.ghost_slot_table().unread_records() == s.ghost_slot_table().unread_records()
                - 1 && t.ghost_slot_table().returned_requests()
                == x.ghost_slot_table().returned_requests() && t.ghost_slot_table().has_read()
                && submit_batch_ensures(mid, b, x, next.0, next.1, r);
        if let Err(BatchRefusal::Row(SubmitRefusal::Engine(e))) = r {
            let asked = choose|asked: Seq<NamedBatchedRequest>| #[trigger]
                b.submit_plan_right(&mid, next.0, asked, Err(e)) && batched_requests_asked(
                    x,
                    next.1,
                    asked,
                );
            assert(b.submit_plan_right(&mid, next.0, asked, Err(e)) && batched_requests_asked(
                x,
                next.1,
                asked,
            ));
            if let CallErr::Refused(why) = e {
                assert(b.submit_plan_right(&mid, next.0, asked, Err(CallErr::Refused(why))));
            }
        }
        assert(Self::went_says(mid, b, x, next, w));
    }

    /// **The tokens that were read go to the requests that they were computed for**
    /// (`CheckedExecution::deliver_completed_tokens`). `js` gets what became of each batched
    /// request.
    pub(crate) fn deliver_completed_tokens(
        &mut self,
        active_requests: &mut ServedActiveRequests<WaitingClient>,
        js: &mut Vec<BatchedRequestResultWire>,
    ) -> (r: Result<(), CallErrWire>)
        ensures
            final(self).deliver_completed_tokens_says(
                old(self),
                *old(active_requests),
                *final(active_requests),
                final(js)@,
                r,
            ),
    {
        proof {
            reveal(RunningSession::deliver_completed_tokens_says);
            reveal(request_results_as);
            reveal(released_extends);
        }
        js.clear();
        let Some(s) = self.execution.take() else {
            return Err(CallErrWire::Stopped(FaultWire::Panicked));
        };
        let ghost s0 = s.execution_state();
        let s = s.deliver_completed_tokens(active_requests);
        let ghost s1 = s.execution_state();
        self.put_back(s, Ghost(*old(self)));
        if let Some(all) = active_requests.look() {
            request_results_out(all.completed_results(), js);
        }
        proof {
            let told = active_requests.ghost_slot_table().returned_requests();
            assert forall|q: ReqId| s0.live(q) && !#[trigger] s1.live(q) implies end_is_reported(
                js@,
                told,
                q,
            ) by {
                lemma_delivered_batched_requests_have_ends(
                    s0,
                    s1,
                    *old(active_requests),
                    *active_requests,
                    q,
                );
                lemma_end_is_reported(js@, told, q);
            }
        }
        Ok(())
    }

    /// **Gets pages for the request at `request_slot`**, as many from each of `stores`, or none
    /// (`CheckedExecution::try_allocate_pages`). `Some`: it has its slot, and so many pages more.
    pub(crate) fn try_allocate_pages(
        &mut self,
        active_requests: &mut ServedActiveRequests<WaitingClient>,
        request_slot: RequestSlot,
        stores: &[StoreIdWire],
        pages: (u32, u32),
    ) -> (n: Option<u32>)
        ensures
            final(self).only_step_names_released(old(self)),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
            reveal(steps_let_go);
        }
        let Some(s) = self.execution.take() else {
            return None;
        };
        let mut of: Vec<u32> = Vec::with_capacity(stores.len());
        let mut i: usize = 0;
        while i < stores.len()
            decreases stores@.len() - i,
        {
            of.push(stores[i].0);
            i += 1;
        }
        let (s, n) = s.try_allocate_pages(active_requests, request_slot.0, of.as_slice(), pages);
        self.put_back(s, Ghost(*old(self)));
        n
    }

    /// **The tokens of the last record go out**, all in one call, after the launch of the next one
    /// (`CheckedExecution::deliver_tokens`). `false`: some still wait, so ask again before the
    /// thread sleeps. The numbers of the clients to wake are added at the end of `wake`.
    pub fn deliver_tokens(&mut self, wake: &mut Vec<WaitingClient>) -> (all: bool)
        ensures
            final(self).deliver_tokens_says(old(self)),
    {
        proof {
            reveal(RunningSession::deliver_tokens_says);
            reveal(steps_let_go);
            reveal(released_extends);
        }
        let Some(s) = self.execution.take() else {
            return true;
        };
        let (s, all) = s.deliver_tokens(wake);
        self.put_back(s, Ghost(*old(self)));
        all
    }

    /// How many pages of store `store` are free (`CheckedExecution::free_page_count`).
    pub fn free_page_count(&self, store: StoreIdWire) -> (n: Option<usize>) {
        match self.execution.get() {
            Some(s) => s.free_page_count(store.0 as usize),
            None => None,
        }
    }

    /// Whether the state after a prompt's last whole page is kept by the record that runs on past
    /// that page (`CheckedExecution::keeps_mid_prompt_state`).
    pub fn keeps_mid_prompt_state(&self) -> (b: bool) {
        match self.execution.get() {
            Some(s) => s.keeps_mid_prompt_state(),
            None => false,
        }
    }

    /// Sets whether the request at `request_slot` keeps the state after its prompt's last whole
    /// page in the record that runs on past it (`CheckedExecution::set_leaves_recurrent_state`).
    pub fn set_leaves_recurrent_state(&mut self, request_slot: RequestSlot, may: bool)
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
        let s = s.set_leaves_recurrent_state(request_slot.0, may);
        self.put_back(s, Ghost(*old(self)));
    }

    /// How many batched requests were to keep a state in the middle of their steps and found no
    /// unit for it (`CheckedExecution::ways_unplaced`).
    pub fn ways_unplaced(&self) -> (n: u64) {
        match self.execution.get() {
            Some(s) => s.ways_unplaced(),
            None => 0,
        }
    }

    /// How many kept states were evicted while the host's memory had no copy of them
    /// (`CheckedExecution::states_evicted_without_offload`).
    pub fn states_evicted_without_offload(&self) -> (n: u64) {
        match self.execution.get() {
            Some(s) => s.states_evicted_without_offload(),
            None => 0,
        }
    }

    /// **A record goes**: batched request `p` makes `takes[p]` steps
    /// (`CheckedExecution::submit_batch`).
    pub(crate) fn submit_batched_requests(
        &mut self,
        active_requests: &mut ServedActiveRequests<WaitingClient>,
        plan: u32,
        takes: &[u32],
    ) -> (r: Result<InvocationIdWire, BatchRefusedWire>)
        ensures
            final(self).submit_batch_says(
                old(self),
                *old(active_requests),
                *final(active_requests),
                plan,
                takes@,
                r,
            ),
    {
        proof {
            reveal(RunningSession::submit_batch_says);
        }
        let Some(s) = self.execution.take() else {
            return Err(BatchRefusedWire::Stopped(FaultWire::Panicked));
        };
        let waits = active_requests.unread_record_count() > 0;
        let ghost s0 = s.execution_state();
        let (s, r) = s.submit_batch(active_requests, plan, takes);
        let kept = s.broken();
        let ghost e = r;
        proof {
            if is_stopped_before(r) {
                old(active_requests).lemma_stopped_before(s0, s.execution_state(), plan, takes@, r);
            }
        }
        self.put_back(s, Ghost(*old(self)));
        let w = went_out(r, waits, kept);
        assert(submission_as(w, e, waits, kept));
        w
    }
}

} // verus!
