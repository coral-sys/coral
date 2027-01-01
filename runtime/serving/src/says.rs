//! **What each call of a session promises, whole and under one name**: `<call>_says`, over the
//! session after the call, the one before it (`old`) and what the call was given and gave back. The
//! call of that name, in `session.rs`, `running.rs` or a file under `running/`, ensures exactly
//! this and nothing beside it.
//!
//! A serving root closes these sessions over its own types, and each of its calls ensures the same
//! name of the session that it wraps. So a root writes one line for a call and never the list
//! again. No tool asks for the line: Verus proves the ones that stand, and a change that takes one
//! out needs a claim-text sign (`tools/needs_sign.py`), as every change of a root's contracts does.
//!
//! Opaque: a proof that needs what a name says reveals it. One call has no such name:
//! `ServingSession::open`, since a root's own startup says more, its pins by name.
use crate::running::RunningSession;
use crate::session::ServingSession;
#[cfg(verus_keep_ghost)]
use crate::names::{err_as, execution_of, leave_of, let_in_as, req_of, step_of};
#[cfg(verus_keep_ghost)]
use crate::opened::{digests_match_pins, matches_config};
#[cfg(verus_keep_ghost)]
use crate::running::{
    clients_kept, close_result_as, done_result_as, over_result_as, rules_are, optional_shape_as,
    optional_fault_as,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::checked_execution::{
    go::{copies_went, nothing_new, steps_let_go},
    active_requests::{
        wait_and_submit::{
            awaited, oldest_record_read_ensures, deliver_completed_tokens_ensures, waits_for,
        },
        batched_requests_asked, ServedActiveRequests,
    },
};
#[cfg(verus_keep_ghost)]
use crate::running::passes::{execution_result_as, run_as, stage_as};
#[cfg(verus_keep_ghost)]
use crate::seam::{end_is_reported, request_results_as};
#[cfg(verus_keep_ghost)]
use crate::start::{longest_fits, windows_said, NotStarted};
#[cfg(verus_keep_ghost)]
use crate::running::batch_session::{lifted_by_a_wait, stop_as};
#[cfg(verus_keep_ghost)]
use crate::{Intake, RequestStream, MultiGpuLimits};
use coral_runtime_execution::session::control::{PageReusePolicy};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{CallErr, CallRefusal, SessionFault};
#[cfg(verus_keep_ghost)]
use coral_runtime_session::{
    execution_state::names::{
        InvocationId, GraphShape, NamedBatchedRequest, LetIn, SentInvocation,
    },
    execution_state::propose::{AskedRun, AskedStage},
    execution_state::by_invariant::invariant_says,
    execution_state::ExecutionState,
};
use coral_runtime_table_checks::session_library::SessionLibrary;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::open::{OpenConfig, OpenedWith, SessionConfig};
use coral_runtime_plugin::plugin::backend::HostKernel;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::close::Closed;
use coral_runtime_plugin::plugin::target::ServedTarget;
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::all_runs::{all_answered_by_any, answered_by_any};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorCodec;
#[cfg(verus_keep_ghost)]
use coral_runtime_executor::FollowingSubmission;
#[cfg(verus_keep_ghost)]
use coral_runtime_requests::{
    AdmittedWire, CallErrWire, InvocationIdWire, FaultWire, ModelInfo, BatchRefusedWire, PassWire,
    ReqIdWire, RequestSlot, BatchedRequestResultWire, ServerEndReason, StepIdWire, StepSchemaWire,
    CallRefusalWire, WaitingClient,
};
use vstd::prelude::*;

verus! {

impl<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
> RunningSession<L, R, F, T, K, P> {
    /// If this session made `x`, its client was given what the session was given for it.
    #[verifier::opaque]
    pub open spec fn stream_read_and_claimed(&self, x: RequestStream) -> bool {
        &&& self.whole() && x.session() == self.clients_at() ==> self.client_read_sent_chunks(x)
        &&& self.whole() ==> self.client_tokens_claimed(x)
    }

    /// While its state is there, what every client was given is its answer, by every measure of an
    /// acceptable result that fits, and in each run all clients have theirs on one valuation in
    /// common.
    #[verifier::opaque]
    pub open spec fn answers_says(&self) -> bool {
        self.whole() ==> {
            &&& self.all_claimed() && all_answered_by_any(self.trace())
            &&& forall|q: ReqId| #[trigger]
                self.given(q).len() > 0 ==> answered_by_any(self.trace(), q, self.given(q))
        }
    }

    /// While its state is there, all that the invariant of the engine's session says of it holds
    /// (`invariant_says`), and its trace is that one's, on the files that its gate names.
    #[verifier::opaque]
    pub open spec fn known_by_invariant_says(&self) -> bool {
        self.whole() ==> invariant_says(self.execution_state()) && self.trace()
            == self.execution_state().trace(self.pins())
    }

    /// `r` is the clients' end of this session's own queue; none when its state is lost.
    #[verifier::opaque]
    pub open spec fn intake_says(&self, r: Option<Intake>) -> bool {
        &&& r is Some == self.whole()
        &&& r matches Some(f) ==> self.execution_state().served_by(f.front()) && f.session()
            == self.clients_at() && f.gate() == self.gate()
    }

    /// `r` tells the name that the session runs under, the decode rules of the certified plan and
    /// the most tokens of a request.
    #[verifier::opaque]
    #[verifier::prophetic]
    pub open spec fn model_info_says(&self, r: Option<ModelInfo>) -> bool {
        &&& r is Some == self.whole()
        &&& r matches Some(m) ==> m.max_request_tokens
            == self.execution_state().spec_max_request_steps()
        &&& r matches Some(m) ==> forall|c: OpenConfig| #[trigger]
            self.opened_for(c) ==> rules_are(
                m.rules@,
                self.execution_state().startup().served().raw().policy.decode@,
            )
        &&& r matches Some(m) ==> forall|c: SessionConfig| #[trigger]
            self.runs_as(c) ==> m.name@ == c.name@
    }

    /// The roots in `r` are of requests that were let in and go on, and no client was given
    /// anything. Not promised: that all who could be let in were, and that the clients to wake are
    /// the right ones, nor anything of the labels.
    #[verifier::opaque]
    #[verifier::prophetic]
    pub open spec fn admit_waiting_says(&self, old: &Self, r: AdmittedWire) -> bool {
        &&& self.whole() == old.whole()
        &&& forall|c: OpenConfig| #[trigger] self.opened_for(c) == old.opened_for(c)
        &&& self.target() == old.target()
        &&& forall|c: SessionConfig| #[trigger] self.runs_as(c) == old.runs_as(c)
        &&& old.whole() ==> self.clients_at() == old.clients_at() && self.gate() == old.gate()
        &&& self.whole() ==> self.all_claimed()
        &&& !old.whole() ==> r.requests@.len() == 0 && r.wake@.len() == 0
        &&& old.whole() ==> exists|e: LetIn<WaitingClient>| #[trigger]
            let_in_as(r, e) && self.execution_state().admit_waiting_right(&old.execution_state(), e)
        &&& old.whole() ==> clients_kept(old.execution_state(), self.execution_state())
    }

    /// **The oldest record came back, its tokens were read, and the next one went on from them, or
    /// did not** (`next`: its plan, and the steps of each batched request). `a`, `b`: the request
    /// slots before and after the call. What was read is not told to any client yet: it waits with
    /// the request slots for [`Self::deliver_completed_tokens_says`].
    #[verifier::opaque]
    #[verifier::prophetic]
    pub open spec fn wait_and_maybe_submit_says(
        &self,
        old: &Self,
        a: ServedActiveRequests<WaitingClient>,
        b: ServedActiveRequests<WaitingClient>,
        next: Option<(u32, &[u32])>,
        r: Result<FollowingSubmission, CallErrWire>,
    ) -> bool {
        &&& self.whole() == old.whole()
        &&& forall|c: OpenConfig| #[trigger] self.opened_for(c) == old.opened_for(c)
        &&& self.target() == old.target()
        &&& forall|c: SessionConfig| #[trigger] self.runs_as(c) == old.runs_as(c)
        &&& old.whole() ==> self.clients_at() == old.clients_at() && self.gate() == old.gate()
        &&& self.whole()
            ==> self.all_claimed()
        // Nobody is given anything: what was read waits.
        &&& old.whole() ==> clients_kept(old.execution_state(), self.execution_state())
        &&& old.whole() ==> self.execution_state().grew(&old.execution_state())
            && self.execution_state().submitted() == old.execution_state().submitted()
        &&& (r matches Err(CallErrWire::Stopped(FaultWire::Panicked))) <==> !old.whole()
        &&& old.whole() ==> match r {
            Ok(went) => if waits_for(a) {
                exists|
                    mid: ExecutionState<'static, P, L, R, F, T::B, K, WaitingClient>,
                    t: ServedActiveRequests<WaitingClient>,
                | #[trigger]
                    oldest_record_read_ensures(old.execution_state(), mid, a, t)
                        && b.ghost_slot_table().returned_requests()
                        == t.ghost_slot_table().returned_requests()
                        && b.ghost_slot_table().has_read() && match went {
                        FollowingSubmission::NotSubmitted => nothing_new(
                            mid,
                            self.execution_state(),
                        ),
                        FollowingSubmission::Attempted(x, _) => next matches Some(n)
                            && Self::went_says(mid, self.execution_state(), t, (n.0, n.1@), x),
                    }
            } else {
                went is NotSubmitted && steps_let_go(old.execution_state(), self.execution_state())
            },
            Err(w) => exists|
                start: ExecutionState<'static, P, L, R, F, T::B, K, WaitingClient>,
                e: CallErr,
            | #[trigger]
                steps_let_go(old.execution_state(), start)
                    && #[trigger] self.execution_state().wait_for_ensures(
                    &start,
                    awaited(a),
                    Err(e),
                ) && done_result_as(Err(w), Err(e)),
        }
    }

    /// **A record of plan `next.0` went from session `a` to `b`, or did not**: what the engine says
    /// of the batched requests that the request slots `s` ask for, whose steps are `next.1`.
    #[verifier::opaque]
    pub open spec fn went_says(
        a: ExecutionState<'static, P, L, R, F, T::B, K, WaitingClient>,
        b: ExecutionState<'static, P, L, R, F, T::B, K, WaitingClient>,
        s: ServedActiveRequests<WaitingClient>,
        next: (u32, Seq<u32>),
        r: Result<InvocationIdWire, BatchRefusedWire>,
    ) -> bool {
        match r {
            Ok(record) => s.there() && exists|
                mid: ExecutionState<'static, P, L, R, F, T::B, K, WaitingClient>,
                asked: Seq<NamedBatchedRequest>,
                x: SentInvocation,
            | #[trigger]
                mid.submit_plan_right(&a, next.0, asked, Ok(x)) && steps_let_go(mid, b)
                    && execution_of(record) == x.invocation && batched_requests_asked(
                    s,
                    next.1,
                    asked,
                ),
            Err(BatchRefusedWire::Stopped(FaultWire::Panicked)) => !s.there() && b == a,
            // The session goes on. The first case: no wait makes room, and the engine was not
            // asked. In the second one a reason that a wait lifts is told only where none can be
            // waited for.
            Err(BatchRefusedWire::Refused(w)) => s.there() && !(w is Faulted) && (w
                == CallRefusalWire::OutOfRange && s.ghost_slot_table().unread_records() <= 0
                && nothing_new(a, b) || exists|asked: Seq<NamedBatchedRequest>, why: CallRefusal|
             #[trigger]
                b.submit_plan_right(&a, next.0, asked, Err(CallErr::Refused(why))) && err_as(
                    CallErrWire::Refused(w),
                    CallErr::Refused(why),
                ) && !(s.ghost_slot_table().unread_records() > 0 && lifted_by_a_wait(why))
                    && batched_requests_asked(s, next.1, asked)),
            Err(BatchRefusedWire::Stopped(w)) => s.there() && exists|
                asked: Seq<NamedBatchedRequest>,
                e: CallErr,
            | #[trigger]
                b.submit_plan_right(&a, next.0, asked, Err(e)) && stop_as(w, e, b.stopped_for())
                    && batched_requests_asked(s, next.1, asked),
            // Said only while a record in flight can still be waited for.
            Err(BatchRefusedWire::Busy) => s.there() && s.ghost_slot_table().unread_records() > 0
                && (nothing_new(a, b) || exists|asked: Seq<NamedBatchedRequest>, why: CallRefusal|
             #[trigger]
                b.submit_plan_right(&a, next.0, asked, Err(CallErr::Refused(why)))
                    && lifted_by_a_wait(why) && batched_requests_asked(s, next.1, asked)),
            Err(
                BatchRefusedWire::InvalidStepCounts
                | BatchRefusedWire::RequestCannotStep(_),
            ) => s.there() && nothing_new(a, b),
        }
    }

    /// **The tokens that were read were told**: each batched request had its turn, for the request
    /// that had the request slot at the launch. `a`, `b`: the request slots before and after the
    /// call. `js`: what became of each batched request, in their order. A request that is over by
    /// this call has an entry there that says how it ended, so the code that makes the records
    /// learns of each one that wants no more.
    #[verifier::opaque]
    #[verifier::prophetic]
    pub open spec fn deliver_completed_tokens_says(
        &self,
        old: &Self,
        a: ServedActiveRequests<WaitingClient>,
        b: ServedActiveRequests<WaitingClient>,
        js: Seq<BatchedRequestResultWire>,
        r: Result<(), CallErrWire>,
    ) -> bool {
        &&& self.whole() == old.whole()
        &&& forall|c: OpenConfig| #[trigger] self.opened_for(c) == old.opened_for(c)
        &&& self.target() == old.target()
        &&& forall|c: SessionConfig| #[trigger] self.runs_as(c) == old.runs_as(c)
        &&& old.whole() ==> self.clients_at() == old.clients_at() && self.gate() == old.gate()
        &&& self.whole() ==> self.all_claimed()
        &&& old.whole() ==> self.execution_state().grew(&old.execution_state())
            && self.execution_state().submitted() == old.execution_state().submitted()
        &&& (r matches Err(CallErrWire::Stopped(FaultWire::Panicked))) <==> !old.whole()
        &&& r is Err ==> !old.whole()
        &&& old.whole() ==> if a.there() && a.ghost_slot_table().has_read() {
            deliver_completed_tokens_ensures(old.execution_state(), self.execution_state(), a, b)
        } else {
            self.execution_state() == old.execution_state()
        }
        &&& request_results_as(
            js,
            if r is Ok && b.there() {
                b.ghost_slot_table().returned_requests()
            } else {
                Seq::empty()
            },
        )
        &&& old.whole() ==> forall|q: ReqId|
            old.execution_state().live(q) && !#[trigger] self.execution_state().live(q)
                ==> end_is_reported(js, b.ghost_slot_table().returned_requests(), q)
    }

    /// **A request slot got pages, or none; or the prefix cache was asked, took pages or let them
    /// go**: beside the pages only names of steps were let go.
    #[verifier::opaque]
    #[verifier::prophetic]
    pub open spec fn only_step_names_released(&self, old: &Self) -> bool {
        &&& self.whole() == old.whole()
        &&& forall|c: OpenConfig| #[trigger] self.opened_for(c) == old.opened_for(c)
        &&& self.target() == old.target()
        &&& forall|c: SessionConfig| #[trigger] self.runs_as(c) == old.runs_as(c)
        &&& old.whole() ==> self.clients_at() == old.clients_at() && self.gate() == old.gate()
        &&& self.whole() ==> self.all_claimed()
        &&& old.whole() ==> steps_let_go(old.execution_state(), self.execution_state())
    }

    /// **Copies went or ended between the GPU and the host's memory**: as
    /// `RunningSession::only_step_names_released`, but that the server may have stopped by one.
    #[verifier::opaque]
    #[verifier::prophetic]
    pub open spec fn copies_says(&self, old: &Self) -> bool {
        &&& self.whole() == old.whole()
        &&& forall|c: OpenConfig| #[trigger] self.opened_for(c) == old.opened_for(c)
        &&& self.target() == old.target()
        &&& forall|c: SessionConfig| #[trigger] self.runs_as(c) == old.runs_as(c)
        &&& old.whole() ==> self.clients_at() == old.clients_at() && self.gate() == old.gate()
        &&& self.whole() ==> self.all_claimed()
        &&& old.whole() ==> copies_went(old.execution_state(), self.execution_state())
    }

    /// **A record went, or did not**: what the engine says of the batched requests that the request
    /// slots ask for. `a`, `b`: the request slots before and after it.
    #[verifier::opaque]
    #[verifier::prophetic]
    pub open spec fn submit_batch_says(
        &self,
        old: &Self,
        a: ServedActiveRequests<WaitingClient>,
        b: ServedActiveRequests<WaitingClient>,
        plan: u32,
        takes: Seq<u32>,
        r: Result<InvocationIdWire, BatchRefusedWire>,
    ) -> bool {
        &&& self.whole() == old.whole()
        &&& forall|c: OpenConfig| #[trigger] self.opened_for(c) == old.opened_for(c)
        &&& self.target() == old.target()
        &&& forall|c: SessionConfig| #[trigger] self.runs_as(c) == old.runs_as(c)
        &&& old.whole() ==> self.clients_at() == old.clients_at() && self.gate() == old.gate()
        &&& self.whole()
            ==> self.all_claimed()
        // Nobody is given anything by a launch.
        &&& old.whole() ==> clients_kept(old.execution_state(), self.execution_state())
        &&& old.whole() ==> self.execution_state().grew(&old.execution_state())
            && self.execution_state().submitted() == old.execution_state().submitted()
        &&& old.whole() ==> match r {
            Ok(record) => a.there() && exists|
                mid: ExecutionState<'static, P, L, R, F, T::B, K, WaitingClient>,
                asked: Seq<NamedBatchedRequest>,
                x: SentInvocation,
            | #[trigger]
                mid.submit_plan_right(&old.execution_state(), plan, asked, Ok(x)) && steps_let_go(
                    mid,
                    self.execution_state(),
                ) && execution_of(record) == x.invocation && batched_requests_asked(
                    a,
                    takes,
                    asked,
                ),
            // The request slots are gone: a call before this one panicked.
            Err(BatchRefusedWire::Stopped(FaultWire::Panicked)) => !a.there()
                && self.execution_state() == old.execution_state(),
            // The session goes on. The first case: no wait makes room, and the engine was not
            // asked. In the second one a reason that a wait lifts is told only where none can be
            // waited for.
            Err(BatchRefusedWire::Refused(w)) => a.there() && !(w is Faulted) && (w
                == CallRefusalWire::OutOfRange && a.ghost_slot_table().unread_records() <= 0
                && self.execution_state() == old.execution_state() || exists|
                asked: Seq<NamedBatchedRequest>,
                why: CallRefusal,
            | #[trigger]
                self.execution_state().submit_plan_right(
                    &old.execution_state(),
                    plan,
                    asked,
                    Err(CallErr::Refused(why)),
                ) && err_as(CallErrWire::Refused(w), CallErr::Refused(why)) && !(
                a.ghost_slot_table().unread_records() > 0 && lifted_by_a_wait(why))
                    && batched_requests_asked(a, takes, asked)),
            Err(BatchRefusedWire::Stopped(w)) => a.there() && exists|
                asked: Seq<NamedBatchedRequest>,
                e: CallErr,
            | #[trigger]
                self.execution_state().submit_plan_right(
                    &old.execution_state(),
                    plan,
                    asked,
                    Err(e),
                ) && stop_as(w, e, self.execution_state().stopped_for()) && batched_requests_asked(
                    a,
                    takes,
                    asked,
                ),
            // Said only while a record in flight can still be waited for.
            Err(BatchRefusedWire::Busy) => a.there() && a.ghost_slot_table().unread_records() > 0
                && (self.execution_state() == old.execution_state() || exists|
                asked: Seq<NamedBatchedRequest>,
                why: CallRefusal,
            | #[trigger]
                self.execution_state().submit_plan_right(
                    &old.execution_state(),
                    plan,
                    asked,
                    Err(CallErr::Refused(why)),
                ) && lifted_by_a_wait(why) && batched_requests_asked(a, takes, asked)),
            Err(
                BatchRefusedWire::InvalidStepCounts
                | BatchRefusedWire::RequestCannotStep(_),
            ) => a.there() && self.execution_state() == old.execution_state(),
        }
        // A lost session or lost request slots are reported so, and nothing else is. The request
        // slots are there after the call if they were there before it, and the call tells and reads
        // no token.
        &&& (r matches Err(BatchRefusedWire::Stopped(FaultWire::Panicked))) <==> !old.whole()
            || !a.there()
        &&& !old.whole() ==> b == a
        &&& old.whole() ==> b.there() == a.there() && (a.there()
            ==> b.ghost_slot_table().returned_requests() == a.ghost_slot_table().returned_requests()
            && b.ghost_slot_table().has_read() == a.ghost_slot_table().has_read())
    }

    /// `r` is the engine's answer to the pass `pass`. A pass changes nothing of the steps, the
    /// stores and the readings of any request, and a refusal nothing at all.
    #[verifier::opaque]
    #[verifier::prophetic]
    pub open spec fn propose_says(
        &self,
        old: &Self,
        pass: PassWire,
        r: Result<InvocationIdWire, CallErrWire>,
    ) -> bool {
        &&& self.whole() == old.whole()
        &&& forall|c: OpenConfig| #[trigger] self.opened_for(c) == old.opened_for(c)
        &&& self.target() == old.target()
        &&& forall|c: SessionConfig| #[trigger] self.runs_as(c) == old.runs_as(c)
        &&& old.whole() ==> self.clients_at() == old.clients_at() && self.gate() == old.gate()
        &&& self.whole() ==> self.all_claimed()
        &&& (r matches Err(CallErrWire::Stopped(FaultWire::Panicked))) <==> !old.whole()
        &&& old.whole() ==> clients_kept(old.execution_state(), self.execution_state())
        &&& old.whole() ==> exists|
            runs: Seq<AskedRun>,
            stages: Seq<AskedStage>,
            e: Result<InvocationId, CallErr>,
        |
            #![trigger self.execution_state().propose_right(&old.execution_state(), pass.plan, execution_of(pass.behind), pass.params@, runs, stages, e)]
            runs.len() == pass.runs@.len() && (forall|i: int|
                0 <= i < runs.len() ==> run_as(pass.runs@[i], #[trigger] runs[i])) && stages.len()
                == pass.stages@.len() && (forall|i: int|
                0 <= i < stages.len() ==> stage_as(pass.stages@[i], #[trigger] stages[i]))
                && execution_result_as(r, e) && self.execution_state().propose_right(
                &old.execution_state(),
                pass.plan,
                execution_of(pass.behind),
                pass.params@,
                runs,
                stages,
                e,
            )
    }

    /// **The engine waited for invocation `invocation`**, and `r` is its answer: `Ok` says that
    /// this very record is over (`ExecutionState::wait_for_ensures`).
    #[verifier::opaque]
    #[verifier::prophetic]
    pub open spec fn wait_says(
        &self,
        old: &Self,
        invocation: InvocationIdWire,
        r: Result<(), CallErrWire>,
    ) -> bool {
        &&& self.whole() == old.whole()
        &&& forall|c: OpenConfig| #[trigger] self.opened_for(c) == old.opened_for(c)
        &&& self.target() == old.target()
        &&& forall|c: SessionConfig| #[trigger] self.runs_as(c) == old.runs_as(c)
        &&& old.whole() ==> self.clients_at() == old.clients_at() && self.gate() == old.gate()
        &&& self.whole() ==> self.all_claimed()
        &&& (r matches Err(CallErrWire::Stopped(FaultWire::Panicked))) <==> !old.whole()
        &&& old.whole() ==> exists|e: Result<(), CallErr>| #[trigger]
            done_result_as(r, e) && self.execution_state().wait_for_ensures(
                &old.execution_state(),
                execution_of(invocation),
                e,
            )
        // What `was_good` says next of the outputs that it dropped.
        &&& old.whole() && r is Ok ==> self.execution_state().late_right(&old.execution_state())
        &&& old.whole() ==> clients_kept(old.execution_state(), self.execution_state())
            && self.execution_state().submitted() == old.execution_state().submitted()
        &&& old.whole() ==> match r {
            Ok(_) => true,
            Err(CallErrWire::Refused(_)) => self.execution_state().unchanged(
                &old.execution_state(),
            ),
            Err(CallErrWire::Stopped(_)) => !self.execution_state().running()
                && self.execution_state().grew(&old.execution_state()),
        }
    }

    /// **The engine looked whether invocation `invocation` is over, and did not wait**, and `r` is
    /// its answer: `Ok(true)` says that this very record is over and its outputs are here,
    /// `Ok(false)` that it was sent and is not over yet (`ExecutionState::try_wait_for_ensures`).
    #[verifier::opaque]
    #[verifier::prophetic]
    pub open spec fn try_wait_says(
        &self,
        old: &Self,
        invocation: InvocationIdWire,
        r: Result<bool, CallErrWire>,
    ) -> bool {
        &&& self.whole() == old.whole()
        &&& forall|c: OpenConfig| #[trigger] self.opened_for(c) == old.opened_for(c)
        &&& self.target() == old.target()
        &&& forall|c: SessionConfig| #[trigger] self.runs_as(c) == old.runs_as(c)
        &&& old.whole() ==> self.clients_at() == old.clients_at() && self.gate() == old.gate()
        &&& self.whole() ==> self.all_claimed()
        &&& (r matches Err(CallErrWire::Stopped(FaultWire::Panicked))) <==> !old.whole()
        &&& old.whole() ==> exists|e: Result<bool, CallErr>| #[trigger]
            over_result_as(r, e) && self.execution_state().try_wait_for_ensures(
                &old.execution_state(),
                execution_of(invocation),
                e,
            )
        // What `was_good` says next of the outputs that it dropped.
        &&& old.whole() && r is Ok ==> self.execution_state().late_right(&old.execution_state())
        &&& old.whole() ==> clients_kept(old.execution_state(), self.execution_state())
            && self.execution_state().submitted() == old.execution_state().submitted()
    }

    /// The engine let step `n` go, or changed nothing.
    #[verifier::opaque]
    #[verifier::prophetic]
    pub open spec fn drop_step_says(
        &self,
        old: &Self,
        n: StepIdWire,
        r: Result<(), CallErrWire>,
    ) -> bool {
        &&& self.whole() == old.whole()
        &&& forall|c: OpenConfig| #[trigger] self.opened_for(c) == old.opened_for(c)
        &&& self.target() == old.target()
        &&& forall|c: SessionConfig| #[trigger] self.runs_as(c) == old.runs_as(c)
        &&& old.whole() ==> self.clients_at() == old.clients_at() && self.gate() == old.gate()
        &&& self.whole() ==> self.all_claimed()
        &&& (r matches Err(CallErrWire::Stopped(FaultWire::Panicked))) <==> !old.whole()
        &&& old.whole() ==> exists|e: Result<(), CallErr>| #[trigger]
            done_result_as(r, e) && self.execution_state().drop_step_right(
                &old.execution_state(),
                step_of(n),
                e,
            )
        &&& old.whole() ==> clients_kept(old.execution_state(), self.execution_state())
            && self.execution_state().submitted() == old.execution_state().submitted()
        &&& old.whole() ==> match r {
            Ok(_) => true,
            Err(CallErrWire::Refused(_)) => self.execution_state() == old.execution_state(),
            Err(CallErrWire::Stopped(_)) => false,
        }
    }

    /// **The request in `request_slot` was preempted, or none was**: as the engine's own promise
    /// says it (`ExecutionState::preempt_right`), of the request that `request_slots` has there. No
    /// client was told or asked anything. `None`: no request was preempted.
    #[verifier::opaque]
    #[verifier::prophetic]
    pub open spec fn set_aside_says(
        &self,
        old: &Self,
        request_slots: ServedActiveRequests<WaitingClient>,
        request_slot: RequestSlot,
        r: Option<StepIdWire>,
    ) -> bool {
        &&& self.whole() == old.whole()
        &&& forall|c: OpenConfig| #[trigger] self.opened_for(c) == old.opened_for(c)
        &&& self.target() == old.target()
        &&& forall|c: SessionConfig| #[trigger] self.runs_as(c) == old.runs_as(c)
        &&& old.whole() ==> self.clients_at() == old.clients_at() && self.gate() == old.gate()
        &&& self.whole() ==> self.all_claimed()
        &&& !old.whole() ==> r is None
        &&& old.whole() ==> clients_kept(old.execution_state(), self.execution_state())
            && self.execution_state().submitted() == old.execution_state().submitted()
        &&& old.whole() ==> match r {
            Some(root) => self.execution_state().preempt_right(
                &old.execution_state(),
                request_slots.ghost_slot_table().active_request(request_slot.0 as int).who,
                Some(step_of(root)),
            ),
            None => self.execution_state() == old.execution_state()
                || self.execution_state().preempt_right(
                &old.execution_state(),
                request_slots.ghost_slot_table().active_request(request_slot.0 as int).who,
                None,
            ),
        }
    }

    /// `r` tells the edges of the engine's step schema and which of them is the chain; none when
    /// the session has stopped.
    #[verifier::opaque]
    pub open spec fn shape_says(&self, r: Option<StepSchemaWire>) -> bool {
        &&& !self.whole() ==> r is None
        &&& self.whole() ==> exists|e: Option<GraphShape>| #[trigger]
            optional_shape_as(r, e) && self.execution_state().step_link_interface_ensures(e)
    }

    /// **What a pass left for the host**: `invocation` has finished, and its plan only proposes, so
    /// it is no record that serves. Of the bytes it promises nothing.
    #[verifier::opaque]
    pub open spec fn proposals_says(
        &self,
        invocation: InvocationIdWire,
        r: Option<Vec<u8>>,
    ) -> bool {
        &&& !self.whole() ==> r is None
        &&& self.whole() && r is Some ==> invocation.0 < self.execution_state().collected()
            && self.execution_state().is_pass(invocation.0)
    }

    /// What `fitting` promises: the first `r` of the proposed tokens are tokens of the decode rule,
    /// and the next one, if there is one, is not. `r` is 0 when the session's state is lost.
    #[verifier::opaque]
    pub open spec fn fitting_says(&self, proposed_tokens: Seq<u32>, r: usize) -> bool {
        &&& self.whole() ==> self.execution_state().valid_proposed_prefix_ensures(
            proposed_tokens,
            r,
        )
        &&& !self.whole() ==> r == 0
    }

    /// If `r`, request `q` goes on.
    #[verifier::opaque]
    pub open spec fn is_live_says(&self, q: ReqIdWire, r: bool) -> bool {
        &&& !self.whole() ==> !r
        &&& self.whole() ==> self.execution_state().is_live_right(req_of(q), r)
    }

    /// If `r`, request `q` is this session's and goes on. Not promised: that its client has room
    /// for one more output.
    #[verifier::opaque]
    pub open spec fn can_reserve_says(&self, q: ReqIdWire, r: bool) -> bool {
        &&& !self.whole() ==> !r
        &&& self.whole() ==> self.execution_state().can_reserve_right(req_of(q), r)
    }

    /// `r` is the request that step `n` belongs to.
    #[verifier::opaque]
    pub open spec fn request_of_says(&self, n: StepIdWire, r: Option<ReqIdWire>) -> bool {
        &&& !self.whole() ==> r is None
        &&& self.whole() ==> self.execution_state().request_of_right(
            step_of(n),
            match r {
                Some(w) => Some(req_of(w)),
                None => None,
            },
        )
    }

    /// A number in `r` is how many tokens the input of the request has that `root` names. None says
    /// nothing.
    #[verifier::opaque]
    pub open spec fn input_rows_says(&self, root: StepIdWire, r: Option<u64>) -> bool {
        &&& !self.whole() ==> r is None
        &&& self.whole() ==> self.execution_state().input_token_count_ensures(step_of(root), r)
    }

    /// A number in `r` is how many tokens the client of the run at `root` was told before that run.
    /// None says nothing.
    #[verifier::opaque]
    pub open spec fn said_rows_says(&self, root: StepIdWire, r: Option<u64>) -> bool {
        &&& !self.whole() ==> r is None
        &&& self.whole() ==> self.execution_state().delivered_token_count_ensures(step_of(root), r)
    }

    /// A number in `r` is no more than the most tokens that the session gives a request, and `root`
    /// is of a request that goes on. None says nothing.
    #[verifier::opaque]
    pub open spec fn max_places_says(&self, root: StepIdWire, r: Option<u64>) -> bool {
        &&& !self.whole() ==> r is None
        &&& self.whole() ==> self.execution_state().max_tokens_of_request_ensures(step_of(root), r)
    }

    /// Request `q`, if it went on, has ended for `why`, or with a fault when the session had
    /// stopped. No client was given anything. Not promised: that `r` is the right client to wake.
    #[verifier::opaque]
    #[verifier::prophetic]
    pub open spec fn end_request_says(
        &self,
        old: &Self,
        q: ReqIdWire,
        why: ServerEndReason,
        r: Option<WaitingClient>,
    ) -> bool {
        &&& self.whole() == old.whole()
        &&& forall|c: OpenConfig| #[trigger] self.opened_for(c) == old.opened_for(c)
        &&& self.target() == old.target()
        &&& forall|c: SessionConfig| #[trigger] self.runs_as(c) == old.runs_as(c)
        &&& old.whole() ==> self.clients_at() == old.clients_at() && self.gate() == old.gate()
        &&& self.whole() ==> self.all_claimed()
        &&& !old.whole() ==> r is None
        &&& old.whole() ==> self.execution_state().end_request_right(
            &old.execution_state(),
            req_of(q),
            leave_of(why),
            r,
        )
        &&& old.whole() ==> clients_kept(old.execution_state(), self.execution_state())
            && self.execution_state().submitted() == old.execution_state().submitted()
    }

    /// **Tokens went out, and nothing else changed**: the clients' requests, the record and all
    /// that is in flight are as they were.
    // verus-lint: allow(no-new-open-spec): the promise of a public call, which the root repeats
    #[verifier::opaque]
    #[verifier::prophetic]
    pub open spec fn deliver_tokens_says(&self, old: &Self) -> bool {
        &&& self.whole() == old.whole()
        &&& forall|c: OpenConfig| #[trigger] self.opened_for(c) == old.opened_for(c)
        &&& self.target() == old.target()
        &&& forall|c: SessionConfig| #[trigger] self.runs_as(c) == old.runs_as(c)
        &&& old.whole() ==> self.clients_at() == old.clients_at() && self.gate() == old.gate()
        &&& self.whole() ==> self.all_claimed()
        &&& old.whole() ==> forall|c: Closed| #[trigger] self.ended_by(c) == old.ended_by(c)
        &&& old.whole() ==> steps_let_go(old.execution_state(), self.execution_state())
    }

    /// `r` is why the session cannot go on.
    #[verifier::opaque]
    pub open spec fn broken_says(&self, r: Option<FaultWire>) -> bool {
        &&& r == Some(FaultWire::Panicked) <==> !self.whole()
        &&& self.whole() ==> exists|e: Option<SessionFault>| #[trigger]
            optional_fault_as(r, e) && self.execution_state().session_stop_reason_ensures(e)
    }

    /// The engine has stopped for good.
    #[verifier::opaque]
    #[verifier::prophetic]
    pub open spec fn give_up_says(&self, old: &Self) -> bool {
        &&& self.whole() == old.whole()
        &&& forall|c: OpenConfig| #[trigger] self.opened_for(c) == old.opened_for(c)
        &&& self.target() == old.target()
        &&& forall|c: SessionConfig| #[trigger] self.runs_as(c) == old.runs_as(c)
        &&& old.whole() ==> self.clients_at() == old.clients_at() && self.gate() == old.gate()
        &&& self.whole() ==> self.all_claimed()
        &&& old.whole() ==> self.execution_state().give_up_ensures(&old.execution_state())
        &&& old.whole() ==> clients_kept(old.execution_state(), self.execution_state())
            && self.execution_state().submitted() == old.execution_state().submitted()
    }

    /// Every request has ended, for `why`, or with a fault when the session had stopped, and it
    /// runs no more. The devices are the same. Not promised: that `r` are the right clients to
    /// wake.
    #[verifier::opaque]
    #[verifier::prophetic]
    pub open spec fn shutdown_says(
        &self,
        old: &Self,
        why: ServerEndReason,
        r: Vec<WaitingClient>,
    ) -> bool {
        &&& self.whole() == old.whole()
        &&& forall|c: OpenConfig| #[trigger] self.opened_for(c) == old.opened_for(c)
        &&& self.target() == old.target()
        &&& forall|c: SessionConfig| #[trigger] self.runs_as(c) == old.runs_as(c)
        &&& old.whole() ==> self.clients_at() == old.clients_at() && self.gate() == old.gate()
        &&& self.whole() ==> self.all_claimed()
        &&& old.whole() ==> forall|c: Closed| #[trigger] self.ended_by(c) == old.ended_by(c)
        &&& !old.whole() ==> r@.len() == 0
        &&& old.whole() ==> self.execution_state().shutdown_right(
            &old.execution_state(),
            leave_of(why),
            r,
        )
        &&& old.whole() ==> clients_kept(old.execution_state(), self.execution_state())
            && self.execution_state().submitted() == old.execution_state().submitted()
    }

    /// `r` is how the close of this session's devices ended.
    #[verifier::opaque]
    pub open spec fn close_says(&self, r: Result<Closed, FaultWire>) -> bool {
        &&& r matches Ok(c) ==> self.whole() && self.ended_by(c)
        &&& (r matches Err(FaultWire::Panicked)) <==> !self.whole()
        &&& self.whole() ==> exists|
            last: ExecutionState<'static, P, L, R, F, T::B, K, WaitingClient>,
            e: Result<Closed, SessionFault>,
        | #[trigger]
            self.execution_state().close_right(last, e) && close_result_as(r, e)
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

}

impl<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
> ServingSession<L, R, F, T, K> {
    /// `w` is what the session was opened with, and it is as it was.
    #[verifier::opaque]
    pub open spec fn opened_with_says(&self, old: &Self, w: Option<OpenedWith>) -> bool {
        &&& self.whole() == old.whole() && w is Some == old.whole()
        &&& forall|c: OpenConfig| #[trigger] self.opened_for(c) == old.opened_for(c)
        &&& w is Some ==> self.target() == old.target()
        &&& w matches Some(w) ==> digests_match_pins(old.target(), w.devices@.len(), w.files@)
        &&& w matches Some(w) ==> forall|c: OpenConfig| #[trigger]
            old.opened_for(c) ==> matches_config(w, c)
    }

    /// `f` is why the session cannot go on.
    #[verifier::opaque]
    pub open spec fn broken_says(&self, f: Option<FaultWire>) -> bool {
        &&& f is None == self.whole()
    }

    /// `r` is a session that runs as `c` says over what was opened here, or how the close of these
    /// devices ended. A request may have the tokens that `c` says and no more, and each store that
    /// keeps every page of a request until it ends has room for them. A store that was said to keep
    /// the last steps of a request alone keeps enough, and every other one keeps every page
    /// (`windows_said`). On more than one GPU it has no more submissions in flight than `several`
    /// allows, and takes no token on the GPU unless `several` allows it.
    #[verifier::opaque]
    #[verifier::prophetic]
    pub open spec fn running_says<P: PageReusePolicy>(
        &self,
        c: SessionConfig,
        row: TensorCodec,
        several: MultiGpuLimits,
        r: Result<RunningSession<L, R, F, T, K, P>, NotStarted>,
    ) -> bool {
        &&& r matches Ok(s) ==> self.whole() && s.whole() && s.runs_as(c)
            && s.execution_state().settings().codec == row
            && s.execution_state().spec_max_request_steps() == c.max_request_tokens && longest_fits(
            c,
        ) && s.all_claimed()
        &&& r matches Ok(s) ==> windows_said(
            s.execution_state().engine().steps().schema(),
            s.execution_state().settings().stores.1,
            c,
            s.execution_state().startup().spec_opened_plans().spec_plans(),
        )
        &&& r matches Ok(s) ==> s.on_several() ==> c.max_submissions_in_flight <= several.depth && (
        s.feeds() ==> several.feed)
        &&& r matches Ok(s) ==> forall|given: OpenConfig| #[trigger]
            self.opened_for(given) ==> s.opened_for(given)
        &&& r matches Ok(s) ==> s.target() == self.target()
        &&& r matches Err(n) ==> n.closed matches Ok(k) ==> self.whole() && self.ended_by(k)
        &&& r matches Err(n) ==> (n.closed matches Err(FaultWire::Panicked) <==> !self.whole())
    }

    /// `r` is how the close of this session's devices ended.
    #[verifier::opaque]
    pub open spec fn close_says(&self, r: Result<Closed, FaultWire>) -> bool {
        &&& r matches Ok(c) ==> self.whole() && self.closed_by(c)
        &&& (r matches Err(FaultWire::Panicked)) <==> !self.whole()
        &&& self.whole() ==> (r matches Err(f) ==> f is Device)
    }
}

} // verus!
