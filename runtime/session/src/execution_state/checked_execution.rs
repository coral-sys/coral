//! **What a caller of the running session has** ([`CheckedExecution`]): the session with its
//! invariant, and every call.
//!
//! No call but `open` has a `requires`: `coral-runtime-serving` hands each of them to plain Rust,
//! and Verus's API check refuses there a function of another crate that has one. A call that
//! changes the session takes the owner and gives it back. So each call takes the session apart and
//! builds it again, its fields can change one by one in between, and a call that panics leaves no
//! owner.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "contracts: plain cargo strips what reads them"
    )
)]
use super::calls::*;
use super::names::*;
#[cfg(verus_keep_ghost)]
use super::built_of::{lemma_kinds_of, parts_of};
use super::passes::PassLeft;
use super::propose::{AskedRun, AskedStage};
use super::*;
#[cfg(verus_keep_ghost)]
use super::rows_ahead::asked;
use super::rows_ahead::rows_named;
#[cfg(verus_keep_ghost)]
use super::steps::observe::waited;
use super::submit::early::Early;
#[cfg(verus_keep_ghost)]
use go::copies_went;
#[cfg(verus_keep_ghost)]
use super::submit::no_request_slot_twice;
use coral_runtime_execution::session::control::intake::SubmissionSender;
use coral_runtime_execution::session::control::{CallErr, StepHandle, CallRefusal};
use coral_runtime_execution::session::startup::VerifiedStartup;
use coral_runtime_output_streams::handoff::output_queues::WakerSink;
use coral_runtime_table_checks::staged_facts::row_lists::RowLists;
use coral_runtime_table_checks::staged_facts::FactScratch;
use coral_runtime_plugin::plugin::backend::FaultAt;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::close::Closed;
use coral_runtime_plugin::plugin::open::OpenedDevices;
use coral_plan_ir::plugin::links::Links;
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use super::session_gate::{
    claim_right, gate_right, released_extends, released_only_to, note_right, read_right,
    lemma_items_match_first, lemma_items_match_kept,
};
use super::session_gate::SessionGate;
#[cfg(verus_keep_ghost)]
use super::grown::lemma_grew_trans;
use coral_runtime_plugin::plugin::serving::{
    gate::{Gate, ReleasedToClient},
    seal::OpenSeal,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::stream::{let_out, names_of, TokenReader};
use coral_runtime_plugin::plugin::serving::seen::DeviceRecordsSeen;
use coral_runtime_execution::session::control::Stream;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::startup_rows::seal_for;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_state;
#[cfg(verus_keep_ghost)]
use super::released::{lemma_asked_has_client_output, trace_from};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::gate::lemma_prefix_may_have_been_read;
use coral_spec::execution::session::PinnedFiles;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::client_may_have_read;

#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::open::{
    lemma_closes_same, lemma_devices_session, same_devices,
};

mod resumption;
mod completed;
pub mod host_offload;
pub mod go;
pub mod marks;
#[cfg(verus_keep_ghost)]
use go::steps_let_go;
mod paged;
pub mod active_requests;
pub use completed::BatchedRequestResult;

verus! {

/// **What a session's trace says it was opened from is what its startup says**
/// (`VerifiedStartup::says`), in the terms of a seal; and the trace belongs to the session that the
/// devices belong to.
proof fn lemma_trace_opened<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles)
    requires
        s.holds(),
    ensures
        s.trace(pins).opened == s.startup().says(pins),
        s.devices().len() > 0 && s.trace(pins).world.sid == s.devices()[0].view().sid,
{
    s.lemma_trace_from(pins);
    reveal(trace_from);
    reveal(ExecutionState::state_holds);
    lemma_state(s.path.view(), s.path.startup().served().d());
    s.path.view().sides.lemma_first_sid();
}

/// A session with the verified startup that `seal` was made for, on its devices, is the seal's
/// session.
proof fn lemma_gate_opened<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    g: &Gate,
    o: VerifiedStartup<'a, L, R, F, B, K>,
    devs: Seq<B>,
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
)
    requires
        s.holds(),
        Gate::opened(g) == o.says(Gate::opened(g).pins),
        forall|i: int| 0 <= i < devs.len() ==> (#[trigger] devs[i]).view().sid == Gate::session(g),
        s.startup().served() == o.served() && s.startup().step_rule() == o.step_rule()
            && s.startup().spec_rule_index() == o.spec_rule_index(),
        s.startup().spec_opened_plans().spec_checked_checkpoint().weights()
            == o.spec_opened_plans().spec_checked_checkpoint().weights(),
        same_devices(devs, s.devices()),
        Gate::asked(g) == s.submitted(),
    ensures
        gate_right(g, s),
{
    let pins = Gate::opened(g).pins;
    lemma_trace_opened(s, pins);
    lemma_devices_session(devs, s.devices());
    assert(devs[0].view().sid == Gate::session(g));
}

/// **A session that only grew, and admitted no request, keeps its gate.**
proof fn lemma_gate_kept<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    g: &Gate,
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
)
    requires
        gate_right(g, old),
        old.holds() && s.holds() && s.grew(&old) && s.submitted() == old.submitted(),
    ensures
        gate_right(g, s),
{
    let pins = Gate::opened(g).pins;
    s.lemma_grew(&old);
    lemma_trace_opened(old, pins);
    lemma_trace_opened(s, pins);
    lemma_devices_session(old.devices(), s.devices());
}

/// Releasing items changes no view of the session: not of the clients, of what waits to be
/// delivered, or of the steps.
proof fn lemma_released_views<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(a: &ExecutionState<'a, P, L, R, F, B, K, W>, b: &ExecutionState<'a, P, L, R, F, B, K, W>)
    requires
        b.same_except_released(a),
    ensures
        b.history() == a.history() && b.submitted() == a.submitted() && b.running() == a.running()
            && b.number() == a.number() && b.stopped_for() == a.stopped_for(),
        forall|q: ReqId| #[trigger] b.live(q) == a.live(q),
        forall|q: ReqId| #[trigger] b.end_of(q) == a.end_of(q),
        forall|q: ReqId| #[trigger] b.gave_numbers(q) == a.gave_numbers(q),
        forall|n: HostOutputName| #[trigger] b.waiting(n) == a.waiting(n),
        forall|n: StepName| #[trigger] b.step(n) == a.step(n),
        forall|old: ExecutionState<'a, P, L, R, F, B, K, W>| #[trigger]
            a.no_new_step(&old) ==> b.no_new_step(&old),
{
    coral_runtime_execution::session::control::deliver::Delivery::lemma_same_except_released(
        &a.delivery,
        &b.delivery,
    );
    coral_runtime_output_streams::emit::Emitter::lemma_same_except_released(
        &a.delivery.emitter(),
        &b.delivery.emitter(),
    );
}

/// No request slot is named twice.
fn each_once(request_slots: &[u16]) -> (b: bool)
    ensures
        b ==> no_request_slot_twice(request_slots@),
{
    let mut i: usize = 0;
    while i < request_slots.len()
        invariant
            i <= request_slots@.len() && forall|x: int, y: int|
                0 <= x < y < i ==> (#[trigger] request_slots@[x]) != (#[trigger] request_slots@[y]),
        decreases request_slots@.len() - i,
    {
        let mut j: usize = 0;
        while j < i
            invariant
                j <= i < request_slots@.len() && forall|x: int|
                    0 <= x < j ==> #[trigger] request_slots@[x] != request_slots@[i as int],
            decreases i - j,
        {
            if request_slots[j] == request_slots[i] {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

/// **With what one call of [`CheckedExecution::open`] was made**: all its options, those too that
/// the contracts of the session do not speak of (`ExecutionState::settings`). Only `open` makes
/// one. So a caller that keeps it can say with which options its session was opened.
///
/// It is of one session: the options hold the session's number, which has no copy and goes into the
/// call. So the options of one call never fit the session of another (`ExecutionState::settings`
/// tells its number, and `open` promises the two equal).
///
/// It is a value and not `call_ensures`: that says only that a function's promises hold for some
/// arguments and an answer, whether or not a call was made with them.
pub struct OptionsGiven {
    /// The options.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost value, which contracts read"))]
    options: Ghost<SessionOptions>,
}

impl OptionsGiven {
    /// The options that the call was made with.
    pub closed spec fn options(&self) -> SessionOptions {
        self.options@
    }
}

/// What [`CheckedExecution::open`] answers: the session, the clients' end of its queue, and with
/// what it was opened. `Err`: why there is no session, and how the devices closed.
pub type CheckedCreation<S, W> = Result<
    (S, SubmissionSender<W>, OptionsGiven),
    (SessionRefused, Result<Closed, FaultAt>),
>;

/// **A running session with its invariant and its gate.** One thread owns it. It has no `Clone`, no
/// `Default` and no public field.
#[verifier::reject_recursive_types(W)]
pub struct CheckedExecution<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> {
    /// Boxed, so that a call that takes the owner and gives it back moves a pointer.
    state: Box<ExecutionState<'a, P, L, R, F, B, K, W>>,
    /// The session's one gate, made in `open` from verified startup's one seal, with the handle of
    /// each request. No call accepts another.
    gate: SessionGate,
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
    /// The session's invariant holds between two calls, and the gate and the released items belong
    /// to this session.
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        self.state.holds() && self.gate.fit(*self.state)
    }

    /// The session.
    pub closed spec fn execution_state(&self) -> ExecutionState<'a, P, L, R, F, B, K, W> {
        *self.state
    }

    /// The session's one gate.
    pub closed spec fn gate(&self) -> Gate {
        self.gate.gate()
    }

    /// Takes out the session, and its gate with the released items.
    #[allow(clippy::type_complexity, reason = "the session with each of its plugins, and its gate")]
    fn apart(self) -> (x: (Box<ExecutionState<'a, P, L, R, F, B, K, W>>, SessionGate))
        ensures
            *x.0 == self.execution_state() && x.0.holds() && x.1.gate() == self.gate() && x.1.fit(
                self.execution_state(),
            ),
    {
        proof {
            use_type_invariant(&self);
        }
        (self.state, self.gate)
    }

    /// Puts the session `state` and its gate together again after a call that found it as `old` and
    /// admitted no request.
    fn again(
        state: Box<ExecutionState<'a, P, L, R, F, B, K, W>>,
        gate: SessionGate,
        Ghost(old): Ghost<ExecutionState<'a, P, L, R, F, B, K, W>>,
    ) -> (o: Self)
        requires
            old.holds() && state.holds() && state.grew(&old) && state.submitted() == old.submitted()
                && gate.fit(old),
        ensures
            o.execution_state() == *state && o.gate() == gate.gate(),
    {
        proof {
            lemma_gate_kept(&gate.gate(), old, *state);
            lemma_items_match_kept(&gate, old, *state);
        }
        CheckedExecution { state, gate }
    }

    /// The session, lent to its theorem.
    pub(super) fn state_ref(&self) -> (s: &ExecutionState<'a, P, L, R, F, B, K, W>)
        ensures
            *s == self.execution_state() && s.holds(),
    {
        proof {
            use_type_invariant(self);
        }
        &self.state
    }

    /// **The invariant**, for a proof that reads the session from outside (no runtime effect).
    pub fn facts(&self)
        ensures
            self.execution_state().holds() && gate_right(&self.gate(), self.execution_state()),
    {
        proof {
            use_type_invariant(self);
        }
    }

    /// **Opens the session over a startup and devices that are open for it, runs the load record,
    /// and makes the clients' queue.** The weights are read from the files that verified startup
    /// checked, which are released as soon as they can be. The load record has finished when `open`
    /// returns, and `open` reports its failure.
    ///
    /// It is the one call here with a `requires`: only checked code makes a session, and it has the
    /// facts of what it opened. `seal` is verified startup's own and is used up: the session's one
    /// gate is made from it. The answer says with which options the call was made (`OptionsGiven`).
    #[allow(clippy::result_large_err, reason = "a refusal is built once, when the session opens, and ends it")]
    pub fn open(
        startup: VerifiedStartup<'a, L, R, F, B, K>,
        files: Vec<CheckpointFile<F>>,
        devices: OpenedDevices<B>,
        policy: P::Config,
        options: SessionOptions,
        Tracked(seal): Tracked<OpenSeal>,
    ) -> (r: CheckedCreation<Self, W>)
        requires
            devices.d() == startup.served().d(),
            files@ == startup.opened_from().files,
            startup.spec_opened_plans().units_own(),
            seal_for(seal, startup, devices.handles()),
        ensures
            open_right(
                startup,
                devices.handles(),
                options,
                match r {
                    Ok(x) => Ok((x.0.execution_state(), x.1)),
                    Err(why) => Err(why),
                },
            ),
            r matches Ok(x) ==> x.2.options() == options,
            r matches Ok(x) ==> x.1.gate() == names_of(&x.0.gate()),
            r matches Ok(x) ==> Gate::opened(&x.0.gate()) == OpenSeal::says(&seal) && Gate::session(
                &x.0.gate(),
            ) == OpenSeal::session(&seal),
    {
        proof {
            reveal(open_right);
            reveal(seal_for);
        }
        let ghost (o, devs, given) = (startup, devices.handles(), options);
        // Made before the session: its emitter and its clients' queue take the gate's names for
        // good.
        let gate = SessionGate::new(Tracked(seal));
        let names = gate.names();
        match ExecutionState::open(startup, files, devices, policy, options, names) {
            Ok((state, front)) => {
                proof {
                    lemma_gate_opened(&gate.gate(), o, devs, state);
                    lemma_items_match_first(&gate, state);
                }
                Ok(
                    (
                        CheckedExecution { state: Box::new(state), gate },
                        front,
                        OptionsGiven { options: Ghost(given) },
                    ),
                )
            },
            Err(why) => Err(why),
        }
    }

    /// The clients' end of the queue.
    pub fn intake(&self) -> (f: SubmissionSender<W>)
        ensures
            self.execution_state().intake_ensures(f) && f.gate() == names_of(&self.gate()),
    {
        proof {
            use_type_invariant(self);
        }
        self.state.intake()
    }

    /// **Admits the requests that wait**, as far as there is room, and answers each with its stream
    /// or with the reason for refusing it. A session that stopped admits none. The gate is asked
    /// for each request before its answer is written, and its released items are kept.
    pub fn admit_waiting(self) -> (o: (Self, LetIn<W>))
        ensures
            Gate::same_server(&o.0.gate(), &self.gate()),
            o.0.execution_state().admit_waiting_right(&self.execution_state(), o.1),
    {
        proof {
            // The owner's invariant: the contract says that the session holds.
            reveal(ExecutionState::admit_waiting_right);
        }
        let ghost before = self.execution_state();
        let (mut state, mut gate) = self.apart();
        let r = state.admit_waiting(&mut gate);
        proof {
            lemma_trace_opened(before, Gate::opened(&gate.gate()).pins);
            lemma_trace_opened(*state, Gate::opened(&gate.gate()).pins);
            state.lemma_grew(&before);
            lemma_devices_session(before.devices(), state.devices());
        }
        (CheckedExecution { state, gate }, r)
    }

    /// **Submits a record**: links the steps of `requests` and has plan `plan` run them, after the
    /// records that the block table needs. Everything that can be refused is refused before a step
    /// is linked or a byte is sent. After that only a device can fail, which stops the session.
    ///
    /// A batched request feeds an output that was delivered at its chain parent, or one that is
    /// back and not delivered yet. A token that only the GPU has must be one that the GPU still
    /// holds, the output of the batched request's own chain parent, on a plan with a feed table.
    /// Any other is refused with its reason.
    ///
    /// `request_slots[i]` is the request slot of `requests[i]`
    /// ([`CheckedExecution::update_request_slot`]). The call is refused if a request slot is named
    /// twice, or if there are not as many request slots as batched requests.
    pub fn submit_plan(
        self,
        plan: u32,
        requests: &[NamedBatchedRequest],
        request_slots: &[u16],
    ) -> (o: (Self, Result<SentInvocation, CallErr>))
        ensures
            Gate::same_server(&o.0.gate(), &self.gate()),
            o.0.execution_state().submit_plan_right(&self.execution_state(), plan, requests@, o.1),
            o.1 matches Ok(x) ==> last_record_matches_submission(
                parts_of(o.0.execution_state()).kinds,
                requests@,
                x.steps@,
            ),
    {
        proof {
            // The owner's invariant: the contract says that the session holds.
            reveal(ExecutionState::submit_plan_right);
        }
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        // If a request slot is named twice, none is passed on, and the submission is refused.
        let request_slots: &[u16] = if each_once(request_slots) {
            request_slots
        } else {
            vstd::slice::slice_subrange(request_slots, 0, 0)
        };
        let r = state.submit_plan(plan, rows_named(requests).as_slice(), None, request_slots);
        proof {
            lemma_kinds_of(*state);
            reveal(ExecutionState::submit_plan_right);
            state.lemma_clients_kept(&before);
        }
        (CheckedExecution::again(state, gate, Ghost(before)), r)
    }

    /// **Sends a pass**: one record of a plan that only proposes, after record `previous_record`,
    /// with at most copies submitted in between. It runs no step and brings back no output. The
    /// caller names the words of its block and sees none of them
    /// ([`AskedWord`](super::propose::AskedWord)), and says what each pass does in the plan's own
    /// cache ([`AskedStage`]). `Ok` has its number, for [`CheckedExecution::proposals`]. `scratch`
    /// is memory of the check, which the caller keeps from pass to pass.
    pub fn propose(
        self,
        plan: u32,
        previous_record: InvocationId,
        params: &[i64],
        runs: &[AskedRun],
        stages: &[AskedStage],
        scratch: &mut FactScratch,
    ) -> (o: (Self, Result<InvocationId, CallErr>))
        ensures
            Gate::same_server(&o.0.gate(), &self.gate()),
            o.0.execution_state().propose_right(
                &self.execution_state(),
                plan,
                previous_record,
                params@,
                runs@,
                stages@,
                o.1,
            ),
    {
        proof {
            // The owner's invariant: the contract says that the session holds.
            reveal(ExecutionState::propose_right);
        }
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let r = state.propose(plan, previous_record, params, runs, stages, scratch);
        proof {
            reveal(ExecutionState::propose_right);
            state.lemma_clients_kept(&before);
        }
        (CheckedExecution::again(state, gate, Ghost(before)), r)
    }

    /// **A record computes the next value that the pieces `next` read and that no unit holds**
    /// (`ExecutionState::values_for`). It is a record of its own, and nobody waits for it. `next`:
    /// which tokens of its prompt each request computes next, from the first to the one after the
    /// last, in the order in which the requests are served.
    pub fn values_for(self, plan: u32, kind: usize, units: u32, next: &[(ReqName, u32, u32)]) -> (o:
        (Self, Result<Option<InvocationId>, CallErr>))
        ensures
            Gate::same_server(&o.0.gate(), &self.gate()),
            copies_went(self.execution_state(), o.0.execution_state()),
    {
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let pieces = state.pieces_of(next);
        let r = state.values_for(plan, kind, units, pieces.as_slice());
        proof {
            reveal(copies_went);
            state.lemma_clients_kept(&before);
        }
        (CheckedExecution::again(state, gate, Ghost(before)), r)
    }

    /// Every value of kind `kind` that the tokens `from..to` of request `q`'s prompt read has a
    /// unit at the moment.
    pub fn aux_inputs_ready(&self, q: ReqName, from: u32, to: u32, kind: usize) -> (b: bool) {
        proof {
            use_type_invariant(self);
        }
        let of = [(q, from, to)];
        let ps = self.state.pieces_of(&of);
        !ps.is_empty() && self.state.aux_inputs_ready(ps[0], kind)
    }

    /// The end of the longest piece of a prompt, within `from..to`, that reads no more than `units`
    /// values of kind `kind` (`ExecutionState::piece_end`).
    pub fn piece_end(&self, q: ReqName, from: u32, to: u32, kind: usize, units: u32) -> (end: u32) {
        proof {
            use_type_invariant(self);
        }
        let of = [(q, from, to)];
        let ps = self.state.pieces_of(&of);
        if ps.is_empty() {
            return to;
        }
        let end = self.state.piece_end(ps[0], kind, units);
        if end < to as usize {
            end as u32
        } else {
            to
        }
    }

    /// Submits batched requests in the request slots `request_slots`: `requests[i]` runs at
    /// `request_slots[i]`, and no two are the same. The pages of a batched request are its request
    /// slot's. `early`: what was looked up of the batched requests before their tokens were there.
    pub(super) fn submit_at(
        self,
        plan: u32,
        requests: &[&NamedBatchedRequest],
        request_slots: &[u16],
        early: Option<Early<L>>,
    ) -> (o: (Self, Result<SentInvocation, CallErr>))
        requires
            no_request_slot_twice(request_slots@),
            early matches Some(e) ==> self.execution_state().early_right(
                asked(requests@),
                request_slots@,
                e,
            ),
        ensures
            Gate::same_server(&o.0.gate(), &self.gate()),
            o.0.execution_state().submit_plan_right(
                &self.execution_state(),
                plan,
                asked(requests@),
                o.1,
            ),
            o.1 matches Ok(x) ==> last_record_matches_submission(
                parts_of(o.0.execution_state()).kinds,
                asked(requests@),
                x.steps@,
            ),
    {
        proof {
            // The owner's invariant: the contract says that the session holds.
            reveal(ExecutionState::submit_plan_right);
        }
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let r = state.submit_plan(plan, requests, early, request_slots);
        proof {
            lemma_kinds_of(*state);
            reveal(ExecutionState::submit_plan_right);
            state.lemma_clients_kept(&before);
        }
        (CheckedExecution::again(state, gate, Ghost(before)), r)
    }

    /// **Takes in every record that is over, and waits for none**: reads their outputs, and drops
    /// those of requests that are over. The number that it gives is that of the first record which
    /// is not over. What was back when it fails keeps its number and its value. Of the outputs that
    /// it drops, [`CheckedExecution::was_good`] says afterwards which were no fault.
    pub fn poll(self) -> (o: (Self, Result<CompletedInvocations, CallErr>))
        ensures
            Gate::same_server(&o.0.gate(), &self.gate()),
            o.0.execution_state().poll_right(&self.execution_state(), o.1),
            o.1 is Ok ==> o.0.execution_state().late_right(&self.execution_state()),
    {
        proof {
            // The owner's invariant: the contract says that the session holds.
            reveal(ExecutionState::collect_records_ensures);
        }
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let r = state.poll();
        proof {
            reveal(ExecutionState::collect_records_ensures);
            state.lemma_clients_kept(&before);
        }
        (CheckedExecution::again(state, gate, Ghost(before)), r)
    }

    /// **Waits until invocation `invocation` is over**, and takes in all up to it, as
    /// [`CheckedExecution::poll`] does: `Ok` says that this very record is over and its outputs are
    /// here, whatever ended before it. It waits however long that takes: a step that never ends is
    /// not noticed here. A record that is over already costs no wait, and one that was never sent
    /// is refused.
    ///
    /// It takes an [`InvocationId`], which a submission gives out. The count of
    /// [`CheckedExecution::poll`] does not compile here, and neither does the number of a request
    /// (`ReqName::number`):
    /// ```compile_fail,E0308
    /// use coral_runtime_execution::session::control::PageReusePolicy;
    /// use coral_runtime_table_checks::session_library::SessionLibrary;
    /// use coral_runtime_session::execution_state::checked_execution::CheckedExecution;
    /// use coral_runtime_plugin::plugin::{backend::{Backend, HostKernel}, checkpoint::CheckpointFormat, StepRule};
    /// fn waits<'a, P: PageReusePolicy, L: SessionLibrary, R: StepRule<L::Ops>, F: CheckpointFormat, B: Backend, K: HostKernel<B>, W: Send + Sync>(o: CheckedExecution<'a, P, L, R, F, B, K, W>) {
    ///     let (o, count) = o.poll();
    ///     let _over = count.map(|count| o.wait_for(count));
    /// }
    /// ```
    /// ```compile_fail,E0308
    /// use coral_runtime_session::execution_state::names::{InvocationId, ReqName};
    /// fn of_request(q: ReqName) -> Option<InvocationId> {
    ///     Some(q.number)
    /// }
    /// ```
    pub fn wait_for(self, invocation: InvocationId) -> (o: (Self, Result<(), CallErr>))
        ensures
            Gate::same_server(&o.0.gate(), &self.gate()),
            o.0.execution_state().wait_for_ensures(&self.execution_state(), invocation, o.1),
            o.1 is Ok ==> o.0.execution_state().late_right(&self.execution_state()),
    {
        self.wait_for_kept(invocation)
    }

    /// The same, for a caller that looked batched requests up before: that stays right.
    fn wait_for_kept(self, invocation: InvocationId) -> (o: (Self, Result<(), CallErr>))
        ensures
            Gate::same_server(&o.0.gate(), &self.gate()),
            o.0.gate() == self.gate(),
            o.0.execution_state().wait_for_ensures(&self.execution_state(), invocation, o.1),
            o.1 is Ok ==> o.0.execution_state().late_right(&self.execution_state()) && waited(
                self.execution_state(),
                o.0.execution_state(),
            ),
    {
        proof {
            // The owner's invariant: the contract says that the session holds.
            reveal(ExecutionState::collect_records_ensures);
        }
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let r = state.wait_for(invocation);
        proof {
            reveal(ExecutionState::collect_records_ensures);
            state.lemma_clients_kept(&before);
        }
        (CheckedExecution::again(state, gate, Ghost(before)), r)
    }

    /// **Whether invocation `invocation` is over**, for a caller that must not wait: as
    /// [`CheckedExecution::wait_for`], but `Ok(false)` says that it is not over yet. What is over
    /// by now is taken in either way, and of the outputs that it drops
    /// [`CheckedExecution::was_good`] speaks until the next call that takes records in.
    pub fn try_wait_for(self, invocation: InvocationId) -> (o: (Self, Result<bool, CallErr>))
        ensures
            Gate::same_server(&o.0.gate(), &self.gate()),
            o.0.execution_state().try_wait_for_ensures(&self.execution_state(), invocation, o.1),
            o.1 is Ok ==> o.0.execution_state().late_right(&self.execution_state()),
    {
        proof {
            // The owner's invariant: the contract says that the session holds.
            reveal(ExecutionState::collect_records_ensures);
        }
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let r = state.try_wait_for(invocation);
        proof {
            reveal(ExecutionState::collect_records_ensures);
            state.lemma_clients_kept(&before);
        }
        (CheckedExecution::again(state, gate, Ghost(before)), r)
    }

    /// Invocation `invocation` has finished, and its outputs are here.
    pub fn is_complete(&self, invocation: InvocationId) -> (b: bool)
        ensures
            self.execution_state().is_complete_right(invocation, b),
    {
        proof {
            use_type_invariant(self);
        }
        self.state.is_complete(invocation)
    }

    /// What pass `invocation` left for the host, once it has finished and until a later call takes
    /// in another one.
    pub fn proposals(&self, invocation: InvocationId) -> (p: Option<&PassLeft>)
        ensures
            self.execution_state().proposals_right(invocation, p),
    {
        proof {
            use_type_invariant(self);
        }
        self.state.proposals(invocation)
    }

    /// **The name of the output that `p` names**, once: the name `p` is used up.
    pub fn readback(self, p: PendingOutputName) -> (o: (Self, Result<HostOutputName, CallErr>))
        ensures
            Gate::same_server(&o.0.gate(), &self.gate()),
            o.0.execution_state().readback_right(&self.execution_state(), p, o.1),
    {
        self.readback_kept(p)
    }

    /// `readback` for a caller that looked up batched requests before: the engine is not touched.
    fn readback_kept(self, p: PendingOutputName) -> (o: (Self, Result<HostOutputName, CallErr>))
        ensures
            o.0.gate() == self.gate(),
            o.0.execution_state().readback_right(&self.execution_state(), p, o.1)
                && o.0.execution_state().handle == self.execution_state().handle
                && o.0.execution_state().own == self.execution_state().own,
    {
        proof {
            // The owner's invariant: the contract says that the session holds.
            reveal(ExecutionState::readback_right);
        }
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let r = state.readback(p);
        proof {
            reveal(ExecutionState::readback_right);
            state.lemma_clients_kept(&before);
        }
        (CheckedExecution::again(state, gate, Ghost(before)), r)
    }

    /// **The output that `p` names is no fault, though its request is over.** It is an output that
    /// the last `poll` or `wait_for` that returned `Ok` dropped and that the step rule may keep
    /// (`good_late`), or such an output that still waits and whose name `readback` did not give out
    /// (`good_waits`). `false` says nothing of why.
    ///
    /// Ask about the dropped ones right after that call, before any other: what it promises of them
    /// (`late_right`) is about the state that it left. The test is the rule's test of the token
    /// alone (`StepRule::valid`): a fault that left a token in range does not show in it. A
    /// delivery also asks the rule's `cut`, which can end a request with a fault though its token
    /// passes.
    pub fn was_good(&self, p: PendingOutputName) -> (b: bool)
        ensures
            b ==> self.execution_state().good_late(p) || self.execution_state().good_waits(p),
            self.execution_state().good_late(p) ==> b,
    {
        proof {
            use_type_invariant(self);
        }
        self.state.was_good(p)
    }

    /// **How many of the proposed tokens a batched request may take**: those before the first that
    /// is no token of the decode rule.
    pub fn fitting(&self, proposed_tokens: &[u32]) -> (n: usize)
        ensures
            self.execution_state().valid_proposed_prefix_ensures(proposed_tokens@, n),
    {
        proof {
            use_type_invariant(self);
        }
        self.state.fitting(proposed_tokens)
    }

    /// The request is served and its client is there. `false` says nothing of the session's state:
    /// a client may leave at any time.
    pub fn is_live(&self, q: ReqName) -> (b: bool)
        ensures
            self.execution_state().is_live_right(q, b),
    {
        proof {
            use_type_invariant(self);
        }
        self.state.is_live(q)
    }

    /// The request's client has room for one more output than those in flight.
    pub fn can_reserve(&self, q: ReqName) -> (b: bool)
        ensures
            self.execution_state().can_reserve_right(q, b),
    {
        proof {
            use_type_invariant(self);
        }
        self.state.can_reserve(q)
    }

    /// How often a client was using its list of tokens when the session tried for it. A statistic;
    /// nothing is promised of it.
    pub fn lists_busy(&self) -> (n: u64) {
        proof {
            use_type_invariant(self);
        }
        self.state.lists_busy()
    }

    /// For each plan whose blocks are checked for facts that no law gives: its place, and how many
    /// such facts. A statistic; nothing is promised of it.
    pub fn facts_asked(&self) -> (n: Vec<(usize, usize)>) {
        proof {
            use_type_invariant(self);
        }
        self.state.facts_asked()
    }

    /// For each plan the places of its two lists of rows. Nothing is promised of it and nothing
    /// rests on it, since the session counts each step again before a launch.
    pub fn row_lists(&self) -> (r: Result<Vec<Option<RowLists>>, &'static str>) {
        proof {
            use_type_invariant(self);
        }
        self.state.row_lists()
    }

    /// What linking a step needs of the step schema. `None`: the session has stopped.
    pub fn shape(&self) -> (g: Option<GraphShape>)
        ensures
            self.execution_state().step_link_interface_ensures(g),
    {
        proof {
            use_type_invariant(self);
        }
        self.state.shape()
    }

    /// The links of the step rule: whom its steps follow, and on which edges.
    pub fn links(&self) -> (l: &Links)
        ensures
            l@ == R::links(self.execution_state().startup().step_rule().words()),
    {
        self.state.path.startup_ref().links()
    }

    /// The request that a step belongs to.
    pub fn request_of(&self, n: StepName) -> (q: Option<ReqName>)
        ensures
            self.execution_state().request_of_right(n, q),
    {
        proof {
            use_type_invariant(self);
        }
        self.state.request_of(n)
    }

    /// How many input tokens the request that `root` names has.
    pub fn input_token_count(&self, root: StepName) -> (n: Option<u64>)
        ensures
            self.execution_state().input_token_count_ensures(root, n),
    {
        proof {
            use_type_invariant(self);
        }
        self.state.input_token_count(root)
    }

    /// The most tokens that the request that `root` names can come to. `None`: give it no request
    /// slot.
    pub fn max_tokens_of_request(&self, root: StepName) -> (n: Option<u64>)
        ensures
            self.execution_state().max_tokens_of_request_ensures(root, n),
    {
        proof {
            use_type_invariant(self);
        }
        self.state.max_places(root)
    }

    /// Releases a step.
    pub fn drop_step(self, n: StepName) -> (o: (Self, Result<(), CallErr>))
        ensures
            o.0.gate() == self.gate(),
            o.0.execution_state().drop_step_right(&self.execution_state(), n, o.1),
    {
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let r = state.drop_step(n);
        proof {
            reveal(ExecutionState::drop_step_right);
            state.lemma_clients_kept(&before);
        }
        (CheckedExecution::again(state, gate, Ghost(before)), r)
    }

    /// Why the session cannot go on. `None`: it can.
    pub fn broken(&self) -> (why: Option<SessionFault>)
        ensures
            self.execution_state().session_stop_reason_ensures(why),
    {
        proof {
            use_type_invariant(self);
        }
        self.state.broken()
    }

    /// **Stops the session for good**, because the caller cannot go on with it. It keeps an earlier
    /// reason.
    pub fn give_up(self) -> (o: Self)
        ensures
            Gate::same_server(&o.gate(), &self.gate()),
            o.execution_state().give_up_ensures(&self.execution_state()),
    {
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        state.give_up();
        proof {
            reveal(ExecutionState::give_up_ensures);
            state.lemma_clients_kept(&before);
        }
        CheckedExecution::again(state, gate, Ghost(before))
    }

    /// The most steps a request may have.
    pub fn max_request_tokens(&self) -> (n: u64)
        ensures
            self.execution_state().max_request_steps_ensures(n),
    {
        proof {
            use_type_invariant(self);
        }
        self.state.most_places()
    }

    /// The most steps that a record may add to a request, by the session's rule. Admission counts
    /// them beside a request's own steps. A server uses it to state its longest request, and
    /// nothing proved rests on it.
    pub fn rule_width(&self) -> (n: u32)
        ensures
            n >= 1,
    {
        self.state.handle.rule_ref().width_exec()
    }

    /// The token of the step that `n` names, for the policy's questions. It names the same step and
    /// nothing more: whoever takes it looks the step up again.
    pub(crate) fn step_token(&self, n: StepName) -> (r: Result<StepHandle, CallErr>)
        ensures
            self.execution_state().step_token_right(n, r),
    {
        proof {
            use_type_invariant(self);
        }
        self.state.step_token(n)
    }

    /// The name of a step that the policy answers with.
    pub fn step_name(&self, t: &StepHandle) -> (n: StepName)
        ensures
            self.execution_state().step_name_right(*t, n),
    {
        proof {
            use_type_invariant(self);
        }
        self.state.step_name(t)
    }
}

/// The calls that release tokens to the clients, and what is claimed of those tokens. The claim
/// speaks of streams that may move to another thread.
impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
> CheckedExecution<'a, P, L, R, F, B, K, W> {
    /// **Releases what earlier calls sent**, to request `only` or to all. This is the one place
    /// where the gate gives out tokens. The claim that the server serves is available here, since
    /// the session holds between two calls. `false`: a client was using its list at that moment,
    /// and what is for it still waits, so a caller asks again before it goes to sleep. `wake`
    /// receives the clients to wake.
    fn let_out_of(self, only: Option<&ReqId>, wake: &mut impl WakerSink<W>) -> (o: (Self, bool))
        ensures
            o.0.execution_state().holds() && o.0.execution_state().same_except_released(
                &self.execution_state(),
            ) && o.0.execution_state().grew(&self.execution_state()) && released_extends(
                &o.0.gate(),
                &self.gate(),
            ),
            only matches Some(q) ==> released_only_to(&o.0.gate(), &self.gate(), *q),
    {
        proof {
            reveal(released_only_to);
            reveal(released_extends);
        }
        self.serves();
        let seen = self.world();
        let ghost pins = Gate::opened(&self.gate()).pins;
        let ghost before = self.execution_state();
        let (mut state, mut gate) = self.apart();
        let all = state.let_out(&mut gate, only, Ghost(pins), Tracked(seen.borrow()), wake);
        proof {
            lemma_released_views(&before, &*state);
            lemma_gate_kept(&gate.gate(), before, *state);
        }
        (CheckedExecution { state, gate }, all)
    }

    /// Releases what was sent to request `q`, and returns the client to wake. What its client could
    /// not be given at that moment waits for the next release ([`Self::deliver_tokens`]).
    fn let_out(self, q: u64) -> (o: (Self, Option<W>))
        ensures
            o.0.execution_state().holds() && o.0.execution_state().same_except_released(
                &self.execution_state(),
            ) && o.0.execution_state().grew(&self.execution_state()) && released_only_to(
                &o.0.gate(),
                &self.gate(),
                ReqId(q),
            ),
    {
        let mut wake: Option<W> = None;
        let id = ReqId(q);
        let (me, _all) = self.let_out_of(Some(&id), &mut wake);
        (me, wake)
    }

    /// **Releases all that waits**, for a step whose tokens go out together after the launch. As
    /// [`Self::let_out_of`].
    pub(super) fn let_out_all(self, wake: &mut Vec<W>) -> (o: (Self, bool))
        ensures
            o.0.execution_state().holds() && o.0.execution_state().same_except_released(
                &self.execution_state(),
            ) && o.0.execution_state().grew(&self.execution_state()) && released_extends(
                &o.0.gate(),
                &self.gate(),
            ),
    {
        self.let_out_of(None, wake)
    }

    /// **Sends out the tokens of the last record**, all in one call, after the launch of the next
    /// record, so that no token keeps the devices waiting. Nothing else changes. `false`: a client
    /// was using its list at that moment, and its tokens still wait, so a caller asks again before
    /// it goes to sleep. The clients to wake are appended to `wake`.
    pub fn deliver_tokens(self, wake: &mut Vec<W>) -> (o: (Self, bool))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && released_extends(
                &o.0.gate(),
                &self.gate(),
            ),
    {
        let ghost before = self.execution_state();
        let (me, all) = self.let_out_all(wake);
        proof {
            lemma_released_views(&before, &me.execution_state());
            reveal(steps_let_go);
        }
        // A session that is over takes no more requests. A client may have been using the queue
        // when it ended, so the queue is stopped here if it was not then. This comes before the
        // late answers, because it may add one more of them.
        let closed = me.state.fault.is_none() || me.state.intake.stop(wake);
        // The answers to clients that asked to be admitted wait in the same way.
        let answered = me.state.intake.late_out(wake);
        (me, all && answered && closed)
    }

    /// **The claim of every token that went out**, by the session's own trace (`claim_right`), for
    /// the state as it is: after the open and after every call. It has no runtime effect and needs
    /// no record of a device.
    pub fn claimed(&self)
        ensures
            claim_right(&self.gate(), self.execution_state()),
    {
        self.serves();
        proof {
            use_type_invariant(self);
            self.gate.lemma_claims(*self.state);
        }
    }

    /// `claimed`, and the witness that the trace's world is what the trusted records of the devices
    /// hold. `Gate::release_token` asked this of each token when it went out; here it is said again
    /// of all of them. No runtime effect.
    pub fn claims(&self) -> (seen: Tracked<DeviceRecordsSeen>)
        ensures
            claim_right(&self.gate(), self.execution_state()),
            DeviceRecordsSeen::says(&seen@) == self.execution_state().trace(
                Gate::opened(&self.gate()).pins,
            ).world,
    {
        self.claimed();
        self.world()
    }

    /// What `l` notes is the start of what this session's gate gave that client. The trace has the
    /// question that `l` notes, and it gives this client those items.
    pub(super) proof fn lemma_let_out(tracked &self, tracked l: &ReleasedToClient)
        requires
            (l.gate(), l.asks()) == names_of(&self.gate()),
            claim_right(&self.gate(), self.execution_state()),
        ensures
            l.items().is_prefix_of(Gate::given(&self.gate(), l.req())),
            note_right(l, &self.gate(), self.execution_state()),
    {
        l.lemma_given(&self.gate.gate);
        l.lemma_question(&self.gate.gate);
        reveal(claim_right);
        let (t, q) = (self.execution_state().trace(Gate::opened(&self.gate()).pins), l.req());
        let given = Gate::given(&self.gate(), q);
        lemma_asked_has_client_output(self.execution_state(), Gate::opened(&self.gate()).pins, q);
        assert(client_may_have_read(t, q, given)) by {
            reveal(client_may_have_read);
        }
        lemma_prefix_may_have_been_read(t, q, l.items(), given);
    }

    /// **What the client of stream `x` read is of its output in the session's trace**
    /// (`read_right`), if `x` is of this session's gate. No runtime effect. The witness goes on to
    /// the caller: that the trace's world is what the TRUSTED RECORDS of the devices hold is no
    /// fact about numbers, and what a handle says of itself (`world_is`) would not show it for a
    /// backend from outside.
    pub fn claim_for_stream(&self, x: &Stream<W>) -> (seen: Tracked<DeviceRecordsSeen>)
        ensures
            DeviceRecordsSeen::says(&seen@) == self.execution_state().trace(
                Gate::opened(&self.gate()).pins,
            ).world,
            claim_right(&self.gate(), self.execution_state()),
            read_right(x, &self.gate(), self.execution_state()),
    {
        let seen = self.claims();
        proof {
            // Called by the trait's names, which `read_right` uses: with this `W` a stream also has
            // closed functions of the same names.
            if (TokenReader::gate(x), TokenReader::asks(x)) == names_of(&self.gate()) {
                let tracked l = let_out(x);
                self.lemma_let_out(&l);
            }
        }
        seen
    }

    /// `deliver`, except that the tokens wait for the next release: no client is given anything
    /// yet.
    pub(super) fn deliver_kept(self, q: ReqName, ids: &[HostOutputName]) -> (o: (
        Self,
        Result<Handed<W>, CallErr>,
    ))
        ensures
            o.0.gate() == self.gate() && o.0.execution_state().deliver_right(
                &self.execution_state(),
                q,
                ids@,
                o.1,
            ),
    {
        proof {
            // The owner's invariant: the contract says that the session holds.
            reveal(ExecutionState::deliver_right);
        }
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let r = state.deliver(q, ids);
        (CheckedExecution::again(state, gate, Ghost(before)), r)
    }

    /// **Delivers** the outputs `ids` of request `q`, all of one record, to its client, as the step
    /// rule says. Each is delivered at most once: afterwards its name names nothing. Outputs that
    /// come after the request's end are taken, and the answer says how it ended.
    pub fn deliver(self, q: ReqName, ids: &[HostOutputName]) -> (o: (
        Self,
        Result<Handed<W>, CallErr>,
    ))
        ensures
            released_only_to(&o.0.gate(), &self.gate(), ReqId(q.number)),
            o.0.execution_state().deliver_right(&self.execution_state(), q, ids@, o.1),
    {
        let ghost before = self.execution_state();
        let (me, r) = self.deliver_kept(q, ids);
        match r {
            // What was sent is released in this same call, so its client is woken before the next
            // step.
            Ok(x) => {
                let ghost sent = me.execution_state();
                let (me, wake) = me.let_out(q.number);
                let handed = Handed { ended: x.ended, wake, next: x.next };
                proof {
                    lemma_released_views(&sent, &me.execution_state());
                    reveal(ExecutionState::deliver_right);
                    lemma_grew_trans(before, sent, me.execution_state());
                }
                (me, Ok(handed))
            },
            Err(e) => {
                proof {
                    reveal(released_only_to);
                }
                (me, Err(e))
            },
        }
    }

    /// **Ends a request** for a reason that the caller gives, and returns the client to wake. It
    /// also works after a stop; the stream then ends with the fault. A request that is over, and a
    /// name of another session, change nothing. The request's outputs that are back stay until the
    /// next `poll` or `wait_for`.
    pub fn end_request(self, q: ReqName, why: RequestEndReason) -> (o: (Self, Option<W>))
        ensures
            released_only_to(&o.0.gate(), &self.gate(), ReqId(q.number)),
            q.session != self.execution_state().number() ==> o.0.gate() == self.gate(),
            o.0.execution_state().end_request_right(&self.execution_state(), q, why, o.1),
    {
        proof {
            // The owner's invariant: the contract says that the session holds.
            reveal(ExecutionState::end_request_right);
            reveal(released_only_to);
        }
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        // For another session's name, or a request that was already over, nothing was sent, so
        // nothing is released.
        let ours = q.session == state.session_num && state.delivery.emit_ref().is_live(
            &ReqId(q.number),
        );
        state.end_request(q, why);
        let me = CheckedExecution::again(state, gate, Ghost(before));
        if !ours {
            return (me, None);
        }
        let ghost sent = me.execution_state();
        let (me, wake) = me.let_out(q.number);
        proof {
            lemma_released_views(&sent, &me.execution_state());
            lemma_grew_trans(before, sent, me.execution_state());
        }
        (me, wake)
    }

    /// **Ends every open stream** and stops the queue: requests that wait, and later ones, are
    /// answered with a fault. Returns the clients to wake. After a fault the streams end with that
    /// fault, whatever `why` says; the reason is set before the first stream ends. It waits for no
    /// client: one that is using its list at that moment learns its end by the next
    /// [`Self::deliver_tokens`].
    pub fn shutdown(self, why: RequestEndReason) -> (o: (Self, Vec<W>))
        ensures
            released_extends(&o.0.gate(), &self.gate()),
            o.0.execution_state().shutdown_right(&self.execution_state(), why, o.1),
    {
        proof {
            // The owner's invariant: the contract says that the session holds.
            reveal(ExecutionState::shutdown_right);
            reveal(released_extends);
        }
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let mut wake = state.shutdown(why);
        let me = CheckedExecution::again(state, gate, Ghost(before));
        let ghost stopped = me.execution_state();
        // Tried once, as in a step. A client that is using its list at that moment is left to
        // `deliver_tokens`, which the caller that ends the session repeats until every client
        // knows.
        let (me, _all) = me.let_out_all(&mut wake);
        proof {
            lemma_released_views(&stopped, &me.execution_state());
            lemma_grew_trans(before, stopped, me.execution_state());
        }
        (me, wake)
    }

    /// Whether an item still waits to be released. For a test that asks after each call, since a
    /// client would sleep on such an item. Nothing is promised of the answer.
    pub fn keeps_back(&self) -> (b: bool) {
        self.state.delivery.emit_ref().has_pending_items()
    }

    /// **Takes the devices down**, after ending what `shutdown` would have ended. It returns the
    /// fault if they did not come to rest: their memory then stays pinned until the process ends.
    /// For the proof it returns, in both cases, the last state before the devices went, and the
    /// claim is about that state.
    pub fn close(self) -> (r: CloseAnswer<ExecutionState<'a, P, L, R, F, B, K, W>>)
        ensures
            self.execution_state().close_right(r.1@, r.0),
    {
        let ghost before = self.execution_state();
        // The ends go to the clients first: the devices can take long, and after them there is no
        // owner to release anything.
        let (me, _wake) = self.shutdown(RequestEndReason::Shutdown);
        let ghost mid = me.execution_state();
        let (state, _gate) = me.apart();
        let r = (*state).close();
        proof {
            reveal(ExecutionState::shutdown_right);
            reveal(ExecutionState::close_right);
            lemma_grew_trans(before, mid, r.1@);
            mid.lemma_grew(&before);
            if r.0 is Ok {
                lemma_closes_same(before.devices(), mid.devices(), r.0->Ok_0);
            }
        }
        r
    }
}

} // verus!
