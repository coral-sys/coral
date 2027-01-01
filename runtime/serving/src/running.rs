//! **The running session of any target and any library**, as a root wraps it for the serving loop's
//! thread: the engine's session, and its calls in the wire's plain data.
//!
//! Every call takes names, which anybody can copy or make up, and the engine looks each one up. A
//! call moves the engine's session out and puts back what comes back, so a call that panicked
//! leaves none, and [`RunningSession::broken`] says so. No call asks its caller for anything.
//!
//! **What each call promises**, in one form, stands in `says.rs` under one name, `<call>_says`,
//! which a root hands on. The session's state is there afterwards exactly when it was there before,
//! and it serves what it was opened for. `Stopped(Panicked)`, or `None`, `false` or an empty list
//! from a call that cannot fail, is said when the state is lost: then it is no answer of the
//! engine. While the state is there, the call keeps the engine's own promise (`<call>_right`), said
//! of the wire's names. What one reads for the claim is written out too: a refusal leaves nothing
//! different to read, a stop is told, and `history()`, which is what the clients were given, grows
//! in `deliver_completed_tokens` and in no other call.
#![allow(
    clippy::manual_map,
    reason = "Verus reads a plain match; Option::map takes a closure it does not specify"
)]
use crate::names::{
    each, err_out, execution, fault_out, leave, let_in_out, req, req_out, row_lists_out, shape_out,
    step,
};
use self::passes::PassMemory;
use crate::opened::OpenedTarget;
#[cfg(verus_keep_ghost)]
use crate::opened::{opened_by, pins_are, read_from, table_opened};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::model_wire::same_model;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::open::AtDevice;
use crate::{Guarded, Intake, RequestStream};
use coral_runtime_execution::session::control::PageReusePolicy;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::several::several_gpus;
use coral_runtime_session::execution_state::checked_execution::{CheckedExecution, OptionsGiven};
use coral_plan_ir::plugin::links::Links;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::checked_execution::active_requests::{
    wait_and_submit::{
        gives::{lemma_delivered_entries_of_batched_requests, of_a_row},
        deliver_completed_tokens_ensures,
    },
    ServedActiveRequests,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::ExecutionState;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::all_runs::{all_answered_by_any, answered_by_any};
#[cfg(verus_keep_ghost)]
use crate::names::{err_as, fault_as, let_in_as, shape_as};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{CallErr, SessionFault};
#[cfg(verus_keep_ghost)]
use coral_runtime_session::{
    execution_state::names::{GraphShape, Handed, HostOutputName, ReqName},
};
use coral_runtime_table_checks::session_library::SessionLibrary;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::RegisteredSpec;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::open::{OpenConfig, SessionConfig};
#[cfg(verus_keep_ghost)]
use crate::start::proposed;
use coral_runtime_plugin::plugin::backend::HostKernel;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::Backend;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    startup::VerifiedStartup,
    path::open::{
        closes, lemma_closes_same, lemma_devices_back, lemma_devices_trans, same_devices,
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::stream_reads_sent_chunks;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::close::Closed;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::{
    gate::Gate, seal::OpenSeal, seen::world_is, stream::names_of,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::session_gate::{
    claim_right, released_extends, released_only_to, read_right,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::claimed_by_any;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{client_may_have_read, ItemV};
use coral_runtime_plugin::plugin::serving::gate::ReleasedToClient;
use coral_runtime_plugin::plugin::serving::seen::DeviceRecordsSeen;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{PinnedFiles, SessionTrace};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{env_matches, plans_have_contracts};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::library_facts;
use coral_runtime_plugin::plugin::target::ServedTarget;
use coral_runtime_plugin::plugin::StepRule;
use coral_runtime_requests::{
    AdmittedWire, CallErrWire, InvocationIdWire, FaultWire, ModelInfo, ReqIdWire, RuleInfo,
    RowListsWire, ServerEndReason, StepIdWire, StepSchemaWire, WaitingClient,
};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

pub mod host_offload;
mod marks;
pub mod passes;
pub mod batch_session;
pub mod values;

verus! {

/// The same of a call that gives nothing.
// verus-lint: allow(no-new-open-spec): one match; a reader outside this crate has to open it
pub open spec fn done_result_as(r: Result<(), CallErrWire>, e: Result<(), CallErr>) -> bool {
    match (r, e) {
        (Ok(w), Ok(x)) => true,
        (Err(w), Err(x)) => err_as(w, x),
        _ => false,
    }
}

/// The same of a call that says whether a record is over.
// verus-lint: allow(no-new-open-spec): one match; a reader outside this crate has to open it
pub open spec fn over_result_as(r: Result<bool, CallErrWire>, e: Result<bool, CallErr>) -> bool {
    match (r, e) {
        (Ok(w), Ok(x)) => w == x,
        (Err(w), Err(x)) => err_as(w, x),
        _ => false,
    }
}

/// The same of the step schema's shape.
// verus-lint: allow(no-new-open-spec): one match; a reader outside this crate has to open it
pub open spec fn optional_shape_as(r: Option<StepSchemaWire>, e: Option<GraphShape>) -> bool {
    match (r, e) {
        (Some(w), Some(x)) => shape_as(w, x),
        (None, None) => true,
        _ => false,
    }
}

/// The same of why a session stopped.
// verus-lint: allow(no-new-open-spec): one match; a reader outside this crate has to open it
pub open spec fn optional_fault_as(r: Option<FaultWire>, e: Option<SessionFault>) -> bool {
    match (r, e) {
        (Some(w), Some(x)) => fault_as(w, x),
        (None, None) => true,
        _ => false,
    }
}

/// The same of a close: the teardown's own value, or the same fault.
// verus-lint: allow(no-new-open-spec): one match; a reader outside this crate has to open it
pub open spec fn close_result_as(
    r: Result<Closed, FaultWire>,
    e: Result<Closed, SessionFault>,
) -> bool {
    match (r, e) {
        (Ok(w), Ok(x)) => w == x,
        (Err(w), Err(x)) => fault_as(w, x),
        _ => false,
    }
}

/// The rules `names` are the decode rules `of` a deployment: each one's name and words, in their
/// order.
// verus-lint: allow(no-new-open-spec): equations; what a client reads of a rule
#[verifier::opaque]
pub open spec fn rules_are(names: Seq<RuleInfo>, of: Seq<RegisteredSpec>) -> bool {
    names.len() == of.len() && forall|i: int|
        0 <= i < of.len() ==> (#[trigger] names[i]).id@ == of[i].id@ && names[i].words@
            == of[i].attributes@
}

/// **A session with the verified startup `a` serves by `b`**: the same certified plan and model,
/// the same files, load plan and row shape, the same rule and the same host kernel. It is not
/// equality, since a session takes the host's units out of its startup.
pub(crate) open spec fn serves_by<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(a: VerifiedStartup<'static, L, R, F, B, K>, b: VerifiedStartup<'static, L, R, F, B, K>) -> bool {
    &&& a.served() == b.served() && a.opened_from() == b.opened_from()
    &&& a.step_rule() == b.step_rule() && a.spec_rule_index() == b.spec_rule_index()
        && a.host_kernel() == b.host_kernel()
}

/// **From `a` to `b` no client was given anything.** Every call but
/// [`RunningSession::deliver_completed_tokens`] keeps it. Most promise it in these words;
/// `try_allocate_pages` and `deliver_tokens` say more of the step: only names of steps were let go.
// verus-lint: allow(no-new-open-spec): one line; a reader of the lemma over all calls has to open it
pub open spec fn clients_kept<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    P: PageReusePolicy,
>(
    a: ExecutionState<'static, P, L, R, F, B, K, WaitingClient>,
    b: ExecutionState<'static, P, L, R, F, B, K, WaitingClient>,
) -> bool {
    b.history() == a.history()
}

/// Step `i` of the calls that took the session through `states` told the tokens that the request
/// slots had read (`by[i]`: the request slots before and after it), or gave no client anything.
// verus-lint: allow(no-new-open-spec): one line; a reader of the lemma over all calls has to open it
pub(crate) open spec fn called<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    P: PageReusePolicy,
>(
    sessions: Seq<ExecutionState<'static, P, L, R, F, B, K, WaitingClient>>,
    by: Seq<Option<(ServedActiveRequests<WaitingClient>, ServedActiveRequests<WaitingClient>)>>,
    i: int,
) -> bool {
    match by[i] {
        Some(x) => deliver_completed_tokens_ensures(sessions[i], sessions[i + 1], x.0, x.1),
        None => clients_kept(sessions[i], sessions[i + 1]),
    }
}

/// Entry `k` of what the clients were given at the end came at step `i`, which told the tokens of a
/// record, and the entry is of a request that one of the record's batched requests ran for.
// verus-lint: allow(no-new-open-spec): one line; a reader of the lemma over all calls has to open it
pub(crate) open spec fn given_at<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    P: PageReusePolicy,
>(
    sessions: Seq<ExecutionState<'static, P, L, R, F, B, K, WaitingClient>>,
    by: Seq<Option<(ServedActiveRequests<WaitingClient>, ServedActiveRequests<WaitingClient>)>>,
    i: int,
    k: int,
) -> bool {
    &&& 0 <= i < by.len() && (by[i] matches Some(x) && of_a_row(
        x.0.ghost_slot_table().returned_requests(),
        sessions.last().history()[k].req,
    ))
    &&& sessions[i].history().len() <= k < sessions[i + 1].history().len()
}

/// Entry `k` of what the clients were given came by one of the calls that tell.
// verus-lint: allow(no-new-open-spec): one line; a reader of the lemma over all calls has to open it
#[verifier::opaque]
pub(crate) open spec fn entry_from_call<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    P: PageReusePolicy,
>(
    sessions: Seq<ExecutionState<'static, P, L, R, F, B, K, WaitingClient>>,
    by: Seq<Option<(ServedActiveRequests<WaitingClient>, ServedActiveRequests<WaitingClient>)>>,
    k: int,
) -> bool {
    exists|i: int| #[trigger] given_at(sessions, by, i, k)
}

/// **Every token that a client gets comes by one kind of call, `deliver_completed_tokens`.** Over
/// any calls, one after another: what the clients were given is never taken back, and each entry
/// that is new at the end was added by one such call, for a request that one of the record's
/// batched requests ran for. A new call that hands out a token in another way cannot promise
/// `clients_kept`.
///
/// Not said here: that the loop calls nothing else on the session. That follows from what a root
/// lets plain code call.
pub(crate) proof fn lemma_client_tokens_come_by_judge<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    P: PageReusePolicy,
>(
    sessions: Seq<ExecutionState<'static, P, L, R, F, B, K, WaitingClient>>,
    by: Seq<Option<(ServedActiveRequests<WaitingClient>, ServedActiveRequests<WaitingClient>)>>,
)
    requires
        sessions.len() == by.len() + 1,
        forall|i: int| 0 <= i < by.len() ==> #[trigger] called(sessions, by, i),
    ensures
        sessions[0].history().is_prefix_of(sessions.last().history()),
        forall|k: int|
            sessions[0].history().len() <= k < sessions.last().history().len()
                ==> #[trigger] entry_from_call(sessions, by, k),
    decreases by.len(),
{
    reveal(entry_from_call);
    if by.len() > 0 {
        let n = by.len() - 1;
        let (before, first) = (sessions.drop_last(), by.drop_last());
        assert forall|i: int| 0 <= i < first.len() implies #[trigger] called(before, first, i) by {
            assert(called(sessions, by, i));
        }
        lemma_client_tokens_come_by_judge(before, first);
        assert(called(sessions, by, n));
        let (a, b) = (sessions[n], sessions[n + 1]);
        assert(before.last() == a && sessions.last() == b && before[0] == sessions[0]);
        if by[n] is Some {
            let x = by[n]->0;
            lemma_delivered_entries_of_batched_requests(a, b, x.0, x.1);
        }
        let (h0, h1, h2) = (sessions[0].history(), a.history(), b.history());
        assert(h0.is_prefix_of(h2)) by {
            assert forall|k: int| 0 <= k < h0.len() implies h0[k] == h2[k] by {
                assert(h0[k] == h1[k]);
            }
        }
        assert forall|k: int| h0.len() <= k < h2.len() implies #[trigger] entry_from_call(
            sessions,
            by,
            k,
        ) by {
            if k < h1.len() {
                assert(entry_from_call(before, first, k));
                let i = choose|i: int| #[trigger] given_at(before, first, i, k);
                assert(h2[k] == h1[k]);
                assert(before[i] == sessions[i] && before[i + 1] == sessions[i + 1] && first[i]
                    == by[i]);
                assert(given_at(sessions, by, i, k));
            } else {
                assert(given_at(sessions, by, n, k));
            }
        }
    }
}

/// A call that keeps the session's devices also keeps whether they are the devices `over`, and what
/// is a close of them.
proof fn lemma_devices_kept<B: Backend>(over: Seq<B>, before: Seq<B>, now: Seq<B>)
    requires
        same_devices(before, now),
    ensures
        same_devices(over, before) == same_devices(over, now),
        forall|c: Closed|
            #![trigger closes(now, c)]
            #![trigger closes(before, c)]
            closes(now, c) == closes(before, c),
{
    if same_devices(over, now) {
        lemma_devices_back(before, now);
        lemma_devices_trans(over, now, before);
    }
    if same_devices(over, before) {
        lemma_devices_trans(over, before, now);
    }
    assert forall|c: Closed|
        #![trigger closes(now, c)]
        #![trigger closes(before, c)]
        closes(now, c) == closes(before, c) by {
        if closes(now, c) {
            lemma_closes_same(before, now, c);
        }
        if closes(before, c) {
            lemma_devices_back(before, now);
            lemma_closes_same(now, before, c);
        }
    }
}

/// What the engine's session does not say of the model.
pub(crate) struct ModelNames {
    /// The model's name.
    pub(crate) name: Vec<u8>,
    /// The deployment's decode rules, in order.
    pub(crate) rules: Vec<RuleInfo>,
}

/// **A running session**, with prefix policy `P`. One thread has it. No `Clone`, and only
/// [`crate::ServingSession::running`] makes one.
#[allow(clippy::type_complexity, reason = "the engine's owner with each of its plugins")]
pub struct RunningSession<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
> {
    /// The engine's session with its invariant; none after a call that did not come to its end.
    execution: Guarded<CheckedExecution<'static, P, L, R, F, T::B, K, WaitingClient>>,
    model: ModelNames,
    /// The open target that it was started over.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost value, which contracts read"))]
    over: Ghost<OpenedTarget<L, R, F, T, K>>,
    /// With what the engine opened the session. The engine alone makes such a value.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost value, which contracts read"))]
    asked: OptionsGiven,
    /// The memory of a pass, kept from pass to pass: no statement speaks of it.
    pass_memory: PassMemory,
}

impl<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
> RunningSession<L, R, F, T, K, P> {
    /// The session can go on: no call was lost to a panic.
    pub closed spec fn whole(&self) -> bool {
        self.execution.whole()
    }

    /// The engine's session, while it is there.
    pub closed spec fn execution_state(&self) -> ExecutionState<
        'static,
        P,
        L,
        R,
        F,
        T::B,
        K,
        WaitingClient,
    > {
        self.execution.value().execution_state()
    }

    /// **Its target was opened for `c`, it serves by the verified startup that was checked then, on
    /// the devices that were opened then**, clients are told that plan's decode rules, and it can
    /// go on.
    pub closed spec fn opened_for(&self, c: OpenConfig) -> bool {
        self.whole() && self.over@.opened_for(c) && serves_by(
            self.execution_state().startup(),
            self.over@.startup_v(),
        ) && same_devices(self.over@.handles(), self.execution_state().devices()) && rules_are(
            self.model.rules@,
            self.over@.startup_v().served().raw().policy.decode@,
        ) && self.gated()
    }

    /// The target that it was opened on. No call changes it. What the target pins is its own to
    /// say; a root ties its own to the pins of its device.
    pub closed spec fn target(&self) -> T {
        self.over@.target()
    }

    /// The files that its target checked, with which its devices were opened. No call changes them.
    pub closed spec fn checked_files(&self) -> T::Files {
        self.over@.checked_files()
    }

    /// **Its gate names what its target was opened from**, the files too (`pins_are`, in the
    /// target's `opened_for`).
    pub closed spec fn gated(&self) -> bool {
        Gate::opened(&self.ghost_gate()) == OpenSeal::says(&self.over@.ghost_seal())
    }

    /// The session's one gate, while the engine's session is there.
    pub closed spec fn ghost_gate(&self) -> Gate {
        self.execution.value().gate()
    }

    /// `c` is the close of its devices, each once and in order: all that was handed to a device had
    /// ended, and no graph of it is left.
    pub closed spec fn ended_by(&self, c: Closed) -> bool {
        closes(self.execution_state().devices(), c)
    }

    /// **It runs with the settings `c`**, and can go on. The engine's session has them
    /// (`ExecutionState::settings`): the most steps of a request, the most live requests, the most
    /// unread outputs, the salt, how many submissions may be in flight, the block table's rows,
    /// entries and pages, and how many pages the store has, of how many cached positions. Clients
    /// are told the name in `c`.
    ///
    /// Of some things in `c` it says only that the engine was asked for them (`OptionsGiven`),
    /// since they are not among the settings that the engine tells. Among these are the places in
    /// the host cache, which plans write the block table, and the size of the engine's own page
    /// lists. The most bytes of host memory are among the settings (`SessionSettings::host_limit`).
    pub closed spec fn runs_as(&self, c: SessionConfig) -> bool {
        &&& self.whole() && self.execution_state().settings() == self.asked.options().asked()
            && proposed(self.asked.options(), c)
        &&& self.model.name@ == c.name@
    }

    /// Its deployment has more than one GPU.
    pub closed spec fn on_several(&self) -> bool {
        several_gpus(self.execution_state().startup().served().raw().devices@)
    }

    /// Its step rule lets a step take its token on the GPU.
    pub closed spec fn feeds(&self) -> bool {
        R::links(self.execution_state().startup().step_rule().words()).feed is Some
    }

    /// The session `invocation`, started over the open target `over`: it has the settings that the
    /// engine was asked for.
    pub(crate) fn of(
        execution: CheckedExecution<'static, P, L, R, F, T::B, K, WaitingClient>,
        model: ModelNames,
        over: Ghost<OpenedTarget<L, R, F, T, K>>,
        asked: OptionsGiven,
    ) -> (r: Self)
        requires
            serves_by(execution.execution_state().startup(), over@.startup_v()) && same_devices(
                over@.handles(),
                execution.execution_state().devices(),
            ),
            execution.execution_state().settings() == asked.options().asked(),
            rules_are(model.rules@, over@.startup_v().served().raw().policy.decode@),
            Gate::opened(&execution.gate()) == OpenSeal::says(&over@.ghost_seal()),
        ensures
            r.whole() && r.execution_state() == execution.execution_state(),
            r.on_several() == several_gpus(
                execution.execution_state().startup().served().raw().devices@,
            ),
            r.feeds() == (R::links(
                execution.execution_state().startup().step_rule().words(),
            ).feed is Some),
            forall|c: OpenConfig| #[trigger] over@.opened_for(c) ==> r.opened_for(c),
            r.target() == over@.target(),
            forall|c: SessionConfig|
                proposed(asked.options(), c) && model.name@ == c.name@ ==> #[trigger] r.runs_as(c),
            r.all_claimed(),
    {
        execution.claimed();
        RunningSession {
            execution: Guarded::new(execution),
            model,
            over,
            asked,
            pass_memory: PassMemory::new(),
        }
    }

    /// **Puts the engine's session back at the end of a call**: `s` is the one that `before`, this
    /// session before the call, had, later and with the gate of the same names. So it is opened for
    /// what it was opened for, runs with the same settings, has the same clients and devices, and
    /// the claim of all that went out holds of it. What the call itself did, the call says.
    fn put_back(
        &mut self,
        s: CheckedExecution<'static, P, L, R, F, T::B, K, WaitingClient>,
        before: Ghost<Self>,
    )
        requires
            old(self).model == before@.model && old(self).over == before@.over && old(self).asked
                == before@.asked,
            before@.whole() && s.execution_state().grew(&before@.execution_state()),
            Gate::opened(&s.gate()) == Gate::opened(&before@.ghost_gate()) && names_of(&s.gate())
                == before@.gate(),
        ensures
            final(self).whole() && final(self).execution_state() == s.execution_state()
                && final(self).ghost_gate() == s.gate(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == before@.opened_for(c),
            final(self).target() == before@.target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == before@.runs_as(c),
            final(self).clients_at() == before@.clients_at() && final(self).gate()
                == before@.gate(),
            forall|c: Closed| #[trigger] final(self).ended_by(c) == before@.ended_by(c),
            final(self).all_claimed(),
    {
        proof {
            s.execution_state().lemma_grew(&before@.execution_state());
            lemma_devices_kept(
                self.over@.handles(),
                before@.execution_state().devices(),
                s.execution_state().devices(),
            );
        }
        s.claimed();
        self.execution.put(s);
    }

    /// **What every client of this session was given is its answer, by every measure of what is an
    /// acceptable result that fits** (`answered_by_any`), and in each run all clients have theirs
    /// on one valuation in common (`all_answered_by_any`): all that the gate let out for it, by the
    /// reference and the weights that the session's own trace names, in every run of which the rows
    /// about devices, host and kernels hold. Nothing is asked and nothing has to be called before,
    /// so it is so of every session that a server holds, after each of its calls, for as long as
    /// the state is there. No runtime effect.
    ///
    /// It does not say whose files these are: that the trace is of the files of a configuration is
    /// `opened_for`'s to say.
    pub fn answers(&self)
        ensures
            self.whole() ==> {
                &&& self.all_claimed() && all_answered_by_any(self.trace())
                &&& forall|q: ReqId| #[trigger]
                    self.given(q).len() > 0 ==> answered_by_any(self.trace(), q, self.given(q))
            },
    {
        if let Some(s) = self.execution.get() {
            s.answers();
            proof {
                assert forall|q: ReqId| #[trigger] self.given(q).len() > 0 implies answered_by_any(
                    self.trace(),
                    q,
                    self.given(q),
                ) by {
                    assert(Gate::given(&self.ghost_gate(), q).len() > 0);
                }
            }
        }
    }

    /// **What the invariant of the engine's session says of it**, for the theorem of a claim, which
    /// cannot ask what stands behind the guard (`CheckedExecution::known_by_invariant`). No server
    /// calls it, and it has no runtime effect.
    pub fn known_by_invariant(&self)
        ensures
            self.known_by_invariant_says(),
    {
        if let Some(s) = self.execution.get() {
            s.known_by_invariant();
        }
        proof {
            reveal(RunningSession::known_by_invariant_says);
        }
    }

    /// **What a client of this session read is its answer so far** (`answered_by_any`), of a client
    /// whose stream another thread has: `l` is the stream's own note of what it read and of what it
    /// had asked (`RequestStream::let_out`). So no thread has to hold the session and a stream
    /// together. Nothing else is asked. No runtime effect.
    pub fn answers_read(&self, l: Tracked<&ReleasedToClient>)
        ensures
    // Of a note of this session, on no condition: the question is this client's own, and it was
    // told what it read.

            self.whole() && (l@.gate(), l@.asks()) == self.gate() ==> {
                &&& self.trace().asked.contains_key(l@.req()) && self.trace().asked[l@.req()]
                    == l@.asked() && client_may_have_read(self.trace(), l@.req(), l@.items())
                &&& l@.items().len() > 0 ==> answered_by_any(self.trace(), l@.req(), l@.items())
            },
    {
        if let Some(s) = self.execution.get() {
            s.answers_read(l);
        }
    }

    /// The one that makes the clients' streams. A stream names its maker, and so does the queue
    /// that asks for it; no call changes who it is.
    pub closed spec fn clients_at(&self) -> Loc {
        self.execution_state().clients_at()
    }

    /// **What the client of stream `x` was told.** What it read is a prefix of what the session was
    /// given for its request, in order, none dropped, repeated or another's, and all of it once it
    /// read its end. That this is the answer to its own question is said of the trace
    /// (`client_tokens_claimed`). Closed, since a root is checked with every fact that its
    /// contracts open; `lemma_client_read_sent_chunks` opens it for a proof.
    pub closed spec fn client_read_sent_chunks(&self, x: RequestStream) -> bool {
        stream_reads_sent_chunks(
            x.stream(),
            self.execution_state().submitted(),
            self.execution_state().history(),
        )
    }

    /// What `client_read_sent_chunks` says, for a proof in another crate.
    pub proof fn lemma_client_read_sent_chunks(&self, x: RequestStream)
        requires
            self.client_read_sent_chunks(x),
        ensures
            stream_reads_sent_chunks(
                x.stream(),
                self.execution_state().submitted(),
                self.execution_state().history(),
            ),
    {
    }

    /// **The client of stream `x` read a prefix of what the session sent for it, if this session
    /// made `x`** (`client_read_sent_chunks`), for a proof that reads it from outside: no runtime
    /// effect, and nothing is asked of a caller.
    ///
    /// With it comes the witness that the world of this session's trace is what the trusted records
    /// of its devices hold (`trace`), which the last sentence of the claim needs beside its words
    /// (`lemma_client_tokens_claimed`). None when the session's state is lost.
    // verus-lint: allow(planted-checks-run): for a checked caller from outside. Our server does not ask it: it has no precondition and no effect when run, so what it says holds of our session without the call
    pub fn claim_for_stream(&self, x: &RequestStream) -> (seen: Option<Tracked<DeviceRecordsSeen>>)
        ensures
            self.stream_read_and_claimed(*x),
            seen is Some == self.whole(),
            seen matches Some(w) ==> DeviceRecordsSeen::says(&w@) == self.trace().world,
    {
        proof {
            reveal(RunningSession::stream_read_and_claimed);
        }
        match self.execution.get() {
            Some(s) => {
                s.serves_stream(x.engine());
                Some(s.claim_for_stream(x.engine()))
            },
            None => None,
        }
    }

    /// **Every token that went out through this session's gate, to any client, is what the
    /// session's own trace tells that client, and the release claim holds of that trace, by every
    /// measure that fits** (`claim_right`). Each call that may change the session says it of the
    /// state that it leaves (`says`), so a server that calls nothing for it has it all the same,
    /// after every call. `claim_for_stream` adds which of those tokens one caller holds in its
    /// hand. Closed, as `client_read_sent_chunks` is; `lemma_all_claimed` opens it.
    pub closed spec fn all_claimed(&self) -> bool {
        claim_right(&self.ghost_gate(), self.execution_state())
    }

    /// The tokens that this session holds of its GPUs' communicators are those GPUs' own
    /// (`ExecutionState::tokens_held`).
    pub closed spec fn tokens_held(&self) -> bool {
        self.execution_state().tokens_held()
    }

    /// The tokens and the end that the gate gave the client of `q` so far.
    pub closed spec fn given(&self, q: ReqId) -> Seq<ItemV> {
        Gate::given(&self.ghost_gate(), q)
    }

    /// What `all_claimed` says, for a proof in another crate.
    pub proof fn lemma_all_claimed(&self)
        requires
            self.all_claimed(),
        ensures
            release_claim(self.trace()) && claimed_by_any(self.trace()) && self.trace().opened
                == Gate::opened(&self.ghost_gate()) && self.tokens_held(),
            world_is(
                self.trace().world,
                Gate::session(&self.ghost_gate()),
                self.execution_state().devices(),
                self.execution_state().host_rows(),
            ),
            forall|q: ReqId| #[trigger]
                self.given(q).len() > 0 ==> self.trace().asked.contains_key(q)
                    && client_may_have_read(self.trace(), q, self.given(q)),
    {
        reveal(claim_right);
    }

    /// The names of this session's gate.
    pub closed spec fn gate(&self) -> (Loc, Loc) {
        names_of(&self.ghost_gate())
    }

    /// **What the clients got rests on the release claim, and what the client of `x` read with it**
    /// (`claim_right`, `read_right`), by this session's own trace. Closed, as
    /// `client_read_sent_chunks` is; `lemma_client_tokens_claimed` opens it for a proof.
    pub closed spec fn client_tokens_claimed(&self, x: RequestStream) -> bool {
        self.all_claimed() && read_right(&x.stream(), &self.ghost_gate(), self.execution_state())
    }

    /// The published files that its gate names: those of its trace.
    pub closed spec fn pins(&self) -> PinnedFiles {
        Gate::opened(&self.ghost_gate()).pins
    }

    /// **What this session did**, on the files that its gate names.
    pub closed spec fn trace(&self) -> SessionTrace {
        self.execution_state().trace(Gate::opened(&self.ghost_gate()).pins)
    }

    /// **The last sentence of the claim, for one client.** The release claim holds of what this
    /// session did, by the served measure of an acceptable result and by every other that fits,
    /// which is of what it was opened from (`gated` says which files); and if `x` gives the tokens
    /// of this session's gate, this client asked what `x` says, and what it read is what the
    /// session's trace tells it, also when it read nothing yet.
    ///
    /// What its world is, by number: what this session's handles and host rows hold (`world_is`).
    /// Who looked: `RunningSession::claim_for_stream` gives the witness that the trusted records of
    /// those handles say the same. Which files: the trace takes them from the gate, the gate from
    /// its seal (`RunningSession::gated`), and the seal has the digests of the files that the
    /// target was opened with (`pins_are`).
    pub proof fn lemma_client_tokens_claimed(&self, x: RequestStream)
        requires
            self.client_tokens_claimed(x),
        ensures
            release_claim(self.trace()) && claimed_by_any(self.trace()) && self.trace().opened
                == Gate::opened(&self.ghost_gate()) && self.tokens_held(),
            // Of the devices that this session was opened on, and of its host rows: what they hold
            // and nothing beside it.
            world_is(
                self.trace().world,
                Gate::session(&self.ghost_gate()),
                self.execution_state().devices(),
                self.execution_state().host_rows(),
            ),
            x.gate() == self.gate() ==> self.trace().asked.contains_key(x.req())
                && self.trace().asked[x.req()] == x.request() && client_may_have_read(
                self.trace(),
                x.req(),
                x.read(),
            ),
    {
        reveal(claim_right);
        x.lemma_stream();
    }

    /// **What the gate was opened from is what the server was opened with, `c`**: the files that
    /// the gate names have the digests of those of `c`, one by one, and the model is that of `c`;
    /// and the devices that the session has are those that were opened for `c`, by its target
    /// `x.0`, with the target's checked files `x.1` and the openers `x.2`, as many as `c` names,
    /// the plan suits those files, and the code of each launch was on its device (`opened_by`).
    /// They were all of the plan's table, and no other (`table_opened`).
    /// **All that the gate names was read from what `c` gave, each contract that needs one has its
    /// line on the target's own list, and the decode rule is the one that this session runs**
    /// (`read_from`). That handle `i` is the GPU of the ordinal `c.devices[i]` is the target's word
    /// (`ServedTarget::openers`), and is not said here. With `lemma_client_tokens_claimed` the
    /// trace is of the same: `trace().opened` is what the gate was opened from.
    pub proof fn lemma_opened_from(&self, c: OpenConfig) -> (x: (
        T,
        T::Files,
        Seq<AtDevice<T::Opener>>,
        Seq<T::B>,
    ))
        requires
            self.opened_for(c),
        ensures
            self.whole(),
            pins_are(
                Gate::opened(&self.ghost_gate()).pins,
                self.execution_state().startup().served().model(),
                c,
            ),
            same_model(c.model, self.execution_state().startup().served().model()),
            // All that the gate names, not its digests alone.
            read_from::<L, R, F>(
                Gate::opened(&self.ghost_gate()),
                c,
                (
                    self.execution_state().startup().spec_rule_index(),
                    self.execution_state().startup().step_rule(),
                ),
            ),
            x.0 == self.target() && x.1 == self.checked_files() && opened_by::<T>(
                x.0,
                x.1,
                x.2,
                x.3,
                self.execution_state().startup().served().raw(),
                c,
            ) && same_devices(x.3, self.execution_state().devices()),
            table_opened(self.execution_state().startup().served().d(), x.3),
    {
        let o = self.over@;
        let y = o.lemma_suits(c);
        o.lemma_table_opened(c);
        o.lemma_pins(c);
        (o.target(), y.0, y.1, o.handles())
    }

    /// **Each unit of the plan that `opened_by` names has its contract in that plan**, of a session
    /// opened for `c`: what a statement about the units of a served plan asks before it can name a
    /// unit's contract.
    pub proof fn lemma_plan_has_contracts(&self, c: OpenConfig)
        requires
            self.opened_for(c),
        ensures
            self.execution_state().startup().served().raw().den()
                == self.execution_state().startup().served().d(),
            plans_have_contracts(self.execution_state().startup().served().d()),
    {
        self.over@.lemma_plan_has_contracts(c);
    }

    /// **The tables of that plan are read by the server's own lists** (`library_facts`), and what
    /// the gate says of operators and number formats is what those lists make of them: what a
    /// statement about a unit's numbers asks of the plan.
    pub proof fn lemma_plan_by_library(&self, c: OpenConfig)
        requires
            self.opened_for(c),
        ensures
            library_facts::<L>(self.execution_state().startup().served().raw()),
            env_matches(
                L::env(self.execution_state().startup().served().raw()),
                Gate::opened(&self.ghost_gate()).sem,
            ),
    {
        self.over@.lemma_plan_by_library(c);
    }

    /// The clients' end of this session's queue. `None`: the session's state is lost.
    pub fn intake(&self) -> (r: Option<Intake>)
        ensures
            self.intake_says(r),
    {
        proof {
            reveal(RunningSession::intake_says);
        }
        match self.execution.get() {
            Some(s) => {
                let front = s.intake();
                proof {
                    self.execution_state().lemma_served_by(front);
                }
                Some(Intake::of(front))
            },
            None => None,
        }
    }

    /// What a client may know of the model. `None`: the session's state is lost.
    pub fn model_info(&self) -> (r: Option<ModelInfo>)
        ensures
            self.model_info_says(r),
    {
        proof {
            reveal(RunningSession::model_info_says);
            reveal(rules_are);
        }
        match self.execution.get() {
            Some(s) => Some(
                ModelInfo {
                    name: slice_to_vec(self.model.name.as_slice()),
                    rules: rules_again(self.model.rules.as_slice()),
                    max_request_tokens: s.max_request_tokens(),
                    width: s.rule_width(),
                },
            ),
            None => None,
        }
    }

    /// **Lets in what waits in the queue**, as far as there is room, and answers it. A session that
    /// stopped lets nobody in.
    pub fn admit_waiting(&mut self) -> (r: AdmittedWire)
        ensures
            final(self).admit_waiting_says(old(self), r),
    {
        proof {
            reveal(RunningSession::admit_waiting_says);
            reveal(ExecutionState::admit_waiting_right);
        }
        let Some(s) = self.execution.take() else {
            return AdmittedWire { requests: Vec::new(), wake: Vec::new() };
        };
        let (s, r) = s.admit_waiting();
        let ghost e = r;
        self.put_back(s, Ghost(*old(self)));
        let w = let_in_out(r);
        assert(let_in_as(w, e));
        w
    }

    /// **Waits until invocation `invocation` is over**, whatever ended before it, and takes in all
    /// up to it. It waits however long that takes: a step that never ends is not noticed here. A
    /// record that is over already costs no wait, and one that was never sent is refused.
    pub fn wait_for(&mut self, invocation: InvocationIdWire) -> (r: Result<(), CallErrWire>)
        ensures
            final(self).wait_says(old(self), invocation, r),
    {
        proof {
            reveal(RunningSession::wait_says);
        }
        let Some(s) = self.execution.take() else {
            return Err(CallErrWire::Stopped(FaultWire::Panicked));
        };
        let ghost s0 = s.execution_state();
        let (s, r) = s.wait_for(execution(invocation));
        proof {
            reveal(ExecutionState::collect_records_ensures);
            s.execution_state().lemma_clients_kept(&s0);
        }
        let ghost e = r;
        self.put_back(s, Ghost(*old(self)));
        let w = match r {
            Ok(x) => Ok(x),
            Err(e) => Err(err_out(e)),
        };
        assert(done_result_as(w, e));
        w
    }

    /// **Whether invocation `invocation` is over**, without a wait: as [`Self::wait_for`], but
    /// `Ok(false)` says that it is not over yet.
    pub fn try_wait_for(&mut self, invocation: InvocationIdWire) -> (r: Result<bool, CallErrWire>)
        ensures
            final(self).try_wait_says(old(self), invocation, r),
    {
        proof {
            reveal(RunningSession::try_wait_says);
        }
        let Some(s) = self.execution.take() else {
            return Err(CallErrWire::Stopped(FaultWire::Panicked));
        };
        let ghost s0 = s.execution_state();
        let (s, r) = s.try_wait_for(execution(invocation));
        proof {
            reveal(ExecutionState::collect_records_ensures);
            s.execution_state().lemma_clients_kept(&s0);
        }
        let ghost e = r;
        self.put_back(s, Ghost(*old(self)));
        let w = match r {
            Ok(over) => Ok(over),
            Err(e) => Err(err_out(e)),
        };
        assert(over_result_as(w, e));
        w
    }

    /// Lets a step go.
    pub fn drop_step(&mut self, n: StepIdWire) -> (r: Result<(), CallErrWire>)
        ensures
            final(self).drop_step_says(old(self), n, r),
    {
        proof {
            reveal(RunningSession::drop_step_says);
        }
        let Some(s) = self.execution.take() else {
            return Err(CallErrWire::Stopped(FaultWire::Panicked));
        };
        let ghost s0 = s.execution_state();
        let (s, r) = s.drop_step(step(n));
        proof {
            s.execution_state().lemma_clients_kept(&s0);
        }
        let ghost e = r;
        self.put_back(s, Ghost(*old(self)));
        let w = match r {
            Ok(x) => Ok(x),
            Err(e) => Err(err_out(e)),
        };
        assert(done_result_as(w, e));
        w
    }

    /// What linking a step needs of the step schema. `None`: the session has stopped.
    pub fn shape(&self) -> (r: Option<StepSchemaWire>)
        ensures
            self.shape_says(r),
    {
        proof {
            reveal(RunningSession::shape_says);
        }
        match self.execution.get() {
            Some(s) => {
                let g = s.shape();
                let ghost e = g;
                let w = match g {
                    Some(x) => Some(shape_out(x)),
                    None => None,
                };
                assert(optional_shape_as(w, e));
                w
            },
            None => None,
        }
    }

    /// The links of the step rule. `None`: the state was lost.
    pub(crate) fn step_links(&self) -> (l: Option<&Links>)
        ensures
            l matches Some(l) ==> l@ == R::links(
                self.execution_state().startup().step_rule().words(),
            ),
    {
        match self.execution.get() {
            Some(s) => Some(s.links()),
            None => None,
        }
    }

    /// **How many of the proposed tokens a batched request may take**
    /// (`CheckedExecution::fitting`). 0 once the session is gone.
    pub fn fitting(&self, proposed_tokens: &[u32]) -> (r: usize)
        ensures
            self.fitting_says(proposed_tokens@, r),
    {
        proof {
            reveal(RunningSession::fitting_says);
        }
        match self.execution.get() {
            Some(s) => s.fitting(proposed_tokens),
            None => 0,
        }
    }

    /// The request goes on, and its client is there. `false` says nothing: a client may leave at
    /// any time.
    pub fn is_live(&self, q: ReqIdWire) -> (r: bool)
        ensures
            self.is_live_says(q, r),
    {
        proof {
            reveal(RunningSession::is_live_says);
        }
        match self.execution.get() {
            Some(s) => s.is_live(req(q)),
            None => false,
        }
    }

    /// The request's client has room for one more output than those in flight.
    pub fn can_reserve(&self, q: ReqIdWire) -> (r: bool)
        ensures
            self.can_reserve_says(q, r),
    {
        proof {
            reveal(RunningSession::can_reserve_says);
        }
        match self.execution.get() {
            Some(s) => s.can_reserve(req(q)),
            None => false,
        }
    }

    /// How often a client was using its list of tokens when the session tried to reach it. This is
    /// a statistic; nothing is promised of it.
    pub fn lists_busy(&self) -> (n: u64) {
        match self.execution.get() {
            Some(s) => s.lists_busy(),
            None => 0,
        }
    }

    /// For each plan whose blocks need facts that no law gives: the plan's place, and how many such
    /// facts. Each record of the plan pays for them. This is a statistic; nothing is promised of
    /// it.
    pub fn facts_asked(&self) -> (n: Vec<(usize, usize)>) {
        match self.execution.get() {
            Some(s) => s.facts_asked(),
            None => Vec::new(),
        }
    }

    /// For each plan the places of its two lists of rows, by which a scheduler deals out a step.
    /// Nothing is promised of it and nothing rests on it, since the session counts each step again
    /// before a launch and refuses one with more entries.
    pub fn row_lists(&self) -> (r: Result<Vec<Option<RowListsWire>>, &'static str>) {
        match self.execution.get() {
            Some(s) => match s.row_lists() {
                Ok(all) => Ok(each(all.as_slice(), row_lists_out)),
                Err(why) => Err(why),
            },
            None => Err("the session has stopped"),
        }
    }

    /// The request that a step belongs to.
    pub fn request_of(&self, n: StepIdWire) -> (r: Option<ReqIdWire>)
        ensures
            self.request_of_says(n, r),
    {
        proof {
            reveal(RunningSession::request_of_says);
        }
        match self.execution.get() {
            Some(s) => match s.request_of(step(n)) {
                Some(x) => Some(req_out(x)),
                None => None,
            },
            None => None,
        }
    }

    /// How many tokens the input of the request that `root` names has.
    pub fn input_token_count(&self, root: StepIdWire) -> (r: Option<u64>)
        ensures
            self.input_rows_says(root, r),
    {
        proof {
            reveal(RunningSession::input_rows_says);
        }
        match self.execution.get() {
            Some(s) => s.input_token_count(step(root)),
            None => None,
        }
    }

    /// The most steps that the request that `root` names can have, its input counted.
    pub fn max_places(&self, root: StepIdWire) -> (r: Option<u64>)
        ensures
            self.max_places_says(root, r),
    {
        proof {
            reveal(RunningSession::max_places_says);
        }
        match self.execution.get() {
            Some(s) => s.max_tokens_of_request(step(root)),
            None => None,
        }
    }

    /// **Ends a request** for a reason of the server's, and gives the number of the client that
    /// sleeps on its stream.
    pub fn end_request(&mut self, q: ReqIdWire, why: ServerEndReason) -> (r: Option<WaitingClient>)
        ensures
            final(self).end_request_says(old(self), q, why, r),
    {
        proof {
            reveal(RunningSession::end_request_says);
            reveal(ExecutionState::end_request_right);
            reveal(released_only_to);
        }
        let s = self.execution.take()?;
        let (s, wake) = s.end_request(req(q), leave(why));
        self.put_back(s, Ghost(*old(self)));
        wake
    }

    /// Why the session cannot go on. `None`: it can.
    pub fn broken(&self) -> (r: Option<FaultWire>)
        ensures
            self.broken_says(r),
    {
        proof {
            reveal(RunningSession::broken_says);
        }
        match self.execution.get() {
            Some(s) => {
                let why = s.broken();
                let ghost e = why;
                let w = match why {
                    Some(x) => Some(fault_out(x)),
                    None => None,
                };
                assert(optional_fault_as(w, e));
                w
            },
            None => Some(FaultWire::Panicked),
        }
    }

    /// **Stops the session for good**, because the server cannot go on with it: at the shutdown
    /// every open request ends with a fault. It keeps an earlier reason.
    pub fn give_up(&mut self)
        ensures
            final(self).give_up_says(old(self)),
    {
        proof {
            reveal(RunningSession::give_up_says);
        }
        if let Some(s) = self.execution.take() {
            let ghost s0 = s.execution_state();
            let s = s.give_up();
            proof {
                s.execution_state().lemma_clients_kept(&s0);
            }
            self.put_back(s, Ghost(*old(self)));
        }
    }

    /// **Ends every open stream**, and answers what waits and what is asked later with a refusal.
    /// Gives the numbers of the clients to wake. After a fault the streams end with that, whatever
    /// `why` says.
    pub fn shutdown(&mut self, why: ServerEndReason) -> (r: Vec<WaitingClient>)
        ensures
            final(self).shutdown_says(old(self), why, r),
    {
        proof {
            reveal(RunningSession::shutdown_says);
            reveal(ExecutionState::shutdown_right);
            reveal(released_extends);
        }
        let Some(s) = self.execution.take() else {
            return Vec::new();
        };
        let (s, wake) = s.shutdown(leave(why));
        self.put_back(s, Ghost(*old(self)));
        wake
    }

    /// **Takes the devices down.** `Ok` is the teardown's own value, which only a finished one
    /// makes. `Err`: they did not come to rest, or the state was lost before.
    pub fn close(self) -> (r: Result<Closed, FaultWire>)
        ensures
            self.close_says(r),
    {
        proof {
            reveal(RunningSession::close_says);
        }
        match self.execution.end() {
            Some(s) => {
                let (r, last) = s.close();
                assert(self.execution_state().close_right(last@, r));
                proof {
                    reveal(ExecutionState::close_right);
                }
                let ghost e = r;
                let w = match r {
                    Ok(c) => Ok(c),
                    Err(why) => Err(fault_out(why)),
                };
                assert(close_result_as(w, e));
                w
            },
            None => Err(FaultWire::Panicked),
        }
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

/// The rules once more, for a caller to keep.
fn rules_again(rules: &[RuleInfo]) -> (out: Vec<RuleInfo>)
    ensures
        out@.len() == rules@.len() && forall|k: int|
            0 <= k < rules@.len() ==> (#[trigger] out@[k]).id@ == rules@[k].id@ && out@[k].words@
                == rules@[k].words@,
{
    let mut out: Vec<RuleInfo> = Vec::new();
    let mut i: usize = 0;
    while let Some(r) = rules.get(i)
        invariant
            i <= rules@.len() && out@.len() == i,
            forall|k: int|
                0 <= k < i ==> (#[trigger] out@[k]).id@ == rules@[k].id@ && out@[k].words@
                    == rules@[k].words@,
        ensures
            i == rules@.len(),
        decreases rules@.len() - i,
    {
        out.push(
            RuleInfo { id: r.id.as_str().to_owned(), words: slice_to_vec(r.words.as_slice()) },
        );
        assert(rules.len() == rules@.len());
        i += 1;
    }
    out
}

} // verus!
