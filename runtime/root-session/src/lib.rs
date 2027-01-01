//! **The session of a served root**: a language model, one token a row, as plain Rust may call it.
//! Closed types over coral-runtime-serving's generic session, written and proved once for every
//! root, whatever the card. What differs from root to root is one type, `P`, the root's picks
//! ([`coral_runtime_serving::RootPicks`]): a root names each type of its own by filling it in.
//!
//! Every call passes to coral-runtime-serving, which says what it does, and ensures the same of the
//! session that it wraps, under the same one name (`<call>_says`).
//!
//! `RootPicks` is the one name of another crate that a public item shows. It is a bound: a caller
//! that depends on a root alone can neither name it nor read what a root picked, and it cannot make
//! a value of the picks, which only the root's own `open` does.
#![forbid(unsafe_code)]
use coral_runtime_executor::{
    PendingAdmission, RequestQueue, PrefixReuse, Executor, CopiesInFlight, TransferCounts,
    PrefixLookup, ItemStream, BatchExecutor, FollowingSubmission,
};
use coral_plan_schema::open::{OpenConfig, OpenRefusedWire, OpenedWith, SessionConfig};
use coral_runtime_serving::{
    Closed, NotStarted, LibraryOf, RootPicks, RunningSession, ServedActiveRequests,
    DeviceRecordsSeen,
};
use coral_runtime_requests::{
    BatchIndex, StoreIdWire, AuxiliaryInputKind, AdmittedWire, CallErrWire, InvocationIdWire,
    FaultWire, ModelInfo, BatchRefusedWire, PageEndWire, PassWire, BatchedRequestResultWire,
    ReqIdWire, RequestSlot, RequestWire, RowListsWire, ServerEndReason, StatesKept, StepIdWire,
    StepSchemaWire, StreamItemWire, SubmitErrorWire, WaitingClient,
};
use std::sync::Arc;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_serving::opened::{digests_match_pins, matches_config},
    coral_runtime_serving::{
        reads_as, request_of, item_of_wire, ItemV, ReqId, ReqInput, ServingSession, StreamItem,
        TensorCodec, WordKindData,
    },
    coral_runtime_executor::{Controller, Engine, Runtime},
    vstd::resource::Loc,
};

verus! {

/// coral-runtime-serving's open session with the picks `P`.
type InnerServingSession<P> = coral_runtime_serving::ServingSession<
    LibraryOf<P>,
    <P as RootPicks>::Rule,
    <P as RootPicks>::Format,
    <P as RootPicks>::Target,
    <P as RootPicks>::Kernel,
>;

/// Its running session with them.
type InnerRunningSession<P> = RunningSession<
    LibraryOf<P>,
    <P as RootPicks>::Rule,
    <P as RootPicks>::Format,
    <P as RootPicks>::Target,
    <P as RootPicks>::Kernel,
    <P as RootPicks>::Cache,
>;

/// **A share of the memory that holds the checkpoint's files.** The session drops its own once the
/// weights are loaded; then whoever has this gives the memory back.
pub struct CheckpointMemory {
    files: Vec<Arc<Vec<u8>>>,
}

impl CheckpointMemory {
    /// Gives back the last file that is left. `false`: none is.
    pub fn give_back_one(&mut self) -> (r: bool) {
        self.files.pop().is_some()
    }
}

/// **An open target.** One thread has it.
pub struct LmSession<P: RootPicks> {
    inner: InnerServingSession<P>,
}

impl<P: RootPicks> LmSession<P> {
    /// Opens for `c` the target that `picks` holds. A root's own `open` is this call, on the pins
    /// that it picks: nobody else has a value of its picks.
    pub fn open(picks: P, c: OpenConfig) -> (r: Result<LmSession<P>, LmNotOpened>)
        ensures
            r matches Ok(s) ==> s.whole() && s.opened_for(c) && s.target() == picks.target(),
    {
        match picks.open(c) {
            Ok(inner) => Ok(LmSession { inner }),
            Err(n) => {
                let (why, closed) = n.into_parts();
                Err(LmNotOpened { why: Box::new(why), closed })
            },
        }
    }

    /// **The session of coral-runtime-serving that this one is.** What a call here promises beside
    /// its own clauses is said of it, by one name a call.
    pub closed spec fn session(&self) -> InnerServingSession<P> {
        self.inner
    }

    /// What this session says of itself, that one says.
    pub proof fn lemma_session(&self)
        ensures
            self.whole() == self.session().whole() && self.target() == self.session().target(),
            forall|c: OpenConfig| #[trigger] self.opened_for(c) == self.session().opened_for(c),
            forall|c: LmClosed| #[trigger] self.closed_by(c) == self.session().closed_by(c.end()),
            forall|c: LmClosed| #[trigger] self.ended_by(c) == self.session().ended_by(c.end()),
    {
    }

    /// The session can go on.
    pub closed spec fn whole(&self) -> bool {
        self.inner.whole()
    }

    /// It was opened for `c`.
    pub closed spec fn opened_for(&self, c: OpenConfig) -> bool {
        self.inner.opened_for(c)
    }

    /// `c` is the close of its own devices.
    pub closed spec fn closed_by(&self, c: LmClosed) -> bool {
        self.inner.closed_by(c.inner)
    }

    /// `c` is the close of its own devices, whatever was done with them since they were open.
    pub closed spec fn ended_by(&self, c: LmClosed) -> bool {
        self.inner.ended_by(c.inner)
    }

    /// The target it opened, with its pins.
    pub closed spec fn target(&self) -> P::Target {
        self.inner.target()
    }

    /// `coral_runtime_serving::ServingSession::opened_with`.
    pub fn opened_with(&mut self) -> (w: Option<OpenedWith>)
        ensures
            final(self).whole() == old(self).whole() && w is Some == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            w is Some ==> final(self).target() == old(self).target(),
            w matches Some(w) ==> digests_match_pins(
                old(self).target(),
                w.devices@.len(),
                w.files@,
            ),
            w matches Some(w) ==> forall|c: OpenConfig| #[trigger]
                old(self).opened_for(c) ==> matches_config(w, c),
            final(self).session().opened_with_says(&old(self).session(), w),
    {
        proof {
            reveal(ServingSession::opened_with_says);
        }
        self.inner.opened_with()
    }

    /// `coral_runtime_serving::ServingSession::checkpoint_memory`.
    pub fn checkpoint_memory(&self) -> (r: CheckpointMemory) {
        CheckpointMemory { files: self.inner.checkpoint_memory() }
    }

    /// `coral_runtime_serving::ServingSession::broken`.
    pub fn broken(&self) -> (f: Option<FaultWire>)
        ensures
            f is None == self.whole(),
            self.session().broken_says(f),
    {
        proof {
            reveal(ServingSession::broken_says);
        }
        self.inner.broken()
    }

    /// `coral_runtime_serving::ServingSession::running`: the hand-over to the serving loop's
    /// thread. A row of a request's input is of the kind that the root picks. A session on more
    /// than one GPU has at most as many submissions in flight as its root's `SEVERAL_DEPTH` says,
    /// and takes no token on the GPU while `SEVERAL_FEED` says no.
    #[allow(clippy::result_large_err, reason = "a refusal is built once, when the session starts, and ends it")]
    pub fn running(self, c: SessionConfig) -> (r: Result<LmRunningSession<P>, LmNotStarted>)
        ensures
            r matches Ok(s) ==> self.whole() && s.whole() && s.runs_as(c) && s.rows_are(
                P::row_format(),
            ) && s.all_claimed(),
            r matches Ok(s) ==> P::row_format() == TensorCodec::Int(WordKindData::U32)
                ==> s.rows_are_tokens(),
            r matches Ok(s) ==> s.on_several() ==> c.max_submissions_in_flight <= P::several().depth
                && (s.feeds() ==> P::several().feed),
            r matches Ok(s) ==> forall|given: OpenConfig| #[trigger]
                self.opened_for(given) ==> s.opened_for(given),
            r matches Ok(s) ==> s.target() == self.target(),
            r matches Err(n) ==> n.closed() matches Ok(k) ==> self.whole() && self.ended_by(k),
            r matches Err(n) ==> (n.closed() matches Err(FaultWire::Panicked) <==> !self.whole()),
            self.session().running_says(c, P::row_format(), P::several(), started(r)),
    {
        proof {
            reveal(ServingSession::running_says);
        }
        let cache = P::cache(&c);
        match self.inner.running(c, P::row_codec(), cache, P::several_rule()) {
            Ok(inner) => Ok(LmRunningSession { inner }),
            Err(NotStarted { why, closed: Ok(inner) }) => Err(
                LmNotStarted { why, closed: Ok(LmClosed { inner }) },
            ),
            Err(NotStarted { why, closed: Err(f) }) => Err(LmNotStarted { why, closed: Err(f) }),
        }
    }

    /// `coral_runtime_serving::ServingSession::close`. What comes back is made from that close's
    /// own value alone.
    pub fn close(self) -> (r: Result<LmClosed, FaultWire>)
        ensures
            r matches Ok(c) ==> self.whole() && self.closed_by(c),
            r matches Err(FaultWire::Panicked) <==> !self.whole(),
            self.whole() ==> (r matches Err(f) ==> f is Device),
            self.session().close_says(ended(r)),
    {
        proof {
            reveal(ServingSession::close_says);
        }
        match self.inner.close() {
            Ok(inner) => Ok(LmClosed { inner }),
            Err(f) => Err(f),
        }
    }
}

/// **Every device was waited for, and its memory freed.** Only [`LmSession::close`] and
/// [`LmRunningSession::close`] give one.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "that it exists is what it says"))]
pub struct LmClosed {
    inner: Closed,
}

/// **Why the target did not open, and whether every GPU that was open came to rest.** Only the
/// root's `open` gives one, from what `coral_runtime_serving::TargetNotOpened` says.
pub struct LmNotOpened {
    /// What was refused.
    why: Box<OpenRefusedWire>,
    /// `Ok`: no GPU was open, or each that was has been closed and came to rest.
    closed: Result<(), FaultWire>,
}

impl LmNotOpened {
    /// Whether every GPU that was open came to rest.
    pub closed spec fn closed(&self) -> Result<(), FaultWire> {
        self.closed
    }

    /// What was refused, and what became of the GPUs.
    pub fn into_parts(self) -> (r: (OpenRefusedWire, Result<(), FaultWire>))
        ensures
            r.1 == self.closed(),
    {
        (*self.why, self.closed)
    }
}

/// **Why no session started, and how the close of the devices ended.** Only [`LmSession::running`]
/// gives one.
pub struct LmNotStarted {
    /// What was refused.
    why: OpenRefusedWire,
    /// The close: its own value, or the fault that it had.
    closed: Result<LmClosed, FaultWire>,
}

/// What `r` says of a start, as coral-runtime-serving says it.
// verus-lint: allow(no-new-open-spec): one match; a reader of `running` outside this crate has to open it
pub open spec fn started<P: RootPicks>(r: Result<LmRunningSession<P>, LmNotStarted>) -> Result<
    InnerRunningSession<P>,
    NotStarted,
> {
    match r {
        Ok(s) => Ok(s.session()),
        Err(n) => Err(NotStarted { why: n.why(), closed: ended(n.closed()) }),
    }
}

/// What `r` says of a close, as coral-runtime-serving says it: the same end of the devices, or the
/// same fault.
// verus-lint: allow(no-new-open-spec): one match; a reader of `close` outside this crate has to open it
pub open spec fn ended(r: Result<LmClosed, FaultWire>) -> Result<Closed, FaultWire> {
    match r {
        Ok(c) => Ok(c.end()),
        Err(f) => Err(f),
    }
}

impl LmClosed {
    /// The close of coral-runtime-serving that this one is.
    pub closed spec fn end(&self) -> Closed {
        self.inner
    }
}

impl LmNotStarted {
    /// What was refused.
    pub closed spec fn why(&self) -> OpenRefusedWire {
        self.why
    }

    /// How the close of the devices ended.
    pub closed spec fn closed(&self) -> Result<LmClosed, FaultWire> {
        self.closed
    }

    /// What was refused, and the close.
    pub fn into_parts(self) -> (r: (OpenRefusedWire, Result<LmClosed, FaultWire>))
        ensures
            r.0 == self.why() && r.1 == self.closed(),
    {
        (self.why, self.closed)
    }
}

/// **A running session**, for the serving loop's thread. [`LmSession::running`] alone gives one.
pub struct LmRunningSession<P: RootPicks> {
    inner: InnerRunningSession<P>,
}

impl<P: RootPicks> LmRunningSession<P> {
    /// **The running session of coral-runtime-serving that this one is.** Each call here ensures of
    /// it all that coral-runtime-serving's own call does, under one name (`<call>_says`, in
    /// coral-runtime-serving's `says.rs`): that the answer is the engine's own of this very step,
    /// what the clients were given, and that a refusal changed nothing.
    pub closed spec fn session(&self) -> InnerRunningSession<P> {
        self.inner
    }

    /// **What this session says of itself, that one says**: with it a reader puts the promises of
    /// the two together.
    pub proof fn lemma_session(&self)
        ensures
            self.whole() == self.session().whole() && self.clients_at()
                == self.session().clients_at() && self.gate() == self.session().gate(),
            self.all_claimed() == self.session().all_claimed(),
            self.rows_are_tokens() == (self.session().execution_state().settings().codec
                == TensorCodec::Int(WordKindData::U32)),
            forall|c: TensorCodec| #[trigger]
                self.rows_are(c) == (self.session().execution_state().settings().codec == c),
            self.on_several() == self.session().on_several() && self.feeds()
                == self.session().feeds(),
            self.target() == self.session().target(),
            forall|c: OpenConfig| #[trigger] self.opened_for(c) == self.session().opened_for(c),
            forall|c: SessionConfig| #[trigger] self.runs_as(c) == self.session().runs_as(c),
            forall|c: LmClosed| #[trigger] self.ended_by(c) == self.session().ended_by(c.end()),
            forall|x: LmStream| #[trigger]
                self.client_read_sent_chunks(x) == self.session().client_read_sent_chunks(
                    x.stream(),
                ),
            forall|x: LmStream| #[trigger]
                self.client_tokens_claimed(x) == self.session().client_tokens_claimed(x.stream()),
    {
    }

    /// The target that it was opened on, with its pins.
    pub closed spec fn target(&self) -> P::Target {
        self.inner.target()
    }

    /// Its target was opened for `c`.
    pub closed spec fn opened_for(&self, c: OpenConfig) -> bool {
        self.inner.opened_for(c)
    }

    /// `c` is the close of its devices, each once and in order.
    pub closed spec fn ended_by(&self, c: LmClosed) -> bool {
        self.inner.ended_by(c.inner)
    }

    /// It runs with the settings `c` (`coral_runtime_serving::RunningSession::runs_as`).
    #[verifier::prophetic]
    pub closed spec fn runs_as(&self, c: SessionConfig) -> bool {
        self.inner.runs_as(c)
    }

    /// Its deployment has more than one GPU.
    pub closed spec fn on_several(&self) -> bool {
        self.inner.on_several()
    }

    /// Its step rule lets a step take its token on the GPU.
    pub closed spec fn feeds(&self) -> bool {
        self.inner.feeds()
    }

    /// One row of a request's input is a number of format `c`: the root's pick.
    pub closed spec fn rows_are(&self, c: TensorCodec) -> bool {
        self.inner.execution_state().settings().codec == c
    }

    /// One row of a request's input is one 32-bit token ID, without a sign.
    pub closed spec fn rows_are_tokens(&self) -> bool {
        self.inner.execution_state().settings().codec == TensorCodec::Int(WordKindData::U32)
    }

    /// The one that makes the clients' streams
    /// (`coral_runtime_serving::RunningSession::clients_at`).
    pub closed spec fn clients_at(&self) -> Loc {
        self.inner.clients_at()
    }

    /// The client of `x` read a prefix of what the session sent for it
    /// (`coral_runtime_serving::RunningSession::client_read_sent_chunks`).
    pub closed spec fn client_read_sent_chunks(&self, x: LmStream) -> bool {
        self.inner.client_read_sent_chunks(x.inner)
    }

    /// The names of the session's one gate (`coral_runtime_serving::RunningSession::gate`).
    pub closed spec fn gate(&self) -> (Loc, Loc) {
        self.inner.gate()
    }

    /// **Every token that went out through this session's gate, to any client, is what the
    /// session's own trace tells that client, and the release claim holds of that trace**
    /// (`coral_runtime_serving::RunningSession::all_claimed`). Each call that may change the
    /// session says it of the state that it leaves.
    pub closed spec fn all_claimed(&self) -> bool {
        self.inner.all_claimed()
    }

    /// What the clients got rests on the release claim, and what the client of `x` read with it
    /// (`coral_runtime_serving::RunningSession::client_tokens_claimed`).
    pub closed spec fn client_tokens_claimed(&self, x: LmStream) -> bool {
        self.inner.client_tokens_claimed(x.inner)
    }

    /// `coral_runtime_serving::RunningSession::known_by_invariant`: for the theorem of a claim. No
    /// server calls it, and it has no runtime effect.
    pub fn known_by_invariant(&self)
        ensures
            self.session().known_by_invariant_says(),
    {
        self.inner.known_by_invariant()
    }

    /// `coral_runtime_serving::RunningSession::answers`: no runtime effect.
    pub fn answers(&self)
        ensures
            self.session().answers_says(),
    {
        self.inner.answers();
        proof {
            reveal(RunningSession::answers_says);
        }
    }

    /// `coral_runtime_serving::RunningSession::claim_for_stream`: no runtime effect. With it comes
    /// the witness that somebody looked at the trusted records of this session's devices, at this
    /// call.
    #[allow(clippy::manual_map, reason = "Verus reads a plain match; Option::map takes a closure it does not specify")]
    pub fn claim_for_stream(&self, x: &LmStream) -> (seen: Option<LmSeen>)
        ensures
            self.whole() && x.session() == self.clients_at() ==> self.client_read_sent_chunks(*x),
            self.whole() ==> self.client_tokens_claimed(*x),
            self.session().stream_read_and_claimed(x.stream()),
            seen is Some == self.whole(),
            seen matches Some(w) ==> w.of(self),
    {
        proof {
            reveal(RunningSession::stream_read_and_claimed);
        }
        match self.inner.claim_for_stream(&x.inner) {
            Some(inner) => Some(LmSeen { inner }),
            None => None,
        }
    }
}

impl<P: RootPicks> Executor for LmRunningSession<P> {
    type Client = LmIntake;

    type Closed = LmClosed;

    /// The session can go on.
    closed spec fn whole(&self) -> bool {
        self.inner.whole()
    }

    /// `c` is the close of its devices, each once and in order.
    closed spec fn closed_by(&self, c: LmClosed) -> bool {
        self.ended_by(c)
    }

    /// `coral_runtime_serving::RunningSession::intake`: the clients' end of the queue. `None`: the
    /// session's state is lost.
    #[allow(clippy::manual_map, reason = "Verus reads a plain match; Option::map takes a closure it does not specify")]
    fn intake(&self) -> (r: Option<LmIntake>)
        ensures
            r is Some == self.whole(),
            r matches Some(f) ==> f.session() == self.clients_at() && f.gate() == self.gate(),
            self.session().intake_says(
                match r {
                    Some(f) => Some(f.queue()),
                    None => None,
                },
            ),
    {
        proof {
            reveal(RunningSession::intake_says);
        }
        match self.inner.intake() {
            Some(inner) => Some(LmIntake { inner }),
            None => None,
        }
    }

    /// `coral_runtime_serving::RunningSession::model_info`.
    fn model_info(&self) -> (r: Option<ModelInfo>)
        ensures
            r is Some == self.whole(),
            r matches Some(m) ==> forall|c: SessionConfig| #[trigger]
                self.runs_as(c) ==> m.name@ == c.name@,
            self.session().model_info_says(r),
    {
        proof {
            reveal(RunningSession::model_info_says);
        }
        self.inner.model_info()
    }

    /// `coral_runtime_serving::RunningSession::give_up`.
    fn give_up(&mut self)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().give_up_says(&old(self).session()),
    {
        proof {
            reveal(RunningSession::give_up_says);
        }
        self.inner.give_up()
    }

    /// `coral_runtime_serving::RunningSession::shutdown`.
    fn shutdown(&mut self, why: ServerEndReason) -> (r: Vec<WaitingClient>)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> forall|c: LmClosed| #[trigger]
                final(self).ended_by(c) == old(self).ended_by(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().shutdown_says(&old(self).session(), why, r),
    {
        proof {
            reveal(RunningSession::shutdown_says);
        }
        self.inner.shutdown(why)
    }

    /// `coral_runtime_serving::RunningSession::close`. What comes back is made from that close's
    /// own value alone.
    fn close(self) -> (r: Result<LmClosed, FaultWire>)
        ensures
            r matches Ok(c) ==> self.whole() && self.ended_by(c),
            r matches Err(FaultWire::Panicked) <==> !self.whole(),
            self.session().close_says(ended(r)),
    {
        proof {
            reveal(RunningSession::close_says);
        }
        match self.inner.close() {
            Ok(inner) => Ok(LmClosed { inner }),
            Err(f) => Err(f),
        }
    }

    /// `coral_runtime_serving::RunningSession::admit_waiting`.
    fn admit_waiting(&mut self) -> (r: AdmittedWire)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().admit_waiting_says(&old(self).session(), r),
    {
        proof {
            reveal(RunningSession::admit_waiting_says);
        }
        self.inner.admit_waiting()
    }

    /// `coral_runtime_serving::RunningSession::request_of`.
    fn request_of(&self, n: StepIdWire) -> (r: Option<ReqIdWire>)
        ensures
            !self.whole() ==> r is None,
            self.session().request_of_says(n, r),
    {
        proof {
            reveal(RunningSession::request_of_says);
        }
        self.inner.request_of(n)
    }

    /// `coral_runtime_serving::RunningSession::is_live`.
    fn is_live(&self, q: ReqIdWire) -> (r: bool)
        ensures
            !self.whole() ==> !r,
            self.session().is_live_says(q, r),
    {
        proof {
            reveal(RunningSession::is_live_says);
        }
        self.inner.is_live(q)
    }

    /// `coral_runtime_serving::RunningSession::end_request`.
    fn end_request(&mut self, q: ReqIdWire, why: ServerEndReason) -> (r: Option<WaitingClient>)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().end_request_says(&old(self).session(), q, why, r),
    {
        proof {
            reveal(RunningSession::end_request_says);
        }
        self.inner.end_request(q, why)
    }

    /// `coral_runtime_serving::RunningSession::deliver_tokens`.
    fn deliver_tokens(&mut self, wake: &mut Vec<WaitingClient>) -> (all: bool)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> forall|c: LmClosed| #[trigger]
                final(self).ended_by(c) == old(self).ended_by(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().deliver_tokens_says(&old(self).session()),
    {
        proof {
            reveal(RunningSession::deliver_tokens_says);
        }
        self.inner.deliver_tokens(wake)
    }

    /// `coral_runtime_serving::RunningSession::broken`.
    fn broken(&self) -> (r: Option<FaultWire>)
        ensures
            r == Some(FaultWire::Panicked) <==> !self.whole(),
            self.session().broken_says(r),
    {
        proof {
            reveal(RunningSession::broken_says);
        }
        self.inner.broken()
    }

    /// `coral_runtime_serving::RunningSession::shape`.
    fn shape(&self) -> (r: Option<StepSchemaWire>)
        ensures
            !self.whole() ==> r is None,
            self.session().shape_says(r),
    {
        proof {
            reveal(RunningSession::shape_says);
        }
        self.inner.shape()
    }

    /// `coral_runtime_serving::RunningSession::propose`.
    fn propose(&mut self, pass: &PassWire) -> (r: Result<InvocationIdWire, CallErrWire>)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            r matches Err(CallErrWire::Stopped(FaultWire::Panicked)) <==> !old(self).whole(),
            final(self).session().propose_says(&old(self).session(), *pass, r),
    {
        proof {
            reveal(RunningSession::propose_says);
        }
        self.inner.propose(pass)
    }

    /// `coral_runtime_serving::RunningSession::proposals`.
    fn proposals(&self, invocation: InvocationIdWire) -> (r: Option<Vec<u8>>)
        ensures
            !self.whole() ==> r is None,
            self.session().proposals_says(invocation, r),
    {
        proof {
            reveal(RunningSession::proposals_says);
        }
        self.inner.proposals(invocation)
    }

    /// `coral_runtime_serving::RunningSession::wait_for`.
    fn wait_for(&mut self, invocation: InvocationIdWire) -> (r: Result<(), CallErrWire>)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            r matches Err(CallErrWire::Stopped(FaultWire::Panicked)) <==> !old(self).whole(),
            final(self).session().wait_says(&old(self).session(), invocation, r),
    {
        proof {
            reveal(RunningSession::wait_says);
        }
        self.inner.wait_for(invocation)
    }

    /// `coral_runtime_serving::RunningSession::try_wait_for`.
    fn try_wait_for(&mut self, invocation: InvocationIdWire) -> (r: Result<bool, CallErrWire>)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            r matches Err(CallErrWire::Stopped(FaultWire::Panicked)) <==> !old(self).whole(),
            final(self).session().try_wait_says(&old(self).session(), invocation, r),
    {
        proof {
            reveal(RunningSession::try_wait_says);
        }
        self.inner.try_wait_for(invocation)
    }

    /// `coral_runtime_serving::RunningSession::fitting`.
    fn fitting(&self, tokens: &[u32]) -> (r: usize)
        ensures
            self.session().fitting_says(tokens@, r),
    {
        self.inner.fitting(tokens)
    }

    /// `coral_runtime_serving::RunningSession::can_reserve`.
    fn can_reserve(&self, q: ReqIdWire) -> (r: bool)
        ensures
            !self.whole() ==> !r,
            self.session().can_reserve_says(q, r),
    {
        proof {
            reveal(RunningSession::can_reserve_says);
        }
        self.inner.can_reserve(q)
    }

    /// `coral_runtime_serving::RunningSession::lists_busy`.
    fn lists_busy(&self) -> (n: u64) {
        self.inner.lists_busy()
    }

    /// `coral_runtime_serving::RunningSession::facts_asked`.
    fn facts_asked(&self) -> (n: Vec<(usize, usize)>) {
        self.inner.facts_asked()
    }

    /// `coral_runtime_serving::RunningSession::input_token_count`.
    fn input_token_count(&self, root: StepIdWire) -> (r: Option<u64>)
        ensures
            !self.whole() ==> r is None,
            self.session().input_rows_says(root, r),
    {
        proof {
            reveal(RunningSession::input_rows_says);
        }
        self.inner.input_token_count(root)
    }

    /// `coral_runtime_serving::RunningSession::max_places`.
    fn max_places(&self, root: StepIdWire) -> (r: Option<u64>)
        ensures
            !self.whole() ==> r is None,
            self.session().max_places_says(root, r),
    {
        proof {
            reveal(RunningSession::max_places_says);
        }
        self.inner.max_places(root)
    }

    /// `coral_runtime_serving::RunningSession::drop_step`.
    fn drop_step(&mut self, n: StepIdWire) -> (r: Result<(), CallErrWire>)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            r matches Err(CallErrWire::Stopped(FaultWire::Panicked)) <==> !old(self).whole(),
            final(self).session().drop_step_says(&old(self).session(), n, r),
    {
        proof {
            reveal(RunningSession::drop_step_says);
        }
        self.inner.drop_step(n)
    }
}

/// The same session by its request slots.
impl<P: RootPicks> BatchExecutor for LmRunningSession<P> {
    type ActiveRequests = LmActiveRequests;

    fn new_active_requests(
        &self,
        depth: usize,
        rows: usize,
        request_slots: u16,
        cells: u32,
    ) -> Option<LmActiveRequests> {
        // No `Option::map`: Verus's library says what it does by `Option::unwrap`, which has a
        // precondition, and `check-api-safety` refuses a crate that reaches it. No `?`: what vstd
        // says of its trait has an `unwind` clause, which `check-api-safety` refuses.
        let inner = match BatchExecutor::new_active_requests(
            &self.inner,
            depth,
            rows,
            request_slots,
            cells,
        ) {
            Some(inner) => inner,
            None => return None,
        };
        Some(LmActiveRequests { inner })
    }

    /// `coral_runtime_serving::RunningSession::row_lists`.
    fn row_lists(&self) -> (r: Result<Vec<Option<RowListsWire>>, &'static str>) {
        BatchExecutor::row_lists(&self.inner)
    }

    fn wait_and_maybe_submit(
        &mut self,
        s: &mut LmActiveRequests,
        next: Option<(u32, &[u32])>,
        joins: bool,
        ends: &mut Vec<PageEndWire>,
    ) -> (r: Result<FollowingSubmission, CallErrWire>)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().wait_and_maybe_submit_says(
                &old(self).session(),
                old(s).active_requests(),
                final(s).active_requests(),
                next,
                r,
            ),
    {
        proof {
            reveal(RunningSession::wait_and_maybe_submit_says);
        }
        BatchExecutor::wait_and_maybe_submit(&mut self.inner, &mut s.inner, next, joins, ends)
    }

    fn deliver_completed_tokens(
        &mut self,
        s: &mut LmActiveRequests,
        js: &mut Vec<BatchedRequestResultWire>,
    ) -> (r: Result<(), CallErrWire>)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().deliver_completed_tokens_says(
                &old(self).session(),
                old(s).active_requests(),
                final(s).active_requests(),
                final(js)@,
                r,
            ),
    {
        proof {
            reveal(RunningSession::deliver_completed_tokens_says);
        }
        BatchExecutor::deliver_completed_tokens(&mut self.inner, &mut s.inner, js)
    }

    fn submit_batch(
        &mut self,
        s: &mut LmActiveRequests,
        plan: u32,
        takes: &[u32],
        ends: &mut Vec<PageEndWire>,
    ) -> (r: Result<InvocationIdWire, BatchRefusedWire>)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().submit_batch_says(
                &old(self).session(),
                old(s).active_requests(),
                final(s).active_requests(),
                plan,
                takes@,
                r,
            ),
    {
        proof {
            reveal(RunningSession::submit_batch_says);
        }
        BatchExecutor::submit_batch(&mut self.inner, &mut s.inner, plan, takes, ends)
    }

    fn try_admit_request(&self, s: &mut LmActiveRequests, root: StepIdWire, room: u32) -> Option<
        RequestSlot,
    > {
        BatchExecutor::try_admit_request(&self.inner, &mut s.inner, root, room)
    }

    fn set_aside(&mut self, s: &LmActiveRequests, request_slot: RequestSlot) -> (r: Option<
        StepIdWire,
    >)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().set_aside_says(
                &old(self).session(),
                s.active_requests(),
                request_slot,
                r,
            ),
    {
        proof {
            reveal(RunningSession::set_aside_says);
        }
        BatchExecutor::set_aside(&mut self.inner, &s.inner, request_slot)
    }

    fn emitted_token_count(&self, root: StepIdWire) -> (r: Option<u64>)
        ensures
            !self.whole() ==> r is None,
            self.session().said_rows_says(root, r),
    {
        proof {
            reveal(RunningSession::said_rows_says);
        }
        BatchExecutor::emitted_token_count(&self.inner, root)
    }

    fn swap_batched_requests(s: &mut LmActiveRequests, a: BatchIndex, b: BatchIndex) {
        <InnerRunningSession<P> as BatchExecutor>::swap_batched_requests(&mut s.inner, a, b)
    }

    fn try_allocate_pages(
        &mut self,
        s: &mut LmActiveRequests,
        request_slot: RequestSlot,
        stores: &[StoreIdWire],
        pages: (u32, u32),
    ) -> (r: Option<u32>)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().only_step_names_released(&old(self).session()),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
        }
        BatchExecutor::try_allocate_pages(
            &mut self.inner,
            &mut s.inner,
            request_slot,
            stores,
            pages,
        )
    }

    fn enable_prefix_reuse(&mut self, s: &mut LmActiveRequests, how: StatesKept) -> (r: Result<
        (),
        &'static str,
    >)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().only_step_names_released(&old(self).session()),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
        }
        BatchExecutor::enable_prefix_reuse(&mut self.inner, &mut s.inner, how)
    }

    fn lookup_prefix(&mut self, root: StepIdWire, now: u64) -> (r: Option<PrefixLookup>)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().only_step_names_released(&old(self).session()),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
        }
        BatchExecutor::lookup_prefix(&mut self.inner, root, now)
    }

    fn missing_window_pages(&mut self, root: StepIdWire, now: u64) -> (n: Option<usize>)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().only_step_names_released(&old(self).session()),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
        }
        BatchExecutor::missing_window_pages(&mut self.inner, root, now)
    }

    fn resume_from_prefix(&mut self, s: &mut LmActiveRequests, request_slot: RequestSlot) -> (r:
        PrefixReuse)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().only_step_names_released(&old(self).session()),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
        }
        BatchExecutor::resume_from_prefix(&mut self.inner, &mut s.inner, request_slot)
    }

    fn recurrent_state_places_for(
        &mut self,
        s: &mut LmActiveRequests,
        n: u32,
        way: u32,
        proposed: u32,
    ) -> (r: u32)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().only_step_names_released(&old(self).session()),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
        }
        BatchExecutor::recurrent_state_places_for(&mut self.inner, &mut s.inner, n, way, proposed)
    }

    fn begin_restore(&mut self, s: &mut LmActiveRequests, request_slot: RequestSlot) -> (r:
        PrefixReuse)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().only_step_names_released(&old(self).session()),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
        }
        BatchExecutor::begin_restore(&mut self.inner, &mut s.inner, request_slot)
    }

    fn make_room_for_restore(
        &mut self,
        s: &mut LmActiveRequests,
        root: StepIdWire,
        want: usize,
    ) -> (r: (usize, usize))
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().only_step_names_released(&old(self).session()),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
        }
        BatchExecutor::make_room_for_restore(&mut self.inner, &mut s.inner, root, want)
    }

    fn values_for(
        &mut self,
        plan: u32,
        kind: AuxiliaryInputKind,
        units: u32,
        next: &[(ReqIdWire, u32, u32)],
    ) -> (r: Result<Option<InvocationIdWire>, CallErrWire>)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().copies_says(&old(self).session()),
    {
        proof {
            reveal(RunningSession::copies_says);
        }
        BatchExecutor::values_for(&mut self.inner, plan, kind, units, next)
    }

    fn aux_inputs_ready(&self, q: ReqIdWire, from: u32, to: u32, kind: AuxiliaryInputKind) -> bool {
        BatchExecutor::aux_inputs_ready(&self.inner, q, from, to, kind)
    }

    fn piece_end(
        &self,
        q: ReqIdWire,
        from: u32,
        to: u32,
        kind: AuxiliaryInputKind,
        units: u32,
    ) -> u32 {
        BatchExecutor::piece_end(&self.inner, q, from, to, kind, units)
    }

    fn submit_offload(&mut self, s: &mut LmActiveRequests, most: u32, enough: u32) -> (r:
        TransferCounts)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().copies_says(&old(self).session()),
    {
        proof {
            reveal(RunningSession::copies_says);
        }
        BatchExecutor::submit_offload(&mut self.inner, &mut s.inner, most, enough)
    }

    fn submit_restore(&mut self, s: &mut LmActiveRequests) -> (r: TransferCounts)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().copies_says(&old(self).session()),
    {
        proof {
            reveal(RunningSession::copies_says);
        }
        BatchExecutor::submit_restore(&mut self.inner, &mut s.inner)
    }

    fn texts_lost(&self, s: &LmActiveRequests) -> u64 {
        BatchExecutor::texts_lost(&self.inner, &s.inner)
    }

    fn max_copies(&self) -> u32 {
        BatchExecutor::max_copies(&self.inner)
    }

    fn poll_transfers(
        &mut self,
        s: &mut LmActiveRequests,
        came: &mut Vec<(RequestSlot, bool)>,
    ) -> (r: CopiesInFlight)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().copies_says(&old(self).session()),
    {
        proof {
            reveal(RunningSession::copies_says);
        }
        BatchExecutor::poll_transfers(&mut self.inner, &mut s.inner, came)
    }

    fn keep_recurrent_state(&mut self, s: &mut LmActiveRequests, request_slot: RequestSlot) -> (r:
        bool)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().only_step_names_released(&old(self).session()),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
        }
        BatchExecutor::keep_recurrent_state(&mut self.inner, &mut s.inner, request_slot)
    }

    fn cache_full_pages(&mut self, s: &mut LmActiveRequests, now: u64) -> (r: usize)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().only_step_names_released(&old(self).session()),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
        }
        BatchExecutor::cache_full_pages(&mut self.inner, &mut s.inner, now)
    }

    fn invalidate_cached_prefix(&mut self, s: &mut LmActiveRequests, request_slot: RequestSlot)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().only_step_names_released(&old(self).session()),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
        }
        BatchExecutor::invalidate_cached_prefix(&mut self.inner, &mut s.inner, request_slot);
    }

    fn set_leaves_recurrent_state(
        &mut self,
        s: &mut LmActiveRequests,
        request_slot: RequestSlot,
        may: bool,
    )
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().only_step_names_released(&old(self).session()),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
        }
        BatchExecutor::set_leaves_recurrent_state(&mut self.inner, &mut s.inner, request_slot, may);
    }

    fn evict_for_room(&mut self, s: &mut LmActiveRequests, want: usize, near: usize) -> (n: (
        usize,
        (Option<usize>, Option<usize>),
    ))
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().only_step_names_released(&old(self).session()),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
        }
        BatchExecutor::evict_for_room(&mut self.inner, &mut s.inner, want, near)
    }

    fn common_prefix_len(&self, a: StepIdWire, b: StepIdWire) -> u32 {
        BatchExecutor::common_prefix_len(&self.inner, a, b)
    }

    fn request_pages(&self, store: StoreIdWire, request_slot: RequestSlot) -> &[u32] {
        BatchExecutor::request_pages(&self.inner, store, request_slot)
    }

    fn free_page_count(&self, store: StoreIdWire) -> Option<usize> {
        BatchExecutor::free_page_count(&self.inner, store)
    }

    fn keeps_mid_prompt_state(&self) -> bool {
        BatchExecutor::keeps_mid_prompt_state(&self.inner)
    }

    fn ways_unplaced(&self) -> u64 {
        BatchExecutor::ways_unplaced(&self.inner)
    }

    fn states_evicted_without_offload(&self) -> u64 {
        BatchExecutor::states_evicted_without_offload(&self.inner)
    }

    fn request_tokens(s: &LmActiveRequests, request_slot: RequestSlot) -> &[u32] {
        <InnerRunningSession<P> as BatchExecutor>::request_tokens(&s.inner, request_slot)
    }

    fn remove_request(&mut self, s: &mut LmActiveRequests, request_slot: RequestSlot) -> (r: bool)
        ensures
            final(self).whole() == old(self).whole(),
            forall|c: OpenConfig| #[trigger] final(self).opened_for(c) == old(self).opened_for(c),
            final(self).target() == old(self).target(),
            forall|c: SessionConfig| #[trigger] final(self).runs_as(c) == old(self).runs_as(c),
            old(self).whole() ==> final(self).clients_at() == old(self).clients_at(),
            old(self).whole() ==> final(self).gate() == old(self).gate(),
            final(self).whole() ==> final(self).all_claimed(),
            final(self).session().only_step_names_released(&old(self).session()),
    {
        proof {
            reveal(RunningSession::only_step_names_released);
        }
        BatchExecutor::remove_request(&mut self.inner, &mut s.inner, request_slot)
    }

    fn set_output_capacity(s: &mut LmActiveRequests, request_slot: RequestSlot, n: u32) {
        <InnerRunningSession<P> as BatchExecutor>::set_output_capacity(
            &mut s.inner,
            request_slot,
            n,
        )
    }

    fn set_proposed_tokens(s: &mut LmActiveRequests, request_slot: RequestSlot, tokens: &[u32]) {
        <InnerRunningSession<P> as BatchExecutor>::set_proposed_tokens(
            &mut s.inner,
            request_slot,
            tokens,
        )
    }

    fn kept_tokens(
        s: &LmActiveRequests,
        token_ids: &mut Vec<(RequestSlot, u32)>,
        ends: &mut Vec<PageEndWire>,
    ) {
        <InnerRunningSession<P> as BatchExecutor>::kept_tokens(&s.inner, token_ids, ends)
    }

    fn order(s: &LmActiveRequests) -> Vec<RequestSlot> {
        <InnerRunningSession<P> as BatchExecutor>::order(&s.inner)
    }
}

/// The requests that are served, by request slot.
pub struct LmActiveRequests {
    inner: ServedActiveRequests<WaitingClient>,
}

impl LmActiveRequests {
    /// The request slots of coral-runtime-serving that these are.
    pub closed spec fn active_requests(&self) -> ServedActiveRequests<WaitingClient> {
        self.inner
    }
}

/// **That somebody looked at the trusted records of a session's devices**, and found what the
/// session's own trace says of them. Only [`LmRunningSession::claim_for_stream`] gives one. It is
/// of the moment of that call: once a later call has sent something to a device, `of` says nothing
/// of the new state.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "that it exists is what it says"))]
pub struct LmSeen {
    inner: Tracked<DeviceRecordsSeen>,
}

impl LmSeen {
    /// The witness of coral-runtime-serving that this one is.
    pub closed spec fn seen(&self) -> DeviceRecordsSeen {
        self.inner@
    }

    /// What it saw is the world of the trace of `s`, in the state that `s` has here.
    pub closed spec fn of<P: RootPicks>(&self, s: &LmRunningSession<P>) -> bool {
        DeviceRecordsSeen::says(&self.inner@) == s.inner.trace().world
    }

    /// `of`, in the words of coral-runtime-serving: of this very session, and no other.
    pub proof fn lemma_of<P: RootPicks>(&self, s: &LmRunningSession<P>)
        requires
            self.of(s),
        ensures
            DeviceRecordsSeen::says(&self.seen()) == s.session().trace().world,
    {
    }
}

/// The clients' end of the session's queue.
pub struct LmIntake {
    inner: coral_runtime_serving::Intake,
}

impl LmIntake {
    /// The queue of coral-runtime-serving that this one is.
    pub closed spec fn queue(&self) -> coral_runtime_serving::Intake {
        self.inner
    }

    /// What this one says of itself, that one says.
    pub proof fn lemma_queue(&self)
        ensures
            self.serves() == self.queue().serves() && self.session() == self.queue().session()
                && self.gate() == self.queue().gate(),
    {
    }

    /// Which requests the session serves.
    pub closed spec fn serves(&self) -> spec_fn(ReqInput) -> bool {
        self.inner.serves()
    }

    /// The emitter that makes its streams: one for each session.
    pub closed spec fn session(&self) -> Loc {
        self.inner.session()
    }

    /// The names of the session's gate, which lets the tokens of its streams out.
    pub closed spec fn gate(&self) -> (Loc, Loc) {
        self.inner.gate()
    }
}

impl RequestQueue for LmIntake {
    type Answer = LmPendingAdmission;

    /// `coral_runtime_serving::Intake::ask`: the engine is asked for what `r` says, field by field.
    fn ask(&self, r: RequestWire) -> (a: LmPendingAdmission)
        ensures
            a.serves() == self.serves() && a.session() == self.session() && a.gate() == self.gate(),
            a.request() == request_of(r) && !a.answer_taken(),
    {
        LmPendingAdmission { inner: self.inner.ask(r) }
    }
}

/// The place where one request's answer comes.
pub struct LmPendingAdmission {
    inner: coral_runtime_serving::PendingAnswer,
}

impl LmPendingAdmission {
    /// The answer of coral-runtime-serving that this one is.
    pub closed spec fn answer(&self) -> coral_runtime_serving::PendingAnswer {
        self.inner
    }

    /// What this one says of itself, that one says.
    pub proof fn lemma_answer(&self)
        ensures
            self.serves() == self.answer().serves() && self.session() == self.answer().session()
                && self.gate() == self.answer().gate(),
            self.request() == self.answer().request() && self.answer_taken()
                == self.answer().answer_taken(),
    {
    }

    /// The names of the gate of the session that was asked.
    pub closed spec fn gate(&self) -> (Loc, Loc) {
        self.inner.gate()
    }

    /// Which requests the session that was asked serves.
    pub closed spec fn serves(&self) -> spec_fn(ReqInput) -> bool {
        self.inner.serves()
    }

    /// The emitter of the session that was asked.
    pub closed spec fn session(&self) -> Loc {
        self.inner.session()
    }

    /// The request that asked.
    pub closed spec fn request(&self) -> ReqInput {
        self.inner.request()
    }

    /// The answer was taken.
    pub closed spec fn answer_taken(&self) -> bool {
        self.inner.answer_taken()
    }

    /// `coral_runtime_serving::PendingAnswer::wake_on`: keeps the number `waiter` until the answer
    /// comes. It keeps none for an answer that lies there already, so the client takes once more
    /// after this call and before it sleeps.
    pub fn wake_on(&mut self, waiter: WaitingClient)
        ensures
            *final(self) == *old(self),
    {
        self.inner.wake_on(waiter)
    }
}

impl PendingAdmission for LmPendingAdmission {
    type Stream = LmStream;

    /// `coral_runtime_serving::PendingAnswer::take`: a stream is one of the session that was asked,
    /// for the same request, and unread.
    fn take(&mut self) -> (a: Option<Result<LmStream, SubmitErrorWire>>)
        ensures
            final(self).serves() == old(self).serves() && final(self).session() == old(
                self,
            ).session(),
            final(self).gate() == old(self).gate(),
            final(self).request() == old(self).request() && final(self).answer_taken() == a is Some,
            old(self).answer_taken() ==> a matches Some(Err(SubmitErrorWire::Faulted)),
            a matches Some(Ok(s)) ==> {
                &&& (old(self).serves())(old(self).request())
                &&& s.session() == old(self).session() && s.request() == old(self).request()
                &&& s.items() == Seq::<StreamItem>::empty() && !s.ended()
                &&& s.gate() == old(self).gate() && s.read() == Seq::<ItemV>::empty()
            },
    {
        match self.inner.take() {
            None => None,
            Some(Err(e)) => Some(Err(e)),
            Some(Ok(inner)) => Some(Ok(LmStream { inner })),
        }
    }

    /// `coral_runtime_serving::PendingAnswer::give_up`.
    fn give_up(self) {
        self.inner.give_up()
    }
}

/// One request's stream.
pub struct LmStream {
    inner: coral_runtime_serving::RequestStream,
}

impl LmStream {
    /// The stream of coral-runtime-serving that this one is.
    pub closed spec fn stream(&self) -> coral_runtime_serving::RequestStream {
        self.inner
    }

    /// What this one says of itself, that one says.
    pub proof fn lemma_stream(&self)
        ensures
            self.session() == self.stream().session() && self.req() == self.stream().req()
                && self.request() == self.stream().request(),
            self.items() == self.stream().items() && self.ended() == self.stream().ended(),
            self.gate() == self.stream().gate() && self.read() == self.stream().read(),
    {
    }

    /// The emitter that made the stream: one for each session.
    pub closed spec fn session(&self) -> Loc {
        self.inner.session()
    }

    /// The stream's request.
    pub closed spec fn req(&self) -> ReqId {
        self.inner.req()
    }

    /// What the request asked for.
    pub closed spec fn request(&self) -> ReqInput {
        self.inner.request()
    }

    /// Every item read, in the engine's form.
    pub closed spec fn items(&self) -> Seq<StreamItem> {
        self.inner.items()
    }

    /// The names of the gate whose tokens it gives.
    pub closed spec fn gate(&self) -> (Loc, Loc) {
        self.inner.gate()
    }

    /// What its client read so far, as the release claim says it.
    pub closed spec fn read(&self) -> Seq<ItemV> {
        self.inner.read()
    }

    /// The end was read.
    pub closed spec fn ended(&self) -> bool {
        self.inner.ended()
    }

    /// `coral_runtime_serving::RequestStream::apart`: two streams of one gate are of two requests.
    /// For a proof alone: it does nothing when run.
    pub fn apart(&mut self, other: &LmStream)
        ensures
            final(self).session() == old(self).session() && final(self).gate() == old(self).gate(),
            final(self).req() == old(self).req() && final(self).request() == old(self).request(),
            final(self).items() == old(self).items() && final(self).ended() == old(self).ended()
                && final(self).read() == old(self).read(),
            old(self).gate() == other.gate() ==> final(self).req() != other.req(),
    {
        self.inner.apart(&other.inner)
    }
}

impl ItemStream for LmStream {
    /// `coral_runtime_serving::RequestStream::try_next`: the next item, as the engine sent it.
    fn try_next(&mut self) -> (i: Option<StreamItemWire>)
        ensures
            final(self).session() == old(self).session() && final(self).req() == old(self).req(),
            final(self).request() == old(self).request() && final(self).gate() == old(self).gate(),
            match i {
                Some(w) => {
                    &&& !old(self).ended() && final(self).ended() == (
                    w is End)
                    // One item more, and the caller gets what it says.
                    &&& final(self).items().len() == old(self).items().len() + 1
                        && final(self).items().drop_last() == old(self).items()
                    &&& reads_as(w, final(self).items().last())
                    &&& final(self).read() == old(self).read().push(item_of_wire(w))
                },
                None => final(self).ended() == old(self).ended() && final(self).items() == old(
                    self,
                ).items() && final(self).read() == old(self).read(),
            },
    {
        self.inner.try_next()
    }

    /// `coral_runtime_serving::RequestStream::wake_on`: keeps the number `waiter` until an item
    /// arrives. It may keep it for an item that lies there already, so the reader reads once more
    /// after this call and before it sleeps.
    fn wake_on(&mut self, waiter: WaitingClient)
        ensures
            *final(self) == *old(self),
    {
        self.inner.wake_on(waiter)
    }

    /// `coral_runtime_serving::RequestStream::stop`.
    fn stop(self, k: u32) {
        self.inner.stop(k)
    }
}

/// **An engine over this session says what the session's own contracts say**, not the traits'
/// defaults, which say nothing: its state is there, and a close is the close of the session's
/// devices. The session is the one that the engine holds at that moment, which need not be the one
/// that it was made of.
proof fn lemma_engine_says<P: RootPicks, C: Controller<LmRunningSession<P>>>(
    e: Runtime<LmRunningSession<P>, C>,
)
    ensures
        e.whole() ==> LmRunningSession::<P>::whole(&e.executor()),
        forall|c: LmClosed| #[trigger] e.closed_by(c) ==> e.executor().ended_by(c),
{
    e.lemma_says();
}

} // verus!
