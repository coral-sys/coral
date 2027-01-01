//! What a server asks of an engine, what the standard engine asks of its executor and of its
//! controller, and that engine itself ([`runtime`]).
//!
//! One file: `check-api-safety` judges a trait's promises by its facts' defaults, and Verus
//! 0.2026.12.27 panics there when it reaches some methods of a trait of another place and not all.
//! A derived `PartialEq` is such a case, for it has `eq` and not `ne`: so one proof function of
//! this crate names `ne` (`lemma_reaches_ne`).
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
use coral_runtime_requests::{
    BatchIndex, StoreIdWire, AuxiliaryInputKind, AdmittedWire, CallErrWire, InvocationIdWire,
    FaultWire, ModelInfo, BatchRefusedWire, PageEndWire, BatchedRequestResultWire, PassWire,
    ReqIdWire, RequestSlot, RequestWire, RowListsWire, ServerEndReason, StatesKept, StepIdWire,
    StepSchemaWire, StreamItemWire, SubmitErrorWire, WaitingClient,
};
use vstd::prelude::*;

pub use next::{PrefixReuse, HowMade, NextPoll, FollowingSubmission};

/// When the next iteration comes, and what became of a request that wants to begin after the
/// cache's pages and of a record that was to go after the wait, in a module of their own: Verus
/// generates undocumented accessors for a variant that carries data, so the module allows that and
/// holds nothing else.
mod next {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use coral_runtime_requests::{InvocationIdWire, BatchRefusedWire};
    use vstd::prelude::*;

    verus! {

/// When an engine wants its next iteration (`Engine::poll`).
///
/// No type of this crate has `Clone`: Verus's library says of the clone of an `Option` what
/// `Option::unwrap` gives, which has a precondition, and `check-api-safety` refuses a crate
/// that reaches both.
#[derive(Debug, PartialEq, Eq)]
pub enum NextPoll {
    /// At once.
    Now,
    /// After this many microseconds, or as soon as a client asks. For an iteration that found
    /// nothing to do though requests are served, such as when every client has to read first.
    After(u64),
    /// Once a client asks: no request is left.
    Idle,
}

/// Whether a request reuses a cached prefix
/// ([`BatchExecutor::resume_from_prefix`](super::BatchExecutor::resume_from_prefix)).
#[derive(Debug, PartialEq, Eq)]
pub enum PrefixReuse {
    /// This many of its first tokens are cached: it holds their pages, and resumes after them.
    Hit(u32),
    /// This many of its first tokens are being restored from the host cache. It holds all its
    /// pages and the step that it resumes from, and runs nothing before
    /// [`BatchExecutor::poll_transfers`](super::BatchExecutor::poll_transfers) names its slot.
    Restoring(u32),
    /// Pages were inserted or evicted since the lookup, or the session dropped the hit. Nothing
    /// changed: look up again.
    Stale,
    /// It reuses nothing: it holds no page and runs its whole prompt. A cache miss is one
    /// reason; others are a page with too many holders, no such request in the slot, or a
    /// session that is gone.
    NotReused,
}

/// What became of the record that was to go right after the wait
/// ([`BatchExecutor::wait_and_maybe_submit`](super::BatchExecutor::wait_and_maybe_submit)).
#[derive(Debug, PartialEq, Eq)]
pub enum FollowingSubmission {
    /// No record was submitted: none was given, or a request arrived that could join it.
    NotSubmitted,
    /// The record was submitted, with its number, or refused, with the reason; a refused record
    /// leaves nothing behind. The second field says how it was made.
    Attempted(Result<InvocationIdWire, BatchRefusedWire>, HowMade),
}

/// **How a record was made ready for its launch**, for counters. While the devices work, a
/// record can be written except for the tokens that are still on their way (*opened*); after
/// the wait those are filled in (*closed*). Where that is not possible the record is made
/// *anew* after the wait: the result is the same, but no time is saved. No contract speaks of
/// this value.
#[derive(Debug, PartialEq, Eq)]
pub enum HowMade {
    /// Opened before the wait, and closed after it.
    Closed,
    /// Opened, and made anew: it had been opened for another plan.
    AnewPlan,
    /// Opened, and made anew: the tokens that came make no run of the plan's, or one is a token
    /// that the GPU does not keep.
    AnewValue,
    /// Opened, and made anew: its tokens were refused.
    AnewBlock,
    /// Its rows were looked up before the wait, and it was not opened: its plan takes no token
    /// so late, or verified startup was refused.
    Looked,
    /// Nothing of it was done before the wait.
    Never,
}

} // verus!
}

verus! {

/// **A running engine**, with the part that decides what runs next inside it. One thread owns it
/// and calls [`Engine::poll`] in a loop.
///
/// No call here returns tokens: each request's tokens leave by its own stream, whose contract says
/// what they are. No call says which client to wake either: a client may ask at any time and sleeps
/// in between, and whoever makes the engine gives it the means to wake one.
///
/// **Plain Rust may implement it, and no proof becomes wrong by that.** The three spec functions
/// `whole`, `given_up` and `closed_by` are `true` for an engine that does not define them, and then
/// every call keeps its promise whatever it does; `check-api-safety` proves that of each trait
/// here. So a caller learns nothing from the contracts of a plain engine. A checked engine defines
/// what they mean for it.
pub trait Engine: Sized {
    /// The clients' end, by which requests are submitted. Each request gets a stream of its own.
    type Client: RequestQueue;

    /// Evidence that the devices came to rest. Only a close that succeeded gives one.
    type Closed;

    /// Its state is there: no call was lost to a panic. **`true` here means "not said"**: an
    /// implementation that does not define this promises nothing by it, and what its `close` gives
    /// is no evidence about devices.
    open spec fn whole(&self) -> bool {
        true
    }

    /// It runs no more. What is left is to close it. `true` here means "not said", as at
    /// [`Self::whole`].
    open spec fn given_up(&self) -> bool {
        true
    }

    /// `c` is the close of its own devices. `true` here means "not said", as at [`Self::whole`].
    open spec fn closed_by(&self, c: Self::Closed) -> bool {
        true
    }

    /// The clients' end. `Err`: the engine runs no more, and why.
    fn client(&self) -> (r: Result<Self::Client, FaultWire>)
        ensures
            r is Ok ==> self.whole(),
    ;

    /// What a client may know of the model. `None`: its state is lost.
    fn model_info(&self) -> Option<ModelInfo>;

    /// **Runs one iteration**: lets requests in, sends work to the devices, and gives out what came
    /// back. `Ok`: when to call it next. `Err`: the engine runs no more; what is left is to close
    /// it.
    ///
    /// Not promised: that `closed_by` means the same afterwards. The standard engine cannot promise
    /// it ([`Runtime`]).
    fn poll(&mut self) -> (r: Result<NextPoll, FaultWire>)
        ensures
            r is Ok ==> final(self).whole(),
            r is Err ==> final(self).given_up(),
    ;

    /// **Ends every open stream, then closes the devices.** `Ok`: every device came to rest. `Err`:
    /// one did not, or the engine's state was lost before; memory that a device may still use is
    /// never freed. After a fault the streams end with that fault, whatever `why` says.
    fn close(self, why: ServerEndReason) -> (r: Result<Self::Closed, FaultWire>)
        ensures
            r matches Ok(c) ==> self.whole() && self.closed_by(c),
    ;
}

/// How often a close tries again to reach clients that do not know of their end yet, with the
/// controller's pause between two tries: two seconds in all.
pub const ASKS: u32 = 2_000;

/// **The standard engine: an executor and the controller that drives it**, made by [`runtime`]. It
/// owns both, so nobody else can drive the executor. Plain Rust uses it as an [`Engine`]; a proof
/// learns more from `Runtime::executor`.
///
/// **Not promised: that it still holds the executor that it was made with.** The controller gets
/// the executor by `&mut` and promises nothing, so it may put another one in its place. After an
/// iteration, what a close gives is about the executor that the engine holds then.
pub struct Runtime<E, C> {
    executor: E,
    controller: C,
    /// Why it runs no more.
    fault: Option<FaultWire>,
}

/// Makes an [`Engine`] of `executor`, driven by `controller`. The result has not given up, and it
/// holds the given executor until its first iteration.
pub fn runtime<E: Executor, C: Controller<E>>(executor: E, controller: C) -> (r: Runtime<E, C>)
    ensures
        r.executor() == executor,
        r.whole() == executor.whole(),
        forall|c: E::Closed| #[trigger] r.closed_by(c) == executor.closed_by(c),
        !r.given_up(),
{
    Runtime { executor, controller, fault: None }
}

impl<E: Executor, C: Controller<E>> Runtime<E, C> {
    /// The executor that it holds now.
    pub closed spec fn executor(&self) -> E {
        self.executor
    }

    /// That executor, to read. After an iteration it is how a caller asks a session what it can
    /// say of its clients' answers. It is lent, so nobody else drives it:
    /// ```compile_fail,E0596
    /// use coral_runtime_executor::{Controller, Executor, Runtime};
    /// fn drives<E: Executor, C: Controller<E>>(engine: &Runtime<E, C>) {
    ///     engine.executor_ref().give_up();
    /// }
    /// ```
    pub fn executor_ref(&self) -> (e: &E)
        ensures
            *e == self.executor(),
    {
        &self.executor
    }

    /// What the engine says of itself is what the executor that it holds says: that its state is
    /// there, and what a close of its devices is.
    pub proof fn lemma_says(&self)
        ensures
            self.whole() == self.executor().whole(),
            forall|c: E::Closed| #[trigger] self.closed_by(c) == self.executor().closed_by(c),
    {
    }

    /// It runs no more, for `why`.
    fn stop(&mut self, why: FaultWire) -> (r: Result<NextPoll, FaultWire>)
        ensures
            r is Err && final(self).given_up(),
    {
        self.fault = Some(why);
        Err(why)
    }
}

impl<E: Executor, C: Controller<E>> Engine for Runtime<E, C> {
    type Client = E::Client;

    type Closed = E::Closed;

    /// Its executor's state is there.
    closed spec fn whole(&self) -> bool {
        self.executor.whole()
    }

    /// An iteration said why it runs no more.
    closed spec fn given_up(&self) -> bool {
        self.fault is Some
    }

    /// `c` is the close of its executor's devices.
    closed spec fn closed_by(&self, c: E::Closed) -> bool {
        self.executor.closed_by(c)
    }

    /// An executor that stopped takes nobody in, though its queue may still be there.
    fn client(&self) -> (r: Result<E::Client, FaultWire>) {
        if let Some(why) = self.fault {
            return Err(why);
        }
        if let Some(why) = self.executor.broken() {
            return Err(why);
        }
        match self.executor.intake() {
            Some(queue) => Ok(queue),
            None => Err(FaultWire::Panicked),
        }
    }

    fn model_info(&self) -> Option<ModelInfo> {
        self.executor.model_info()
    }

    /// An executor that stopped gets no iteration. A controller that cannot go on stops the
    /// executor: only the executor can end a stream with a fault, so it has to know that it stops
    /// for one.
    fn poll(&mut self) -> (r: Result<NextPoll, FaultWire>) {
        if let Some(why) = self.fault {
            return Err(why);
        }
        if let Some(why) = self.executor.broken() {
            return self.stop(why);
        }
        let next = self.controller.run_iteration(&mut self.executor);
        // The executor may have stopped although the controller went on as if nothing had happened.
        if let Some(why) = self.executor.broken() {
            return self.stop(why);
        }
        match next {
            Some(turn) => Ok(turn),
            None => {
                self.executor.give_up();
                self.stop(FaultWire::GivenUp)
            },
        }
    }

    /// The clients are woken before the devices are closed, which can take long. A client that has
    /// its list just then is asked for again, `ASKS` times, with the controller's pause between
    /// two: a client's thread that the system has put to sleep holds up no server for longer. The
    /// controller is dropped before this gives its answer, so it has said its last by then: a
    /// server may end the process at once.
    fn close(self, why: ServerEndReason) -> (r: Result<E::Closed, FaultWire>) {
        let ghost was = self;
        let Runtime { mut executor, mut controller, fault: _ } = self;
        let mut wake = executor.shutdown(why);
        let mut all = false;
        let mut left = ASKS;
        while !all && left > 0
            invariant
                executor.whole() == was.whole(),
                was.whole() ==> forall|c: E::Closed| #[trigger]
                    executor.closed_by(c) == was.closed_by(c),
            decreases left,
        {
            all = executor.deliver_tokens(&mut wake);
            left -= 1;
            if !all {
                controller.pause(wake);
                wake = Vec::new();
            }
        }
        controller.ended(wake, all);
        executor.close()
    }
}

/// **Decides what an executor runs next**: which requests are let in, which of them go into a
/// record, and when output is read back and delivered. It is plain Rust, and anyone can write one.
/// The executor checks every call, so a wrong decision costs a refusal, never a wrong token. A
/// controller promises nothing, and no proof relies on it.
pub trait Controller<E: Executor> {
    /// Runs one iteration. It may wait for a record in flight ([`Executor::wait_for`]), and must
    /// not wait for anything else. It has to wake the clients whose numbers the executor returns.
    /// `None`: it cannot go on, and has reported why itself; the engine then stops the executor for
    /// good.
    fn run_iteration(&mut self, executor: &mut E) -> Option<NextPoll>;

    /// Called during a close, when every stream has ended but a client was using its list and does
    /// not know it yet. Wake the clients in `wake` and let about a millisecond pass; the engine
    /// then tries that client again.
    fn pause(&mut self, wake: Vec<WaitingClient>);

    /// Called last, when every stream has ended and before the devices are closed, which can take
    /// long. `wake`: the numbers of the clients to wake. `all`: every client can read its end;
    /// `false` if some never gave their lists back.
    fn ended(&mut self, wake: Vec<WaitingClient>, all: bool);
}

/// **What executes the requests**: the calls of a session, in plain data. First come those with
/// which the standard engine ([`runtime`](crate::runtime)) starts and ends its work, then those for
/// the [`Controller`](crate::Controller) that drives it.
///
/// The trait promises only when the executor's state is there and what a close is. What each call
/// does is for the implementation's own contracts to say. As for an [`Engine`](crate::Engine),
/// `whole` and `closed_by` are `true` for an executor that does not define them.
pub trait Executor: Sized {
    /// The clients' end of its queue.
    type Client: RequestQueue;

    /// That its devices came to rest.
    type Closed;

    /// Its state is there: no call was lost to a panic. **`true` here means "not said"**: an
    /// implementation that does not define this promises nothing by it, and what its `close` gives
    /// is no evidence about devices.
    open spec fn whole(&self) -> bool {
        true
    }

    /// `c` is the close of its own devices. `true` here means "not said", as at [`Self::whole`].
    open spec fn closed_by(&self, c: Self::Closed) -> bool {
        true
    }

    /// Why the session cannot go on. `None`: it can.
    fn broken(&self) -> (r: Option<FaultWire>)
        ensures
            r is None ==> self.whole(),
    ;

    /// The clients' end of its queue. `None`: its state is lost.
    fn intake(&self) -> (r: Option<Self::Client>)
        ensures
            r is Some ==> self.whole(),
    ;

    /// What a client may know of the model. `None`: its state is lost.
    fn model_info(&self) -> Option<ModelInfo>;

    /// Stops the executor for good: on shutdown every open request ends with a fault. An earlier
    /// reason is kept.
    fn give_up(&mut self)
        ensures
            final(self).whole() == old(self).whole(),
    ;

    /// Ends every open stream, and returns the numbers of the clients to wake. After a fault the
    /// streams end with that fault, whatever `why` says.
    fn shutdown(&mut self, why: ServerEndReason) -> (r: Vec<WaitingClient>)
        ensures
            final(self).whole() == old(self).whole(),
            old(self).whole() ==> forall|c: Self::Closed| #[trigger]
                final(self).closed_by(c) == old(self).closed_by(c),
    ;

    /// Closes the devices. `Ok`: every device came to rest.
    fn close(self) -> (r: Result<Self::Closed, FaultWire>)
        ensures
            r matches Ok(c) ==> self.whole() && self.closed_by(c),
    ;

    /// Admits the requests that wait in the queue, as far as there is room, and answers them.
    fn admit_waiting(&mut self) -> AdmittedWire;

    /// The request that a step belongs to.
    fn request_of(&self, step: StepIdWire) -> Option<ReqIdWire>;

    /// Whether the request still runs and its client is still there.
    fn is_live(&self, q: ReqIdWire) -> bool;

    /// Ends a request, and returns the number of the client that sleeps on its stream, if one does.
    fn end_request(&mut self, q: ReqIdWire, why: ServerEndReason) -> Option<WaitingClient>;

    /// **Hands all waiting tokens to their clients**, in one call, and appends the numbers of the
    /// clients to wake to `wake`. It waits for no client. `false`: a client was using its list, and
    /// its tokens still wait, so call again before going to sleep.
    fn deliver_tokens(&mut self, wake: &mut Vec<WaitingClient>) -> bool
        ensures
            final(self).whole() == old(self).whole(),
            old(self).whole() ==> forall|c: Self::Closed| #[trigger]
                final(self).closed_by(c) == old(self).closed_by(c),
    ;

    /// What linking a step needs of the step schema. `None`: the session has stopped.
    fn shape(&self) -> Option<StepSchemaWire>;

    /// Submits a record of a plan that only proposes, and returns its number. The caller names the
    /// tokens that it wants and the session fills them in. Of a request's own tokens only those
    /// that were delivered can be named.
    fn propose(&mut self, pass: &PassWire) -> Result<InvocationIdWire, CallErrWire>;

    /// The bytes that pass `invocation` left for the host: `Some` once the pass has finished, until
    /// a later wait takes in another pass. Nothing is promised of their content. They may be used
    /// as proposed tokens, which the decode rule judges. The plan's builder says where each token
    /// lies and how wide it is.
    fn proposals(&self, invocation: InvocationIdWire) -> Option<Vec<u8>>;

    /// **Waits until invocation `invocation` is over**, and takes in every record up to it. After
    /// `Ok` this record is over, whatever ended before it, and its output is on the host. A record
    /// that is over already costs no wait. A record that was never submitted is refused
    /// (`NotLive`), and nothing changes.
    ///
    /// ```
    /// use coral_runtime_executor::Executor;
    /// use coral_runtime_requests::PassWire;
    /// fn waits(s: &mut impl Executor, pass: &PassWire) {
    ///     let _over = s.propose(pass).and_then(|sent| s.wait_for(sent));
    /// }
    /// ```
    /// The number of a request, or any other number, does not compile here:
    /// ```compile_fail,E0308
    /// use coral_runtime_executor::Executor;
    /// use coral_runtime_requests::ReqIdWire;
    /// fn waits(s: &mut impl Executor, q: ReqIdWire) {
    ///     let _over = s.wait_for(q.number);
    /// }
    /// ```
    fn wait_for(&mut self, invocation: InvocationIdWire) -> Result<(), CallErrWire>;

    /// **Whether invocation `invocation` is over**, as [`Executor::wait_for`], but it never waits.
    /// `Ok(true)`: it is over and taken in, and its output is on the host. `Ok(false)`: it was not
    /// taken in yet. An executor that cannot look without waiting may say so for ever, so a caller
    /// that needs the record ends in [`Executor::wait_for`]. A record that was never submitted is
    /// refused (`NotLive`), and after a stop the answer is the error, never `Ok(false)`.
    ///
    /// It takes in what is over by now. So asked between a batch's launch and the call that reads
    /// its tokens, it can cost the prefix cache a page of a request that ended meanwhile. It costs
    /// no token.
    fn try_wait_for(&mut self, invocation: InvocationIdWire) -> Result<bool, CallErrWire>;

    /// How many of the proposed tokens `tokens` a request may take: those before the first that is
    /// no token of the decode rule. A record that names a token past that count is refused.
    fn fitting(&self, tokens: &[u32]) -> usize;

    /// Whether request `q` has room at its client for one more output, so that a record that brings
    /// one is not refused for want of room.
    fn can_reserve(&self, q: ReqIdWire) -> bool;

    /// How often a client was using its list of tokens when the session tried to write to it. Its
    /// tokens then wait, and its free room is taken from the last look. For counters alone: 0 from
    /// an executor that does not count.
    fn lists_busy(&self) -> u64 {
        0
    }

    /// For each plan with facts that no law of the engine gives, so that they are computed on the
    /// block of each of its records: the plan's index and the number of such facts. For counters
    /// alone: empty from an executor that does not count.
    fn facts_asked(&self) -> Vec<(usize, usize)> {
        Vec::new()
    }

    /// The number of input rows of the request with root `root`.
    fn input_token_count(&self, root: StepIdWire) -> Option<u64>;

    /// The most steps that the request with root `root` can come to.
    fn max_places(&self, root: StepIdWire) -> Option<u64>;

    /// Releases a step.
    fn drop_step(&mut self, step: StepIdWire) -> Result<(), CallErrWire>;
}

/// How much of a request's prompt the prefix cache has ([`BatchExecutor::lookup_prefix`]).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PrefixLookup {
    /// How many of its tokens the request need not run: whole pages, and never the whole prompt.
    pub reusable_tokens: u32,
    /// How many of its tokens any path in the cache has, whether its pages are on the device or in
    /// the host cache: this is where prompts diverge. It does not say how much is on the device
    /// ([`PrefixLookup::device_tokens`]).
    pub found: u32,
    /// How many of its tokens the cache has pages of in all, wherever they are, those of its own
    /// answer included. For counters alone.
    pub reached: u32,
    /// After how many of its tokens the request could resume if what is in the host cache were
    /// restored. No more than `reusable_tokens` where a restore brings it no further.
    pub restorable_tokens: u32,
    /// How many of those are on the device, on the path that goes that far; the pages of the others
    /// have to be restored. Never more than `restorable_tokens`.
    pub device_tokens: u32,
}

/// What one copy between a GPU and the host cache moves.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct TransferCounts {
    /// The number of pages.
    pub pages: u32,
    /// The number of recurrent states.
    pub recurrent_states: u32,
}

/// How many copies between a GPU and the host cache are in flight.
#[derive(Debug, Default)]
pub struct CopiesInFlight {
    /// To the host cache.
    pub offloads: u32,
    /// Back to the GPU.
    pub restores: u32,
}

/// **An executor that runs batches**: the operations that a batch scheduler needs. Each active
/// request has a request slot, named by a [`RequestSlot`]. The scheduler says how many steps each
/// batched request makes. The session knows whose the tokens are, what each request takes in, which
/// requests are over, and which slots are free for another request.
pub trait BatchExecutor: Executor {
    /// The active requests by slot, with the batches in flight.
    type ActiveRequests: Send + 'static;

    /// Makes room for `depth` records of at most `rows` batched requests each, and for
    /// `request_slots` requests. `cells`: the positions in a page.
    fn new_active_requests(
        &self,
        depth: usize,
        rows: usize,
        request_slots: u16,
        cells: u32,
    ) -> Option<Self::ActiveRequests>;

    /// By plan, how many groups of rows and how many requests with few rows a step may have, where
    /// the plan has lists of them; fewer entries than plans, or none, where the last ones have no
    /// lists. A scheduler deals out no more than they hold. Nothing rests on the answer: the
    /// session counts each step again before a launch and refuses one with more. `Err`: the lists
    /// of a plan do not fit each other, so nobody can go by them.
    fn row_lists(&self) -> Result<Vec<Option<RowListsWire>>, &'static str>;

    /// **Waits for the oldest batch in flight, reads its tokens, and may submit the next batch
    /// right after it**, in which each request goes on from its own token. So the devices do not
    /// wait for the clients: the tokens reach them in [`Self::deliver_completed_tokens`], which has
    /// to be called before this is called again.
    ///
    /// `next`: the plan of the next batch, and how many steps each batched request makes. `ends`
    /// gets the step at the end of each page that is filled. `joins`: whether a request slot is
    /// free. If one is, nothing is submitted when a request arrived meanwhile that could join the
    /// batch. If none is, nothing is submitted when a request arrived and the client of a request
    /// with a slot left.
    fn wait_and_maybe_submit(
        &mut self,
        s: &mut Self::ActiveRequests,
        next: Option<(u32, &[u32])>,
        joins: bool,
        ends: &mut Vec<PageEndWire>,
    ) -> Result<FollowingSubmission, CallErrWire>;

    /// **Delivers each token that was read to the request that it was computed for.** `js` gets an
    /// entry for each batched request. A request that ends here may be in the batch submitted
    /// meanwhile; that batch reports it as `over` once more. If nothing was read, nothing is done.
    fn deliver_completed_tokens(
        &mut self,
        s: &mut Self::ActiveRequests,
        js: &mut Vec<BatchedRequestResultWire>,
    ) -> Result<(), CallErrWire>;

    /// **Submits a batch of plan `plan`** and returns the number of its record. Batched request `p`
    /// makes `takes[p]` steps, and 0 leaves it out. `ends` gets the step at the end of each page
    /// that is filled.
    fn submit_batch(
        &mut self,
        s: &mut Self::ActiveRequests,
        plan: u32,
        takes: &[u32],
        ends: &mut Vec<PageEndWire>,
    ) -> Result<InvocationIdWire, BatchRefusedWire>;

    /// Gives the request of `root` a free request slot and the last batch index. `root`: what
    /// [`Executor::admit_waiting`] or [`Self::set_aside`] gave, by which the session finds the
    /// request ([`Executor::request_of`]) and its prompt. `room`: how many tokens its client can
    /// take. `None`: no slot is free, or the request no longer exists.
    fn try_admit_request(
        &self,
        s: &mut Self::ActiveRequests,
        root: StepIdWire,
        room: u32,
    ) -> Option<RequestSlot>;

    /// **Preempts the request in `request_slot`, to go on later.** Returns the root of a later run
    /// of its text, with which the request is admitted again ([`Self::try_admit_request`]). Its
    /// client keeps the tokens that it was given, and gets only the tokens after them. The request
    /// keeps the slot until [`Self::remove_request`].
    ///
    /// `None`, and nothing changed: an output of the request is on its way, it was given no token
    /// yet, it is over, or the session's rule is not fed its tokens. A request that was given no
    /// token can be admitted again by its old root, as long as the last token of its prompt did not
    /// go in: a run takes that in only once.
    ///
    /// This call and the next one have no default. With one, a session that forgot them would run a
    /// text from its beginning for a client that has some of it, and the client would get those
    /// tokens twice.
    fn set_aside(&mut self, s: &Self::ActiveRequests, request_slot: RequestSlot) -> Option<
        StepIdWire,
    >;

    /// How many tokens the client of the run at `root` was given before that run. They follow the
    /// prompt, and the run takes them in from the host, in pieces of their own. 0: it is a first
    /// run. `None`: there is no such request.
    fn emitted_token_count(&self, root: StepIdWire) -> Option<u64>;

    /// Swaps the batch indices `a` and `b`, so that the requests that run come first. Nothing else
    /// moves.
    fn swap_batched_requests(s: &mut Self::ActiveRequests, a: BatchIndex, b: BatchIndex);

    /// **Allocates pages for the request in `request_slot`**: the same number in each of `stores`,
    /// at least `pages.0` and at most `pages.1`, or none. No store is named twice. A request that
    /// has nothing there yet takes its slot in the session with them. `Some(n)`: the request has
    /// its slot, and `n` pages more in each of `stores`. `Some(0)` is said where `stores` is empty,
    /// and only there: the call then takes the slot alone. `None`: some store has fewer free or is
    /// not listed by [`Executor::shape`], or the unit for the recurrent state of a request that
    /// takes its slot is not free yet; then neither pages nor the slot are taken.
    fn try_allocate_pages(
        &mut self,
        s: &mut Self::ActiveRequests,
        request_slot: RequestSlot,
        stores: &[StoreIdWire],
        pages: (u32, u32),
    ) -> Option<u32>;

    /// How many pages of store `store` are free. `None`: [`Executor::shape`] lists no such store.
    fn free_page_count(&self, store: StoreIdWire) -> Option<usize>;

    /// Keeps the pages of prompts for later requests from now on. Call it at most once, before the
    /// first request comes. `Err`: why this session cannot. `how`: how the recurrent states of
    /// texts are kept, where the model keeps one for each request. It is advice: the answers are
    /// the same whatever it says.
    fn enable_prefix_reuse(&mut self, s: &mut Self::ActiveRequests, how: StatesKept) -> Result<
        (),
        &'static str,
    >;

    /// Looks up what the prefix cache has of the prompt of the request at `root`. The session keeps
    /// the hit for [`Self::resume_from_prefix`]. `now` is the time of this use: of the pages that
    /// no request reads, the least recently used are evicted first. Nothing else changes, so the
    /// hit is valid until a page is inserted or evicted. `None`: this session has no prefix cache,
    /// or there is no such request.
    fn lookup_prefix(&mut self, root: StepIdWire, now: u64) -> Option<PrefixLookup>;

    /// The number of equal tokens with which the prompts of the requests at `a` and `b` begin. 0 if
    /// there is no such request, or if this session keeps no prefixes.
    fn common_prefix_len(&self, a: StepIdWire, b: StepIdWire) -> u32;

    /// Lets the request in `request_slot`, which was admitted and ran nothing yet, resume after the
    /// prefix that was found for its root.
    fn resume_from_prefix(
        &mut self,
        s: &mut Self::ActiveRequests,
        request_slot: RequestSlot,
    ) -> PrefixReuse;

    /// Makes places for the states of `n` batched requests that end the next record where their
    /// state is to stay ([`Self::keep_recurrent_state`]), and returns how many there are. Kept
    /// states that nobody is about to read make room, the least recently used first. Call it before
    /// that record is submitted, while the one before it runs; the record takes none of these
    /// places. `way`: how many more batched requests leave a state in the middle of their text. For
    /// these no text's last state is dropped. `proposed`: how many more places the steps of that
    /// record want that may not count, beside those set aside for it. For these only states that
    /// are in the host's memory too are dropped.
    fn recurrent_state_places_for(
        &mut self,
        s: &mut Self::ActiveRequests,
        n: u32,
        way: u32,
        proposed: u32,
    ) -> u32;

    /// Begins to restore the request in `request_slot`, which was admitted and ran nothing yet. It
    /// gets a place for every page and state that it lacks up to where it could resume
    /// ([`PrefixLookup::restorable_tokens`]), and their copies are in flight or soon will be
    /// ([`PrefixReuse::Restoring`]). Any other answer: nothing was allocated, and the request may
    /// resume from what is on the device ([`Self::resume_from_prefix`]).
    fn begin_restore(
        &mut self,
        _s: &mut Self::ActiveRequests,
        _request_slot: RequestSlot,
    ) -> PrefixReuse {
        PrefixReuse::NotReused
    }

    /// **Makes room for what the request at `root` would restore**: evicts pages that nobody reads
    /// until `want` are free, or will be once what is in flight is over. The request's own pages
    /// stay, and a text is dropped for good only if it can have no copy. Returns how many pages
    /// were evicted, and how many are free or will be once the copies in flight end.
    fn make_room_for_restore(
        &mut self,
        _s: &mut Self::ActiveRequests,
        _root: StepIdWire,
        _want: usize,
    ) -> (usize, usize) {
        (0, 0)
    }

    /// **How many pages the request at `root` lacks in a store of which steps read only the last
    /// positions**, out of all that a restore would bring ([`PrefixLookup::restorable_tokens`]),
    /// for the store that lacks the most. It looks the prefix up again at time `now`, as
    /// [`Self::lookup_prefix`] does. [`Self::make_room_for_restore`] makes room there too, and
    /// [`Self::begin_restore`] takes places there. `None`: the session does not say, and the caller
    /// counts a whole window.
    fn missing_window_pages(&mut self, _root: StepIdWire, _now: u64) -> Option<usize> {
        None
    }

    /// **Submits a record that computes the next auxiliary input that the pieces `next` read and
    /// that has no unit yet.** It is of kind `kind`, computed by plan `plan`, in a store of `units`
    /// units. `next`: which rows of its prompt each request computes next, from the first to one
    /// past the last, in the order in which the requests are served.
    ///
    /// Returns the record's number. No client waits for tokens of it, and it ends like any other
    /// record ([`Executor::wait_for`]). Call it before those rows are submitted, until it returns
    /// `None`. Then every value of the first piece has a unit; the values of a later piece whose
    /// units the earlier pieces still read are computed after those. A session whose model takes no
    /// such value computes none.
    ///
    /// This call and the two after it have no default. With one, a session that forgot them would
    /// serve a request with an auxiliary input as if it had only tokens, and nobody would notice.
    fn values_for(
        &mut self,
        plan: u32,
        kind: AuxiliaryInputKind,
        units: u32,
        next: &[(ReqIdWire, u32, u32)],
    ) -> Result<Option<InvocationIdWire>, CallErrWire>;

    /// Whether every value of kind `kind` that the rows `from..to` of request `q`'s prompt read has
    /// a unit, so that a record of them may be submitted. Nothing changes.
    /// Asked only by a scheduler that was given plans for such inputs. An executor that refuses
    /// each request with one at its admission answers `true`.
    fn aux_inputs_ready(&self, q: ReqIdWire, from: u32, to: u32, kind: AuxiliaryInputKind) -> bool;

    /// Where the longest piece ends that begins at row `from` of request `q`'s prompt, goes no
    /// further than `to`, and reads no more than `units` values of kind `kind`. A longer one could
    /// not run.
    fn piece_end(
        &self,
        q: ReqIdWire,
        from: u32,
        to: u32,
        kind: AuxiliaryInputKind,
        units: u32,
    ) -> u32;

    /// **Submits one copy to the host cache**, after what was launched: at most `most` pages of a
    /// request that rests, from the end of its text backwards, with the states after them. The
    /// session chooses the request. Returns what the copy moves. That is nothing if this session
    /// has no host cache, if every resting request has a copy, or if `enough` pages are free or in
    /// the host cache too; the largest number switches that last test off.
    fn submit_offload(
        &mut self,
        _s: &mut Self::ActiveRequests,
        _most: u32,
        _enough: u32,
    ) -> TransferCounts {
        TransferCounts { pages: 0, recurrent_states: 0 }
    }

    /// **Submits one copy that restores pages that a request lacks**, or the state after the last
    /// of them, for the request in [`PrefixReuse::Restoring`] that has waited longest. Returns what
    /// the copy moves: nothing if every such request has all its copies in flight.
    fn submit_restore(&mut self, _s: &mut Self::ActiveRequests) -> TransferCounts {
        TransferCounts { pages: 0, recurrent_states: 0 }
    }

    /// Takes in every copy whose end the host sees by now, and waits for none. What a copy wrote
    /// counts, unless the copy was called off, and its places can be used again. Returns how many
    /// copies are still in flight: to the host cache, and back.
    ///
    /// `came` gets the request slots that have all that they lacked and may run, and, with `false`,
    /// those whose copy failed or whose place in the host cache holds something else by now: these
    /// have nothing left, and run their tokens again from what is on the device. A request that
    /// leaves calls its copy off ([`Self::remove_request`]). Its slot is named too, once no copy
    /// writes there, and is not free before.
    fn poll_transfers(
        &mut self,
        _s: &mut Self::ActiveRequests,
        _came: &mut Vec<(RequestSlot, bool)>,
    ) -> CopiesInFlight {
        CopiesInFlight { offloads: 0, restores: 0 }
    }

    /// How often a request went on without a step's token being known here, though the devices gave
    /// it, so that no later page of the request can be reused. A session that always learns its
    /// tokens says 0.
    fn texts_lost(&self, _s: &Self::ActiveRequests) -> u64 {
        0
    }

    /// How many copies of one page may be in flight at once in each direction, or one copy of as
    /// many pages. 0: this session has no host cache for what it keeps, and then none of the five
    /// calls above is made. Asked once, after [`Self::enable_prefix_reuse`].
    fn max_copies(&self) -> u32 {
        0
    }

    /// Keeps the state that the request in `request_slot` stands on for others; its next record
    /// writes another one. Call it where the request's last piece ends at the end of a page, after
    /// the launch of the record that runs that piece. `false`, and nothing changed: there is no
    /// place for one more, or the model keeps no states.
    fn keep_recurrent_state(
        &mut self,
        s: &mut Self::ActiveRequests,
        request_slot: RequestSlot,
    ) -> bool;

    /// Whether the last piece of a prompt can leave the state after its last whole page and go on
    /// in the same record, whichever plan takes it. The cache then has the state with that page,
    /// and no prompt has to stop there. Asked once, before the first request comes.
    fn keeps_mid_prompt_state(&self) -> bool {
        false
    }

    /// Says whether the request in `request_slot` may leave its state in that way (`_may`). Called
    /// for each request as it takes its slot, if [`Self::keeps_mid_prompt_state`] says yes. A
    /// request for which it was not called leaves none.
    fn set_leaves_recurrent_state(
        &mut self,
        _s: &mut Self::ActiveRequests,
        _request_slot: RequestSlot,
        _may: bool,
    ) {
    }

    /// How many batched requests of all records so far were to leave a state in that way and found
    /// no place for it.
    fn ways_unplaced(&self) -> u64 {
        0
    }

    /// How many kept states were dropped for others without a copy in the host cache. A request
    /// that goes on from such a state has to run its tokens again.
    fn states_evicted_without_offload(&self) -> u64 {
        0
    }

    /// Gives the cache each full page of a request slot whose tokens are all judged, once. Returns
    /// how many came in.
    fn cache_full_pages(&mut self, s: &mut Self::ActiveRequests, now: u64) -> usize;

    /// Makes the pages of the request in `request_slot` unfindable, with everything after them,
    /// because a value that was stored for its tokens is broken. The request itself goes on.
    fn invalidate_cached_prefix(&mut self, s: &mut Self::ActiveRequests, request_slot: RequestSlot);

    /// Evicts pages that nobody reads, the least recently used first, until each store that keeps
    /// every page has `want` free ones, and each store of which steps read only the last positions
    /// has `windowed_pages`, or will have them once the records in flight are over. Returns how
    /// many were evicted, and how many are then free or in flight in the store that has the fewest:
    /// of those that keep every page, and of the others. `None`: there is no store of that kind, or
    /// the session has no prefix cache.
    fn evict_for_room(
        &mut self,
        s: &mut Self::ActiveRequests,
        want: usize,
        windowed_pages: usize,
    ) -> (usize, (Option<usize>, Option<usize>));

    /// The pages of `request_slot` in store `store`, by their numbers there, including those that
    /// others read too. Empty if the request slots have no pages.
    fn request_pages(&self, store: StoreIdWire, request_slot: RequestSlot) -> &[u32];

    /// The tokens of the request in `request_slot`: its prompt and those that it was given, except
    /// for at most the last three. Empty: there is no such request slot.
    fn request_tokens(s: &Self::ActiveRequests, request_slot: RequestSlot) -> &[u32];

    /// Removes the request in `request_slot`, which was ended or preempted. Returns whether it had
    /// a batch index. With no record in flight its pages are free when this returns. A record in
    /// flight keeps those that it may read until it is over. If a record in flight has a part of
    /// this request, the slot and all its pages come back once that record's tokens were delivered
    /// ([`Self::deliver_completed_tokens`]). If a copy to or from the host's memory holds the slot,
    /// they come back once [`Self::poll_transfers`] saw the copy's end.
    fn remove_request(&mut self, s: &mut Self::ActiveRequests, request_slot: RequestSlot) -> bool;

    /// Notes that the client of `request_slot` can take `n` tokens, not counting those on their
    /// way.
    fn set_output_capacity(s: &mut Self::ActiveRequests, request_slot: RequestSlot, n: u32);

    /// Sets the proposed tokens after the last token of `request_slot`, for its next record only:
    /// the request then makes one more step for each, and takes them all in. It goes on from no
    /// more of them than were right. Called only where tokens are proposed. An executor that takes
    /// none in leaves them, and refuses the record.
    fn set_proposed_tokens(s: &mut Self::ActiveRequests, request_slot: RequestSlot, tokens: &[u32]);

    /// The tokens of the last record that came back: each token that its request goes on with, by
    /// request slot, in batch order; and the steps at the ends of the pages that requests filled
    /// with proposed tokens. Before [`Self::deliver_completed_tokens`] nothing is judged, so these
    /// are all the tokens that each request gave, including those after a proposed token that is
    /// not right.
    fn kept_tokens(
        s: &Self::ActiveRequests,
        token_ids: &mut Vec<(RequestSlot, u32)>,
        ends: &mut Vec<PageEndWire>,
    );

    /// The request slot of each batched request of the next batch.
    fn order(s: &Self::ActiveRequests) -> Vec<RequestSlot>;
}

/// Where clients submit requests. Threads share one.
pub trait RequestQueue: Send + Sync + 'static {
    /// The place where the answer to one request comes.
    type Answer: PendingAdmission;

    /// Submits request `r`. Never waits.
    fn ask(&self, r: RequestWire) -> Self::Answer;
}

/// The place where the answer to one request comes.
pub trait PendingAdmission {
    /// The stream of an admitted request.
    type Stream: ItemStream;

    /// Takes the answer, if it is there. Never waits.
    fn take(&mut self) -> Option<Result<Self::Stream, SubmitErrorWire>>;

    /// Gives the answer up: the request ends as one whose client left.
    fn give_up(self);
}

/// One request's items. Dropping it ends the request as one whose client left.
pub trait ItemStream: Send + 'static {
    /// The next item, if it is there. Never waits.
    fn try_next(&mut self) -> Option<StreamItemWire>;

    /// Asks the session to keep `number` until an item arrives, and to return it then, so that this
    /// client can be woken.
    fn wake_on(&mut self, number: WaitingClient);

    /// Ends the request because its text completed stop string `k`.
    fn stop(self, k: u32);
}

/// This lemma says nothing. It stands here because it names `ne`: without it Verus panics on this
/// crate (see the head of the file).
proof fn lemma_reaches_ne(a: TransferCounts, b: TransferCounts, r: bool)
    requires
        call_ensures(<TransferCounts as PartialEq>::ne, (&a, &b), r),
{
}

} // verus!
