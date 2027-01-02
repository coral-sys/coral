//! **The executor over a [`CompiledDevice`]**: one request, and one step on its way.
//!
//! **It has no clients.** The request is given as the executor is made, its answers stay here
//! ([`CompiledExecutor::answers`]), and whoever asks the queue is refused. It has no pages, no
//! prefix cache, no kept states, no auxiliary inputs, no proposed tokens and no preemption either:
//! where the interface asks for one it says so by the interface's own word for it.
use crate::device::{CompiledDevice, StepDone, SubmitFailed};
use coral_runtime_executor::{
    BatchExecutor, Executor, FollowingSubmission, HowMade, ItemStream, PendingAdmission,
    PrefixLookup, PrefixReuse, RequestQueue,
};
use coral_runtime_requests::{
    AdmittedRequestWire, AdmittedWire, AuxiliaryInputKind, BatchIndex, BatchRefusedWire,
    BatchedRequestResultWire, CallErrWire, CallRefusalWire, DeviceFaultWire, EndWire, FaultWire,
    InvocationIdWire, ModelInfo, PageEndWire, PassWire, ReqIdWire, RequestSlot, RequestWire,
    ServerEndReason, StatesKept, StepIdWire, StepSchemaWire, StoreIdWire, StreamItemWire,
    SubmitErrorWire, WaitingClient,
};
use vstd::prelude::*;

verus! {

/// The name of the one request's root.
fn is_root(step: StepIdWire) -> bool {
    step.session == 0 && step.slot == 0 && step.generation == 0
}

/// The name of the one request.
fn is_request(q: ReqIdWire) -> bool {
    q.session == 0 && q.number == 0
}

/// A queue that lets nobody in.
pub struct NoClients;

/// The answer to a request that was refused.
pub struct RequestRefused;

/// A stream that nobody ever gets: its invariant is false, so no checked code makes one.
pub struct NoStream {
    _none: (),
}

impl NoStream {
    #[verifier::type_invariant]
    spec fn is_there(&self) -> bool {
        false
    }
}

impl RequestQueue for NoClients {
    type Answer = RequestRefused;

    fn ask(&self, _r: RequestWire) -> RequestRefused {
        RequestRefused
    }
}

impl PendingAdmission for RequestRefused {
    type Stream = NoStream;

    fn take(&mut self) -> Option<Result<NoStream, SubmitErrorWire>> {
        Some(Err(SubmitErrorWire::Invalid))
    }

    fn give_up(self) {
    }
}

impl ItemStream for NoStream {
    fn try_next(&mut self) -> Option<StreamItemWire> {
        None
    }

    fn wake_on(&mut self, _number: WaitingClient) {
    }

    fn stop(self, _k: u32) {
    }
}

/// An executor over one device, with one request.
pub struct CompiledExecutor<D: CompiledDevice> {
    device: D,
    program: D::Program,
    /// The most tokens that the program takes in at once.
    tokens_per_step: u32,
    prompt: Vec<u32>,
    /// How many answers it is to get, and those that it got.
    max_new: u32,
    answers: Vec<u32>,
    /// It was handed to the controller.
    admitted: bool,
    ended: bool,
    /// Its state, if no step has it.
    state: Option<D::State>,
    running: Option<D::Running>,
    /// What the last step gave, until its batch takes it.
    token: Option<u32>,
    submitted: u64,
    finished: u64,
    /// Why it runs no more.
    fault: Option<FaultWire>,
}

/// That the device of this executor came to rest.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, which plain cargo does not see read"))]
pub struct CompiledClosed<D> {
    device: Ghost<D>,
}

/// The one request slot.
pub struct CompiledRequests {
    seated: bool,
    /// The request's prompt and its answers, and how many of these tokens went into a step.
    text: Vec<u32>,
    fed: usize,
    /// A step is on its way, or is over and was not delivered.
    in_flight: bool,
    /// What that step gave: a token, or none as some of the prompt is still to go in.
    came: Option<Option<u32>>,
}

/// Why no executor was made, and whether the device came to rest.
pub struct NotOpened {
    /// What the device said.
    pub why: DeviceFaultWire,
    /// `Ok`: it came to rest.
    pub closed: Result<(), DeviceFaultWire>,
}

/// The batch is refused, and nothing changed.
fn no_batch<T>(why: CallRefusalWire) -> Result<T, BatchRefusedWire> {
    Err(BatchRefusedWire::Refused(why))
}

impl<D: CompiledDevice> CompiledExecutor<D> {
    /// Loads the program on `device`, for one request that is to get `max_new` answers to `prompt`.
    /// `tokens_per_step`: the most tokens that the program takes in at once.
    pub fn open(
        device: D,
        image: &[u8],
        tokens_per_step: u32,
        prompt: Vec<u32>,
        max_new: u32,
    ) -> Result<Self, NotOpened> {
        let mut device = device;
        match device.load(image) {
            Err(why) => Err(NotOpened { why, closed: device.close() }),
            Ok(program) => Ok(
                CompiledExecutor {
                    device,
                    program,
                    tokens_per_step,
                    prompt,
                    max_new,
                    answers: Vec::new(),
                    admitted: false,
                    ended: false,
                    state: None,
                    running: None,
                    token: None,
                    submitted: 0,
                    finished: 0,
                    fault: None,
                },
            ),
        }
    }

    /// The answers that were delivered.
    pub fn answers(&self) -> &[u32] {
        self.answers.as_slice()
    }

    /// It stops, for the device's `why` if it did not stop before. For what it stopped.
    fn stop(&mut self, why: DeviceFaultWire) -> FaultWire {
        let why = match self.fault {
            Some(first) => first,
            None => FaultWire::Device { cause: Some(why) },
        };
        self.fault = Some(why);
        why
    }

    /// Waits for the step on its way. Only advances `finished` on `Ok`, so a failed step never
    /// counts as completed and poisons the executor for good.
    fn take_in(&mut self) -> Result<(), CallErrWire> {
        if let Some(why) = self.fault {
            return Err(CallErrWire::Stopped(why));
        }
        let mut running = None;
        core::mem::swap(&mut running, &mut self.running);
        let Some(running) = running else {
            return Ok(());
        };
        match self.device.finish(running) {
            Ok(StepDone { state, next_token }) => {
                self.finished = self.submitted;
                self.state = Some(state);
                self.token = Some(next_token);
                Ok(())
            },
            Err(why) => Err(CallErrWire::Stopped(self.stop(why))),
        }
    }

    /// Hands a step to the device, on the state that the step before it left, or on an empty one.
    fn start(&mut self, tokens: &[u32], is_first: bool) -> Result<
        InvocationIdWire,
        BatchRefusedWire,
    > {
        if self.submitted == u64::MAX {
            return no_batch(CallRefusalWire::OutOfRange);
        }
        let number = self.submitted + 1;
        let mut state = None;
        core::mem::swap(&mut state, &mut self.state);
        let state = match state {
            Some(state) => state,
            None if is_first => match self.device.make_empty_state() {
                Ok(state) => state,
                Err(why) => {
                    return Err(BatchRefusedWire::Stopped(self.stop(why)));
                },
            },
            None => {
                return no_batch(CallRefusalWire::NotStored);
            },
        };
        match self.device.submit(&self.program, state, tokens) {
            Ok(running) => {
                self.running = Some(running);
                self.submitted = number;
                Ok(InvocationIdWire(number))
            },
            // This skeleton tries nothing again: what the device refuses stops it, with the
            // device's reason.
            Err(SubmitFailed::Refused(_, why)) | Err(SubmitFailed::Uncertain(why)) => Err(
                BatchRefusedWire::Stopped(self.stop(why)),
            ),
        }
    }
}

impl<D: CompiledDevice> Executor for CompiledExecutor<D> {
    type Client = NoClients;

    type Closed = CompiledClosed<D>;

    /// `c` is of this very device. (`whole` keeps its default, `true`, which says nothing.)
    closed spec fn closed_by(&self, c: CompiledClosed<D>) -> bool {
        c.device@ == self.device
    }

    fn broken(&self) -> Option<FaultWire> {
        self.fault
    }

    fn intake(&self) -> Option<NoClients> {
        Some(NoClients)
    }

    /// It serves no client a model.
    fn model_info(&self) -> Option<ModelInfo> {
        None
    }

    fn give_up(&mut self) {
        if self.fault.is_none() {
            self.fault = Some(FaultWire::GivenUp);
        }
    }

    fn shutdown(&mut self, _why: ServerEndReason) -> Vec<WaitingClient> {
        self.ended = true;
        Vec::new()
    }

    fn close(self) -> Result<CompiledClosed<D>, FaultWire> {
        let ghost given = self.device;
        let mut device = self.device;
        if let Some(running) = self.running {
            let _last = device.finish(running);
        }
        match device.close() {
            Ok(()) => Ok(CompiledClosed { device: Ghost(given) }),
            Err(why) => Err(FaultWire::Device { cause: Some(why) }),
        }
    }

    /// Hands over the one request, once.
    fn admit_waiting(&mut self) -> AdmittedWire {
        let mut requests = Vec::new();
        if !self.admitted && !self.ended && self.prompt.len() > 0 && self.max_new > 0 {
            self.admitted = true;
            let root = StepIdWire { session: 0, slot: 0, generation: 0 };
            // No client asked for it, so it has no label.
            requests.push(AdmittedRequestWire { root, label: 0 });
        }
        AdmittedWire { requests, wake: Vec::new() }
    }

    fn request_of(&self, step: StepIdWire) -> Option<ReqIdWire> {
        if is_root(step) {
            Some(ReqIdWire { session: 0, number: 0 })
        } else {
            None
        }
    }

    fn is_live(&self, q: ReqIdWire) -> bool {
        is_request(q) && self.admitted && !self.ended
    }

    fn end_request(&mut self, q: ReqIdWire, _why: ServerEndReason) -> Option<WaitingClient> {
        if is_request(q) {
            self.ended = true;
        }
        None
    }

    /// There is no client, so nobody waits for a token.
    fn deliver_tokens(&mut self, _wake: &mut Vec<WaitingClient>) -> bool {
        true
    }

    /// It has no step graph: one edge, on which a step follows the one before it, and no store.
    fn shape(&self) -> Option<StepSchemaWire> {
        Some(StepSchemaWire { edges: vec![0], chain: 0, feed: None, stores: Vec::new() })
    }

    fn propose(&mut self, _pass: &PassWire) -> Result<InvocationIdWire, CallErrWire> {
        Err(CallErrWire::Refused(CallRefusalWire::Unsupported))
    }

    fn proposals(&self, _invocation: InvocationIdWire) -> Option<Vec<u8>> {
        None
    }

    fn wait_for(&mut self, invocation: InvocationIdWire) -> Result<(), CallErrWire> {
        if let Some(why) = self.fault {
            Err(CallErrWire::Stopped(why))
        } else if invocation.0 > self.submitted {
            Err(CallErrWire::Refused(CallRefusalWire::NotLive))
        } else if invocation.0 <= self.finished {
            Ok(())
        } else {
            self.take_in()
        }
    }

    /// It cannot look at the device without waiting, so it says `Ok(false)` of a step that no wait
    /// took in yet.
    fn try_wait_for(&mut self, invocation: InvocationIdWire) -> Result<bool, CallErrWire> {
        if let Some(why) = self.broken() {
            Err(CallErrWire::Stopped(why))
        } else if invocation.0 > self.submitted {
            Err(CallErrWire::Refused(CallRefusalWire::NotLive))
        } else {
            Ok(invocation.0 <= self.finished)
        }
    }

    fn fitting(&self, _tokens: &[u32]) -> usize {
        0
    }

    fn can_reserve(&self, _q: ReqIdWire) -> bool {
        true
    }

    fn input_token_count(&self, root: StepIdWire) -> Option<u64> {
        if is_root(root) {
            Some(self.prompt.len() as u64)
        } else {
            None
        }
    }

    fn max_places(&self, root: StepIdWire) -> Option<u64> {
        if is_root(root) {
            Some((self.prompt.len() as u64).saturating_add(self.max_new.saturating_sub(1) as u64))
        } else {
            None
        }
    }

    fn drop_step(&mut self, step: StepIdWire) -> Result<(), CallErrWire> {
        if is_root(step) {
            Ok(())
        } else {
            Err(CallErrWire::Refused(CallRefusalWire::NotLive))
        }
    }
}

impl<D: CompiledDevice> BatchExecutor for CompiledExecutor<D> {
    type ActiveRequests = CompiledRequests;

    /// One request slot, and one step on its way.
    fn new_active_requests(&self, depth: usize, _rows: usize, slots: u16, _cells: u32) -> Option<
        CompiledRequests,
    > {
        if depth != 1 || slots != 1 {
            return None;
        }
        Some(
            CompiledRequests {
                seated: false,
                text: Vec::new(),
                fed: 0,
                in_flight: false,
                came: None,
            },
        )
    }

    fn try_admit_request(&self, s: &mut CompiledRequests, root: StepIdWire, _room: u32) -> Option<
        RequestSlot,
    > {
        if s.seated || !is_root(root) || self.ended || self.submitted > 0 {
            return None;
        }
        s.seated = true;
        s.text = self.prompt.clone();
        Some(RequestSlot(0))
    }

    /// Its one plan, 0, is the program.
    fn submit_batch(
        &mut self,
        s: &mut CompiledRequests,
        plan: u32,
        takes: &[u32],
        ends: &mut Vec<PageEndWire>,
    ) -> Result<InvocationIdWire, BatchRefusedWire> {
        ends.clear();
        if let Some(why) = self.fault {
            return Err(BatchRefusedWire::Stopped(why));
        }
        if self.running.is_some() {
            return Err(BatchRefusedWire::Busy);
        }
        if !s.seated || takes.len() != 1 || takes[0] == 0 {
            return Err(BatchRefusedWire::InvalidStepCounts);
        }
        if plan != 0 || takes[0] > self.tokens_per_step {
            return no_batch(CallRefusalWire::OutOfRange);
        }
        if self.ended {
            return no_batch(CallRefusalWire::NotLive);
        }
        let take = takes[0] as usize;
        if s.in_flight || s.fed > s.text.len() || take > s.text.len() - s.fed {
            return Err(BatchRefusedWire::RequestCannotStep(0));
        }
        let tokens = vstd::slice::slice_subrange(s.text.as_slice(), s.fed, s.fed + take);
        let sent = self.start(tokens, s.fed == 0);
        if sent.is_ok() {
            s.fed += take;
            s.in_flight = true;
        }
        sent
    }

    /// It takes in the step on its way. It never submits the next one here: the token of this one
    /// would have to go in, and it is not delivered yet.
    fn wait_and_maybe_submit(
        &mut self,
        s: &mut CompiledRequests,
        next: Option<(u32, &[u32])>,
        _joins: bool,
        ends: &mut Vec<PageEndWire>,
    ) -> Result<FollowingSubmission, CallErrWire> {
        ends.clear();
        if let Some(why) = self.fault {
            s.came = None;
            s.in_flight = false;
            return Err(CallErrWire::Stopped(why));
        }
        if !s.in_flight || s.came.is_some() {
            return Ok(FollowingSubmission::NotSubmitted);
        }
        if let Err(e) = self.take_in() {
            s.came = None;
            s.in_flight = false;
            return Err(e);
        }
        let mut token = None;
        core::mem::swap(&mut token, &mut self.token);
        s.came = Some(
            if s.fed == s.text.len() {
                token
            } else {
                None
            },
        );
        Ok(
            if next.is_some() {
                FollowingSubmission::Attempted(
                    no_batch(CallRefusalWire::NotCompleted),
                    HowMade::Never,
                )
            } else {
                FollowingSubmission::NotSubmitted
            },
        )
    }

    fn deliver_completed_tokens(
        &mut self,
        s: &mut CompiledRequests,
        js: &mut Vec<BatchedRequestResultWire>,
    ) -> Result<(), CallErrWire> {
        if let Some(why) = self.fault {
            s.came = None;
            s.in_flight = false;
            return Err(CallErrWire::Stopped(why));
        }
        let Some(came) = s.came else {
            return Ok(());
        };
        s.came = None;
        s.in_flight = false;
        let over = self.ended;
        let mut j = BatchedRequestResultWire {
            request_slot: RequestSlot(0),
            token_id: None,
            ended: None,
            wake: None,
            over,
            good: true,
        };
        if let Some(token) = came {
            if !over {
                j.token_id = Some(token);
                s.text.push(token);
                self.answers.push(token);
                if self.answers.len() >= self.max_new as usize {
                    self.ended = true;
                    j.ended = Some(EndWire::Done);
                }
            }
        }
        if self.ended {
            s.seated = false;
        }
        js.push(j);
        Ok(())
    }

    fn order(s: &CompiledRequests) -> Vec<RequestSlot> {
        if s.seated {
            vec![RequestSlot(0)]
        } else {
            Vec::new()
        }
    }

    fn remove_request(&mut self, s: &mut CompiledRequests, _slot: RequestSlot) -> bool {
        let was = s.seated;
        s.seated = false;
        was
    }

    /// There is no client whose room could run out.
    fn set_output_capacity(_s: &mut CompiledRequests, _slot: RequestSlot, _n: u32) {
    }

    fn request_tokens(s: &CompiledRequests, _slot: RequestSlot) -> &[u32] {
        s.text.as_slice()
    }

    /// There is one request, so nothing changes places.
    fn swap_batched_requests(_s: &mut CompiledRequests, _a: BatchIndex, _b: BatchIndex) {
    }

    fn kept_tokens(
        s: &CompiledRequests,
        token_ids: &mut Vec<(RequestSlot, u32)>,
        ends: &mut Vec<PageEndWire>,
    ) {
        token_ids.clear();
        ends.clear();
        if let Some(Some(token)) = s.came {
            token_ids.push((RequestSlot(0), token));
        }
    }

    // What follows it does not have.
    fn set_aside(&mut self, _s: &CompiledRequests, _slot: RequestSlot) -> Option<StepIdWire> {
        None
    }

    fn emitted_token_count(&self, root: StepIdWire) -> Option<u64> {
        if is_root(root) {
            Some(0)
        } else {
            None
        }
    }

    /// It has no store, so there are no pages to take: a request that sits has its slot already.
    fn try_allocate_pages(
        &mut self,
        s: &mut CompiledRequests,
        _slot: RequestSlot,
        stores: &[StoreIdWire],
        _pages: (u32, u32),
    ) -> Option<u32> {
        if s.seated && stores.is_empty() {
            Some(0)
        } else {
            None
        }
    }

    fn free_page_count(&self, _store: StoreIdWire) -> Option<usize> {
        None
    }

    fn request_pages(&self, _store: StoreIdWire, _slot: RequestSlot) -> &[u32] {
        &[]
    }

    /// There is no store of either kind.
    fn evict_for_room(&mut self, _s: &mut CompiledRequests, _want: usize, _windowed: usize) -> (
        usize,
        (Option<usize>, Option<usize>),
    ) {
        (0, (None, None))
    }

    fn enable_prefix_reuse(&mut self, _s: &mut CompiledRequests, _how: StatesKept) -> Result<
        (),
        &'static str,
    > {
        Err("a compiled executor keeps nothing of a request for a later one")
    }

    fn lookup_prefix(&mut self, _root: StepIdWire, _now: u64) -> Option<PrefixLookup> {
        None
    }

    fn common_prefix_len(&self, _a: StepIdWire, _b: StepIdWire) -> u32 {
        0
    }

    fn resume_from_prefix(&mut self, _s: &mut CompiledRequests, _slot: RequestSlot) -> PrefixReuse {
        PrefixReuse::NotReused
    }

    fn cache_full_pages(&mut self, _s: &mut CompiledRequests, _now: u64) -> usize {
        0
    }

    fn invalidate_cached_prefix(&mut self, _s: &mut CompiledRequests, _slot: RequestSlot) {
    }

    fn recurrent_state_places_for(
        &mut self,
        _s: &mut CompiledRequests,
        _n: u32,
        _way: u32,
        _proposed: u32,
    ) -> u32 {
        0
    }

    fn keep_recurrent_state(&mut self, _s: &mut CompiledRequests, _slot: RequestSlot) -> bool {
        false
    }

    fn values_for(
        &mut self,
        _plan: u32,
        _kind: AuxiliaryInputKind,
        _units: u32,
        _next: &[(ReqIdWire, u32, u32)],
    ) -> Result<Option<InvocationIdWire>, CallErrWire> {
        Err(CallErrWire::Refused(CallRefusalWire::Unsupported))
    }

    /// True of its one request, which has a prompt alone.
    fn aux_inputs_ready(
        &self,
        _q: ReqIdWire,
        _from: u32,
        _to: u32,
        _kind: AuxiliaryInputKind,
    ) -> bool {
        true
    }

    fn piece_end(
        &self,
        _q: ReqIdWire,
        _from: u32,
        to: u32,
        _kind: AuxiliaryInputKind,
        _units: u32,
    ) -> u32 {
        to
    }

    /// It takes no proposed token ([`Executor::fitting`]), and this call has no word for a refusal.
    fn set_proposed_tokens(_s: &mut CompiledRequests, _slot: RequestSlot, _tokens: &[u32]) {
    }
}

} // verus!
