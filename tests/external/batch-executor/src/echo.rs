//! The executor: all of its state is in this process, behind one lock.
use coral_server_worker::wire::tensor::{of_u32s, words};
use coral_server_worker::wire::{
    AdmittedRequestWire, AdmittedWire, AuxiliaryInputKind, BatchIndex, BatchRefusedWire,
    BatchedRequestResultWire, CallErrWire, CallRefusalWire, ChunkWire, EndWire, FaultWire,
    InvocationIdWire, ModelInfo, NamedTensorWire, PageEndWire, PassWire, ReqIdWire, RequestSlot,
    RowListsWire, RequestWire, RuleInfo, ServerEndReason, StatesKept, StepIdWire, StepSchemaWire,
    StoreIdWire, StreamItemWire, SubmitErrorWire, WaitingClient,
};
use coral_server_worker::{
    BatchExecutor, Executor, FollowingSubmission, HowMade, ItemStream, PendingAdmission,
    PrefixLookup, PrefixReuse, RequestQueue,
};
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// The most tokens of one request, its prompt's and its answer's.
pub const MAX_TOKENS: u32 = 1 << 12;

/// **An executor that answers a prompt with the prompt**, from its first token on and round again,
/// for as many tokens as were asked for. It has no device: a batch is over when it was submitted.
#[derive(Clone)]
pub struct Echo(Arc<Mutex<State>>);

/// Its clients' end.
pub struct Queue(Echo);

/// An answer to come: whether the request is let in.
pub struct Answer(Option<Items>);

/// The items of a request. Dropping it ends the request.
pub struct Items {
    of: Echo,
    q: u64,
}

#[derive(Default)]
struct State {
    /// The requests by number, in the order in which they were asked.
    requests: BTreeMap<u64, Request>,
    asked: u64,
    /// Nobody is let in before this many wait.
    first: usize,
    /// The batches that were submitted, and the most requests in one.
    batches: u64,
    largest: usize,
    stopped: bool,
}

/// How far the engine is with a request.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Waits,
    Runs,
    Over,
}

struct Request {
    prompt: Vec<u32>,
    most: u32,
    stage: Stage,
    refused: Option<SubmitErrorWire>,
    /// What the asker calls it, given back as it is let in.
    label: u64,
    /// The client left.
    left: bool,
    /// The scheduler still holds its root.
    rooted: bool,
    given: u32,
    items: VecDeque<StreamItemWire>,
    /// The number of the client that sleeps until an item comes.
    sleeper: Option<WaitingClient>,
}

impl Request {
    /// It takes one step for each token but the last of its answer, which goes in no more.
    fn steps(&self) -> u32 {
        self.prompt.len() as u32 + self.most - 1
    }

    fn end(&mut self, why: EndWire) -> Option<WaitingClient> {
        self.stage = Stage::Over;
        self.items.push_back(StreamItemWire::End(why));
        self.sleeper.take()
    }

    /// Gives the client its next token. Returns the token, and how the request ended with it.
    fn give(&mut self) -> (u32, Option<EndWire>) {
        let token = self.prompt[self.given as usize % self.prompt.len()];
        self.items.push_back(StreamItemWire::Chunk(ChunkWire {
            at: self.given.into(),
            data: of_u32s(&[token]),
            settled: true,
        }));
        self.given += 1;
        (token, (self.given == self.most).then_some(EndWire::Done))
    }
}

/// The request in a slot, and how many of its steps were submitted.
#[derive(Clone, Copy)]
struct Seat {
    q: u64,
    at: u32,
}

/// One request of a batch, and whether it gives a token there.
struct Part {
    slot: RequestSlot,
    q: u64,
    gives: bool,
}

/// The request slots, and the one batch that may be in flight.
pub struct Slots {
    seats: Vec<Option<Seat>>,
    /// The slot at each batch index.
    order: Vec<RequestSlot>,
    /// How many tokens the client of each slot can take.
    room: Vec<u32>,
    in_flight: Option<Vec<Part>>,
    /// The batch that was waited for, and whose tokens nobody has yet.
    read: Option<Vec<Part>>,
}

impl Slots {
    /// Empties `slot`. Whether somebody sat there.
    fn empty(&mut self, slot: RequestSlot) -> bool {
        self.order.retain(|s| *s != slot);
        self.seats[slot.index()].take().is_some()
    }

    /// A batch that is not judged yet has a part of `slot`.
    fn runs(&self, slot: RequestSlot) -> bool {
        let parts = self.in_flight.iter().chain(&self.read).flatten();
        parts.into_iter().any(|p| p.slot == slot)
    }
}

fn refused<T>(why: CallRefusalWire) -> Result<T, CallErrWire> {
    Err(CallErrWire::Refused(why))
}

fn root(q: u64) -> StepIdWire {
    StepIdWire {
        session: 0,
        slot: q,
        generation: 0,
    }
}

fn request_id(number: u64) -> ReqIdWire {
    ReqIdWire { session: 0, number }
}

impl State {
    fn rooted(&self, step: StepIdWire) -> Option<&Request> {
        self.requests.get(&step.slot).filter(|r| r.rooted)
    }

    fn live(&self, q: u64) -> Option<&Request> {
        self.requests
            .get(&q)
            .filter(|r| r.stage == Stage::Runs && !r.left)
    }

    /// Forgets a request that is over once nobody holds it.
    fn forget(&mut self, q: u64) {
        let gone = |r: &Request| r.left && !r.rooted && r.stage != Stage::Runs;
        if self.requests.get(&q).is_some_and(gone) {
            self.requests.remove(&q);
        }
    }

    fn waits(&self) -> usize {
        let waits = |r: &&Request| r.stage == Stage::Waits && !r.left;
        self.requests.values().filter(waits).count()
    }
}

impl Echo {
    /// It lets nobody in before `first` requests wait, so that these run together.
    pub fn new(first: usize) -> Self {
        Echo(Arc::new(Mutex::new(State {
            first,
            ..State::default()
        })))
    }

    /// The most requests that one batch had so far.
    pub fn largest_batch(&self) -> usize {
        self.state().largest
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The words of the tensor `name`. None, if it is not there or has words that are no `u32`.
fn list(all: &[NamedTensorWire], name: &str) -> Vec<u32> {
    let found = all.iter().find(|t| t.name == name);
    found
        .and_then(|t| words(&t.data)?.map(|w| u32::try_from(w).ok()).collect())
        .unwrap_or_default()
}

impl RequestQueue for Queue {
    type Answer = Answer;

    fn ask(&self, r: RequestWire) -> Answer {
        let prompt = list(&r.inputs, "prompt");
        let most = list(&r.params, "max_new").first().copied().unwrap_or(0);
        let asked = prompt.len() as u64 + u64::from(most);
        let why = match () {
            () if r.rule != 0 || prompt.is_empty() || most == 0 => Some(SubmitErrorWire::Invalid),
            () if asked > MAX_TOKENS.into() => Some(SubmitErrorWire::TooLarge {
                asked,
                limit: MAX_TOKENS.into(),
            }),
            () => None,
        };
        let mut all = self.0.state();
        all.asked += 1;
        let q = all.asked;
        let request = Request {
            prompt,
            most,
            stage: why.map_or(Stage::Waits, |_| Stage::Over),
            refused: why,
            label: r.label,
            left: false,
            rooted: false,
            given: 0,
            items: VecDeque::new(),
            sleeper: None,
        };
        all.requests.insert(q, request);
        Answer(Some(Items {
            of: self.0.clone(),
            q,
        }))
    }
}

impl PendingAdmission for Answer {
    type Stream = Items;

    fn take(&mut self) -> Option<Result<Items, SubmitErrorWire>> {
        let waiting = self.0.as_ref()?;
        let (stage, refused) = {
            let all = waiting.of.state();
            let r = all.requests.get(&waiting.q)?;
            (r.stage, r.refused)
        };
        if stage == Stage::Waits {
            return None;
        }
        let items = self.0.take()?;
        Some(refused.map_or(Ok(items), Err))
    }

    // Dropping the items ends the request.
    fn give_up(self) {}
}

impl ItemStream for Items {
    fn try_next(&mut self) -> Option<StreamItemWire> {
        let mut all = self.of.state();
        all.requests.get_mut(&self.q)?.items.pop_front()
    }

    fn wake_on(&mut self, number: WaitingClient) {
        if let Some(r) = self.of.state().requests.get_mut(&self.q) {
            r.sleeper = Some(number);
        }
    }

    // Dropping it ends the request.
    fn stop(self, _k: u32) {}
}

impl Drop for Items {
    fn drop(&mut self) {
        let mut all = self.of.state();
        if let Some(r) = all.requests.get_mut(&self.q) {
            r.left = true;
        }
        all.forget(self.q);
    }
}

impl Executor for Echo {
    type Client = Queue;
    type Closed = ();

    fn broken(&self) -> Option<FaultWire> {
        self.state().stopped.then_some(FaultWire::GivenUp)
    }

    fn intake(&self) -> Option<Queue> {
        Some(Queue(self.clone()))
    }

    fn model_info(&self) -> Option<ModelInfo> {
        Some(ModelInfo {
            name: b"echo".to_vec(),
            rules: vec![RuleInfo {
                id: "example/echo".into(),
                words: Vec::new(),
            }],
            max_request_tokens: MAX_TOKENS.into(),
            width: 1,
        })
    }

    fn give_up(&mut self) {
        self.state().stopped = true;
    }

    fn shutdown(&mut self, _why: ServerEndReason) -> Vec<WaitingClient> {
        let mut all = self.state();
        let why = if all.stopped {
            EndWire::Fault
        } else {
            EndWire::Shutdown
        };
        let mut wake = Vec::new();
        for r in all.requests.values_mut() {
            match r.stage {
                Stage::Waits => {
                    r.stage = Stage::Over;
                    r.refused = Some(SubmitErrorWire::Faulted);
                }
                Stage::Runs => wake.extend(r.end(why)),
                Stage::Over => {}
            }
        }
        wake
    }

    fn close(self) -> Result<(), FaultWire> {
        Ok(())
    }

    fn admit_waiting(&mut self) -> AdmittedWire {
        let mut all = self.state();
        let mut requests = Vec::new();
        if all.waits() >= all.first {
            all.first = 0;
            for (q, r) in &mut all.requests {
                if r.stage == Stage::Waits && !r.left {
                    (r.stage, r.rooted) = (Stage::Runs, true);
                    requests.push(AdmittedRequestWire {
                        root: root(*q),
                        label: r.label,
                    });
                }
            }
        }
        // The loop wakes who waits for an answer.
        AdmittedWire {
            requests,
            wake: Vec::new(),
        }
    }

    fn request_of(&self, step: StepIdWire) -> Option<ReqIdWire> {
        self.state().rooted(step).map(|_| request_id(step.slot))
    }

    fn is_live(&self, q: ReqIdWire) -> bool {
        self.state().live(q.number).is_some()
    }

    fn end_request(&mut self, q: ReqIdWire, why: ServerEndReason) -> Option<WaitingClient> {
        let why = match why {
            ServerEndReason::Cancelled => EndWire::Cancelled,
            ServerEndReason::Stopped => EndWire::Shutdown,
            ServerEndReason::Unserved => EndWire::Unserved,
        };
        let mut all = self.state();
        let r = all.requests.get_mut(&q.number);
        let wake = r.filter(|r| r.stage == Stage::Runs)?.end(why);
        all.forget(q.number);
        wake
    }

    // A token is with its client as soon as it was judged.
    fn deliver_tokens(&mut self, _wake: &mut Vec<WaitingClient>) -> bool {
        true
    }

    fn shape(&self) -> Option<StepSchemaWire> {
        Some(StepSchemaWire {
            edges: vec![0],
            chain: 0,
            feed: None,
            stores: Vec::new(),
        })
    }

    fn propose(&mut self, _pass: &PassWire) -> Result<InvocationIdWire, CallErrWire> {
        refused(CallRefusalWire::Unsupported)
    }

    fn proposals(&self, _invocation: InvocationIdWire) -> Option<Vec<u8>> {
        None
    }

    fn wait_for(&mut self, invocation: InvocationIdWire) -> Result<(), CallErrWire> {
        self.try_wait_for(invocation).map(|_over| ())
    }

    // A batch is over when it was submitted, so nobody ever waits.
    fn try_wait_for(&mut self, invocation: InvocationIdWire) -> Result<bool, CallErrWire> {
        let all = self.state();
        if all.stopped {
            Err(CallErrWire::Stopped(FaultWire::GivenUp))
        } else if invocation.0 <= all.batches {
            Ok(true)
        } else {
            refused(CallRefusalWire::NotLive)
        }
    }

    fn fitting(&self, tokens: &[u32]) -> usize {
        tokens.len()
    }

    fn can_reserve(&self, _q: ReqIdWire) -> bool {
        true
    }

    fn input_token_count(&self, root: StepIdWire) -> Option<u64> {
        self.state().rooted(root).map(|r| r.prompt.len() as u64)
    }

    fn max_places(&self, root: StepIdWire) -> Option<u64> {
        self.state().rooted(root).map(|r| r.steps().into())
    }

    fn drop_step(&mut self, step: StepIdWire) -> Result<(), CallErrWire> {
        let mut all = self.state();
        let r = all.requests.get_mut(&step.slot).filter(|r| r.rooted);
        let Some(r) = r else {
            return refused(CallRefusalWire::NotLive);
        };
        r.rooted = false;
        all.forget(step.slot);
        Ok(())
    }
}

impl BatchExecutor for Echo {
    type ActiveRequests = Slots;

    /// Its batches have room for any split of their rows.
    fn row_lists(&self) -> Result<Vec<Option<RowListsWire>>, &'static str> {
        Ok(vec![])
    }

    fn new_active_requests(
        &self,
        _depth: usize,
        _rows: usize,
        request_slots: u16,
        _cells: u32,
    ) -> Option<Slots> {
        Some(Slots {
            seats: vec![None; request_slots.into()],
            order: Vec::new(),
            room: vec![0; request_slots.into()],
            in_flight: None,
            read: None,
        })
    }

    fn wait_and_maybe_submit(
        &mut self,
        s: &mut Slots,
        next: Option<(u32, &[u32])>,
        joins: bool,
        ends: &mut Vec<PageEndWire>,
    ) -> Result<FollowingSubmission, CallErrWire> {
        s.read = s.in_flight.take();
        let somebody_asks = self.state().waits() > 0;
        Ok(match next {
            Some((plan, takes)) if s.read.is_some() && !(joins && somebody_asks) => {
                FollowingSubmission::Attempted(
                    self.submit_batch(s, plan, takes, ends),
                    HowMade::Never,
                )
            }
            _ => FollowingSubmission::NotSubmitted,
        })
    }

    fn deliver_completed_tokens(
        &mut self,
        s: &mut Slots,
        js: &mut Vec<BatchedRequestResultWire>,
    ) -> Result<(), CallErrWire> {
        let mut all = self.state();
        for Part { slot, q, gives } in s.read.take().into_iter().flatten() {
            let mut result = BatchedRequestResultWire {
                request_slot: slot,
                token_id: None,
                ended: None,
                wake: None,
                over: false,
                good: true,
            };
            let r = all.requests.get_mut(&q);
            match r.filter(|r| r.stage == Stage::Runs) {
                None => result.over = true,
                Some(r) if gives => {
                    let (token, end) = r.give();
                    (result.token_id, result.ended) = (Some(token), end);
                    result.wake = r.sleeper.take();
                    if let Some(end) = end {
                        r.end(end);
                    }
                }
                Some(_) => {}
            }
            // A request that is over has no slot any more.
            let its = s.seats[slot.index()].is_some_and(|seat| seat.q == q);
            if its && (result.over || result.ended.is_some()) {
                s.empty(slot);
            }
            js.push(result);
        }
        Ok(())
    }

    fn submit_batch(
        &mut self,
        s: &mut Slots,
        _plan: u32,
        takes: &[u32],
        ends: &mut Vec<PageEndWire>,
    ) -> Result<InvocationIdWire, BatchRefusedWire> {
        // No request is as long as a page.
        ends.clear();
        if s.in_flight.is_some() {
            return Err(BatchRefusedWire::Busy);
        }
        if takes.len() != s.order.len() || takes.iter().all(|n| *n == 0) {
            return Err(BatchRefusedWire::InvalidStepCounts);
        }
        let mut all = self.state();
        let mut parts = Vec::new();
        for (at, (slot, take)) in s.order.iter().zip(takes).enumerate() {
            if *take == 0 {
                continue;
            }
            let cannot = BatchRefusedWire::RequestCannotStep(at);
            let seat = s.seats[slot.index()].ok_or(cannot)?;
            let r = all
                .live(seat.q)
                .ok_or(BatchRefusedWire::Refused(CallRefusalWire::NotLive))?;
            let (prompt, to) = (r.prompt.len() as u32, seat.at + take);
            // A piece of the prompt, or the one token that it was given last.
            let fits = to <= prompt || seat.at >= prompt && *take == 1 && to <= r.steps();
            let gives = to >= prompt;
            if !fits || gives && s.room[slot.index()] == 0 {
                return Err(cannot);
            }
            parts.push(Part {
                slot: *slot,
                q: seat.q,
                gives,
            });
        }
        for (slot, take) in s.order.iter().zip(takes) {
            if let Some(seat) = &mut s.seats[slot.index()] {
                seat.at += take;
            }
        }
        all.largest = all.largest.max(parts.len());
        all.batches += 1;
        s.in_flight = Some(parts);
        Ok(InvocationIdWire(all.batches))
    }

    fn try_admit_request(&self, s: &mut Slots, root: StepIdWire, room: u32) -> Option<RequestSlot> {
        let q = self.request_of(root)?.number;
        self.state().live(q)?;
        let slot = (0..s.seats.len() as u16)
            .map(RequestSlot)
            .find(|slot| s.seats[slot.index()].is_none() && !s.runs(*slot))?;
        s.seats[slot.index()] = Some(Seat { q, at: 0 });
        s.room[slot.index()] = room;
        s.order.push(slot);
        Some(slot)
    }

    // Without pages nobody has to make room for another.
    fn set_aside(&mut self, _s: &Slots, _request_slot: RequestSlot) -> Option<StepIdWire> {
        None
    }

    fn emitted_token_count(&self, root: StepIdWire) -> Option<u64> {
        self.state().rooted(root).map(|_| 0)
    }

    fn swap_batched_requests(s: &mut Slots, a: BatchIndex, b: BatchIndex) {
        s.order.swap(a.index(), b.index());
    }

    fn try_allocate_pages(
        &mut self,
        _s: &mut Slots,
        _request_slot: RequestSlot,
        stores: &[StoreIdWire],
        _pages: (u32, u32),
    ) -> Option<u32> {
        // It lists no store, so there is only the slot, which the request has.
        stores.is_empty().then_some(0)
    }

    fn free_page_count(&self, _store: StoreIdWire) -> Option<usize> {
        None
    }

    fn enable_prefix_reuse(
        &mut self,
        _s: &mut Slots,
        _how: StatesKept,
    ) -> Result<(), &'static str> {
        Err("it keeps no prefixes")
    }

    fn lookup_prefix(&mut self, _root: StepIdWire, _now: u64) -> Option<PrefixLookup> {
        None
    }

    fn common_prefix_len(&self, _a: StepIdWire, _b: StepIdWire) -> u32 {
        0
    }

    fn resume_from_prefix(&mut self, _s: &mut Slots, _request_slot: RequestSlot) -> PrefixReuse {
        PrefixReuse::NotReused
    }

    fn recurrent_state_places_for(
        &mut self,
        _s: &mut Slots,
        _n: u32,
        _way: u32,
        _proposed: u32,
    ) -> u32 {
        0
    }

    fn values_for(
        &mut self,
        _plan: u32,
        _kind: AuxiliaryInputKind,
        _units: u32,
        _next: &[(ReqIdWire, u32, u32)],
    ) -> Result<Option<InvocationIdWire>, CallErrWire> {
        Ok(None)
    }

    fn aux_inputs_ready(&self, _q: ReqIdWire, _: u32, _: u32, _kind: AuxiliaryInputKind) -> bool {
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

    fn keep_recurrent_state(&mut self, _s: &mut Slots, _request_slot: RequestSlot) -> bool {
        false
    }

    fn cache_full_pages(&mut self, _s: &mut Slots, _now: u64) -> usize {
        0
    }

    fn invalidate_cached_prefix(&mut self, _s: &mut Slots, _request_slot: RequestSlot) {}

    fn evict_for_room(
        &mut self,
        _s: &mut Slots,
        _want: usize,
        _windowed_pages: usize,
    ) -> (usize, (Option<usize>, Option<usize>)) {
        (0, (None, None))
    }

    fn request_pages(&self, _store: StoreIdWire, _request_slot: RequestSlot) -> &[u32] {
        &[]
    }

    fn request_tokens(_s: &Slots, _request_slot: RequestSlot) -> &[u32] {
        &[]
    }

    fn remove_request(&mut self, s: &mut Slots, request_slot: RequestSlot) -> bool {
        s.empty(request_slot)
    }

    fn set_output_capacity(s: &mut Slots, request_slot: RequestSlot, n: u32) {
        s.room[request_slot.index()] = n;
    }

    // Its plan takes none.
    fn set_proposed_tokens(_s: &mut Slots, _request_slot: RequestSlot, _tokens: &[u32]) {}

    fn kept_tokens(
        _s: &Slots,
        token_ids: &mut Vec<(RequestSlot, u32)>,
        ends: &mut Vec<PageEndWire>,
    ) {
        token_ids.clear();
        ends.clear();
    }

    fn order(s: &Slots) -> Vec<RequestSlot> {
        s.order.clone()
    }
}
