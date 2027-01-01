//! **A session that takes down what the scheduler asks of it** ([`Seen`]): each record with its
//! rows and their requests, and each verdict. Left alone it changes nothing. A test can have it let
//! a client leave while a record is on its way, refuse passes or records, or change a record that
//! is asked for.
#![allow(dead_code, reason = "each test reads some of what it takes down")]
use coral_server_worker::{
    PendingAdmission, RequestQueue, PrefixReuse, Executor, CopiesInFlight, TransferCounts,
    PrefixLookup, BatchExecutor, FollowingSubmission,
};
use coral_runtime_requests::{
    BatchIndex, StoreIdWire, AuxiliaryInputKind, AdmittedWire, CallErrWire, InvocationIdWire,
    EndWire, FaultWire, ModelInfo, BatchRefusedWire, PageEndWire, PassWire, ReqIdWire, RequestSlot,
    BatchedRequestResultWire, RowListsWire, ServerEndReason, StatesKept, StepIdWire,
    StepSchemaWire, CallRefusalWire, WaitingClient,
};

/// What a row of a record takes in.
#[derive(Clone, Debug)]
pub struct AskedRow {
    /// The rows `lo..hi` of its prompt. `None`: the token that it was given last.
    pub input: Option<(u32, u32)>,
    /// Its draft tokens for the places after that one.
    pub draft_tokens: Vec<u32>,
}

/// What happened, in order.
#[derive(Clone, Debug)]
pub enum Event {
    /// A record went out by plan `plan`: its rows, each with its request's number.
    Sent {
        plan: u32,
        rows: Vec<(u64, AskedRow)>,
    },
    /// The outputs of a row of this request were judged: how many there were, and how the request
    /// ended, if it did.
    Judged {
        request: u64,
        outputs: usize,
        ended: Option<EndWire>,
    },
    /// A record was refused.
    Refused {
        rows: Vec<(u64, AskedRow)>,
        why: CallErrWire,
    },
    /// A draft pass went out, or was refused.
    Passed {
        said: Result<InvocationIdWire, CallErrWire>,
    },
    /// The client of this request left.
    Left { request: u64 },
}

/// The stream of a client of `S`.
pub type StreamOf<S> =
    <<<S as Executor>::Client as RequestQueue>::Answer as PendingAdmission>::Stream;

/// What a control makes of a record before the session hears of it: it gets the plan, the steps of
/// each row, and the rows that run, and says the plan that is asked for.
pub type Alters = Box<dyn FnMut(u32, &mut [u32], &[(u64, AskedRow)]) -> u32>;

/// A session, and what was asked of it.
pub struct Seen<S: Executor> {
    session: S,
    /// What happened.
    pub events: Vec<Event>,
    /// How often a state was to stay for later requests and did not, and how often it did.
    pub holds: [usize; 2],
    /// If it is counted, how many times a chat's last state went so that others could stay: there
    /// were fewer places than the next record's prompts leave states.
    pub went: Option<usize>,
    /// The client of this request and stream leaves when the loop next waits for a record in which
    /// the request has draft tokens.
    pub leaves: Option<(u64, StreamOf<S>)>,
    /// So many of the next passes are refused before the session hears of them.
    pub no_pass: usize,
    /// So many of the next records of request slots with draft tokens are refused before the
    /// session hears of them: there is no place for the state behind each of their steps.
    pub no_states: usize,
    /// Changes each record that the scheduler asks for.
    pub alters: Option<Alters>,
}

impl<S: Executor> Seen<S> {
    /// `session`, of which nothing was asked yet.
    pub fn new(session: S) -> Self {
        Seen {
            session,
            events: vec![],
            holds: [0; 2],
            went: None,
            leaves: None,
            no_pass: 0,
            no_states: 0,
            alters: None,
        }
    }

    /// The most positions of a request.
    pub fn places(&self) -> u32 {
        u32::try_from(
            self.session
                .model_info()
                .expect("a session")
                .max_request_tokens,
        )
        .expect("few places")
    }

    /// The host waits for a record: the client that a test has leave then leaves, if the record has
    /// draft tokens of its request.
    fn client_leaves(&mut self) {
        let has_drafts = |q: u64| match self.events.last() {
            Some(Event::Sent { rows, .. }) => rows
                .iter()
                .any(|(of, r)| *of == q && !r.draft_tokens.is_empty()),
            _ => false,
        };
        if let Some((request, stream)) = self.leaves.take_if(|(q, _)| has_drafts(*q)) {
            drop(stream);
            self.events.push(Event::Left { request });
        }
    }
}

impl<S: Executor> Executor for Seen<S> {
    type Client = S::Client;
    type Closed = S::Closed;
    fn propose(&mut self, pass: &PassWire) -> Result<InvocationIdWire, CallErrWire> {
        let said = match self.no_pass.checked_sub(1) {
            Some(left) => {
                self.no_pass = left;
                Err(CallErrWire::Refused(CallRefusalWire::NotLive))
            }
            None => self.session.propose(pass),
        };
        self.events.push(Event::Passed { said });
        said
    }
    fn proposals(&self, invocation: InvocationIdWire) -> Option<Vec<u8>> {
        self.session.proposals(invocation)
    }
    fn wait_for(&mut self, invocation: InvocationIdWire) -> Result<(), CallErrWire> {
        self.client_leaves();
        self.session.wait_for(invocation)
    }
    fn close(self) -> Result<S::Closed, FaultWire> {
        self.session.close()
    }
    fn broken(&self) -> Option<FaultWire> {
        self.session.broken()
    }
    fn intake(&self) -> Option<S::Client> {
        self.session.intake()
    }
    fn model_info(&self) -> Option<ModelInfo> {
        self.session.model_info()
    }
    fn give_up(&mut self) {
        self.session.give_up()
    }
    fn shutdown(&mut self, why: ServerEndReason) -> Vec<WaitingClient> {
        self.session.shutdown(why)
    }
    fn admit_waiting(&mut self) -> AdmittedWire {
        self.session.admit_waiting()
    }
    fn request_of(&self, step: StepIdWire) -> Option<ReqIdWire> {
        self.session.request_of(step)
    }
    fn is_live(&self, q: ReqIdWire) -> bool {
        self.session.is_live(q)
    }
    fn end_request(&mut self, q: ReqIdWire, why: ServerEndReason) -> Option<WaitingClient> {
        self.session.end_request(q, why)
    }
    fn deliver_tokens(&mut self, wake: &mut Vec<WaitingClient>) -> bool {
        self.session.deliver_tokens(wake)
    }
    fn shape(&self) -> Option<StepSchemaWire> {
        self.session.shape()
    }
    fn try_wait_for(&mut self, invocation: InvocationIdWire) -> Result<bool, CallErrWire> {
        self.session.try_wait_for(invocation)
    }
    fn fitting(&self, draft_tokens: &[u32]) -> usize {
        self.session.fitting(draft_tokens)
    }
    fn can_reserve(&self, q: ReqIdWire) -> bool {
        self.session.can_reserve(q)
    }
    fn lists_busy(&self) -> u64 {
        self.session.lists_busy()
    }
    fn facts_asked(&self) -> Vec<(usize, usize)> {
        self.session.facts_asked()
    }
    fn input_token_count(&self, root: StepIdWire) -> Option<u64> {
        self.session.input_token_count(root)
    }
    fn max_places(&self, root: StepIdWire) -> Option<u64> {
        self.session.max_places(root)
    }
    fn drop_step(&mut self, step: StepIdWire) -> Result<(), CallErrWire> {
        self.session.drop_step(step)
    }
}

/// The request slots of [`Seen`], with who has each.
pub struct SeenActiveRequests<S: BatchExecutor> {
    request_slots: S::ActiveRequests,
    who: Vec<Option<ActiveRequest>>,
    tokens: Vec<(RequestSlot, u32)>,
    ends: Vec<PageEndWire>,
    /// A record was read, and its tokens are not given out yet.
    read: bool,
    /// The records that are on their way.
    sent: usize,
}

/// Who has a request slot.
struct ActiveRequest {
    request: u64,
    root: StepIdWire,
    prompt: u32,
    /// Its steps so far, but for those of a row with draft tokens that is on its way.
    pos: u32,
    /// Its draft tokens for the next record.
    draft_tokens: Vec<u32>,
    /// Its row on the way has draft tokens.
    tries: bool,
}

impl<S: BatchExecutor> SeenActiveRequests<S> {
    /// What the rows of a record would run, each with its request's number.
    fn rows(&self, takes: &[u32]) -> Vec<(u64, AskedRow)> {
        let row = |(request_slot, take): (&RequestSlot, &u32)| {
            let x = self.who[request_slot.index()]
                .as_ref()
                .expect("a request has this slot");
            // A token that was given: the session alone knows its output.
            let fed = x.pos >= x.prompt;
            let row = AskedRow {
                input: (!fed).then_some((x.pos, x.pos + take)),
                draft_tokens: if fed { x.draft_tokens.clone() } else { vec![] },
            };
            (x.request, row)
        };
        S::order(&self.request_slots)
            .iter()
            .zip(takes)
            .filter(|(_, take)| **take > 0)
            .map(row)
            .collect()
    }
}

impl<S: BatchExecutor + 'static> Seen<S> {
    /// The record that the session is asked for in place of this one.
    fn altered(&mut self, s: &SeenActiveRequests<S>, plan: u32, takes: &[u32]) -> (u32, Vec<u32>) {
        let mut takes = takes.to_vec();
        let plan = match &mut self.alters {
            Some(alters) => {
                let rows = s.rows(&takes);
                alters(plan, &mut takes, &rows)
            }
            None => plan,
        };
        (plan, takes)
    }

    /// What became of a record that the session was asked for.
    fn noted(
        &mut self,
        s: &mut SeenActiveRequests<S>,
        r: Result<InvocationIdWire, BatchRefusedWire>,
        (plan, takes): (u32, &[u32]),
        rows: Vec<(u64, AskedRow)>,
    ) {
        match r {
            Ok(_) => {
                s.sent += 1;
                self.events.push(Event::Sent { plan, rows });
                for (request_slot, take) in S::order(&s.request_slots)
                    .iter()
                    .zip(takes)
                    .filter(|(_, take)| **take > 0)
                {
                    let x = s.who[request_slot.index()]
                        .as_mut()
                        .expect("a request has this slot");
                    x.tries = !std::mem::take(&mut x.draft_tokens).is_empty();
                    x.pos += if x.tries { 0 } else { *take };
                }
            }
            Err(BatchRefusedWire::Refused(why)) => {
                let why = CallErrWire::Refused(why);
                self.events.push(Event::Refused { rows, why });
            }
            Err(BatchRefusedWire::Stopped(why)) => {
                let why = CallErrWire::Stopped(why);
                self.events.push(Event::Refused { rows, why });
            }
            Err(_) => {}
        }
    }
}

impl<S: BatchExecutor + 'static> BatchExecutor for Seen<S> {
    type ActiveRequests = SeenActiveRequests<S>;

    fn row_lists(&self) -> Result<Vec<Option<RowListsWire>>, &'static str> {
        self.session.row_lists()
    }

    fn new_active_requests(
        &self,
        depth: usize,
        rows: usize,
        request_slots: u16,
        cells: u32,
    ) -> Option<Self::ActiveRequests> {
        let who = std::iter::repeat_with(|| None)
            .take(request_slots.into())
            .collect();
        Some(SeenActiveRequests {
            request_slots: self
                .session
                .new_active_requests(depth, rows, request_slots, cells)?,
            who,
            tokens: vec![],
            ends: vec![],
            read: false,
            sent: 0,
        })
    }
    fn wait_and_maybe_submit(
        &mut self,
        s: &mut Self::ActiveRequests,
        next: Option<(u32, &[u32])>,
        joins: bool,
        ends: &mut Vec<PageEndWire>,
    ) -> Result<FollowingSubmission, CallErrWire> {
        self.client_leaves();
        s.read = s.sent > 0;
        s.sent = s.sent.saturating_sub(1);
        let altered = next.map(|(plan, takes)| self.altered(s, plan, takes));
        let next = altered.as_ref().map(|(plan, takes)| (*plan, &takes[..]));
        let rows = next.map(|(_, takes)| s.rows(takes));
        let went = self
            .session
            .wait_and_maybe_submit(&mut s.request_slots, next, joins, ends)?;
        if let (FollowingSubmission::Attempted(r, _), Some((plan, takes)), Some(rows)) =
            (&went, next, rows)
        {
            self.noted(s, *r, (plan, takes), rows);
        }
        Ok(went)
    }
    fn deliver_completed_tokens(
        &mut self,
        s: &mut Self::ActiveRequests,
        js: &mut Vec<BatchedRequestResultWire>,
    ) -> Result<(), CallErrWire> {
        // Of a rule with draft tokens no record goes between the reading of the last one and its
        // telling: the request slots would count its steps wrongly. Asked with nobody who runs, so
        // that nothing goes either way.
        if std::mem::take(&mut s.read) && s.who.iter().flatten().any(|x| x.tries) {
            let none = vec![0; S::order(&s.request_slots).len()];
            let between = self
                .session
                .submit_batch(&mut s.request_slots, 0, &none, &mut vec![]);
            assert_eq!(
                between,
                Err(BatchRefusedWire::Refused(CallRefusalWire::OutOfRange)),
                "a record between the reading and the telling, beside draft tokens"
            );
        }
        self.session
            .deliver_completed_tokens(&mut s.request_slots, js)?;
        S::kept_tokens(&s.request_slots, &mut s.tokens, &mut s.ends);
        for j in js.iter().filter(|j| !j.over && j.token_id.is_some()) {
            let x = s.who[j.request_slot.index()]
                .as_mut()
                .expect("a request has this slot");
            let outputs = s.tokens.iter().filter(|w| w.0 == j.request_slot).count();
            x.pos += if std::mem::take(&mut x.tries) {
                outputs as u32
            } else {
                0
            };
            self.events.push(Event::Judged {
                request: x.request,
                outputs,
                ended: j.ended,
            });
        }
        Ok(())
    }
    fn submit_batch(
        &mut self,
        s: &mut Self::ActiveRequests,
        plan: u32,
        takes: &[u32],
        ends: &mut Vec<PageEndWire>,
    ) -> Result<InvocationIdWire, BatchRefusedWire> {
        let (plan, takes) = &self.altered(s, plan, takes);
        let (plan, takes) = (*plan, &takes[..]);
        let rows = s.rows(takes);
        let draft_token = rows.iter().any(|(_, r)| !r.draft_tokens.is_empty());
        let r = match self.no_states.checked_sub(1) {
            Some(left) if draft_token => {
                self.no_states = left;
                Err(BatchRefusedWire::Refused(CallRefusalWire::StatesUnkept))
            }
            _ => self
                .session
                .submit_batch(&mut s.request_slots, plan, takes, ends),
        };
        self.noted(s, r, (plan, takes), rows);
        r
    }
    fn try_admit_request(
        &self,
        s: &mut Self::ActiveRequests,
        root: StepIdWire,
        room: u32,
    ) -> Option<RequestSlot> {
        let q = self.session.request_of(root)?;
        let front =
            self.session.input_token_count(root)? + self.session.emitted_token_count(root)?;
        let prompt = u32::try_from(front).ok()?;
        let request_slot = self
            .session
            .try_admit_request(&mut s.request_slots, root, room)?;
        s.who[request_slot.index()] = Some(ActiveRequest {
            request: q.number,
            root,
            prompt,
            pos: 0,
            draft_tokens: vec![],
            tries: false,
        });
        Some(request_slot)
    }
    fn try_allocate_pages(
        &mut self,
        s: &mut Self::ActiveRequests,
        request_slot: RequestSlot,
        stores: &[StoreIdWire],
        pages: (u32, u32),
    ) -> Option<u32> {
        self.session
            .try_allocate_pages(&mut s.request_slots, request_slot, stores, pages)
    }
    fn enable_prefix_reuse(
        &mut self,
        s: &mut Self::ActiveRequests,
        how: StatesKept,
    ) -> Result<(), &'static str> {
        BatchExecutor::enable_prefix_reuse(&mut self.session, &mut s.request_slots, how)
    }

    fn lookup_prefix(&mut self, root: StepIdWire, now: u64) -> Option<PrefixLookup> {
        BatchExecutor::lookup_prefix(&mut self.session, root, now)
    }

    fn missing_window_pages(&mut self, root: StepIdWire, now: u64) -> Option<usize> {
        BatchExecutor::missing_window_pages(&mut self.session, root, now)
    }

    fn resume_from_prefix(
        &mut self,
        s: &mut Self::ActiveRequests,
        request_slot: RequestSlot,
    ) -> PrefixReuse {
        let said = BatchExecutor::resume_from_prefix(
            &mut self.session,
            &mut s.request_slots,
            request_slot,
        );
        if let (PrefixReuse::Hit(tokens), Some(who)) = (&said, &mut s.who[request_slot.index()]) {
            who.pos = *tokens;
        }
        said
    }

    fn keeps_mid_prompt_state(&self) -> bool {
        BatchExecutor::keeps_mid_prompt_state(&self.session)
    }

    fn set_leaves_recurrent_state(
        &mut self,
        s: &mut Self::ActiveRequests,
        request_slot: RequestSlot,
        may: bool,
    ) {
        BatchExecutor::set_leaves_recurrent_state(
            &mut self.session,
            &mut s.request_slots,
            request_slot,
            may,
        );
    }

    fn ways_unplaced(&self) -> u64 {
        BatchExecutor::ways_unplaced(&self.session)
    }

    fn recurrent_state_places_for(
        &mut self,
        s: &mut Self::ActiveRequests,
        n: u32,
        way: u32,
        drafts: u32,
    ) -> u32 {
        // Asked for states on the way alone, no chat's last one goes: so this says how many places
        // are there without that.
        if let Some(went) = self.went.as_mut().filter(|_| n > 0) {
            *went += usize::from(
                BatchExecutor::recurrent_state_places_for(
                    &mut self.session,
                    &mut s.request_slots,
                    0,
                    n,
                    0,
                ) < n,
            );
        }
        BatchExecutor::recurrent_state_places_for(
            &mut self.session,
            &mut s.request_slots,
            n,
            way,
            drafts,
        )
    }

    fn begin_restore(
        &mut self,
        s: &mut Self::ActiveRequests,
        request_slot: RequestSlot,
    ) -> PrefixReuse {
        let said =
            BatchExecutor::begin_restore(&mut self.session, &mut s.request_slots, request_slot);
        if let (PrefixReuse::Restoring(tokens), Some(who)) =
            (&said, &mut s.who[request_slot.index()])
        {
            who.pos = *tokens;
        }
        said
    }

    fn make_room_for_restore(
        &mut self,
        s: &mut Self::ActiveRequests,
        root: StepIdWire,
        want: usize,
    ) -> (usize, usize) {
        BatchExecutor::make_room_for_restore(&mut self.session, &mut s.request_slots, root, want)
    }

    fn submit_offload(
        &mut self,
        s: &mut Self::ActiveRequests,
        most: u32,
        enough: u32,
    ) -> TransferCounts {
        BatchExecutor::submit_offload(&mut self.session, &mut s.request_slots, most, enough)
    }

    fn submit_restore(&mut self, s: &mut Self::ActiveRequests) -> TransferCounts {
        BatchExecutor::submit_restore(&mut self.session, &mut s.request_slots)
    }

    fn texts_lost(&self, s: &Self::ActiveRequests) -> u64 {
        BatchExecutor::texts_lost(&self.session, &s.request_slots)
    }

    fn max_copies(&self) -> u32 {
        BatchExecutor::max_copies(&self.session)
    }

    fn poll_transfers(
        &mut self,
        s: &mut Self::ActiveRequests,
        came: &mut Vec<(RequestSlot, bool)>,
    ) -> CopiesInFlight {
        BatchExecutor::poll_transfers(&mut self.session, &mut s.request_slots, came)
    }

    fn keep_recurrent_state(
        &mut self,
        s: &mut Self::ActiveRequests,
        request_slot: RequestSlot,
    ) -> bool {
        let stays = BatchExecutor::keep_recurrent_state(
            &mut self.session,
            &mut s.request_slots,
            request_slot,
        );
        self.holds[usize::from(stays)] += 1;
        stays
    }

    fn cache_full_pages(&mut self, s: &mut Self::ActiveRequests, now: u64) -> usize {
        BatchExecutor::cache_full_pages(&mut self.session, &mut s.request_slots, now)
    }

    fn invalidate_cached_prefix(
        &mut self,
        s: &mut Self::ActiveRequests,
        request_slot: RequestSlot,
    ) {
        BatchExecutor::invalidate_cached_prefix(
            &mut self.session,
            &mut s.request_slots,
            request_slot,
        );
    }

    fn evict_for_room(
        &mut self,
        s: &mut Self::ActiveRequests,
        want: usize,
        near: usize,
    ) -> (usize, (Option<usize>, Option<usize>)) {
        BatchExecutor::evict_for_room(&mut self.session, &mut s.request_slots, want, near)
    }

    fn common_prefix_len(&self, a: StepIdWire, b: StepIdWire) -> u32 {
        BatchExecutor::common_prefix_len(&self.session, a, b)
    }

    fn values_for(
        &mut self,
        plan: u32,
        kind: AuxiliaryInputKind,
        units: u32,
        next: &[(ReqIdWire, u32, u32)],
    ) -> Result<Option<InvocationIdWire>, CallErrWire> {
        BatchExecutor::values_for(&mut self.session, plan, kind, units, next)
    }

    fn aux_inputs_ready(&self, q: ReqIdWire, from: u32, to: u32, kind: AuxiliaryInputKind) -> bool {
        BatchExecutor::aux_inputs_ready(&self.session, q, from, to, kind)
    }

    fn piece_end(
        &self,
        q: ReqIdWire,
        from: u32,
        to: u32,
        kind: AuxiliaryInputKind,
        units: u32,
    ) -> u32 {
        BatchExecutor::piece_end(&self.session, q, from, to, kind, units)
    }

    fn request_pages(&self, store: StoreIdWire, request_slot: RequestSlot) -> &[u32] {
        BatchExecutor::request_pages(&self.session, store, request_slot)
    }

    fn free_page_count(&self, store: StoreIdWire) -> Option<usize> {
        self.session.free_page_count(store)
    }
    fn request_tokens(s: &Self::ActiveRequests, request_slot: RequestSlot) -> &[u32] {
        S::request_tokens(&s.request_slots, request_slot)
    }
    fn remove_request(&mut self, s: &mut Self::ActiveRequests, request_slot: RequestSlot) -> bool {
        BatchExecutor::remove_request(&mut self.session, &mut s.request_slots, request_slot)
    }
    fn set_output_capacity(s: &mut Self::ActiveRequests, request_slot: RequestSlot, n: u32) {
        S::set_output_capacity(&mut s.request_slots, request_slot, n)
    }
    fn set_proposed_tokens(
        s: &mut Self::ActiveRequests,
        request_slot: RequestSlot,
        tokens: &[u32],
    ) {
        s.who[request_slot.index()]
            .as_mut()
            .expect("a request has this slot")
            .draft_tokens = tokens.to_vec();
        S::set_proposed_tokens(&mut s.request_slots, request_slot, tokens)
    }
    fn kept_tokens(
        s: &Self::ActiveRequests,
        tokens: &mut Vec<(RequestSlot, u32)>,
        ends: &mut Vec<PageEndWire>,
    ) {
        S::kept_tokens(&s.request_slots, tokens, ends)
    }
    fn set_aside(
        &mut self,
        s: &Self::ActiveRequests,
        request_slot: RequestSlot,
    ) -> Option<StepIdWire> {
        BatchExecutor::set_aside(&mut self.session, &s.request_slots, request_slot)
    }
    fn emitted_token_count(&self, root: StepIdWire) -> Option<u64> {
        BatchExecutor::emitted_token_count(&self.session, root)
    }
    fn swap_batched_requests(s: &mut Self::ActiveRequests, a: BatchIndex, b: BatchIndex) {
        S::swap_batched_requests(&mut s.request_slots, a, b)
    }
    fn order(s: &Self::ActiveRequests) -> Vec<RequestSlot> {
        S::order(&s.request_slots)
    }
}
