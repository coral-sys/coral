//! The part of the session of [`super`] that runs batches by request slot. It keeps the pages of
//! its request slots, takes the parts of a batch by slot, and hands tokens to clients only when it
//! is told to ([`Executor::deliver_tokens`]), as the engine does. It refuses what the engine
//! refuses: a request without its pages, one whose client left or has no room, and draft tokens
//! that the plan does not take. A draft token is accepted if it and all before it are the tokens
//! that the target gives there.
use super::*;
use coral_runtime_executor::{PrefixReuse, PrefixLookup, HowMade, BatchExecutor, FollowingSubmission};

/// The request in a request slot.
struct ActiveRequest {
    request: u64,
    prompt: u32,
    /// How many of its steps are in batches that were sent.
    at: u32,
    /// The last batch in which its part gives a token. 0: none.
    last: u64,
    /// Its pages in each store, and how many pages before those have left it.
    pages: [u32; 2],
    first: [u32; 2],
    /// The draft tokens for its next batch.
    draft_tokens: Vec<u32>,
    /// Its text: a prompt that counts up in the same way as its answer will, and the tokens that
    /// came back.
    text: Vec<u32>,
}

/// A request's part of a batch in flight.
struct InFlight {
    request_slot: RequestSlot,
    request: u64,
    /// How many steps the request had before it.
    from: u32,
    /// How many tokens it gives, if every draft token is accepted.
    gives: u32,
    draft_tokens: Vec<u32>,
    /// The first page that its list had in each store.
    first: [u32; 2],
}

/// The request slots, beside the session's own state.
pub(crate) struct FakeActiveRequests {
    s: Fake,
    active_requests: Vec<Option<ActiveRequest>>,
    order: Vec<RequestSlot>,
    /// How many tokens each client can take, as the scheduler last said.
    room: Vec<u32>,
    /// The most batches in flight.
    depth: usize,
    /// The batches in flight, the oldest first.
    in_flight: VecDeque<Vec<InFlight>>,
    /// The batch that is back and whose tokens were not delivered yet.
    read: Option<Vec<InFlight>>,
    /// Pages that request slots gave up while batches were in flight, each with how many of these
    /// must still come back.
    owed: Vec<(usize, [u32; 2])>,
    /// The tokens of the last batch that were kept, and the page ends of its requests with draft
    /// tokens.
    stays: (Vec<(RequestSlot, u32)>, Vec<PageEndWire>),
}

impl World {
    /// No page and no step is held any more, and every token is with its client.
    pub(crate) fn is_drained(&self) -> bool {
        self.free == self.size && self.steps.is_empty() && self.unheard.is_empty()
    }

    /// Hands the tokens that came back to their clients: all, or those of request `of` only.
    pub(super) fn hand_out(&mut self, of: Option<u64>, wake: &mut Vec<WaitingClient>) {
        let (now, later) = std::mem::take(&mut self.unheard)
            .into_iter()
            .partition(|u| of.is_none_or(|q| q == u.0));
        self.unheard = later;
        for (q, token, end) in now {
            let r = self.reqs.get_mut(&q).expect("a request");
            if let Some(token) = token {
                r.items.push_back(StreamItemWire::Chunk(ChunkWire {
                    at: (token - r.asked.first).into(),
                    data: of_u32s(&[token]),
                    settled: true,
                }));
                self.did.push(Did::Delivered);
            }
            r.items.extend(end.map(StreamItemWire::End));
            wake.extend(r.sleeper.take());
        }
    }

    /// Gives ids to the steps of request `q` that end the pages filled by `steps`.
    fn page_ends(
        &mut self,
        request_slot: RequestSlot,
        q: u64,
        invocation: u64,
        steps: std::ops::Range<u32>,
    ) -> Vec<PageEndWire> {
        let ends = (steps.start + 1..=steps.end).filter(|len| len.is_multiple_of(PAGE));
        ends.map(|len| {
            let slot = self.name();
            self.steps.insert(slot, (q, invocation, len));
            PageEndWire {
                request_slot,
                len,
                step: step(slot),
            }
        })
        .collect()
    }

    /// The tokens of a part of `q` are back. Returns those that are kept, up to and including the
    /// one in place of the first rejected draft token, and how the request ended with the last of
    /// them.
    fn take_batch_back(
        &mut self,
        q: u64,
        gives: u32,
        draft_tokens: &[u32],
    ) -> (Vec<u32>, Option<EndWire>) {
        let r = self.reqs.get_mut(&q).expect("a request");
        r.on_the_way -= gives as usize;
        let (mut stay, mut end) = (vec![], None);
        while end.is_none() {
            let k = r.delivered;
            let token = r.asked.first + k;
            end = match r {
                _ if r.asked.fault_at == Some(k) => Some(EndWire::Fault),
                _ if r.left => Some(EndWire::Cancelled),
                _ => {
                    r.delivered += 1;
                    stay.push(token);
                    let over = r.delivered == r.asked.outputs || r.asked.stop_at == Some(k);
                    over.then_some(EndWire::Done)
                }
            };
            let told = (stay.last() == Some(&token)).then_some(token);
            self.unheard.push((q, told, end));
            if draft_tokens.get(stay.len() - usize::from(told.is_some())) != Some(&token) {
                break;
            }
        }
        if end.is_some() {
            (r.live, r.ended) = (false, end);
        }
        self.draft_counts.1 += (stay.len() as u32).saturating_sub(1);
        (stay, end)
    }

    /// Why the engine refuses a request that makes `take` steps from `at` and gives `gives` tokens,
    /// with these draft tokens, in plan `plan`. `None`: it does not.
    fn takes_none(
        &self,
        plan: u32,
        o: &ActiveRequest,
        take: u32,
        gives: u32,
    ) -> Option<CallRefusalWire> {
        let r = &self.reqs[&o.request];
        let most = self
            .max_draft_tokens
            .get(plan as usize)
            .copied()
            .unwrap_or(u64::MAX);
        let prompt = o.at < o.prompt;
        Some(match () {
            () if !r.live || r.left => CallRefusalWire::NotLive,
            () if !self.no_stores
                && o.pages
                    .iter()
                    .zip(&o.first)
                    .any(|(n, left)| (n + left) * PAGE < o.at + take) =>
            {
                CallRefusalWire::OutOfRange
            }
            // A list in the block table has only this many places.
            () if (0..2).any(|i| {
                self.windows[i].is_some() && self.width > 0 && o.pages[i] > self.width
            }) =>
            {
                CallRefusalWire::OutOfRange
            }
            () if u64::from(o.at + take) > r.asked.places() + u64::from(self.past) => {
                CallRefusalWire::OutOfRange
            }
            () if o.draft_tokens.len() as u64 > most => CallRefusalWire::StatesUnkept,
            () if prompt && self.no_prompts.contains(&plan) => CallRefusalWire::Unsupported,
            () if !o.draft_tokens.iter().all(|g| self.is_token(*g)) => {
                CallRefusalWire::TokensDiffer
            }
            () if gives > 0 && !self.room(o.request, gives) => CallRefusalWire::Full,
            () => return None,
        })
    }
}

/// As many page numbers as a request slot may list. The scheduler only asks how many there are, and
/// no page is shared here.
static NUMBERS: [u32; 1 << 17] = [0; 1 << 17];

impl ActiveRequest {
    /// Called when a batch is over: the pages that no later step reads leave the request's list,
    /// in each store with a sliding window. They return to the pool at once, or, if `in_flight`
    /// batches that may list them are still in flight, when those are over (`owed`). `at`: the
    /// steps that no batch in flight runs.
    fn passes(
        &mut self,
        request_slot: RequestSlot,
        w: &mut World,
        (at, in_flight): (u32, usize),
        owed: &mut Vec<(usize, [u32; 2])>,
    ) {
        let mut left = [0; 2];
        for (i, store) in STORES.into_iter().enumerate() {
            let Some(steps) = w.windows[i] else { continue };
            let gone = at.saturating_sub(steps) / PAGE - self.first[i];
            self.first[i] += gone;
            self.pages[i] -= gone;
            left[i] = gone;
            w.listed
                .insert((store, request_slot), self.pages[i] as usize);
        }
        let wait = if w.gives_on_early { 0 } else { in_flight };
        if let Some(numbers) = &mut w.numbers {
            numbers.leave(request_slot, left, wait);
        }
        if wait > 0 {
            owed.push((in_flight, left));
        } else {
            w.free.iter_mut().zip(left).for_each(|(n, gone)| *n += gone);
        }
    }
}

impl FakeActiveRequests {
    /// How many tokens of `q` were read and not delivered yet. One that will be a fault is no
    /// token.
    fn reads(&self, w: &World, q: u64) -> u32 {
        let r = &w.reqs[&q];
        let its = self
            .read
            .iter()
            .flatten()
            .filter(|x| x.request == q && r.asked.fault_at != Some(r.delivered));
        its.map(|x| x.gives).sum()
    }

    /// Empties request slot `request_slot`. Its pages return to the pool at once, or when the
    /// batches in flight are over. Returns whether the slot was in use.
    fn empty(&mut self, request_slot: RequestSlot) -> bool {
        let Some(o) = self.active_requests[request_slot.index()].take() else {
            return false;
        };
        self.order.retain(|s| *s != request_slot);
        // As in the engine: its pages are free once the last batch that was sent is over, whoever
        // had a part in it.
        self.s
            .lock()
            .listed
            .retain(|(_, of), _| *of != request_slot);
        if let Some(numbers) = &mut self.s.lock().numbers {
            numbers.leave(request_slot, o.pages, self.in_flight.len());
        }
        self.owed.push((self.in_flight.len(), o.pages));
        self.gives_back(0);
        true
    }

    /// Counts the pages behind a window that somebody has got while a batch in flight had them in
    /// its list: more are listed, now or by such a batch, than are taken.
    fn counts_pages_given_early(&self, w: &mut World) {
        for i in (0..2).filter(|i| w.windows[*i].is_some()) {
            let of = |o: &ActiveRequest| {
                let sent = self.in_flight.iter().flatten();
                let first = sent.filter(|x| x.request == o.request).map(|x| x.first[i]);
                o.first[i] + o.pages[i] - first.min().unwrap_or(o.first[i]).min(o.first[i])
            };
            let listed: u32 = self.active_requests.iter().flatten().map(of).sum();
            w.given_while_listed += listed.saturating_sub(w.size[i] - w.free[i]);
        }
    }

    /// `back` more batches are over: returns the pages that waited only for them.
    fn gives_back(&mut self, back: usize) {
        let mut w = self.s.lock();
        if let Some(numbers) = &mut w.numbers {
            numbers.come_back(back);
        }
        self.owed.retain_mut(|(wait, pages)| {
            *wait = wait.saturating_sub(back);
            if *wait == 0 {
                (0..2).for_each(|i| w.free[i] += pages[i]);
            }
            *wait > 0
        });
    }
}

impl BatchExecutor for Fake {
    type ActiveRequests = FakeActiveRequests;

    fn row_lists(&self) -> Result<Vec<Option<RowListsWire>>, &'static str> {
        Ok(self.lock().row_lists.clone())
    }

    fn new_active_requests(
        &self,
        depth: usize,
        _: usize,
        request_slots: u16,
        cells: u32,
    ) -> Option<FakeActiveRequests> {
        assert_eq!(cells, PAGE);
        let n = usize::from(request_slots);
        let active_requests = std::iter::repeat_with(|| None).take(n).collect();
        Some(FakeActiveRequests {
            s: self.clone(),
            active_requests,
            order: vec![],
            room: vec![0; n],
            depth,
            in_flight: VecDeque::new(),
            read: None,
            owed: vec![],
            stays: Default::default(),
        })
    }

    fn wait_and_maybe_submit(
        &mut self,
        s: &mut FakeActiveRequests,
        next: Option<(u32, &[u32])>,
        joins: bool,
        ends: &mut Vec<PageEndWire>,
    ) -> Result<FollowingSubmission, CallErrWire> {
        assert!(s.read.is_none(), "the tokens before are nobody's yet");
        let Some(requests) = s.in_flight.pop_front() else {
            return Ok(FollowingSubmission::NotSubmitted);
        };
        let asks = {
            let mut w = self.lock();
            w.way_over(false);
            w.finished = w.batches;
            if let Some(q) = w.leaves_in_wait.take() {
                w.reqs.get_mut(&q).expect("a request").left = true;
            }
            let new = w.asks_in_wait.take();
            w.queue.extend(new);
            !w.queue.is_empty()
        };
        s.read = Some(requests);
        Ok(match next {
            Some((plan, takes)) if !(joins && asks) => FollowingSubmission::Attempted(
                self.submit_batch(s, plan, takes, ends),
                HowMade::Never,
            ),
            _ => FollowingSubmission::NotSubmitted,
        })
    }

    fn deliver_completed_tokens(
        &mut self,
        s: &mut FakeActiveRequests,
        js: &mut Vec<BatchedRequestResultWire>,
    ) -> Result<(), CallErrWire> {
        s.stays = Default::default();
        let Some(requests) = s.read.take() else {
            return Ok(());
        };
        // Who was over before the batch after this one was sent held its pages until now.
        s.gives_back(1);
        let mut w = self.lock();
        let judged = (w.finished, w.batches);
        w.judged.push(judged);
        let mut ended = vec![];
        for InFlight {
            request_slot,
            request: q,
            from,
            gives,
            draft_tokens,
            first: _,
        } in requests
        {
            let mut x = BatchedRequestResultWire {
                request_slot,
                token_id: None,
                ended: None,
                wake: None,
                over: false,
                good: true,
            };
            let active_requests = s.active_requests[request_slot.index()]
                .as_mut()
                .filter(|o| o.request == q);
            let Some(o) = active_requests.filter(|_| w.reqs[&q].live) else {
                x.over = true;
                w.reqs.get_mut(&q).expect("a request").on_the_way -= gives as usize;
                ended.push((request_slot, q));
                js.push(x);
                continue;
            };
            if gives > 0 {
                let (stay, end) = w.take_batch_back(q, gives, &draft_tokens);
                let token = stay.last().copied().filter(|_| !w.outputs_are_no_tokens);
                (x.token_id, x.ended) = (token, end);
                ended.extend(end.map(|_| (request_slot, q)));
                if !draft_tokens.is_empty() {
                    o.at = from + stay.len() as u32;
                    if end.is_none() {
                        // Named after the batch that came back, since its pass may have been sent
                        // by now.
                        let invocation = w.finished;
                        s.stays
                            .1
                            .extend(w.page_ends(request_slot, q, invocation, from..o.at));
                    }
                }
                o.text.extend_from_slice(&stay);
                s.stays
                    .0
                    .extend(stay.into_iter().map(|token| (request_slot, token)));
            }
            if x.ended.is_none() {
                // With one batch in flight at most, the one that was sent as this one ended counts
                // as over too. With more, as in the engine, only what is judged.
                let later = s.in_flight.iter().flatten().filter(|x| x.request == q);
                let at = later.map(|x| x.from).min().filter(|_| s.depth > 1);
                let at = (at.unwrap_or(o.at), s.in_flight.len());
                o.passes(request_slot, &mut w, at, &mut s.owed);
            }
            js.push(x);
        }
        drop(w);
        for (request_slot, q) in ended {
            if s.active_requests[request_slot.index()]
                .as_ref()
                .is_some_and(|o| o.request == q)
            {
                let _it_sat = s.empty(request_slot);
            }
        }
        Ok(())
    }

    fn submit_batch(
        &mut self,
        s: &mut FakeActiveRequests,
        plan: u32,
        takes: &[u32],
        ends: &mut Vec<PageEndWire>,
    ) -> Result<InvocationIdWire, BatchRefusedWire> {
        ends.clear();
        let mut w = self.lock();
        if s.in_flight.len() >= s.depth || w.values.as_ref().is_some_and(|u| u.way.len() >= u.depth)
        {
            return Err(BatchRefusedWire::Busy);
        }
        // As in the engine: a pass that nobody waited for takes the only place in flight.
        if w.pass > w.finished {
            return Err(BatchRefusedWire::Refused(CallRefusalWire::Full));
        }
        if w.stops_at == Some(w.batches + 1) {
            w.broken = Some(LOST);
            return Err(BatchRefusedWire::Stopped(LOST));
        }
        if w.out_of_numbers {
            return Err(BatchRefusedWire::Refused(CallRefusalWire::OutOfRange));
        }
        if w.always_busy || w.one_at_a_time && !s.in_flight.is_empty() {
            w.told_to_wait += 1;
            return Err(BatchRefusedWire::Busy);
        }
        if w.not_ready > 0 {
            w.not_ready -= 1;
            return Err(BatchRefusedWire::RequestCannotStep(0));
        }
        if let Some(q) = w.leaves_in_submit.take() {
            w.reqs.get_mut(&q).expect("a request").left = true;
        }
        if takes.len() != s.order.len() || takes.iter().all(|t| *t == 0) {
            return Err(BatchRefusedWire::InvalidStepCounts);
        }
        let runs: Vec<(usize, RequestSlot, u32)> = takes
            .iter()
            .zip(&s.order)
            .enumerate()
            .filter(|(_, (t, _))| **t > 0)
            .map(|(p, (t, request_slot))| (p, *request_slot, *t))
            .collect();
        assert!(
            runs.iter().map(|r| r.0).eq(0..runs.len()),
            "those that run stand first: {takes:?}"
        );
        let apart = w.parts > 0 && runs.len() > 1;
        w.parts -= u32::from(apart);
        let (mut why, mut requests) = (apart.then_some(CallRefusalWire::BadBinding), vec![]);
        for (p, request_slot, take) in &runs {
            let o = s.active_requests[request_slot.index()]
                .as_ref()
                .expect("who has a part sits");
            let prompt = o.at < o.prompt;
            // After its prompt: one step from the token that is back, and one for each draft token.
            let has = match prompt {
                true => {
                    let seam = o.prompt - w.reqs[&o.request].said;
                    o.at + take <= o.prompt
                        && o.draft_tokens.is_empty()
                        && (o.at >= seam || o.at + take <= seam)
                }
                // Or from the token that is still on the GPU, which keeps only those of the last
                // batch.
                false => {
                    let back = w.delivered(o.request) - w.reqs[&o.request].said
                        + s.reads(&w, o.request)
                        > o.at - o.prompt;
                    *take == 1 + o.draft_tokens.len() as u32
                        && (back || s.depth > 1 && o.last == w.batches)
                }
            };
            let gives = if prompt {
                u32::from(o.at + take == o.prompt)
            } else {
                *take
            };
            if !has || s.room[request_slot.index()] < gives {
                return Err(BatchRefusedWire::RequestCannotStep(*p));
            }
            // As in the engine: a step whose numbers do not fit its plan is refused before anything
            // of it is written.
            let unmet = w
                .unmet
                .is_some_and(|(of, at)| of == o.request && o.at >= at);
            why = why
                .or(unmet.then_some(CallRefusalWire::BadBinding))
                .or(w.takes_none(plan, o, *take, gives));
            requests.push(InFlight {
                request_slot: *request_slot,
                request: o.request,
                from: o.at,
                gives,
                draft_tokens: o.draft_tokens.clone(),
                first: o.first,
            });
        }
        let mut why = why.or_else(|| {
            let of = |x: &InFlight| w.reqs[&x.request].asked.values;
            let requests: Vec<_> = requests
                .iter()
                .zip(&runs)
                .map(|(x, r)| (of(x), x.from, x.from + r.2))
                .collect();
            let u = w.values.as_mut()?;
            let reads = requests
                .iter()
                .any(|(values, from, to)| !u.read(values, *from, *to).is_empty());
            if !reads && u.using.contains(&plan) {
                u.lone
                    .push((plan, requests.iter().map(|(_, from, to)| to - from).sum()));
            }
            let gone = u.gone > 0 && reads;
            u.gone -= u32::from(gone);
            if gone {
                u.held.fill(None);
            }
            u.refuses(plan, &requests)
        });
        if w.pieces.contains(&plan) {
            let places = 1 + u32::try_from(w.max_draft_tokens[plan as usize]).expect("a few");
            let short: Vec<bool> = runs
                .iter()
                .zip(&requests)
                .map(|((_, _, take), r)| r.from > 0 && *take <= places)
                .collect();
            let wrong = short.windows(2).any(|w| !w[0] && w[1]);
            why = why.or(wrong.then_some(CallRefusalWire::StatesUnkept));
        }
        // A plan that takes draft tokens leaves a state after each row, and of a longer piece of a
        // prompt the last one.
        if let Some([aside, more]) = w
            .states_free
            .filter(|_| w.max_draft_tokens[plan as usize] > 0)
        {
            let most = 1 + u32::try_from(w.max_draft_tokens[plan as usize]).expect("a few");
            let places: u32 = runs
                .iter()
                .map(|(_, _, take)| if *take > most { 1 } else { *take })
                .sum();
            let asked: u32 = std::mem::take(&mut w.places_asked).iter().sum();
            why =
                why.or((places > aside + more.min(asked)).then_some(CallRefusalWire::StatesUnkept));
            w.places_most = w.places_most.max(places);
        }
        if let Some(why) = why {
            w.refusals += 1;
            w.whys.push(why);
            return Err(BatchRefusedWire::Refused(why));
        }
        (w.batches, w.looks) = (w.batches + 1, 0);
        let invocation = w.batches;
        w.values.iter_mut().for_each(|u| u.way.push_back(false));
        w.did.push(Did::Sent(runs.len()));
        let writes = |request_slot: RequestSlot| {
            s.active_requests[request_slot.index()]
                .as_ref()
                .is_some_and(|o| o.at >= o.prompt)
        };
        let prompts = runs.iter().any(|r| !writes(r.1));
        let sent = |(r, request): (&(usize, RequestSlot, u32), &InFlight)| SentRequest {
            request: request.request,
            prefill: !writes(r.1),
            from: request.from,
            tokens: r.2,
        };
        w.sent_batches
            .push(runs.iter().zip(&requests).map(sent).collect());
        if prompts && runs.iter().any(|r| writes(r.1)) {
            w.plans_beside.insert(plan);
        }
        w.beside += if prompts {
            requests.iter().map(|r| r.draft_tokens.len() as u32).sum()
        } else {
            0
        };
        for ((p, request_slot, take), request) in runs.iter().zip(&requests) {
            let o = s.active_requests[request_slot.index()]
                .as_mut()
                .expect("who has a part sits");
            // A draft network's cached positions may lie in any store, so a pass has the room of
            // the one with the least.
            let room = o.pages.iter().zip(&o.first).map(|(n, left)| n + left);
            w.rooms
                .insert(BatchIndex(*p as u32), room.min().unwrap_or(0) * PAGE);
            o.draft_tokens.clear();
            // For a request with draft tokens, its tokens say how many of its steps are kept.
            if request.draft_tokens.is_empty() {
                ends.extend(w.page_ends(*request_slot, o.request, invocation, o.at..o.at + take));
                o.at += take;
            }
            o.last = if request.gives > 0 {
                invocation
            } else {
                o.last
            };
            w.draft_counts.0 += request.draft_tokens.len() as u32;
            w.reqs.get_mut(&o.request).expect("a request").on_the_way += request.gives as usize;
        }
        s.in_flight.push_back(requests);
        Ok(InvocationIdWire(invocation))
    }

    fn try_admit_request(
        &self,
        s: &mut FakeActiveRequests,
        root: StepIdWire,
        room: u32,
    ) -> Option<RequestSlot> {
        let q = self.request_of(root)?;
        let prompt =
            u32::try_from(self.input_token_count(root)? + self.emitted_token_count(root)?).ok()?;
        // As in the engine: a request slot is not given out while a part of its last request is in
        // flight.
        let runs = |request_slot: usize| {
            s.in_flight
                .iter()
                .flatten()
                .any(|x| x.request_slot.index() == request_slot)
        };
        let request_slot =
            (0..s.active_requests.len()).find(|i| s.active_requests[*i].is_none() && !runs(*i))?;
        s.active_requests[request_slot] = Some(ActiveRequest {
            request: q.number,
            prompt,
            at: 0,
            last: 0,
            pages: [0; 2],
            first: [0; 2],
            draft_tokens: vec![],
            text: {
                let first = self.lock().reqs[&q.number].asked.first;
                (0..prompt).map(|i| first.wrapping_add(i)).collect()
            },
        });
        s.room[request_slot] = room;
        s.order.push(RequestSlot(request_slot as u16));
        Some(RequestSlot(request_slot as u16))
    }

    fn emitted_token_count(&self, root: StepIdWire) -> Option<u64> {
        let w = self.lock();
        w.steps.get(&root.slot).map(|(q, ..)| w.reqs[q].said.into())
    }

    fn set_aside(
        &mut self,
        s: &FakeActiveRequests,
        request_slot: RequestSlot,
    ) -> Option<StepIdWire> {
        let q = s.active_requests[request_slot.index()].as_ref()?.request;
        let mut w = self.lock();
        let r = w
            .reqs
            .get_mut(&q)
            .filter(|r| r.live && !r.left && r.delivered > 0)?;
        assert_eq!(
            r.on_the_way, 0,
            "request {} is set aside with a token on its way",
            q
        );
        r.said = r.delivered;
        let root = w.name();
        w.steps.insert(root, (q, 0, 0));
        Some(step(root))
    }

    fn swap_batched_requests(s: &mut FakeActiveRequests, a: BatchIndex, b: BatchIndex) {
        s.order.swap(a.index(), b.index());
    }

    fn try_allocate_pages(
        &mut self,
        s: &mut FakeActiveRequests,
        request_slot: RequestSlot,
        stores: &[StoreIdWire],
        (least, most): (u32, u32),
    ) -> Option<u32> {
        let at: Vec<usize> = stores
            .iter()
            .map(|store| STORES.iter().position(|x| *x == store.0).expect("a store"))
            .collect();
        let mut w = self.lock();
        let o = s.active_requests[request_slot.index()]
            .as_mut()
            .expect("who gets a page sits");
        // As in the engine: this asks only for free pages. Whether the list in the block table has
        // a place for them is checked at the launch.
        let n = at.iter().map(|i| w.free[*i]).min().unwrap_or(0).min(most);
        if !stores.is_empty() && (n == 0 || n < least) {
            return None;
        }
        for i in at {
            w.free[i] -= n;
            if let Some(numbers) = &mut w.numbers {
                numbers.take(i, request_slot, n);
            }
            o.pages[i] += n;
            w.listed
                .insert((STORES[i], request_slot), o.pages[i] as usize);
        }
        s.counts_pages_given_early(&mut w);
        Some(n)
    }

    fn free_page_count(&self, store: StoreIdWire) -> Option<usize> {
        let i = STORES.iter().position(|x| *x == store.0)?;
        let w = self.lock();
        (!w.no_stores && !w.no_pages_in_stores).then(|| w.free[i] as usize)
    }

    // It keeps no prefixes. The scheduler over a session that does is tested in
    // `batch_scheduler/marks_tests.rs`.
    fn enable_prefix_reuse(
        &mut self,
        _: &mut FakeActiveRequests,
        _: StatesKept,
    ) -> Result<(), &'static str> {
        Err("the scripted session keeps no prefixes")
    }

    fn lookup_prefix(&mut self, _: StepIdWire, _: u64) -> Option<PrefixLookup> {
        None
    }

    fn resume_from_prefix(&mut self, _: &mut FakeActiveRequests, _: RequestSlot) -> PrefixReuse {
        PrefixReuse::NotReused
    }

    fn recurrent_state_places_for(
        &mut self,
        _: &mut FakeActiveRequests,
        n: u32,
        way: u32,
        drafts: u32,
    ) -> u32 {
        let mut w = self.lock();
        w.places_asked = [n + way, drafts];
        w.states_free
            .map_or(n + way + drafts, |[_, more]| more.min(n + way + drafts))
    }

    fn keep_recurrent_state(&mut self, _: &mut FakeActiveRequests, _: RequestSlot) -> bool {
        false
    }

    fn cache_full_pages(&mut self, _: &mut FakeActiveRequests, _: u64) -> usize {
        0
    }

    fn invalidate_cached_prefix(&mut self, _: &mut FakeActiveRequests, _: RequestSlot) {}

    fn evict_for_room(
        &mut self,
        _: &mut FakeActiveRequests,
        _: usize,
        _: usize,
    ) -> (usize, (Option<usize>, Option<usize>)) {
        (0, (None, None))
    }

    fn values_for(
        &mut self,
        plan: u32,
        _: AuxiliaryInputKind,
        _: u32,
        next: &[(ReqIdWire, u32, u32)],
    ) -> Result<Option<InvocationIdWire>, CallErrWire> {
        self.lock().computes(plan, next)
    }

    fn aux_inputs_ready(&self, q: ReqIdWire, from: u32, to: u32, _: AuxiliaryInputKind) -> bool {
        self.lock().all_lie(q, from, to)
    }

    fn piece_end(
        &self,
        q: ReqIdWire,
        from: u32,
        to: u32,
        _: AuxiliaryInputKind,
        units: u32,
    ) -> u32 {
        self.lock().ends_at(q, from, to, units)
    }

    fn common_prefix_len(&self, _: StepIdWire, _: StepIdWire) -> u32 {
        0
    }

    fn request_pages(&self, store: StoreIdWire, request_slot: RequestSlot) -> &[u32] {
        let w = self.lock();
        if let Some(numbers) = &w.numbers {
            let i = STORES.iter().position(|x| *x == store.0).expect("a store");
            let listed = numbers.listed.get(&(i, request_slot));
            // The lists change behind the lock, and a test reads few of them.
            return listed.cloned().unwrap_or_default().leak();
        }
        let n = w.listed.get(&(store.0, request_slot)).copied();
        &NUMBERS[..n.unwrap_or(0)]
    }

    /// As in the engine, it lags behind by up to three tokens.
    fn request_tokens(s: &FakeActiveRequests, request_slot: RequestSlot) -> &[u32] {
        let of = s
            .active_requests
            .get(request_slot.index())
            .and_then(Option::as_ref);
        of.map_or(&[], |o| {
            &o.text[..(o.text.len() / 4 * 4).max(o.prompt as usize)]
        })
    }

    fn remove_request(&mut self, s: &mut FakeActiveRequests, request_slot: RequestSlot) -> bool {
        s.empty(request_slot)
    }

    fn set_output_capacity(s: &mut FakeActiveRequests, request_slot: RequestSlot, n: u32) {
        s.room[request_slot.index()] = n;
    }

    fn set_proposed_tokens(s: &mut FakeActiveRequests, request_slot: RequestSlot, tokens: &[u32]) {
        s.active_requests[request_slot.index()]
            .as_mut()
            .expect("it sits")
            .draft_tokens = tokens.to_vec();
    }

    fn kept_tokens(
        s: &FakeActiveRequests,
        tokens: &mut Vec<(RequestSlot, u32)>,
        ends: &mut Vec<PageEndWire>,
    ) {
        (*tokens, *ends) = s.stays.clone();
        let Some(requests) = &s.read else { return };
        tokens.clear();
        ends.clear();
        let w = s.s.lock();
        for x in requests.iter().filter(|x| w.reqs[&x.request].live) {
            let r = &w.reqs[&x.request];
            // After a rejected draft token the model continues from that token, so what it gives
            // there does not belong to the answer.
            let next = |k: u32| r.asked.first + r.delivered + k;
            let right = (0u32..)
                .zip(&x.draft_tokens)
                .take_while(|(k, draft)| **draft == next(*k))
                .count() as u32;
            let told = |k: u32| match k {
                _ if k > right => next(k) + 7,
                _ if k == right && w.tells_another => next(k) + 100,
                _ => next(k),
            };
            tokens.extend((0..x.gives).map(|k| (x.request_slot, told(k))));
        }
    }

    fn order(s: &FakeActiveRequests) -> Vec<RequestSlot> {
        s.order.clone()
    }
}
