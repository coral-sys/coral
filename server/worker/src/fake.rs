//! A session for the tests. It keeps the ids that it gave out and refuses what it does not know, as
//! the engine does, and it computes nothing. Output `k` of a request is token `Asked::first + k`.
//! For a client that asks through [`FakeQueue`], `first` is the [`first_token`] of its prompt.
use coral_runtime_executor::Executor;
use coral_runtime_executor::{PendingAdmission, RequestQueue, ItemStream};
use coral_runtime_requests::tensor::{of_u32s, words};
use coral_runtime_requests::*;
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

pub(crate) mod batch_session;
pub(crate) mod values;

/// How a device fails in the tests, and what is reported of it.
pub(crate) const LOST: FaultWire = FaultWire::Device {
    cause: Some(DeviceFaultWire {
        device: Some(1),
        kind: FaultKindWire::Device,
        origin: FaultOriginWire::Driver,
        code: Some(3),
        reason: "a planted fault",
        index: None,
    }),
};
pub(crate) const LOST_SAYS: &str =
    "a device failed: a planted fault, code 3, on device 1 (the driver)";

/// If the session is called this often between two batches, the scheduler
/// is taken to go round forever.
const LOOKS: u64 = 1_000_000;
/// The positions in a page.
pub(crate) const PAGE: u32 = 4;
/// The stores that a step writes. A page has a part in each.
const STORES: [u32; 2] = [3, 9];
/// The parent edges of the step graph. A step follows its predecessor on the second.
const EDGES: [u64; 2] = [50, 60];
/// The decode rule that it serves.
pub(crate) const RULE: &str = "test/one";
/// A prompt that begins with this token makes the asking thread panic.
pub(crate) const PANICS: u32 = 66;

/// What a request asks for, and how it goes.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Asked {
    pub(crate) tokens: u32,
    pub(crate) outputs: u32,
    /// The output at which the engine ends it with a fault.
    pub(crate) fault_at: Option<u32>,
    /// The output that ends it, before it has all that it asked for.
    pub(crate) stop_at: Option<u32>,
    /// The most items that its client leaves unread. 0: no limit.
    pub(crate) unread: usize,
    /// Its output 0.
    pub(crate) first: u32,
    /// Its auxiliary inputs: the first token that stands for each, and its number.
    pub(crate) values: &'static [(u32, u32)],
    /// What it was asked with, to be given back.
    pub(crate) label: u64,
}

/// Output 0 for `prompt`: different prompts get different ones, with room for further outputs after
/// each. (FNV-1a over the tokens.)
pub(crate) fn first_token(prompt: &[u32]) -> u32 {
    let hash = prompt
        .iter()
        .fold(0x811c_9dc5_u32, |h, w| (h ^ w).wrapping_mul(0x0100_0193));
    (hash ^ (hash >> 15)) << 8
}

impl Asked {
    /// The most positions that it can use, as the engine counts them: the last output is the input
    /// of no step.
    fn places(&self) -> u64 {
        u64::from(self.tokens) + u64::from(self.outputs.max(1)) - 1
    }
}

#[derive(Default)]
struct Req {
    asked: Asked,
    items: VecDeque<StreamItemWire>,
    /// The number of the client that sleeps on its stream.
    sleeper: Option<WaitingClient>,
    live: bool,
    /// How it ended.
    ended: Option<EndWire>,
    left: bool,
    delivered: u32,
    /// How many tokens it had emitted when it was last preempted. They go in with its prompt
    /// afterwards.
    pub(crate) said: u32,
    on_the_way: usize,
    last_step: u64,
}

/// An answer: the request's number, or why there is none.
pub(crate) type AnswerSlot = Arc<Mutex<Option<Result<u64, SubmitErrorWire>>>>;

/// What the scheduler had the session do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Did {
    /// It submitted a batch with this many requests.
    Sent(usize),
    Delivered,
    /// It dropped a step that a request held.
    GaveBack,
}

/// One request's part of a batch: whether it ran prompt tokens, the position of the first one, and
/// how many.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SentRequest {
    pub(crate) request: u64,
    pub(crate) prefill: bool,
    pub(crate) from: u32,
    pub(crate) tokens: u32,
}

/// The pages of each store by their numbers. As in the engine, the page that came back last is
/// given out first.
#[derive(Default)]
struct Numbers {
    /// The free ones, the next one last.
    free: [Vec<u32>; 2],
    /// Those that each request slot lists in each store, the oldest first.
    listed: BTreeMap<(usize, RequestSlot), Vec<u32>>,
    /// Those that left a list while batches were in flight, each with how many of these must still
    /// come back.
    owed: Vec<(usize, [Vec<u32>; 2])>,
}

impl Numbers {
    /// Request slot `of` gets `n` pages of store `i`.
    fn take(&mut self, i: usize, of: RequestSlot, n: u32) {
        let free = &mut self.free[i];
        let got = free.split_off(free.len() - n as usize);
        let listed = self.listed.entry((i, of)).or_default();
        listed.extend(got.into_iter().rev());
    }

    /// The oldest `gone` pages of `of` in each store leave its lists. They are free once `wait`
    /// batches are over.
    fn leave(&mut self, of: RequestSlot, gone: [u32; 2], wait: usize) {
        let left = [0, 1].map(|i| {
            let n = gone[i] as usize;
            let listed = self.listed.get_mut(&(i, of)).filter(|_| n > 0);
            listed.map_or(vec![], |l| l.drain(..n).collect())
        });
        self.owed.push((wait, left));
        self.come_back(0);
    }

    /// `over` more batches are over.
    fn come_back(&mut self, over: usize) {
        for (wait, pages) in &mut self.owed {
            *wait = wait.saturating_sub(over);
            if *wait == 0 {
                (0..2).for_each(|i| self.free[i].append(&mut pages[i]));
            }
        }
        self.owed.retain(|(wait, _)| *wait > 0);
    }
}

#[derive(Default)]
pub(crate) struct World {
    /// While this is set nobody is let in, so that a test says in which order requests wait.
    pub(crate) holds_queue: bool,
    queue: VecDeque<(Asked, AnswerSlot)>,
    /// What the session says of its plans' lists of rows.
    pub(crate) row_lists: Vec<Option<RowListsWire>>,
    reqs: BTreeMap<u64, Req>,
    /// Steps by slot: the request, the batch that ran the step (0 for a root), and the request's
    /// length up to it.
    steps: BTreeMap<u64, (u64, u64, u32)>,
    /// Free pages in each store.
    pub(crate) free: [u32; 2],
    /// The pages in each store's pool.
    size: [u32; 2],
    /// How many steps back a step reads in each store, itself included. `None`: all steps before
    /// it.
    pub(crate) windows: [Option<u32>; 2],
    /// The most pages that a request may list in a sliding-window store. 0: no limit.
    pub(crate) width: u32,
    /// How many steps the decode rule may run past a request's last one. The session adds them to
    /// the request's positions.
    pub(crate) past: u32,
    /// Why batches were refused.
    pub(crate) whys: Vec<CallRefusalWire>,
    /// The most positions that a client's request may ask for. A longer one is refused, as in the
    /// engine.
    pub(crate) limit: Option<u64>,
    /// The most items that a client who asks through the queue leaves unread. 0: no limit.
    pub(crate) unread: usize,
    names: u64,
    /// The passes in flight, by batch number.
    flight: VecDeque<u64>,
    finished: u64,
    batches: u64,
    /// How often the session was called since the last batch was sent.
    looks: u64,
    /// Of runs by request slot: what came back and has not gone to its client yet, as the request,
    /// its token and its end.
    unheard: Vec<(u64, Option<u32>, Option<EndWire>)>,
    /// The pages by their numbers, for a test that reads which ones a request has. `None`: every
    /// page is number 0.
    numbers: Option<Numbers>,
    /// How many pages each request slot lists in each store.
    listed: BTreeMap<(u32, RequestSlot), usize>,
    broken: Option<FaultWire>,
    /// What was done, in order: batches with their number of requests, outputs that were delivered,
    /// and steps that were dropped.
    pub(crate) did: Vec<Did>,
    /// The parts of each batch, in the order in which the batches went.
    pub(crate) sent_batches: Vec<Vec<SentRequest>>,
    /// This request's client leaves while a batch with the request is submitted.
    pub(crate) leaves_in_submit: Option<u64>,
    /// This many of the next batches are refused before the engine is asked, as if the first
    /// request's slot had no token for its step.
    pub(crate) not_ready: u32,
    /// PLANTED: a page that leaves a request's window is given on at once, though a batch in flight
    /// may read it.
    pub(crate) gives_on_early: bool,
    /// How many pages were given to a request while a batch in flight had them in its list.
    pub(crate) given_while_listed: u32,
    /// It takes one batch at a time: while one is in flight the next one is told to wait.
    pub(crate) one_at_a_time: bool,
    /// It tells every batch to wait, also with nothing in flight, which no session may do.
    pub(crate) always_busy: bool,
    /// It can number no batch any more, so it refuses each for good.
    pub(crate) out_of_numbers: bool,
    /// How many batches were told to wait.
    pub(crate) told_to_wait: u32,
    /// Tokens from this one on are none of the decode rule's. `None`: every number is a token.
    pub(crate) first_invalid_token: Option<u32>,
    /// Its outputs are no tokens, as those of a model that fills a block over a few rounds: none is
    /// reported to the scheduler.
    pub(crate) outputs_are_no_tokens: bool,
    /// The model keeps no pages: the session lists no store, and has none.
    pub(crate) no_stores: bool,
    /// The session lists its stores, and its request slots have no pages in them.
    pub(crate) no_pages_in_stores: bool,
    /// How many draft tokens the batches took, and how many of them were accepted.
    pub(crate) draft_counts: (u32, u32),
    /// For each batch index, how many positions its request's pages in the first store had in the
    /// last batch.
    pub(crate) rooms: BTreeMap<BatchIndex, u32>,
    /// It has a plan that only proposes. A pass leaves the tokens that it was given, 8 bytes each.
    pub(crate) drafts: bool,
    /// Why it refuses every pass, if it does.
    pub(crate) no_pass: Option<CallRefusalWire>,
    /// This many copies are in flight before each pass and still run when it is sent. Each wait
    /// takes in the oldest one and nothing else.
    pub(crate) copies_before_a_pass: u32,
    /// How many copies before the current pass are not over yet.
    older: u32,
    /// The tokens that each pass was given, in their order.
    pub(crate) passes: Vec<Vec<i64>>,
    /// For each batch whose tokens were judged: its number, and the last batch that had been sent
    /// by then.
    pub(crate) judged: Vec<(u64, u64)>,
    /// Until a step is judged, its last right token is reported as a different one, so the
    /// scheduler cannot foresee it.
    pub(crate) tells_another: bool,
    /// The batch number of the last pass.
    pass: u64,
    /// The most draft tokens that a request may have in each plan. Plans past the end of the list
    /// have no limit.
    pub(crate) max_draft_tokens: Vec<u64>,
    /// The plans that keep several states for a request and take no prompt tokens.
    pub(crate) no_prompts: Vec<u32>,
    /// The plans that take prompts beside draft tokens, of a model that keeps states: requests that
    /// have a state before them and at most as many steps as draft tokens and one must stand before
    /// the others.
    pub(crate) pieces: Vec<u32>,
    /// The places for states that a record may take: those set aside for it, and how many more are
    /// freed by others. `None`: any number.
    pub(crate) states_free: Option<[u32; 2]>,
    /// How many of these the scheduler asked for since the last record: from any state, and only
    /// from states with a copy.
    pub(crate) places_asked: [u32; 2],
    /// The most that one record took.
    pub(crate) places_most: u32,
    /// How many draft tokens went beside prompt tokens.
    pub(crate) beside: u32,
    /// The plans of the batches that had prompt tokens beside a decoding request.
    pub(crate) plans_beside: std::collections::BTreeSet<u32>,
    /// This many batches with several requests are refused. The scheduler then sends their requests
    /// alone, one after the other.
    pub(crate) parts: u32,
    /// This request's client leaves while the host waits for a batch.
    pub(crate) leaves_in_wait: Option<u64>,
    /// This request's client leaves while the host waits for a draft pass.
    pub(crate) leaves_in_pass: Option<u64>,
    /// This request comes while the host waits for a batch.
    pub(crate) asks_in_wait: Option<(Asked, AnswerSlot)>,
    /// How many batches were refused.
    pub(crate) refusals: u32,
    /// This request, from this step on, has a step that no plan accepts.
    pub(crate) unmet: Option<(u64, u32)>,
    /// The batch whose submission stops the session.
    pub(crate) stops_at: Option<u64>,
    /// The units for auxiliary inputs of requests.
    pub(crate) values: Option<values::Units>,
    closed: bool,
}

/// Token 0 of every input, as a pass gets it. The others count up from it.
pub(crate) const INPUT: i64 = 10_000;

/// The session and its clients' end, over one shared state.
#[derive(Clone, Default)]
pub(crate) struct Fake(Arc<Mutex<World>>);

fn refused<T>(why: CallRefusalWire) -> Result<T, CallErrWire> {
    Err(CallErrWire::Refused(why))
}

fn step(slot: u64) -> StepIdWire {
    StepIdWire {
        session: 1,
        slot,
        generation: 0,
    }
}

pub(crate) fn req(number: u64) -> ReqIdWire {
    ReqIdWire { session: 1, number }
}

impl World {
    fn name(&mut self) -> u64 {
        self.names += 1;
        self.names
    }

    fn end(&mut self, q: u64, why: EndWire) -> Option<WaitingClient> {
        self.reqs.get(&q).filter(|r| r.live)?;
        // As in the engine: what came back for it goes out before its end. A request that is over
        // gets nothing.
        let mut wake = vec![];
        self.hand_out(Some(q), &mut wake);
        let r = self.reqs.get_mut(&q)?;
        r.live = false;
        r.ended = Some(why);
        r.items.push_back(StreamItemWire::End(why));
        wake.pop().or(r.sleeper.take())
    }

    /// Whether the client of `q` has room for `n` more outputs.
    fn room(&self, q: u64, n: u32) -> bool {
        let back = self
            .unheard
            .iter()
            .filter(|u| u.0 == q && u.1.is_some())
            .count();
        let of = |r: &Req| {
            r.asked.unread == 0
                || r.items.len() + back + r.on_the_way + n as usize <= r.asked.unread
        };
        self.reqs.get(&q).is_none_or(of)
    }

    /// The token that a pass is given for `word`.
    fn answer(&self, word: PassValue) -> Result<i64, CallRefusalWire> {
        let of = |s: StepIdWire| {
            let q = self.steps.get(&s.slot).ok_or(CallRefusalWire::NotLive)?.0;
            Some(&self.reqs[&q])
                .filter(|r| r.live)
                .ok_or(CallRefusalWire::NotLive)
        };
        match word {
            PassValue::Number(n) => Ok(n),
            PassValue::Input { root, token_index } => {
                let r = of(root)?;
                if token_index < r.asked.tokens {
                    Ok(INPUT + i64::from(token_index))
                } else {
                    Err(CallRefusalWire::OutOfRange)
                }
            }
            // As in the engine: only for the step that its request continues from.
            PassValue::Delivered(step) => match of(step)? {
                r if r.last_step == step.slot && r.on_the_way == 0 && r.delivered > 0 => {
                    Ok(i64::from(r.asked.first + r.delivered - 1))
                }
                _ => Err(CallRefusalWire::NotCompleted),
            },
            // There is no page table here, so this is a number that names both.
            PassValue::Cell { batch_index, at } => {
                Ok(i64::from(batch_index.0) << 32 | i64::from(at))
            }
            // It keeps every page of a request.
            PassValue::HeldLength { to, .. } => Ok(to.into()),
            PassValue::OwnFirst { .. } => Ok(0),
        }
    }

    /// Whether `w` is a token of the decode rule.
    fn is_token(&self, w: u32) -> bool {
        self.first_invalid_token.is_none_or(|end| w < end)
    }

    /// How many outputs request `q` was given.
    pub(crate) fn delivered(&self, q: u64) -> u32 {
        self.reqs[&q].delivered
    }

    /// The client of `q` leaves.
    pub(crate) fn leave(&mut self, q: u64) {
        self.reqs.get_mut(&q).expect("a request").left = true;
    }

    /// The number of the request that came last.
    pub(crate) fn last_name(&self) -> u64 {
        *self.reqs.keys().next_back().expect("a request")
    }

    /// How many batches were submitted, passes included.
    pub(crate) fn batches(&self) -> u64 {
        self.batches
    }

    /// The pages of each store that are not in its pool.
    pub(crate) fn taken(&self) -> [u32; 2] {
        [0, 1].map(|i| self.size[i] - self.free[i])
    }

    /// Every step was dropped, and no pass is in flight.
    pub(crate) fn is_empty(&self) -> bool {
        self.steps.is_empty() && self.flight.is_empty()
    }
}

impl Fake {
    /// A session with `pages` pages in each store's pool.
    pub(crate) fn new(pages: u32) -> Self {
        let s = Fake::default();
        s.with_pools([pages; 2])
    }

    /// The same, with a pool size for each store.
    pub(crate) fn with_pools(self, pages: [u32; 2]) -> Self {
        let mut w = self.lock();
        (w.free, w.size) = (pages, pages);
        drop(w);
        self
    }

    /// The same, and each page has a number of its own.
    pub(crate) fn with_numbered_pages(self) -> Self {
        let mut w = self.lock();
        w.numbers = Some(Numbers {
            free: w.size.map(|n| (0..n).collect()),
            ..Numbers::default()
        });
        drop(w);
        self
    }

    /// Locks the state, and counts the call. A test fails here if [`LOOKS`] calls came without a
    /// batch: a scheduler that is always refused would otherwise go round forever.
    pub(crate) fn lock(&self) -> MutexGuard<'_, World> {
        let mut w = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        w.looks += 1;
        assert!(
            w.looks < LOOKS || std::thread::panicking(),
            "no batch went for {LOOKS} looks at the session: whoever schedules goes round"
        );
        w
    }

    /// Puts a request into the queue, and returns where its answer will be.
    pub(crate) fn put(&self, asked: Asked) -> AnswerSlot {
        let answer = AnswerSlot::default();
        self.lock().queue.push_back((asked, Arc::clone(&answer)));
        answer
    }

    /// How many requests wait in the queue.
    pub(crate) fn queued(&self) -> usize {
        self.lock().queue.len()
    }

    /// Takes out what the client of `q` has not read: the tokens, and the end.
    pub(crate) fn read(&self, q: u64) -> (Vec<u32>, Option<EndWire>) {
        let (mut out, mut end) = (Vec::new(), None);
        for i in self
            .lock()
            .reqs
            .get_mut(&q)
            .map(|r| std::mem::take(&mut r.items))
            .unwrap_or_default()
        {
            match i {
                StreamItemWire::Chunk(c) => {
                    out.extend(
                        words(&c.data)
                            .expect("tokens")
                            .map(|w| u32::try_from(w).expect("a token")),
                    );
                }
                StreamItemWire::End(e) => end = Some(e),
            }
        }
        (out, end)
    }

    /// The client of `q` sleeps under this number until its next output, if the request was
    /// admitted.
    pub(crate) fn sleep(&self, q: u64, number: WaitingClient) {
        self.lock()
            .reqs
            .get_mut(&q)
            .into_iter()
            .for_each(|r| r.sleeper = Some(number));
    }

    /// The client of `q` leaves.
    pub(crate) fn leave(&self, q: u64) {
        self.lock().leave(q);
    }

    pub(crate) fn closed(&self) -> bool {
        self.lock().closed
    }

    /// No request is served or waits in the queue.
    pub(crate) fn idle(&self) -> bool {
        let w = self.lock();
        w.queue.is_empty() && w.reqs.values().all(|r| !r.live)
    }
}

impl Executor for Fake {
    type Client = FakeQueue;
    type Closed = ();

    fn intake(&self) -> Option<FakeQueue> {
        Some(FakeQueue(self.clone()))
    }

    fn model_info(&self) -> Option<ModelInfo> {
        let w = self.lock();
        Some(ModelInfo {
            name: b"m".to_vec(),
            rules: vec![RuleInfo {
                id: RULE.into(),
                words: vec![],
            }],
            max_request_tokens: w.limit.unwrap_or(64),
            width: w.past.saturating_add(1),
        })
    }

    fn admit_waiting(&mut self) -> AdmittedWire {
        let mut w = self.lock();
        let mut requests = Vec::new();
        if w.holds_queue {
            return AdmittedWire {
                requests,
                wake: Vec::new(),
            };
        }
        while let Some((asked, answer)) = w.queue.pop_front() {
            let places = asked.places();
            if let Some(limit) = w.limit.filter(|limit| places > *limit) {
                *answer.lock().expect("no panic held it") = Some(Err(SubmitErrorWire::TooLarge {
                    asked: places,
                    limit,
                }));
                continue;
            }
            let (q, root) = (w.name(), w.name());
            w.steps.insert(root, (q, 0, 0));
            w.reqs.insert(
                q,
                Req {
                    asked,
                    live: true,
                    last_step: root,
                    ..Req::default()
                },
            );
            if let Some(u) = w.values.as_mut().filter(|_| !asked.values.is_empty()) {
                u.kept.push(q);
            }
            *answer.lock().expect("no panic held it") = Some(Ok(q));
            requests.push(AdmittedRequestWire {
                root: step(root),
                label: asked.label,
            });
        }
        AdmittedWire {
            requests,
            wake: Vec::new(),
        }
    }

    fn request_of(&self, s: StepIdWire) -> Option<ReqIdWire> {
        self.lock().steps.get(&s.slot).map(|(q, ..)| req(*q))
    }

    fn is_live(&self, q: ReqIdWire) -> bool {
        self.lock()
            .reqs
            .get(&q.number)
            .is_some_and(|r| r.live && !r.left)
    }

    fn end_request(&mut self, q: ReqIdWire, why: ServerEndReason) -> Option<WaitingClient> {
        let why = match why {
            ServerEndReason::Cancelled => EndWire::Cancelled,
            ServerEndReason::Stopped => EndWire::Shutdown,
            ServerEndReason::Unserved => EndWire::Unserved,
        };
        self.lock().end(q.number, why)
    }

    fn deliver_tokens(&mut self, wake: &mut Vec<WaitingClient>) -> bool {
        self.lock().hand_out(None, wake);
        true
    }

    fn broken(&self) -> Option<FaultWire> {
        self.lock().broken
    }

    fn give_up(&mut self) {
        self.lock().broken.get_or_insert(FaultWire::GivenUp);
    }

    fn shutdown(&mut self, _: ServerEndReason) -> Vec<WaitingClient> {
        let mut w = self.lock();
        let why = if w.broken.is_some() {
            EndWire::Fault
        } else {
            EndWire::Shutdown
        };
        for (_, answer) in w.queue.drain(..) {
            *answer.lock().expect("no panic held it") = Some(Err(SubmitErrorWire::Faulted));
        }
        // As in the engine: whatever came back goes out first.
        let mut wake = vec![];
        w.hand_out(None, &mut wake);
        let open: Vec<u64> = w.reqs.keys().copied().collect();
        wake.extend(open.into_iter().filter_map(|q| w.end(q, why)));
        wake
    }

    fn close(self) -> Result<(), FaultWire> {
        self.lock().closed = true;
        Ok(())
    }

    fn shape(&self) -> Option<StepSchemaWire> {
        let w = self.lock();
        let of = |i: usize| StoreSchema {
            store: StoreIdWire(STORES[i]),
            cells: PAGE,
            max_request_units: w.size[i],
            width: if w.windows[i].is_some() && w.width > 0 {
                w.width
            } else {
                u32::MAX
            },
            window: w.windows[i],
        };
        let stores = if w.no_stores {
            vec![]
        } else {
            vec![of(0), of(1)]
        };
        Some(StepSchemaWire {
            edges: EDGES.into(),
            chain: 1,
            feed: None,
            stores,
        })
    }

    fn propose(&mut self, pass: &PassWire) -> Result<InvocationIdWire, CallErrWire> {
        let mut w = self.lock();
        if !w.drafts {
            return refused(CallRefusalWire::OutOfRange);
        }
        if let Some(why) = w.no_pass {
            return refused(why);
        }
        if w.stops_at == Some(w.batches + 1) {
            w.broken = Some(LOST);
            return Err(CallErrWire::Stopped(LOST));
        }
        // As in the engine: a pass goes right after its batch, whose cached positions it reads.
        if pass.behind.0 != w.batches || !w.flight.is_empty() {
            return refused(CallRefusalWire::NotLive);
        }
        let words: Result<Vec<i64>, CallRefusalWire> = pass
            .runs
            .iter()
            .flat_map(|r| &r.words)
            .map(|x| w.answer(*x))
            .collect();
        let words = words.map_err(CallErrWire::Refused)?;
        (w.batches, w.looks) = (w.batches + 1, 0);
        let invocation = w.batches;
        w.passes.push(words);
        w.pass = invocation;
        w.older = w.copies_before_a_pass;
        w.flight.push_back(invocation);
        Ok(InvocationIdWire(invocation))
    }

    fn proposals(&self, InvocationIdWire(invocation): InvocationIdWire) -> Option<Vec<u8>> {
        let w = self.lock();
        let last = w
            .passes
            .last()
            .filter(|_| w.pass == invocation && invocation <= w.finished)?;
        Some(last.iter().flat_map(|x| x.to_le_bytes()).collect())
    }

    /// As in the engine: takes in the oldest batch in flight, then the next one, until `invocation`
    /// is in.
    fn wait_for(
        &mut self,
        InvocationIdWire(invocation): InvocationIdWire,
    ) -> Result<(), CallErrWire> {
        let mut w = self.lock();
        if invocation > w.batches {
            return refused(CallRefusalWire::NotLive);
        }
        if w.values.is_some() {
            // The batch of a value is the oldest one when the scheduler waits for it.
            w.way_over(true);
            if w.values.as_ref().is_some_and(|u| u.faults) {
                w.broken = Some(LOST);
                return Err(CallErrWire::Stopped(LOST));
            }
            w.finished = w.finished.max(invocation);
        }
        if !w.passes.is_empty() && w.pass == invocation {
            if let Some(q) = w.leaves_in_pass.take() {
                w.reqs.get_mut(&q).expect("a request").left = true;
            }
        }
        while w.finished < invocation {
            if w.older > 0 {
                w.older -= 1;
            } else {
                w.finished = w
                    .flight
                    .pop_front()
                    .expect("a batch that was sent and is not over is on its way");
            }
        }
        Ok(())
    }

    fn try_wait_for(
        &mut self,
        InvocationIdWire(invocation): InvocationIdWire,
    ) -> Result<bool, CallErrWire> {
        let w = self.lock();
        match w.broken {
            Some(why) => Err(CallErrWire::Stopped(why)),
            None if invocation > w.batches => refused(CallRefusalWire::NotLive),
            None => Ok(invocation <= w.finished),
        }
    }

    fn fitting(&self, draft_tokens: &[u32]) -> usize {
        let w = self.lock();
        draft_tokens.iter().take_while(|g| w.is_token(**g)).count()
    }

    fn can_reserve(&self, q: ReqIdWire) -> bool {
        self.lock().room(q.number, 1)
    }

    fn input_token_count(&self, root: StepIdWire) -> Option<u64> {
        let w = self.lock();
        w.steps
            .get(&root.slot)
            .map(|(q, ..)| w.reqs[q].asked.tokens.into())
    }

    fn max_places(&self, root: StepIdWire) -> Option<u64> {
        let w = self.lock();
        w.steps
            .get(&root.slot)
            .map(|(q, ..)| w.reqs[q].asked.places() + u64::from(w.past))
    }

    fn drop_step(&mut self, s: StepIdWire) -> Result<(), CallErrWire> {
        let mut w = self.lock();
        w.did.push(Did::GaveBack);
        w.steps
            .remove(&s.slot)
            .map_or(refused(CallRefusalWire::NotLive), |_| Ok(()))
    }
}

/// The clients' end.
pub(crate) struct FakeQueue(pub(crate) Fake);

pub(crate) struct FakeAnswer {
    of: Fake,
    answer: AnswerSlot,
}

/// When this is dropped, its request ends as one whose client left.
pub(crate) struct FakeStream {
    of: Fake,
    q: u64,
}

impl RequestQueue for FakeQueue {
    type Answer = FakeAnswer;

    fn ask(&self, r: RequestWire) -> FakeAnswer {
        let list = |l: &[NamedTensorWire], name: &str| -> Vec<i128> {
            l.iter()
                .find(|t| t.name == name)
                .and_then(|t| Some(words(&t.data)?.collect()))
                .unwrap_or_default()
        };
        let (prompt, outputs) = (list(&r.inputs, "prompt"), list(&r.params, "max_new"));
        assert!(prompt.first() != Some(&PANICS.into()), "told to panic");
        let prompt: Vec<u32> = prompt
            .into_iter()
            .map(|w| u32::try_from(w).expect("a token"))
            .collect();
        let unread = self.0.lock().unread;
        let (tokens, first) = (prompt.len() as u32, first_token(&prompt));
        let asked = Asked {
            tokens,
            outputs: outputs[0] as u32,
            unread,
            first,
            label: r.label,
            ..Asked::default()
        };
        FakeAnswer {
            of: self.0.clone(),
            answer: self.0.put(asked),
        }
    }
}

impl FakeStream {
    /// The number of its request.
    pub(crate) fn number(&self) -> u64 {
        self.q
    }
}

impl PendingAdmission for FakeAnswer {
    type Stream = FakeStream;

    fn take(&mut self) -> Option<Result<FakeStream, SubmitErrorWire>> {
        let answer = self.answer.lock().expect("no panic held it").take()?;
        Some(answer.map(|q| FakeStream {
            of: self.of.clone(),
            q,
        }))
    }

    fn give_up(self) {
        if let Some(Ok(q)) = *self.answer.lock().expect("no panic held it") {
            self.of.leave(q);
        }
    }
}

impl ItemStream for FakeStream {
    fn try_next(&mut self) -> Option<StreamItemWire> {
        self.of.lock().reqs.get_mut(&self.q)?.items.pop_front()
    }

    fn wake_on(&mut self, number: WaitingClient) {
        self.of
            .lock()
            .reqs
            .get_mut(&self.q)
            .expect("a request")
            .sleeper = Some(number);
    }

    fn stop(self, _: u32) {}
}

impl Drop for FakeStream {
    fn drop(&mut self) {
        self.of.leave(self.q);
    }
}
