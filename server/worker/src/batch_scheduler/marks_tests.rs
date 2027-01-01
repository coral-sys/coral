//! The batch scheduler over a made-up session that keeps prefixes ([`Made`]). It computes nothing,
//! but each of its pages holds the tokens that a batch wrote there, and
//! each step checks that all it reads is its own text. So a page that was reused too early, or that
//! belongs to another prompt, is noticed at once.
use crate::policies_for_tests::CutByTimes;
use coral_runtime_requests::{BatchIndex, RequestSlot, StoreIdWire, AuxiliaryInputKind, WaitingClient};
use super::*;
use crate::batch_scheduler_tests::FIRST_COPIES;
use crate::drafter::{Drafter, DraftOutput, DraftBatch};
use crate::cached::CachedPromptTokens;
use crate::clients::Clients;
use crate::fake::{req, FakeQueue};
use crate::scheduler::{NextIteration, Scheduler};
use crate::batch_scheduler::{Out, AHEAD, CLIENT_READ_SLEEP, STANDS, AuxInputPlans};
use crate::Executor;
use coral_server_scheduling_policy::{Knobs, WindowPoolSizing, Window};
use coral_runtime_executor::{
    CopiesInFlight, TransferCounts, PrefixLookup, HowMade, FollowingSubmission,
};
use coral_runtime_requests::*;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

const PAGE: usize = 4;
const STORES: usize = 2;
/// In a page list, or at a mark of the cache: the page of the sliding-window store has left.
const GONE: u32 = u32::MAX;

/// How texts keep their recurrent states here, with one in each stretch of `each` tokens. The
/// scheduler only passes `lookback` and `look` on to the session. They differ, so that a mix-up
/// shows.
fn kept(each: u32) -> StatesKept {
    StatesKept {
        tokens_between_states: each,
        lookback: 5,
        max_pages_searched: 7,
        prompt_ends_offloaded: false,
    }
}

/// A page: the tokens in its cells, how many request slots read it, and whether the cache has it.
#[derive(Clone, Default)]
struct Paper {
    tokens: Vec<u32>,
    readers: u32,
    cached: bool,
    /// A batch wrote here and no draft pass did after it, or a pass left a number that is not
    /// finite.
    broke: bool,
    /// For each position the token after it that a draft pass was given since a batch wrote there.
    /// `None`: no pass wrote it. [`NOT_FINITE`]: one left a number there that is not finite.
    behind: [Option<i64>; PAGE],
}

/// See [`Paper::behind`].
const NOT_FINITE: i64 = i64::MIN;

/// What a draft pass knows of one part of the batch that it follows.
struct Part {
    /// The pages of its request, and the tokens that ran.
    lists: [Vec<u32>; STORES],
    text: Vec<u32>,
}

struct Asked {
    prompt: Vec<u32>,
    outputs: usize,
    heard: Vec<u32>,
    ended: Option<EndWire>,
    /// How often the request was preempted, how many of its tokens had been said by the last time,
    /// and how many of these its current run takes in by pieces, as a prompt. The others go in one
    /// a step, and its client does not get them again.
    runs: u32,
    said: usize,
    pieces: usize,
}

impl Asked {
    /// The tokens that its current run takes in before the answer goes on: the prompt, and what was
    /// said before the run began.
    fn input(&self) -> Vec<u32> {
        [&self.prompt[..], &self.heard[..self.said]].concat()
    }

    /// How many of those go in by pieces.
    fn tokens(&self) -> usize {
        self.prompt.len() + self.pieces
    }
}

struct Mark {
    pages: [u32; STORES],
    /// The state after it is kept.
    state: bool,
    used: u64,
}

/// What the scheduler asked of the session, in order. The numbers in `Look`, `Begin` and `Hold`
/// name the request.
#[derive(Debug, PartialEq, Eq)]
enum Did {
    Go,
    Back,
    Look(u64),
    Begin(u64, PrefixReuse),
    Keep,
    Room(usize),
    /// Room for so many pages of the sliding-window store is asked for.
    WindowedRoom(usize),
    /// A request asked for more pages than were free.
    Short,
    Invalidate,
    /// A state of the request is kept, after so many of its tokens.
    Hold(u64, usize),
    /// Room is asked for what this request would bring back from host memory.
    RestoreRoom(u64),
    /// The request starts a restore: its slot gets pages for all that comes back.
    Fetch(u64),
}

struct Made {
    pool: [Vec<Paper>; STORES],
    asked: BTreeMap<u64, Asked>,
    /// The requests that end at a stop token, and after how many output tokens. The scheduler does
    /// not know this.
    stops: BTreeMap<u64, usize>,
    /// Every third request ends that way, where the scheduler expects some more tokens.
    some_stop: bool,
    /// A request arrives while the batch in flight runs, and is admitted after this iteration.
    knocks: bool,
    cache: BTreeMap<Vec<u32>, Mark>,
    changes: u64,
    /// When the cache was last given pages, and how many it got since then as batches came back.
    /// The next `cache_full_pages` counts those too, as the real session does
    /// (`ServedActiveRequests::take_early`). Without that the scheduler would rely on outdated
    /// lookups, and no test over this session would show it. The real session is tested by
    /// `who_comes_a_record_later_finds_the_common_pages` (tests/fake-driver).
    kept_at: u64,
    early: usize,
    /// The requests that are told that they cannot continue from the cache, though it has pages for
    /// them.
    crowded: BTreeSet<u64>,
    /// States of these requests find no place to be kept.
    unkept: BTreeSet<u64>,
    /// How many places for states are free. All others have states that no request is about to
    /// read. `None`: there are always enough.
    places: Option<u32>,
    /// It cannot keep prefixes, and says so when it is asked to.
    cannot: bool,
    /// It keeps no prefixes, and every lookup finds nothing.
    none: bool,
    /// How many batches may be in flight at once.
    depth: usize,
    /// Behind a multiple of how many tokens a prompt is cut: where a page ends, or inside one.
    grain: u32,
    /// Full pages also go into the cache if a batch took one of their tokens, or an earlier one,
    /// directly from the GPU, once the host has it. The engine offers no page of that request from
    /// there on.
    keeps_fed: bool,
    /// How often room was asked for while no batch ran, so in front of a launch.
    in_front: usize,
    /// The last piece of a prompt leaves the state after the last whole page and goes on in the
    /// same batch.
    on_the_way: bool,
    /// How many parts were to leave such a state and found no place for it.
    unplaced: u64,
    /// There are never more places for states than `most`. `wanted`: how many were asked for since
    /// the last batch.
    most: u32,
    wanted: u32,
    /// The client of this request has no room for a token.
    full: Option<u64>,
    /// The client of this request holds its output list when a batch reserves the place for its
    /// token, so many times: it had room when it was asked right before, and the batch is refused.
    has_list: Option<(u64, u32)>,
    /// Its model keeps a recurrent state for each request.
    recurrent_states: bool,
    /// The most tokens of one text. It does not count with a sliding window.
    longest: u32,
    /// Whether it takes a preempted request's earlier output back in by pieces ([`Asked::pieces`]).
    /// `None`: it cannot preempt.
    anew: Option<bool>,
    /// How many preemptions there were, and how many of them hit a request with no new token since
    /// its last one.
    preemption_counts: [usize; 2],
    /// These requests cannot be preempted.
    stay: BTreeSet<u64>,
    /// For these the session does not know, once they were preempted, how many tokens they said.
    forgets: BTreeSet<u64>,
    /// On every `told[0]`th delivery some client holds its output list, so tokens stay undelivered
    /// (0: never). `told[1]`: how many deliveries there were.
    told: [u32; 2],
    /// How many positions of the second store a step reads, its own among them. `None`: all.
    window: Option<usize>,
    did: Vec<Did>,
    /// The plan of each batch that went.
    went: Vec<u32>,
    /// Each piece of a prompt that went: the request, where it began, and its tokens.
    pieces: Vec<(u64, usize, usize)>,
    /// The plans that are for greedy requests alone, the requests for which something is drawn,
    /// and how many batches were refused since one of these was in such a plan.
    greedy_plans: Vec<u32>,
    draws: BTreeSet<u64>,
    drawn_in_twins: usize,
    /// To whom each batch that went gives a token, behind its plan.
    gives: Vec<(u32, Vec<u64>)>,
    /// The parts that read a kept state and wrote another one: the request, the place where the
    /// part began, and its steps.
    parted: Vec<(u64, usize, usize)>,
    /// How many steps the batches ran.
    steps: u64,
    /// What the last lookup of each request found: the tokens that it can continue after, the count
    /// of cache changes at that time, and how far the cache has pages of its prompt.
    found: BTreeMap<u64, (u32, u64, usize)>,
    /// The pages of each request slot, as the last call left them.
    lists: Vec<[Vec<u32>; STORES]>,
    plans: Vec<Option<PlanLimits>>,
    /// A text keeps a state in each stretch of so many tokens. 0: none but at its end.
    each: u32,
    /// The seed for what happens to the draft pass after each batch. 0: no speculative decoding.
    passes: u64,
    /// Every draft pass goes and leaves good numbers.
    sure: bool,
    /// No pass leaves the host any output, and the drafter says so (`true`) or does not (`false`).
    /// `None`: they leave some.
    silent: Option<bool>,
    /// What the draft model keeps for a position does not depend on the next token. So a request
    /// may continue from a text whose last positions no pass wrote, after the last batch of its
    /// answer. A draft token that reads them is worse, and no output token is wrong.
    by_positions: bool,
    /// How many pairs of prompts were compared.
    compared: std::cell::Cell<usize>,
    /// What the last pass left: for each request of its batch, whether its numbers are broken.
    /// `None`: it left nothing.
    left: Option<Vec<u8>>,
    /// For each part of the last completed batch, the pages that it was the first to write since a
    /// pass wrote them: store and page number.
    ran: Vec<Vec<(usize, u32)>>,
    /// The parts of that batch. `None`: its request left while the batch ran.
    parts: Vec<Option<Part>>,
    /// How many positions no pass had written in the pages that requests found.
    unmade: usize,
    /// The requests that the last batch ran and no pass wrote for, and those of all batches before
    /// it.
    no_pass: [BTreeSet<u64>; 2],
    /// What it has in host memory. By default nothing, and then the scheduler asks for no copies.
    host: host_offload::Host,
    /// Ranges of prompt tokens that must go in together, as those of a picture, by request: from
    /// the first of each pair on, before the second. The next `unlaid` values still have to be
    /// computed, each by a batch of its own; all others are ready.
    groups: BTreeMap<u64, Vec<(u32, u32)>>,
    unlaid: u32,
    /// How many pages a slot's list for the sliding-window store can hold, and how many entries of
    /// it name pages in front of the window that have not left yet.
    width: u32,
    before: usize,
    /// How often the scheduler may still ask how many pages are free. So a plan that is dealt out
    /// over and over fails the test instead of hanging it.
    asks: std::cell::Cell<u64>,
}

/// A drafter that proposes no draft tokens but whose passes go after batches, some of them not. The
/// fields: the pass, whether every pass goes ([`BlockOrigin::sure`]), [`BlockOrigin::silent`], and
/// [`BlockOrigin::by_positions`].
struct Sometimes(Mutex<PassWire>, bool, Option<bool>, bool);

impl Drafter for Sometimes {
    fn prepare_draft_pass(
        &self,
        _: u32,
        batch: &DraftBatch,
    ) -> Result<Option<MutexGuard<'_, PassWire>>, String> {
        match batch.invocation.0 % 13 {
            _ if self.1 => {}
            5 => return Ok(None),
            9 => return Err("its block has no room".into()),
            _ => {}
        }
        // The tokens after all steps, and each request's first position and its steps.
        let run = |buffer, words| PassRunWire {
            buffer,
            kind: IntKind::I64,
            words,
        };
        let rows = batch
            .requests
            .iter()
            .flat_map(|r| [i64::from(r.first), r.step_inputs.len() as i64]);
        let mut pass = self.0.lock().expect("no panic held it");
        pass.runs = vec![
            run(
                0,
                batch
                    .requests
                    .iter()
                    .flat_map(|r| r.step_inputs.iter().copied())
                    .collect(),
            ),
            run(1, rows.map(PassValue::Number).collect()),
        ];
        Ok(Some(pass))
    }

    fn read_draft_outputs(
        &self,
        _: u32,
        batch: &DraftBatch,
        left: &[u8],
        each: &mut dyn FnMut(BatchIndex, DraftOutput),
    ) {
        assert_eq!(
            left.len(),
            if self.2.is_some() {
                0
            } else {
                batch.requests.len()
            }
        );
        left.iter().enumerate().for_each(|(i, b)| {
            each(
                BatchIndex(i as u32),
                DraftOutput {
                    token_ids: vec![],
                    has_invalid_output: *b > 0,
                },
            )
        });
    }

    fn proposes_draft_tokens(&self, _: u32) -> bool {
        self.2 != Some(true)
    }

    fn needs_next_token(&self) -> bool {
        !self.3
    }
}

struct ActiveRequest {
    q: u64,
    /// Its tokens as the GPU has them. The host has read the first `host` of them.
    text: Vec<u32>,
    host: usize,
    /// How many of them ran in batches that are back, and (`ran`) in all batches that went.
    pos: usize,
    ran: usize,
    lists: [Vec<u32>; STORES],
    /// How many of its pages were offered to the cache.
    kept: usize,
    /// How many tokens of a cached prefix it continued after.
    began: usize,
    /// After how many of its tokens a state of it is kept.
    held: Vec<usize>,
    /// How far its lookup found pages, if that is further than it could continue from. Else 0.
    led: usize,
    /// Its next step reads a kept state and writes another one.
    parts: bool,
    /// The scheduler said that it leaves a state inside a batch.
    leaves: bool,
    /// It took in a token that the host had not read.
    fed: bool,
    /// How many of the tokens that come next its client already has.
    silent: usize,
}

#[derive(Default)]
struct MadeActiveRequests {
    active_requests: Vec<Option<ActiveRequest>>,
    order: Vec<RequestSlot>,
    /// The batches in flight, the oldest first: for each part its request slot, its request and its
    /// steps.
    flight: VecDeque<Vec<(RequestSlot, u64, usize)>>,
    /// The pages that each of those batches reads or writes, by store and number. No request may
    /// get one of them before the batch is back.
    uses: VecDeque<BTreeSet<(usize, u32)>>,
    /// How many batches went, and how many are back.
    went: [u64; 2],
    /// The parts of the batch that is back, each with its token, not yet delivered.
    read: Option<Vec<(RequestSlot, u64, Option<u32>)>>,
    /// The token that each part of the batch that is back gave, by its request slot.
    gave: Vec<(RequestSlot, u32)>,
    /// The pages of requests that left, each until so many batches are back: batches that went
    /// while the request had its slot may read them.
    left: Vec<(u64, [Vec<u32>; STORES])>,
    /// The pages of requests that left with a part still in flight. As in the engine, the slot
    /// keeps them until that part's batch is judged, and by then the next batch has gone. So they
    /// are free one batch later than if they had been given back at once.
    leaving: Vec<(u64, [Vec<u32>; STORES])>,
    /// The pages of slots that came free since the last look ([`Made::releases`]).
    unsaid: Vec<[Vec<u32>; STORES]>,
    /// The request slots whose pages come back from host memory.
    comes: Vec<host_offload::RestoringSlot>,
    /// Pages that the cache evicted while a batch or a copy ran: until so many batches and so many
    /// copies are over, then the store and the page. As in the engine, a page is free once all that
    /// was in flight at the eviction is over.
    going: Vec<(u64, u64, usize, u32)>,
}

impl MadeActiveRequests {
    /// Request `q` left its slot, which had the pages `lists`.
    fn leaves_with(&mut self, q: u64, lists: [Vec<u32>; STORES]) {
        if self.flight.iter().flatten().any(|x| x.1 == q) {
            self.leaving.push((q, lists));
        } else {
            self.unsaid.push(lists);
        }
    }

    /// Requests that left and have no part in flight any more give their pages back. These wait for
    /// all batches that have gone by now.
    fn frees_up(&mut self) {
        let runs = |q: u64| self.flight.iter().flatten().any(|x| x.1 == q);
        for (_, lists) in self
            .leaving
            .extract_if(.., |(q, _)| !runs(*q))
            .collect::<Vec<_>>()
        {
            self.left.push((self.went[0], lists));
        }
    }
}

/// The token that follows `text`: another one for another text.
fn next(text: &[u32]) -> u32 {
    text.iter()
        .fold(0x811c_9dc5_u32, |h, w| (h ^ w).wrapping_mul(0x0100_0193))
        % 50_000
        + 1_000
}

/// The `outputs` tokens that the client of a request with this prompt gets.
fn story(prompt: &[u32], outputs: usize) -> Vec<u32> {
    let mut text = prompt.to_vec();
    (0..outputs).for_each(|_| text.push(next(&text)));
    text.split_off(prompt.len())
}

/// Checks page `k` of `text`, which request `q` finds: **each position in it is what the request's
/// own passes would have made**, by the token after it if the network goes by that one
/// (`needs_next`), and with [`BEHIND_A_PAGE`] at the end. Returns how many no pass wrote.
fn made_as_its_own(page: &Paper, (q, k): (u64, usize), text: &[u32], needs_next: bool) -> usize {
    let own = |i: usize| {
        if i + 1 < PAGE {
            i64::from(text[k * PAGE + i + 1])
        } else {
            BEHIND_A_PAGE
        }
    };
    for (i, behind) in page.behind.iter().enumerate() {
        let right = behind.is_none_or(|w| !needs_next || w == own(i) || w == NOT_FINITE);
        assert!(
            right,
            "request {q} finds page {k}, whose position {i} was made with {behind:?} and not {}",
            own(i)
        );
    }
    page.behind.iter().filter(|b| b.is_none()).count()
}

fn root(q: u64) -> StepIdWire {
    StepIdWire {
        session: req(q).session,
        slot: q,
        generation: 0,
    }
}

impl Made {
    fn new(pages: usize) -> Self {
        let plan = |requests, steps, prompts| {
            Some(PlanLimits {
                max_requests: requests,
                max_steps: steps,
                takes_silent_steps: prompts,
                max_proposed_tokens: 0,
                takes_prompts: prompts,
                takes_answers: true,
            })
        };
        Made {
            pool: [vec![Paper::default(); pages], vec![Paper::default(); pages]],
            asked: BTreeMap::new(),
            stops: BTreeMap::new(),
            some_stop: false,
            knocks: false,
            cache: BTreeMap::new(),
            changes: 0,
            kept_at: 0,
            early: 0,
            crowded: BTreeSet::new(),
            unkept: BTreeSet::new(),
            places: None,
            cannot: false,
            none: false,
            depth: 1,
            grain: PAGE as u32,
            keeps_fed: true,
            in_front: 0,
            on_the_way: false,
            unplaced: 0,
            most: u32::MAX,
            wanted: 0,
            full: None,
            has_list: None,
            recurrent_states: false,
            longest: 64,
            anew: Some(false),
            preemption_counts: [0; 2],
            stay: BTreeSet::new(),
            forgets: BTreeSet::new(),
            told: [0; 2],
            window: None,
            did: vec![],
            went: vec![],
            pieces: vec![],
            greedy_plans: vec![],
            draws: BTreeSet::new(),
            drawn_in_twins: 0,
            gives: vec![],
            steps: 0,
            parted: vec![],
            found: BTreeMap::new(),
            lists: vec![],
            plans: vec![plan(2, 2, false), plan(8, 8, false), plan(8, 32, true)],
            each: 0,
            passes: 0,
            sure: false,
            silent: None,
            by_positions: false,
            compared: std::cell::Cell::new(0),
            left: None,
            ran: vec![],
            parts: vec![],
            unmade: 0,
            no_pass: Default::default(),
            host: host_offload::Host::default(),
            groups: BTreeMap::new(),
            unlaid: 0,
            width: u32::MAX,
            before: 0,
            asks: std::cell::Cell::new(u64::MAX),
        }
    }

    /// A scheduler for four requests at once.
    fn scheduler(&self) -> BatchScheduler<Made> {
        self.scheduler_for(4)
    }

    /// A scheduler for `requests` requests at once.
    fn scheduler_for(&self, requests: u16) -> BatchScheduler<Made> {
        let k = Knobs {
            chunk: self
                .plans
                .iter()
                .flatten()
                .filter(|p| p.takes_prompts)
                .map(|p| p.max_steps as u32)
                .max()
                .expect("a plan of prompts"),
            page: PAGE as u32,
            grain: self.grain,
            steps_per_batch: if self.passes > 0 { 2 } else { 1 },
            pages_at_once: 2,
            token_from_host: true,
            token_from_gpu: self.depth > 1,
            depth: self.depth,
            places: if self.window.is_some() {
                160
            } else {
                self.longest
            },
            pages: self.pool[0].len() as u32,
            window: Window::of(&self.shape().expect("a shape").stores, PAGE as u32)
                .expect("one window"),
        };
        let mut scheduler = BatchScheduler::new(self.plans.clone(), k, requests)
            .expect("a scheduler")
            .with_prefix_cache(self.recurrent_states, kept(self.each));
        // How many pages come back at once until a copy was timed. Most tests have no clock, so
        // none is.
        scheduler.pace.first = Some(FIRST_COPIES);
        if self.passes == 0 {
            return scheduler;
        }
        let pass = PassWire {
            plan: 9,
            behind: InvocationIdWire(0),
            params: vec![],
            runs: vec![],
            stages: vec![],
        };
        scheduler
            .drafting(
                Arc::new(Sometimes(
                    Mutex::new(pass),
                    self.sure,
                    self.silent,
                    self.by_positions,
                )),
                self.recurrent_states,
            )
            .expect("a rule that verifies draft tokens")
    }

    /// How many draft tokens one batch may run past a request's last token.
    fn past(&self) -> usize {
        usize::from(self.passes > 0)
    }

    /// Asks for `outputs` tokens after `prompt`. Returns the request's number.
    fn ask(&mut self, prompt: Vec<u32>, outputs: usize) -> u64 {
        let q = self.asked.len() as u64 + 1;
        let stops = self.some_stop && q.is_multiple_of(3);
        if stops {
            self.stops.insert(q, outputs);
        }
        // As many more as it has places for, those for draft tokens past its last token included.
        let most = 65 - self.past();
        let outputs = outputs
            + if stops {
                6.min(most.saturating_sub(prompt.len() + outputs))
            } else {
                0
            };
        self.asked.insert(
            q,
            Asked {
                prompt,
                outputs,
                heard: vec![],
                ended: None,
                runs: 0,
                said: 0,
                pieces: 0,
            },
        );
        q
    }

    /// The first page of the second store that a step at position `at` reads.
    fn first_read(&self, at: usize) -> usize {
        self.window.map_or(0, |w| (at + 1).saturating_sub(w) / PAGE)
    }

    /// Whether a request can continue after the first `n` pages of `text`: the last of them must
    /// also be in the sliding-window store.
    fn goes_on(&self, text: &[u32], n: usize) -> bool {
        (self.first_read(n * PAGE)..n).all(|k| self.cache[&text[..(k + 1) * PAGE]].pages[1] != GONE)
    }

    /// How many pages of store `e` are free, or will be once the batches in flight are over: only
    /// requests that left still read those.
    fn comes_to(&self, s: &MadeActiveRequests, e: usize) -> usize {
        let left = |p: usize| {
            let lists = s
                .left
                .iter()
                .chain(&s.leaving)
                .map(|(_, l)| l)
                .chain(&s.unsaid);
            let going = s
                .going
                .iter()
                .filter(|g| g.2 == e && g.3 as usize == p)
                .count();
            lists
                .flat_map(|l| &l[e])
                .filter(|q| **q as usize == p)
                .count()
                + going
        };
        self.pool[e]
            .iter()
            .enumerate()
            .filter(|(p, x)| !x.cached && x.readers as usize == left(*p))
            .count()
    }

    /// No request reads page `p` of store `e`, or it is not there.
    fn unread(&self, e: usize, p: u32) -> bool {
        p == GONE || self.pool[e][p as usize].readers == 0
    }

    /// The cache loses its mark for `text`, with its pages.
    fn loses(&mut self, text: &[u32]) {
        let m = self.cache.remove(text).expect("a mark");
        for (pool, p) in self.pool.iter_mut().zip(m.pages) {
            if p != GONE {
                pool[p as usize].cached = false;
            }
        }
        self.changes += 1;
    }

    /// After a batch: the pages that no later step of a slot reads go back to the pool. Judged
    /// pages are first offered to the cache, as the session does (`ServedActiveRequests`,
    /// `release_window_pages`). Otherwise a page that waits for the cache would hold them back, and
    /// a long prompt would keep more pages than its slot is counted with.
    fn passes_window(&mut self, s: &mut MadeActiveRequests) {
        if self.window.is_none() {
            return;
        }
        for o in s.active_requests.iter_mut().flatten() {
            if !self.recurrent_states {
                self.early += self.offers(o, self.kept_at);
            }
            for k in 0..self.first_read(o.pos).min(o.kept) {
                let p = std::mem::replace(&mut o.lists[1][k], GONE);
                if p != GONE {
                    self.pool[1][p as usize].readers -= 1;
                }
            }
        }
    }

    fn free_of(&self, e: usize) -> usize {
        self.pool[e]
            .iter()
            .filter(|p| p.readers == 0 && !p.cached)
            .count()
    }

    fn lets_go(&mut self, lists: &[Vec<u32>; STORES]) {
        for (pool, list) in self.pool.iter_mut().zip(lists) {
            list.iter()
                .filter(|p| **p != GONE)
                .for_each(|p| pool[*p as usize].readers -= 1);
        }
    }

    /// Before a call: a request that was just admitted gets its tokens.
    fn tokens_in(&self, s: &mut MadeActiveRequests) {
        for o in s
            .active_requests
            .iter_mut()
            .flatten()
            .filter(|o| o.text.is_empty())
        {
            let a = &self.asked[&o.q];
            (o.text, o.host, o.silent) = (a.input(), a.tokens(), a.said - a.pieces);
        }
    }

    /// After a call: notes the pages that each request slot has now.
    fn show(&mut self, s: &MadeActiveRequests) {
        let there = |l: &Vec<u32>| l.iter().copied().filter(|p| *p != GONE).collect();
        let of = |o: &Option<ActiveRequest>| {
            o.as_ref()
                .map_or_else(|| [vec![], vec![]], |o| o.lists.each_ref().map(there))
        };
        self.lists = s.active_requests.iter().map(of).collect();
        self.lists
            .iter_mut()
            .for_each(|l| l[1].extend(std::iter::repeat_n(GONE, self.before)));
    }

    fn sweep(&mut self, s: &mut MadeActiveRequests) {
        self.tokens_in(s);
        self.releases(s);
        self.frees_gone(s);
    }

    /// The requests that left give back the pages that no batch in flight may read.
    fn releases(&mut self, s: &mut MadeActiveRequests) {
        let (newest, back) = (s.went[0], s.went[1]);
        s.left
            .extend(s.unsaid.drain(..).map(|lists| (newest, lists)));
        for (_, lists) in s
            .left
            .extract_if(.., |(until, _)| *until <= back)
            .collect::<Vec<_>>()
        {
            self.lets_go(&lists);
        }
    }

    /// Frees the evicted pages that nothing in flight may use any more.
    fn frees_gone(&mut self, s: &mut MadeActiveRequests) {
        let (back, over) = (s.went[1], self.host.copies[1]);
        for (_, _, e, p) in s
            .going
            .extract_if(.., |(until, copies, ..)| *until <= back && *copies <= over)
        {
            self.pool[e][p as usize].readers -= 1;
        }
    }

    /// The cache has evicted page `p` of store `e`: no request gets it before all that is in flight
    /// now is over. Without a sliding-window store it is free at once, which is sooner than in the
    /// engine.
    fn goes(&mut self, s: &mut MadeActiveRequests, e: usize, p: u32) {
        if self.window.is_none() {
            return;
        }
        if !s.flight.is_empty() || self.host.copies[0] > self.host.copies[1] {
            self.pool[e][p as usize].readers += 1;
            s.going.push((s.went[0], self.host.copies[0], e, p));
        }
    }

    /// A draft pass writes the positions of the last batch, each with the token after it that the
    /// pass was given. `breaks`: whether it leaves a number for this request that is not finite.
    fn pass_writes(&mut self, pass: &PassWire, breaks: impl Fn(usize) -> bool) {
        let [words, rows] = [0, 1].map(|i| &pass.runs[i].words);
        let number = |w: &PassValue| match w {
            PassValue::Number(n) => *n,
            PassValue::Input { root, token_index } => {
                i64::from(self.asked[&root.slot].input()[*token_index as usize])
            }
            other => panic!("no such word goes to this pass: {other:?}"),
        };
        let words: Vec<i64> = words.iter().map(number).collect();
        let rows: Vec<usize> = rows.iter().map(|w| number(w) as usize).collect();
        assert_eq!(
            rows.len(),
            2 * self.parts.len(),
            "a pass has the requests of its batch"
        );
        let mut words = words.into_iter();
        for (i, (part, row)) in self.parts.iter().zip(rows.chunks(2)).enumerate() {
            for (at, behind) in (row[0]..).zip(words.by_ref().take(row[1])) {
                let Some(part) = part else { continue };
                assert!(
                    at < part.text.len(),
                    "a pass writes position {at}, which did not run"
                );
                for (e, list) in part
                    .lists
                    .iter()
                    .enumerate()
                    .filter(|(_, l)| l[at / PAGE] != GONE)
                {
                    let page = &mut self.pool[e][list[at / PAGE] as usize];
                    page.behind[at % PAGE] = Some(if breaks(i) { NOT_FINITE } else { behind });
                }
            }
        }
    }

    /// Offers the full pages of `o` whose tokens are judged to the cache. Returns how many went in.
    fn offers(&mut self, o: &mut ActiveRequest, now: u64) -> usize {
        let mut n = 0;
        while !self.none && (self.keeps_fed || !o.fed) && (o.kept + 1) * PAGE <= o.pos {
            let (before, text) = (o.kept * PAGE, o.text[..(o.kept + 1) * PAGE].to_vec());
            // Only after its own previous page. If the page in front were another request's equal
            // one, that could not be evicted while this slot reads the page after it.
            let own = |m: &Mark| {
                m.pages[0] == o.lists[0][o.kept - 1]
                    && (self.window.is_some() || m.pages[1] == o.lists[1][o.kept - 1])
            };
            let goes_in = before == 0 || self.cache.get(&text[..before]).is_some_and(own);
            // With recurrent states a slot may run a text a second time. Another request's equal
            // page then goes, with all after it, if no request reads one of them. Otherwise nothing
            // that this slot runs from here on would go in.
            let theirs: Vec<Vec<u32>> = self
                .cache
                .keys()
                .filter(|k| self.recurrent_states && goes_in && k.starts_with(&text))
                .cloned()
                .collect();
            let unread = |k: &Vec<u32>| (0..STORES).all(|e| self.unread(e, self.cache[k].pages[e]));
            // Up to where its lookup found pages that it could not use, it brings a state for
            // others. There an equal page makes way even if a request reads it, as long as at most
            // one state goes with it.
            let leads =
                text.len() <= o.led && theirs.iter().filter(|k| self.cache[*k].state).count() <= 1;
            if leads || theirs.iter().all(unread) {
                theirs.iter().for_each(|k| self.loses(k));
            }
            if goes_in && !self.cache.contains_key(&text) {
                let state = o.held.contains(&text.len());
                let pages = [o.lists[0][o.kept], o.lists[1][o.kept]];
                (0..STORES).for_each(|e| self.pool[e][pages[e] as usize].cached = true);
                self.cache.insert(
                    text,
                    Mark {
                        pages,
                        state,
                        used: now,
                    },
                );
                (n, self.changes) = (n + 1, self.changes + 1);
            }
            o.kept += 1;
        }
        n
    }

    /// The cache loses everything, as after a fault.
    fn forget(&mut self) {
        self.cache.clear();
        self.changes += 1;
        self.pool
            .iter_mut()
            .flatten()
            .for_each(|p| p.cached = false);
    }

    fn refused<T>() -> Result<T, CallErrWire> {
        Err(CallErrWire::Refused(CallRefusalWire::NotLive))
    }
}

impl Executor for Made {
    type Client = FakeQueue;
    type Closed = ();

    fn broken(&self) -> Option<FaultWire> {
        None
    }
    fn deliver_tokens(&mut self, _: &mut Vec<WaitingClient>) -> bool {
        self.told[1] += 1;
        self.told[0] == 0 || !self.told[1].is_multiple_of(self.told[0])
    }
    fn intake(&self) -> Option<FakeQueue> {
        None
    }
    fn model_info(&self) -> Option<ModelInfo> {
        None
    }
    fn give_up(&mut self) {}
    fn shutdown(&mut self, _: ServerEndReason) -> Vec<WaitingClient> {
        vec![]
    }
    fn close(self) -> Result<(), FaultWire> {
        Ok(())
    }
    fn admit_waiting(&mut self) -> AdmittedWire {
        AdmittedWire {
            requests: vec![],
            wake: vec![],
        }
    }
    fn request_of(&self, s: StepIdWire) -> Option<ReqIdWire> {
        self.asked.contains_key(&s.slot).then(|| req(s.slot))
    }
    fn is_live(&self, q: ReqIdWire) -> bool {
        self.asked.get(&q.number).is_some_and(|a| a.ended.is_none())
    }
    fn end_request(&mut self, q: ReqIdWire, why: ServerEndReason) -> Option<WaitingClient> {
        let end = if why == ServerEndReason::Unserved {
            EndWire::Unserved
        } else {
            EndWire::Cancelled
        };
        self.asked.get_mut(&q.number)?.ended.get_or_insert(end);
        None
    }
    fn shape(&self) -> Option<StepSchemaWire> {
        let of = |store: u32, window| StoreSchema {
            store: StoreIdWire(store),
            cells: PAGE as u32,
            max_request_units: self.pool[store as usize].len() as u32,
            width: if store == 1 { self.width } else { u32::MAX },
            window,
        };
        let stores = vec![of(0, None), of(1, self.window.map(|w| w as u32))];
        Some(StepSchemaWire {
            edges: vec![1],
            chain: 0,
            feed: None,
            stores,
        })
    }
    fn propose(&mut self, pass: &PassWire) -> Result<InvocationIdWire, CallErrWire> {
        assert!(self.passes > 0, "no speculative decoding");
        self.passes = self
            .passes
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let r = self.passes >> 33;
        self.left = None;
        match if self.sure { 2 } else { r % 11 } {
            0 => return Self::refused(),
            1 => return Ok(InvocationIdWire(self.steps)),
            _ => self.no_pass[0].clear(),
        }
        let sure = self.sure;
        let breaks = move |i: usize| !sure && (r >> 8) % 17 == i as u64;
        for (_, wrote) in self.ran.iter().enumerate().filter(|(i, _)| !breaks(*i)) {
            wrote
                .iter()
                .for_each(|(e, p)| self.pool[*e][*p as usize].broke = false);
        }
        self.pass_writes(pass, breaks);
        let left = (0..self.ran.len()).map(|i| breaks(i).into()).collect();
        self.left = self.silent.is_none().then_some(left);
        // The copies that were submitted after the step are submissions before the pass.
        let before = self.host.time.as_mut().map_or(0, |t| t.pass_goes());
        Ok(InvocationIdWire(self.steps + before))
    }
    fn proposals(&self, _: InvocationIdWire) -> Option<Vec<u8>> {
        assert!(
            self.host.time.as_ref().is_none_or(|t| t.is_over()),
            "what a pass left is asked while it runs"
        );
        self.left.clone()
    }
    /// The oldest copy that went before the pass is over, then the next one, and at last the pass.
    fn wait_for(&mut self, _: InvocationIdWire) -> Result<(), CallErrWire> {
        while let Some(t) = self.host.time.as_mut().filter(|t| !t.is_over()) {
            t.pass_waits();
        }
        Ok(())
    }
    fn try_wait_for(&mut self, _: InvocationIdWire) -> Result<bool, CallErrWire> {
        Ok(self.host.time.as_ref().is_none_or(|t| t.is_over()))
    }
    fn fitting(&self, _: &[u32]) -> usize {
        0
    }
    fn can_reserve(&self, q: ReqIdWire) -> bool {
        self.full != Some(q.number)
    }
    fn input_token_count(&self, root: StepIdWire) -> Option<u64> {
        self.asked.get(&root.slot).map(|a| a.prompt.len() as u64)
    }
    fn max_places(&self, root: StepIdWire) -> Option<u64> {
        // The session counts the draft tokens that one batch may run past the last token
        // (`admission::max_places`).
        self.asked
            .get(&root.slot)
            .map(|a| (a.prompt.len() + a.outputs - 1 + self.past()) as u64)
    }
    fn drop_step(&mut self, _: StepIdWire) -> Result<(), CallErrWire> {
        Ok(())
    }
}

impl BatchExecutor for Made {
    type ActiveRequests = MadeActiveRequests;

    /// Its batches have room for any split of their rows.
    fn row_lists(&self) -> Result<Vec<Option<RowListsWire>>, &'static str> {
        Ok(vec![])
    }

    fn new_active_requests(
        &self,
        _: usize,
        _: usize,
        request_slots: u16,
        _: u32,
    ) -> Option<MadeActiveRequests> {
        Some(MadeActiveRequests {
            active_requests: (0..request_slots).map(|_| None).collect(),
            ..MadeActiveRequests::default()
        })
    }

    fn wait_and_maybe_submit(
        &mut self,
        s: &mut MadeActiveRequests,
        goes: Option<(u32, &[u32])>,
        joins: bool,
        ends: &mut Vec<PageEndWire>,
    ) -> Result<FollowingSubmission, CallErrWire> {
        assert!(s.read.is_none(), "the tokens before are nobody's yet");
        let Some(requests) = s.flight.pop_front() else {
            self.sweep(s);
            self.wanted = 0;
            return Ok(FollowingSubmission::NotSubmitted);
        };
        if let Some(t) = &mut self.host.time {
            t.waits();
        }
        self.did.push(Did::Back);
        s.went[1] += 1;
        s.uses.pop_front();
        let [last, before] = &mut self.no_pass;
        before.append(last);
        self.ran.clear();
        self.parts.clear();
        let mut read = vec![];
        for (request_slot, q, take) in requests {
            self.no_pass[0].insert(q);
            let (mut wrote, mut token, mut part) = (vec![], None, None);
            if let Some(o) = s.active_requests[request_slot.index()]
                .as_mut()
                .filter(|o| o.q == q)
            {
                for (e, list) in o.lists.iter().enumerate().filter(|_| self.passes > 0) {
                    for p in &list[o.pos / PAGE..(o.pos + take).div_ceil(PAGE)] {
                        if !std::mem::replace(&mut self.pool[e][*p as usize].broke, true) {
                            wrote.push((e, *p));
                        }
                    }
                }
                o.pos += take;
                part = Some(Part {
                    lists: o.lists.clone(),
                    text: o.text[..o.pos].to_vec(),
                });
                if o.pos == o.host {
                    // Its slot continued from this token, or does so at once, whatever its client
                    // does.
                    token = Some(o.text[o.host]);
                    o.host += 1;
                }
            }
            self.ran.push(wrote);
            self.parts.push(part);
            read.push((request_slot, q, token));
        }
        s.gave = read
            .iter()
            .filter_map(|(request_slot, _, token)| Some((*request_slot, (*token)?)))
            .collect();
        s.read = Some(read);
        self.sweep(s);
        self.show(s);
        let Some((plan, takes)) = goes.filter(|_| !(joins && self.knocks)) else {
            self.wanted = 0;
            return Ok(FollowingSubmission::NotSubmitted);
        };
        let sent = self.submit_batch(s, plan, takes, ends);
        Ok(FollowingSubmission::Attempted(sent, HowMade::Never))
    }

    fn deliver_completed_tokens(
        &mut self,
        s: &mut MadeActiveRequests,
        js: &mut Vec<BatchedRequestResultWire>,
    ) -> Result<(), CallErrWire> {
        for (request_slot, q, token) in s.read.take().into_iter().flatten() {
            let slot = &mut s.active_requests[request_slot.index()];
            let over = slot.as_ref().is_none_or(|o| o.q != q);
            let mut j = BatchedRequestResultWire {
                request_slot,
                token_id: token,
                ended: None,
                wake: None,
                over,
                good: true,
            };
            if let (Some(token), false) = (token, over) {
                let a = self.asked.get_mut(&q).expect("a request");
                if a.ended.is_some() {
                    // It was ended after its token was read. The serving loop tells the scheduler
                    // with the next iteration.
                    js.push(j);
                    continue;
                }
                let again = slot.as_ref().map_or(0, |o| o.silent);
                slot.iter_mut()
                    .for_each(|o| o.silent = again.saturating_sub(1));
                if again > 0 {
                    assert_eq!(
                        a.heard[a.said - again],
                        token,
                        "request {q} gives another token where its client has one"
                    );
                    js.push(j);
                    continue;
                }
                a.heard.push(token);
                if a.heard.len() == a.outputs || self.stops.get(&q) == Some(&a.heard.len()) {
                    (a.ended, j.ended) = (Some(EndWire::Done), Some(EndWire::Done));
                    // Its request slot is given back here. Without recurrent states the pages that
                    // it filled went into the cache as the batch came back. With them they wait
                    // for the scheduler's call, and are lost with the slot.
                    let mut o = slot.take().expect("it has a request slot");
                    if !self.recurrent_states {
                        self.early += self.offers(&mut o, self.kept_at);
                    }
                    s.leaves_with(o.q, o.lists);
                    s.order.retain(|x| *x != request_slot);
                }
            }
            js.push(j);
        }
        s.frees_up();
        self.passes_window(s);
        self.sweep(s);
        self.show(s);
        Ok(())
    }

    fn submit_batch(
        &mut self,
        s: &mut MadeActiveRequests,
        plan: u32,
        takes: &[u32],
        _: &mut Vec<PageEndWire>,
    ) -> Result<InvocationIdWire, BatchRefusedWire> {
        // If this batch is refused, the scheduler asks again for the next one.
        let wanted = std::mem::take(&mut self.wanted);
        assert!(
            s.flight.len() < self.depth && takes.len() == s.order.len(),
            "a batch too many, or no entry for a request"
        );
        assert!(
            self.passes == 0 || s.read.is_none(),
            "with speculative decoding no batch goes before the last tokens are judged"
        );
        let running = takes.iter().take_while(|t| **t > 0).count();
        assert!(
            running > 0 && takes[running..].iter().all(|t| *t == 0),
            "a gap: {takes:?}"
        );
        self.stand(s, takes);
        let size = self.plans[plan as usize].expect("a plan");
        assert!(
            size.max_requests >= running as u64
                && size.max_steps >= takes.iter().map(|t| u64::from(*t)).sum(),
            "{size:?} {takes:?}"
        );
        // As in the engine: the values that a plan asks for are looked at before anything goes.
        let gives: Vec<u64> = s
            .order
            .iter()
            .zip(takes)
            .take(running)
            .filter_map(|(slot, take)| {
                let o = s.active_requests[slot.index()].as_ref()?;
                (o.ran + *take as usize >= self.asked[&o.q].tokens()).then_some(o.q)
            })
            .collect();
        if self.greedy_plans.contains(&plan) && gives.iter().any(|q| self.draws.contains(q)) {
            self.drawn_in_twins += 1;
            return Err(BatchRefusedWire::Refused(CallRefusalWire::BadBinding));
        }
        // As in the engine: it reserves the places for the tokens before anything goes, and checks
        // each client for that.
        if let Some((who, times @ 1..)) = self.has_list {
            let active_requests = |request_slot: &RequestSlot| {
                s.active_requests[request_slot.index()]
                    .as_ref()
                    .expect("it has a request slot")
            };
            let token = |(request_slot, take): (&RequestSlot, &u32)| {
                active_requests(request_slot).q == who
                    && active_requests(request_slot).ran + *take as usize
                        >= self.asked[&who].tokens()
            };
            if s.order.iter().zip(takes).take(running).any(token) {
                self.has_list = Some((who, times - 1));
                return Err(BatchRefusedWire::Refused(CallRefusalWire::Full));
            }
        }
        self.went.push(plan);
        for (slot, take) in s.order.iter().zip(takes).take(running) {
            let o = s.active_requests[slot.index()]
                .as_ref()
                .expect("it has a request slot");
            if o.ran < self.asked[&o.q].prompt.len() {
                self.pieces.push((o.q, o.ran, *take as usize));
            }
        }
        self.gives.push((plan, gives));
        let (mut flight, mut uses) = (vec![], BTreeSet::new());
        let mut leave = 0;
        for (request_slot, take) in s.order.iter().zip(takes).take(running) {
            let (o, take) = (
                s.active_requests[request_slot.index()]
                    .as_mut()
                    .expect("it has a request slot"),
                *take as usize,
            );
            if std::mem::take(&mut o.parts) {
                // The kernel of a plan without prompts writes each state in place.
                assert!(
                    size.takes_prompts,
                    "request {} reads a state and writes another one, in plan {plan}",
                    o.q
                );
                self.parted.push((o.q, o.ran, take));
            }
            let to = o.ran + take;
            let prompt = self.asked[&o.q].prompt.len();
            assert!(
                o.ran >= prompt || to <= prompt || self.asked[&o.q].said == 0,
                "request {} goes over its seam",
                o.q
            );
            assert!(to <= o.text.len(), "request {} has not so many tokens", o.q);
            assert!(
                s.comes.iter().all(|c| c.request_slot != *request_slot),
                "request {} runs before its pages are back",
                o.q
            );
            let places = self.asked[&o.q].prompt.len() + self.asked[&o.q].outputs;
            assert!(
                to < places,
                "request {} makes a step more than its answer has",
                o.q
            );
            // If the host has not read this token, the part takes it from the GPU, which keeps the
            // tokens of the last batch alone.
            let last = s.flight.back().is_some_and(|requests| {
                requests
                    .iter()
                    .any(|(of, q, _)| (of, *q) == (request_slot, o.q))
            });
            assert!(
                to <= o.host || last,
                "request {} takes in a token that the GPU does not have any more",
                o.q
            );
            for (e, list) in o.lists.iter().enumerate() {
                assert!(
                    list.len() * PAGE >= to,
                    "request {} has no page for its step",
                    o.q
                );
                let from = if e == 1 {
                    self.first_read(o.pos) * PAGE
                } else {
                    0
                };
                uses.extend(list.iter().skip(from / PAGE).map(|p| (e, *p)));
                for at in from..to {
                    assert!(
                        list[at / PAGE] != GONE,
                        "request {} reads a page that left",
                        o.q
                    );
                    let page = &mut self.pool[e][list[at / PAGE] as usize];
                    if at < o.ran {
                        assert_eq!(
                            page.tokens.get(at % PAGE),
                            Some(&o.text[at]),
                            "request {} reads another's page",
                            o.q
                        );
                    } else {
                        assert!(
                            page.readers == 1 && !page.cached,
                            "request {} writes where others read",
                            o.q
                        );
                        page.tokens.truncate(at % PAGE);
                        page.tokens.push(o.text[at]);
                        page.behind[at % PAGE] = None;
                    }
                }
            }
            // After the last whole page that an equal prompt can use, in the batch that goes past
            // it. A batch that ends there leaves no state inside.
            let end = (self.asked[&o.q].prompt.len() - 1) / PAGE * PAGE;
            if self.on_the_way && self.recurrent_states && o.leaves && o.pos < end && end < to {
                leave += 1;
                if leave > self.most {
                    self.unplaced += 1;
                } else {
                    o.held.push(end);
                    self.did.push(Did::Hold(o.q, end));
                }
            }
            o.fed |= to > o.host;
            o.ran = to;
            if to == o.text.len() {
                o.text.push(next(&o.text));
            }
            self.steps += take as u64;
            flight.push((*request_slot, o.q, take));
        }
        assert!(
            leave <= wanted,
            "{leave} requests leave a state on the way, and {wanted} places were asked for"
        );
        s.flight.push_back(flight);
        if let Some(t) = &mut self.host.time {
            t.goes();
        }
        s.uses.push_back(uses);
        s.went[0] += 1;
        self.did.push(Did::Go);
        Ok(InvocationIdWire(
            self.did.iter().filter(|d| **d == Did::Go).count() as u64,
        ))
    }

    fn try_admit_request(
        &self,
        s: &mut MadeActiveRequests,
        root: StepIdWire,
        _: u32,
    ) -> Option<RequestSlot> {
        let q = self.request_of(root)?;
        // The slot of an ended request is reused once its last part was judged.
        let has_part = |request_slot: usize| {
            let on_the_way = s
                .flight
                .iter()
                .flatten()
                .any(|(of, ..)| of.index() == request_slot);
            on_the_way
                || s.read
                    .iter()
                    .flatten()
                    .any(|(of, ..)| of.index() == request_slot)
        };
        let copies = |request_slot: usize| {
            s.comes
                .iter()
                .any(|c| c.request_slot.index() == request_slot)
        };
        let request_slot = s
            .active_requests
            .iter()
            .enumerate()
            .position(|(i, o)| o.is_none() && !has_part(i) && !copies(i))?;
        // The session has its tokens: they come with the next call.
        let text = vec![];
        s.active_requests[request_slot] = Some(ActiveRequest {
            q: q.number,
            text,
            host: 0,
            pos: 0,
            ran: 0,
            lists: [vec![], vec![]],
            kept: 0,
            began: 0,
            held: vec![],
            parts: false,
            fed: false,
            led: 0,
            leaves: false,
            silent: 0,
        });
        s.order.push(RequestSlot(request_slot as u16));
        Some(RequestSlot(request_slot as u16))
    }

    fn emitted_token_count(&self, root: StepIdWire) -> Option<u64> {
        self.asked
            .get(&root.slot)
            .filter(|a| a.runs == 0 || !self.forgets.contains(&root.slot))
            .map(|a| a.pieces as u64)
    }

    fn set_aside(
        &mut self,
        s: &MadeActiveRequests,
        request_slot: RequestSlot,
    ) -> Option<StepIdWire> {
        let q = req(s.active_requests[request_slot.index()]
            .as_ref()
            .expect("it has a request slot")
            .q);
        assert!(
            s.flight.iter().flatten().all(|x| x.1 != q.number),
            "request {} has a part on its way",
            q.number
        );
        assert!(
            self.told[0] == 0 || !self.told[1].is_multiple_of(self.told[0]),
            "its client has not all its tokens"
        );
        // Some request whose client has room is at the end of its last page, so it lacks one.
        let past = self.past();
        let lacks = |o: &ActiveRequest| {
            o.ran >= self.asked[&o.q].tokens()
                && o.lists[0].len() * PAGE <= o.ran + past
                && self.full != Some(o.q)
        };
        assert!(
            s.active_requests.iter().flatten().any(lacks),
            "request {} is to give way, and nobody lacks a page",
            q.number
        );
        let pieces = self.anew.filter(|_| !self.stay.contains(&q.number))?;
        let a = self
            .asked
            .get_mut(&q.number)
            .filter(|a| a.ended.is_none() && !a.heard.is_empty())?;
        for x in &mut self.no_pass {
            let _it_was_there = x.remove(&q.number);
        }
        self.preemption_counts[0] += 1;
        self.preemption_counts[1] += usize::from(a.said == a.heard.len());
        a.said = a.heard.len();
        (a.runs, a.pieces) = (a.runs + 1, if pieces { a.said } else { 0 });
        Some(StepIdWire {
            generation: a.runs.into(),
            ..root(q.number)
        })
    }

    fn swap_batched_requests(s: &mut MadeActiveRequests, a: BatchIndex, b: BatchIndex) {
        s.order.swap(a.index(), b.index());
    }

    fn try_allocate_pages(
        &mut self,
        s: &mut MadeActiveRequests,
        request_slot: RequestSlot,
        stores: &[StoreIdWire],
        (least, most): (u32, u32),
    ) -> Option<u32> {
        self.sweep(s);
        let free = |x: &Self, store: StoreIdWire| {
            x.pool[store.0 as usize]
                .iter()
                .filter(|p| p.readers == 0 && !p.cached)
                .count()
        };
        let n = stores
            .iter()
            .map(|store| free(self, *store) as u32)
            .min()
            .unwrap_or(0)
            .min(most);
        if n < most && !stores.is_empty() {
            self.did.push(Did::Short);
        }
        if !stores.is_empty() && (n == 0 || n < least) {
            return None;
        }
        for store in stores.iter().map(|store| store.0 as usize) {
            for _ in 0..n {
                let p = self.pool[store]
                    .iter()
                    .position(|p| p.readers == 0 && !p.cached)
                    .expect("a free page");
                assert!(
                    !s.uses.iter().any(|u| u.contains(&(store, p as u32))),
                    "page {p} is given on, and a batch on its way uses it"
                );
                self.pool[store][p] = Paper {
                    readers: 1,
                    ..Paper::default()
                };
                s.active_requests[request_slot.index()]
                    .as_mut()
                    .expect("it has a request slot")
                    .lists[store]
                    .push(p as u32);
            }
        }
        self.show(s);
        Some(n)
    }

    fn free_page_count(&self, store: StoreIdWire) -> Option<usize> {
        let left = self
            .asks
            .get()
            .checked_sub(1)
            .expect("a plan is dealt out without end");
        self.asks.set(left);
        Some(self.free_of(store.0 as usize))
    }

    fn enable_prefix_reuse(
        &mut self,
        _: &mut MadeActiveRequests,
        how: StatesKept,
    ) -> Result<(), &'static str> {
        assert_eq!(
            how,
            kept(if self.recurrent_states { self.each } else { 0 }),
            "how texts keep their states"
        );
        if self.cannot {
            return Err("it keeps none");
        }
        Ok(())
    }

    fn lookup_prefix(&mut self, root: StepIdWire, now: u64) -> Option<PrefixLookup> {
        if self.none {
            return None;
        }
        self.did.push(Did::Look(root.slot));
        self.host.looks(root.slot, now);
        let a = &self.asked[&root.slot];
        let prompt = &a.prompt;
        let (mut found, mut tokens) = (0, 0);
        while found + PAGE < prompt.len() {
            let Some(m) = self.cache.get_mut(&prompt[..found + PAGE]) else {
                break;
            };
            (m.used, found) = (now, found + PAGE);
            tokens = if m.state || !self.recurrent_states {
                found
            } else {
                tokens
            };
        }
        while !self.goes_on(prompt, tokens / PAGE) {
            tokens -= PAGE;
        }
        // Whether other texts continue from there, and not only this chat's own answer.
        let goes_on = |k: &Vec<u32>| k.len() > found && k.starts_with(&prompt[..found]);
        let parts = found > 0 && self.cache.keys().any(goes_on);
        self.found
            .insert(root.slot, (tokens as u32, self.changes, found));
        let restorable = self.host.has.get(&root.slot).copied().unwrap_or(0);
        // None of the restorable pages is on the device: in this session a text leaves it whole.
        Some(PrefixLookup {
            reusable_tokens: tokens as u32,
            found: if parts { found.max(tokens) } else { tokens } as u32,
            reached: found.max(tokens) as u32,
            restorable_tokens: restorable,
            device_tokens: 0,
        })
    }

    fn resume_from_prefix(
        &mut self,
        s: &mut MadeActiveRequests,
        request_slot: RequestSlot,
    ) -> PrefixReuse {
        self.sweep(s);
        if self.none {
            return PrefixReuse::NotReused;
        }
        let o = s.active_requests[request_slot.index()]
            .as_mut()
            .expect("it has a request slot");
        assert!(o.pos == 0 && o.lists[0].is_empty(), "it ran already");
        if self.crowded.contains(&o.q) {
            self.did.push(Did::Begin(o.q, PrefixReuse::NotReused));
            return PrefixReuse::NotReused;
        }
        let hit = self
            .found
            .get(&o.q)
            .filter(|(_, changes, _)| *changes == self.changes)
            .map(|x| (x.0, x.2));
        let said = || hit.map_or(PrefixReuse::Stale, |x| PrefixReuse::Hit(x.0));
        self.did.push(Did::Begin(o.q, said()));
        let Some((tokens, reached)) = hit else {
            return said();
        };
        let tokens = tokens as usize;
        (o.pos, o.ran, o.began, o.kept) = (tokens, tokens, tokens, tokens / PAGE);
        assert!(
            !self.recurrent_states || o.pos == 0 || self.cache[&o.text[..o.pos]].state,
            "it goes on from no state"
        );
        o.parts = self.recurrent_states && o.pos > 0;
        let first = self
            .window
            .map_or(0, |w| (o.pos + 1).saturating_sub(w) / PAGE);
        o.led = if reached > tokens { reached } else { 0 };
        for k in 1..=o.kept {
            let m = &self.cache[&o.text[..k * PAGE]];
            for e in 0..STORES {
                if e == 1 && k <= first {
                    o.lists[e].push(GONE);
                    continue;
                }
                assert!(
                    self.by_positions
                        || !self.recurrent_states
                        || !self.pool[e][m.pages[e] as usize].broke,
                    "request {} finds what a pass left out or broke",
                    o.q
                );
                if self.passes > 0 {
                    let page = &self.pool[e][m.pages[e] as usize];
                    self.unmade += made_as_its_own(page, (o.q, k - 1), &o.text, !self.by_positions);
                }
                o.lists[e].push(m.pages[e]);
                self.pool[e][m.pages[e] as usize].readers += 1;
            }
        }
        self.show(s);
        said()
    }

    fn recurrent_state_places_for(
        &mut self,
        s: &mut MadeActiveRequests,
        n: u32,
        way: u32,
        drafts: u32,
    ) -> u32 {
        let (active, all) = (s.active_requests.iter().flatten().count(), n + way);
        assert!(
            all + drafts > 0 && (all as usize <= active || active == 0),
            "places for {n} and {way} states"
        );
        self.wanted = all;
        // No place is made for a state inside a prompt.
        self.places = self.places.map(|free| free.max(n));
        // The states of draft tokens find places here, whatever stays.
        self.places.map_or(all, |free| free.min(all)).min(self.most) + drafts
    }

    fn keep_recurrent_state(
        &mut self,
        s: &mut MadeActiveRequests,
        request_slot: RequestSlot,
    ) -> bool {
        let o = s.active_requests[request_slot.index()]
            .as_mut()
            .expect("it has a request slot");
        assert!(
            self.recurrent_states
                && o.ran.is_multiple_of(PAGE)
                && o.ran < self.asked[&o.q].prompt.len(),
            "request {} has no state to keep at {}",
            o.q,
            o.ran
        );
        assert!(o.ran > o.began, "it ran nothing since it began");
        assert!(
            o.kept * PAGE < o.ran,
            "its page went in before, and nobody finds a state that comes behind it"
        );
        let out = s.flight.iter().flatten().any(|(_, q, _)| *q == o.q);
        // This keeps the state of the last token that went, whose batch may still run. With
        // speculative decoding it is kept after the pass, and by then no batch runs.
        assert!(
            self.passes == 0 || !out,
            "request {} has a part on its way as its state is to be kept",
            o.q
        );
        if self.unkept.contains(&o.q) || self.places == Some(0) {
            return false;
        }
        self.places = self.places.map(|n| n - 1);
        assert!(
            self.passes == 0 || !self.no_pass.iter().any(|n| n.contains(&o.q)),
            "request {} ran a batch that no pass wrote for",
            o.q
        );
        // The slot's state is that of the last token that any batch in flight runs. The caller
        // names no token, so a call that comes too late keeps another state than it means.
        o.held.push(o.ran);
        o.parts = true;
        self.did.push(Did::Hold(o.q, o.ran));
        true
    }

    fn keeps_mid_prompt_state(&self) -> bool {
        self.on_the_way
    }

    fn set_leaves_recurrent_state(
        &mut self,
        s: &mut MadeActiveRequests,
        request_slot: RequestSlot,
        may: bool,
    ) {
        s.active_requests[request_slot.index()]
            .as_mut()
            .expect("it has a request slot")
            .leaves = may;
    }

    fn ways_unplaced(&self) -> u64 {
        self.unplaced
    }

    fn cache_full_pages(&mut self, s: &mut MadeActiveRequests, now: u64) -> usize {
        self.sweep(s);
        self.did.push(Did::Keep);
        let mut n = 0;
        for o in s.active_requests.iter_mut().flatten() {
            n += self.offers(o, now);
        }
        (self.kept_at, n) = (now, n + std::mem::take(&mut self.early));
        n
    }

    fn invalidate_cached_prefix(&mut self, s: &mut MadeActiveRequests, request_slot: RequestSlot) {
        let Some(o) = &mut s.active_requests[request_slot.index()] else {
            return;
        };
        // None of its pages is offered any more, and those that the cache has leave it, with all
        // after them.
        o.kept = usize::MAX / PAGE - 1;
        let its = |t: &[u32]| {
            (1..=t.len() / PAGE)
                .filter_map(|k| self.cache.get(&t[..k * PAGE]))
                .any(|m| {
                    o.lists[0].contains(&m.pages[0]) && self.pool[0][m.pages[0] as usize].broke
                })
        };
        let go: Vec<Vec<u32>> = self.cache.keys().filter(|t| its(t)).cloned().collect();
        go.iter().for_each(|t| self.loses(t));
        self.did.push(Did::Invalidate);
    }

    fn evict_for_room(
        &mut self,
        s: &mut MadeActiveRequests,
        want: usize,
        windowed_pages: usize,
    ) -> (usize, (Option<usize>, Option<usize>)) {
        self.sweep(s);
        let had = [self.comes_to(s, 0), self.comes_to(s, 1)];
        if want > 0 || windowed_pages > 0 {
            self.did.push(Did::Room(want));
            self.in_front += usize::from(s.flight.is_empty());
        }
        if windowed_pages > 0 {
            self.did.push(Did::WindowedRoom(windowed_pages));
        }
        // Evicts until so many are free or in flight, and no more. The sliding-window store is
        // handled below. With such a store no text leaves before its copy is made, if it will have
        // one.
        let may = self.window.is_none() || self.host.has_copies();
        while may
            && (self.comes_to(s, 0) < want || self.window.is_none() && self.comes_to(s, 1) < want)
        {
            let leaf = |t: &[u32]| {
                !self
                    .cache
                    .keys()
                    .any(|k| k.len() > t.len() && k.starts_with(t))
            };
            let unread = |m: &Mark| (0..STORES).all(|e| self.unread(e, m.pages[e]));
            let all = self.cache.iter().filter(|(t, m)| unread(m) && leaf(t));
            let Some((t, m)) = all
                .min_by_key(|(_, m)| m.used)
                .map(|(t, m)| (t.clone(), m.pages))
            else {
                break;
            };
            self.loses(&t);
            m.into_iter()
                .enumerate()
                .filter(|(_, p)| *p != GONE)
                .for_each(|(e, p)| self.goes(s, e, p));
        }
        // A mark may lose its page of the sliding-window store alone, but not before its copy is
        // made, if it will have one.
        while self.window.is_some()
            && self.host.has_copies()
            && self.comes_to(s, 1) < windowed_pages
        {
            let all = self
                .cache
                .iter()
                .filter(|(_, m)| m.pages[1] != GONE && self.unread(1, m.pages[1]));
            let Some(t) = all.min_by_key(|(_, m)| m.used).map(|(t, _)| t.clone()) else {
                break;
            };
            let p = std::mem::replace(&mut self.cache.get_mut(&t).expect("a mark").pages[1], GONE);
            self.pool[1][p as usize].cached = false;
            self.changes += 1;
            self.goes(s, 1, p);
        }
        let has = [self.comes_to(s, 0), self.comes_to(s, 1)];
        if self.window.is_some() {
            (
                has[0] - had[0] + has[1] - had[1],
                (Some(has[0]), Some(has[1])),
            )
        } else {
            let (had, has) = (had[0].min(had[1]), has[0].min(has[1]));
            (has - had, (Some(has), None))
        }
    }

    /// Starts the batch that computes the next value that is not ready. Without a piece none is
    /// asked for.
    fn values_for(
        &mut self,
        _: u32,
        _: AuxiliaryInputKind,
        _: u32,
        next: &[(ReqIdWire, u32, u32)],
    ) -> Result<Option<InvocationIdWire>, CallErrWire> {
        if next.is_empty() || self.unlaid == 0 {
            return Ok(None);
        }
        self.unlaid -= 1;
        self.did.push(Did::Go);
        Ok(Some(InvocationIdWire(
            self.did.iter().filter(|d| **d == Did::Go).count() as u64,
        )))
    }
    fn aux_inputs_ready(&self, _: ReqIdWire, _: u32, _: u32, _: AuxiliaryInputKind) -> bool {
        self.unlaid == 0
    }
    fn piece_end(
        &self,
        q: ReqIdWire,
        from: u32,
        to: u32,
        _: AuxiliaryInputKind,
        units: u32,
    ) -> u32 {
        let of = self
            .groups
            .get(&q.number)
            .into_iter()
            .flatten()
            .filter(|g| g.1 > from);
        of.map(|g| g.0)
            .nth(units as usize)
            .map_or(to, |first| first.max(from).min(to))
    }

    fn common_prefix_len(&self, a: StepIdWire, b: StepIdWire) -> u32 {
        self.compared.set(self.compared.get() + 1);
        let (a, b) = (self.asked[&a.slot].input(), self.asked[&b.slot].input());
        a.iter().zip(&b).take_while(|(x, y)| x == y).count() as u32
    }

    fn request_pages(&self, store: StoreIdWire, request_slot: RequestSlot) -> &[u32] {
        self.lists
            .get(request_slot.index())
            .map_or(&[], |l| &l[store.0 as usize])
    }

    fn remove_request(&mut self, s: &mut MadeActiveRequests, request_slot: RequestSlot) -> bool {
        let Some(o) = s.active_requests[request_slot.index()].take() else {
            return false;
        };
        s.order.retain(|x| *x != request_slot);
        match s.comes.iter_mut().find(|c| c.request_slot == request_slot) {
            // Copies still write there.
            Some(c) => c.left = Some(o.lists),
            None => s.leaves_with(o.q, o.lists),
        }
        self.releases(s);
        true
    }

    fn max_copies(&self) -> u32 {
        self.host.most
    }
    fn begin_restore(
        &mut self,
        s: &mut MadeActiveRequests,
        request_slot: RequestSlot,
    ) -> PrefixReuse {
        self.fetches(s, request_slot)
    }
    fn make_room_for_restore(
        &mut self,
        s: &mut MadeActiveRequests,
        root: StepIdWire,
        want: usize,
    ) -> (usize, usize) {
        self.did.push(Did::RestoreRoom(root.slot));
        self.gives_room(s, root.slot, want)
    }
    fn missing_window_pages(&mut self, root: StepIdWire, _: u64) -> Option<usize> {
        self.lacks_windowed_pages(root.slot)
    }
    fn submit_offload(
        &mut self,
        s: &mut MadeActiveRequests,
        most: u32,
        enough: u32,
    ) -> TransferCounts {
        self.offloads(s, most, enough)
    }
    fn submit_restore(&mut self, s: &mut MadeActiveRequests) -> TransferCounts {
        self.sends_back(s)
    }
    fn poll_transfers(
        &mut self,
        s: &mut MadeActiveRequests,
        came: &mut Vec<(RequestSlot, bool)>,
    ) -> CopiesInFlight {
        self.ends_one(s, came)
    }

    fn request_tokens(_: &MadeActiveRequests, _: RequestSlot) -> &[u32] {
        &[]
    }
    fn set_output_capacity(_: &mut MadeActiveRequests, _: RequestSlot, _: u32) {}
    fn set_proposed_tokens(_: &mut MadeActiveRequests, _: RequestSlot, _: &[u32]) {}
    fn kept_tokens(
        s: &MadeActiveRequests,
        tokens: &mut Vec<(RequestSlot, u32)>,
        _: &mut Vec<PageEndWire>,
    ) {
        tokens.clone_from(&s.gave);
    }
    fn order(s: &MadeActiveRequests) -> Vec<RequestSlot> {
        s.order.clone()
    }
}

/// Runs the scheduler until all requests are over. Each comes at its iteration, with a prompt and
/// the number of output tokens it asks for. Every client gets the tokens that follow its own
/// prompt, and no page stays read or is lost. Returns the requests' numbers.
fn serve(
    h: &mut Made,
    scheduler: &mut BatchScheduler<Made>,
    comes: &[(usize, Vec<u32>, usize)],
) -> Vec<u64> {
    let (clients, mut who) = (Clients::default(), vec![0; comes.len()]);
    for t in 0..5_000 {
        let mut new = vec![];
        for (i, (_, prompt, outputs)) in comes.iter().enumerate().filter(|(_, c)| c.0 == t) {
            who[i] = h.ask(prompt.clone(), *outputs);
            new.push(root(who[i]));
        }
        h.knocks = comes.iter().any(|c| c.0 == t + 1);
        scheduler
            .schedule(h, &clients, new, &[])
            .expect("the session goes on");
        counts_no_page_too_many(h, scheduler, "a script");
        if comes.iter().all(|c| c.0 <= t) && h.asked.values().all(|a| a.ended.is_some()) {
            break;
        }
    }
    for (q, (_, _, outputs)) in who.iter().zip(comes) {
        let a = &h.asked[q];
        assert_eq!(
            (a.ended, &a.heard),
            (Some(EndWire::Done), &story(&a.prompt, *outputs)),
            "request {q}"
        );
    }
    // One more iteration gives back what the last ones held.
    scheduler
        .schedule(h, &clients, vec![], &[])
        .expect("the session goes on");
    for e in 0..STORES {
        assert!(
            h.pool[e].iter().all(|p| p.readers == 0),
            "a page is still read"
        );
        let has = h.cache.values().filter(|m| m.pages[e] != GONE).count();
        assert_eq!(
            h.pool[e].iter().filter(|p| p.cached).count(),
            has,
            "a page is lost"
        );
    }
    who
}

fn tokens(from: u32, n: u32) -> Vec<u32> {
    (from..from + n).collect()
}

/// Checks that the scheduler counts no page as free that a request reads, in the stores that keep
/// every page and, by its own count, in the one with a sliding window.
fn counts_no_page_too_many(h: &Made, scheduler: &BatchScheduler<Made>, when: &str) {
    // A page that was evicted belongs to no request, though it still waits for what is in flight.
    let gone = |e: usize, p: usize| {
        scheduler
            .request_slots
            .iter()
            .flat_map(|s| &s.going)
            .filter(|g| g.2 == e && g.3 as usize == p)
            .count()
    };
    let unread = |e: usize| {
        h.pool[e]
            .iter()
            .enumerate()
            .filter(|(p, x)| x.readers as usize == gone(e, *p))
            .count()
    };
    let whole = if scheduler.windowed_stores.is_some() {
        1
    } else {
        STORES
    };
    let least = (0..whole).map(unread).min().unwrap_or(0);
    assert!(
        scheduler.free() as usize <= least,
        "{when}: {} pages are free by the scheduler, and {least} are",
        scheduler.free()
    );
    // No request has more pages of the sliding-window store than of the other one: it could not run
    // with them.
    for o in scheduler
        .ones
        .iter()
        .flatten()
        .filter(|_| scheduler.windowed_stores.is_some())
    {
        assert!(
            o.windowed_pages <= o.has,
            "{when}: request {} has {} pages behind the window and {} in the other store",
            o.req.number,
            o.windowed_pages,
            o.has
        );
    }
    // The pages of ended requests go back before a new request gets a slot, so with some of these
    // left there is nothing to compare.
    let (Some(windowed_stores), Some(s), true) = (
        &scheduler.windowed_stores,
        &scheduler.request_slots,
        scheduler.over.is_empty(),
    ) else {
        return;
    };
    // Pages that go back with the batch in flight are not counted: a request that lacks one waits
    // for that batch and no longer.
    let behind = |(request_slot, o): (usize, &ActiveRequest)| {
        let runs = s
            .flight
            .iter()
            .flatten()
            .filter(|r| r.0.index() == request_slot && r.1 == o.q)
            .map(|r| r.2);
        let first = h.first_read(o.pos + runs.sum::<usize>());
        o.lists[1].iter().skip(first).copied().collect::<Vec<_>>()
    };
    let active_requests = s
        .active_requests
        .iter()
        .enumerate()
        .filter_map(|(request_slot, o)| Some((request_slot, o.as_ref()?)));
    let left = s
        .left
        .iter()
        .chain(&s.leaving)
        .map(|(_, l)| l)
        .chain(&s.unsaid)
        .chain(s.comes.iter().filter_map(|c| c.left.as_ref()));
    let mut read: BTreeSet<u32> = active_requests
        .flat_map(behind)
        .chain(left.flat_map(|l| l[1].clone()))
        .collect();
    read.remove(&GONE);
    let (free, are) = (
        scheduler.free_windowed_pages(windowed_stores),
        h.pool[1].len() - read.len(),
    );
    assert!(
        free <= are as u64,
        "{when}: {free} pages behind the window are free by the scheduler, and {are} are"
    );
}

/// **An ended request with a part in flight still reads its pages**, also those that count as a
/// younger request's. Here a stop token ends the older of two requests that read one chat's pages,
/// in the same batch that has the last token of the younger one. None of their pages is counted as
/// free before that part is judged.
#[test]
fn one_who_is_over_with_a_step_on_its_way_keeps_his_pages() {
    for recurrent_states in [false, true] {
        let mut h = Made {
            recurrent_states,
            ..Made::new(60)
        };
        let mut scheduler = h.scheduler();
        let first = tokens(100, 4 * PAGE as u32 + 1);
        serve(&mut h, &mut scheduler, &[(0, first.clone(), 1)]);
        let clients = Clients::default();
        let two = [1_000, 2_000].map(|c| [first.clone(), tokens(c, 3)].concat());
        let [older, younger] = [h.ask(two[0].clone(), 9), h.ask(two[1].clone(), 4)];
        h.stops.insert(older, 4);
        // A third request decodes beside them, so the next batch goes right after each one.
        let talker = h.ask(tokens(9_000, 5), 20);
        let (mut new, mut late) = (
            vec![root(older), root(younger), root(talker)],
            BTreeSet::new(),
        );
        for t in 0..60 {
            scheduler
                .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
                .expect("the session goes on");
            counts_no_page_too_many(
                &h,
                &scheduler,
                &format!("states {recurrent_states}, iteration {t}"),
            );
            late.extend(scheduler.departed.iter().map(|l| l.one.req.number));
        }
        assert_eq!(
            late,
            BTreeSet::from([older, younger]),
            "both ended behind the launch of the batch that the third one is in"
        );
        assert_eq!(h.asked[&older].heard, story(&two[0], 4));
        assert_eq!(h.asked[&younger].heard, story(&two[1], 4));
        assert!(
            h.pool.iter().flatten().all(|p| p.readers == 0),
            "a page is still read"
        );
    }
}

/// Whether a request gets a slot next, before a batch goes or full pages go into the cache once
/// more.
fn admits_request_next(next: &[Did]) -> bool {
    let first = next
        .iter()
        .find(|d| matches!(d, Did::Begin(..) | Did::Go | Did::Keep | Did::Back));
    matches!(first, Some(Did::Begin(..)))
}

/// **A caller that asks for pages again as long as some were given back comes to an end**, also
/// while an ended request has its last part in flight. The pages are counted once, and that
/// request's belong to no other and are not free until the part is back. With several batches in
/// flight there is nearly always such a request, so counting anew because of it would never end.
#[test]
fn a_count_beside_one_who_is_late_is_made_once() {
    let mut h = Made::new(60);
    let mut scheduler = h.scheduler();
    let clients = Clients::default();
    let mut new = [5, 6]
        .map(|n| root(h.ask(tokens(1_000 * n, n), 20)))
        .to_vec();
    for _ in 0..4 {
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
    }
    // One request ends right after the launch, and another's pages left just before.
    scheduler.stands_up(0);
    assert_eq!(scheduler.departed.len(), 1, "its last step is on its way");
    scheduler.marks.stale = true;
    let has = scheduler.departed[0].one.has;
    let asks = [(); 2].map(|()| scheduler.gives_back(&mut h).expect("the session goes on"));
    assert_eq!(asks, [true, false], "they are counted, once");
    assert!(
        has > 0 && scheduler.marks.unsure() == has && scheduler.departed[0].one.own == 0,
        "{has} pages are nobody's yet"
    );
    counts_no_page_too_many(&h, &scheduler, "one is late");
}

/// **The free pages and those that come back are together never more than the pool**, also right
/// after the end of a request whose last part is in flight and whose pages another one reads too.
/// These pages count for the one that still has a slot, and not for the one that left as well. If
/// they counted for both, the scheduler could give away a page that no request can finish with.
#[test]
fn pages_that_one_who_left_shared_do_not_come_back_twice() {
    for recurrent_states in [false, true] {
        let mut h = Made {
            recurrent_states,
            ..Made::new(60)
        };
        let mut scheduler = h.scheduler();
        let (clients, first) = (Clients::default(), tokens(100, 4 * PAGE as u32 + 1));
        serve(&mut h, &mut scheduler, &[(0, first.clone(), 1)]);
        let two = [1_000, 2_000].map(|c| h.ask([first.clone(), tokens(c, 3)].concat(), 20));
        let mut new = two.map(root).to_vec();
        for _ in 0..4 {
            scheduler
                .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
                .expect("the session goes on");
        }
        let younger = scheduler
            .ones
            .iter()
            .position(|o| o.as_ref().is_some_and(|o| o.req == req(two[1])))
            .expect("it has a request slot");
        scheduler.stands_up(younger);
        let late = &scheduler
            .departed
            .first()
            .expect("its last step is on its way")
            .one;
        assert!(late.has >= 4, "it had the four pages that both read");
        scheduler.count_pages(&h);
        let own = scheduler
            .ones
            .iter()
            .flatten()
            .map(|o| o.own)
            .max()
            .expect("the older one has a request slot");
        assert!(own >= 4, "states {recurrent_states}: they come back with the last one that reads them, and {own} do");
        let all = scheduler.free() + scheduler.held().map(|h| h.own).sum::<u32>();
        assert!(
            all <= scheduler.knobs.pages,
            "states {recurrent_states}: {all} of {} pages",
            scheduler.knobs.pages
        );
    }
}

/// Checks that no page counts as coming back with a request that left while a batch with it is in
/// flight: others may read them.
fn comes_back_once(_: &Made, scheduler: &mut BatchScheduler<Made>, when: &str) {
    let late = scheduler.departed.iter().all(|l| l.one.own == 0);
    assert!(
        late,
        "{when}: pages come back with one who left, and others read them"
    );
}

/// **A request that leaves beside another reader of its pages causes no other request to be
/// ended.** The pools are nearly too small. Two requests begin alike and two do not, and one client
/// leaves at some iteration, also right after a launch. If the pages counted as coming back with it
/// though the other one still reads them, a page could be given away that the other one needs to
/// its end. Then all requests would wait, and the scheduler would end one of them.
#[test]
fn who_leaves_beside_a_reader_of_its_pages_ends_nobody_else() {
    let (mut stood, mut late, mut preemptions) = (vec![], 0, 0);
    for seed in 1..=2_000_u64 {
        let mut r = seed;
        let mut below = |n: usize| {
            r = r
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (r >> 33) as usize % n
        };
        let shared = tokens(100, 4 * (2 + below(7)) as u32);
        let mut h = Made {
            recurrent_states: seed % 2 == 0,
            depth: 1 + below(2),
            ..Made::new(16 + below(14))
        };
        let mut scheduler = h.scheduler();
        let clients = Clients::default();
        let begins = [shared.clone(), shared, vec![], vec![]];
        let first = below(4);
        let who: Vec<u64> = (0..4)
            .map(|i| {
                let i = (first + i) % 4;
                let prompt = [
                    begins[i].clone(),
                    tokens(1_000 * (1 + i as u32), 1 + below(8) as u32),
                ]
                .concat();
                let outputs = 1 + below(64 - prompt.len());
                h.ask(prompt, outputs)
            })
            .collect();
        let (leaves, at) = (who[(4 - first) % 4], 2 + below(40));
        let (mut new, mut gone) = (who.iter().map(|q| root(*q)).collect::<Vec<_>>(), vec![]);
        for t in 0.. {
            assert!(t < 2_000, "seed {seed}: they come to no end");
            if t == at && h.asked[&leaves].ended.is_none() {
                h.end_request(req(leaves), ServerEndReason::Cancelled);
                gone.push(req(leaves));
            }
            scheduler
                .schedule(
                    &mut h,
                    &clients,
                    std::mem::take(&mut new),
                    &std::mem::take(&mut gone),
                )
                .expect("it goes on");
            late += usize::from(scheduler.departed.iter().any(|l| l.one.req == req(leaves)));
            if h.asked.values().all(|a| a.ended.is_some()) {
                break;
            }
        }
        preemptions += usize::from(scheduler.went().preemptions > 0);
        if h.asked
            .iter()
            .any(|(q, a)| *q != leaves && a.ended != Some(EndWire::Done))
        {
            stood.push(seed);
        }
    }
    assert!(
        late > 200 && preemptions > 200,
        "{late} left behind a launch, and in {preemptions} pools somebody gave way"
    );
    assert!(
        stood.is_empty(),
        "{} pools stood still, and one was ended for it: seeds {stood:?}",
        stood.len()
    );
}

/// Whether the prompt of request `q` shares its first page with a request that got a slot by then,
/// so that `q` may wait for that one to run it.
fn waits_for_a_prefix(h: &Made, q: u64, by_then: &[Did]) -> bool {
    let first_page = |q: u64| h.asked[&q].prompt.get(..PAGE);
    let shares =
        |d: &Did| matches!(d, Did::Begin(who, _) if *who != q && first_page(*who) == first_page(q));
    first_page(q).is_some() && by_then.iter().any(shares)
}

/// Checks what is done in front of a launch, while the devices wait. No page is evicted there
/// except for a request that found none, and full pages go into the cache only for a request that
/// gets a slot right then. Except while a request lacks a page, a prompt is looked up there only if
/// its request gets a slot right then, or may wait for a prefix that another request runs. With
/// recurrent states the next requests in line are looked up beside these
/// ([`BatchScheduler::look_first`]).
fn front_is_clean(h: &Made) {
    let (mut front, mut short) = (true, false);
    for (i, d) in h.did.iter().enumerate() {
        match d {
            Did::Back => (front, short) = (true, false),
            Did::Short => short = true,
            // For a request that gets a slot right then. Nothing else may be done there with it.
            Did::Keep if front && admits_request_next(&h.did[i + 1..]) => {}
            // After the launch, or in an iteration in which no request could run.
            Did::Go | Did::Keep => front = false,
            Did::Room(_) if front && !short => panic!("{i}: {:?}", &h.did[i.saturating_sub(6)..=i]),
            Did::Look(q) if front && !short => {
                let launch = |d: &Did| matches!(d, Did::Go | Did::Back);
                let from = h.did[..i].iter().rposition(launch).map_or(0, |at| at + 1);
                let to = h.did[i..]
                    .iter()
                    .position(launch)
                    .map_or(h.did.len(), |n| i + n);
                let has_reason = |q: &u64| {
                    let sits = h.did[i..to]
                        .iter()
                        .any(|d| matches!(d, Did::Begin(who, _) if who == q));
                    sits || waits_for_a_prefix(h, *q, &h.did[..to])
                };
                let beside =
                    |d: &Did| matches!(d, Did::Look(who) | Did::Begin(who, _) if has_reason(who));
                let clean =
                    has_reason(q) || h.recurrent_states && h.did[from..to].iter().any(beside);
                assert!(
                    clean,
                    "{i}: request {q} in {:?}",
                    &h.did[from..(to + 1).min(h.did.len())]
                );
            }
            _ => {}
        }
    }
}

/// **A chat's next question runs its new tokens alone**: all full pages of the question before are
/// found, those of its answer too.
#[test]
fn a_second_question_goes_on_behind_the_first() {
    let mut h = Made::new(40);
    let mut scheduler = h.scheduler();
    let first = tokens(100, 21);
    serve(&mut h, &mut scheduler, &[(0, first.clone(), 9)]);
    // 21 tokens and 8 of its answer went in: seven full pages.
    assert_eq!((h.steps, h.cache.len()), (29, 7));
    let mut second = first.clone();
    second.extend(story(&first, 9));
    second.extend(tokens(900, 5));
    let before = h.steps;
    let q = serve(&mut h, &mut scheduler, &[(0, second, 3)]);
    assert_eq!(h.steps - before, 35 - 28 + 2);
    assert!(
        h.did.contains(&Did::Begin(q[0], PrefixReuse::Hit(28))),
        "{:?}",
        h.did
    );
}

/// **A lookup that is outdated is made again** in front of the launch, and no request continues
/// after a page that is gone.
#[test]
fn a_hit_that_is_old_is_looked_for_again() {
    let mut h = Made::new(40);
    let mut scheduler = h.scheduler();
    let (clients, shared) = (Clients::default(), tokens(100, 16));
    serve(&mut h, &mut scheduler, &[(0, shared.clone(), 2)]);
    // Four requests have slots. One waits, and was looked up after a launch.
    let mut prompt = shared;
    prompt.extend(tokens(500, 3));
    let active: Vec<_> = (0..4)
        .map(|i| h.ask(tokens(1_000 * (i + 1), 6), 6))
        .collect();
    let late = h.ask(prompt, 2);
    let mut new: Vec<_> = active.iter().chain([&late]).map(|q| root(*q)).collect();
    while h.asked[&active[3]].ended.is_none() {
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
    }
    assert!(
        h.did.iter().rev().take(4).any(|d| *d == Did::Look(late))
            || h.did.contains(&Did::Look(late))
    );
    h.forget();
    while h.asked[&late].ended.is_none() {
        scheduler
            .schedule(&mut h, &clients, vec![], &[])
            .expect("the session goes on");
    }
    let begun: Vec<_> = h
        .did
        .iter()
        .filter_map(|d| {
            if let Did::Begin(q, b) = d {
                Some((*q, b))
            } else {
                None
            }
        })
        .collect();
    assert!(
        begun.contains(&(late, &PrefixReuse::Stale))
            && !begun.contains(&(late, &PrefixReuse::Hit(16))),
        "{begun:?}"
    );
    assert_eq!(h.asked[&late].heard, story(&h.asked[&late].prompt, 2));
}

/// **Random chats over a pool that is too small**: they share beginnings, wait for request slots,
/// and find what others left. Every token is right and no page is lost. With the cache at least a
/// tenth fewer steps run than with a session that keeps no prefixes.
#[test]
fn random_requests_over_a_short_pool_get_their_tokens() {
    for recurrent_states in [false, true] {
        let (mut with, mut without, mut rooms) = (0, 0, 0);
        for seed in 1..=60 {
            let (a, b) = (
                random_run(seed, false, recurrent_states, 0),
                random_run(seed, true, recurrent_states, 0),
            );
            (with, without, rooms) = (with + a.0, without + b.0, rooms + a.1);
            assert!(a.2 >= 2, "more than one sits");
        }
        let said = format!(
            "states {recurrent_states}: {with} steps with the cache, {without} without, {rooms} times room was made"
        );
        assert!(with * 10 < without * 9 && rooms > 60, "{said}");
    }
}

/// **Draft passes that are refused, leave nothing, or break a position**: no state is kept of a
/// request for whose positions no pass wrote, and no request finds a page that a pass broke. Chats
/// still find some of what others left. The made-up session checks both, at each state and at each
/// page.
#[test]
fn nobody_finds_what_a_pass_left_out_or_broke() {
    let (mut with, mut without, mut gone, mut held) = (0, 0, 0, 0);
    for seed in 1..=60 {
        let (a, b) = (
            random_run(seed, false, true, seed),
            random_run(seed, true, true, seed),
        );
        (with, without, gone, held) = (with + a.0, without + b.0, gone + a.3, held + a.4);
    }
    let said = format!("{with} steps with the cache, {without} without, {gone} positions broke, {held} states stayed");
    assert!(
        with * 100 < without * 97 && gone > 100 && held > 300,
        "{said}"
    );
}

/// **Beside a network that makes a position from the token after it, prefixes are shared as without
/// speculative decoding**: a chat's next question begins after all full pages of its last one and
/// of the answer, wherever the answer ends in a page. Each position that it finds is what its own
/// passes would have made ([`made_as_its_own`]), and a pass wrote every one, although nobody goes
/// on behind the last batch of an answer.
#[test]
fn beside_a_network_that_reads_the_next_token_all_is_shared() {
    for (prompt, outputs) in (5..=12).flat_map(|p| (1..=9).map(move |n| (p, n))) {
        let mut h = Made {
            passes: 1,
            sure: true,
            ..Made::new(40)
        };
        let mut scheduler = h.scheduler().opened(&mut h).expect("the request slots");
        let (mut text, mut ran) = (tokens(100, prompt), 0);
        for turn in 0..3 {
            let q = serve(&mut h, &mut scheduler, &[(0, text.clone(), outputs)]);
            let found = began(&h, q[0]).unwrap_or(0);
            assert_eq!(
                found as usize,
                ran / PAGE * PAGE,
                "{prompt} tokens, {outputs} said, turn {turn}: {:?}",
                h.did
            );
            // The last token of an answer runs in no step.
            ran = text.len() + outputs - 1;
            text.extend(story(&text, outputs));
            text.extend(tokens(1_000 * (turn + 1), 3));
        }
        assert_eq!(
            h.unmade, 0,
            "{prompt} tokens, {outputs} said: positions that no pass wrote"
        );
    }
}

/// **A client that hangs up leaves no position made with a wrong token**: whoever comes with its
/// text, whenever it hung up, finds what its own passes would have made.
#[test]
fn who_hangs_up_leaves_no_wrong_position() {
    let mut found = 0;
    for hangs_up in 0..12 {
        let mut h = Made {
            passes: 1,
            sure: true,
            ..Made::new(40)
        };
        // Six prompt tokens a batch, so the prompt takes several.
        h.plans[2].as_mut().expect("the plan for prompts").max_steps = 6;
        let mut scheduler = h.scheduler().opened(&mut h).expect("the request slots");
        let (clients, prompt) = (Clients::default(), tokens(100, 21));
        let first = h.ask(prompt.clone(), 9);
        let mut new = vec![root(first)];
        for _ in 0..hangs_up {
            scheduler
                .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
                .expect("the session goes on");
        }
        let _nobody_sleeps = h.end_request(req(first), ServerEndReason::Cancelled);
        scheduler
            .schedule(&mut h, &clients, new, &[req(first)])
            .expect("the session goes on");
        let text = [prompt.clone(), story(&prompt, 9), tokens(1_000, 3)].concat();
        let q = serve(&mut h, &mut scheduler, &[(0, text, 2)]);
        found += usize::from(began(&h, q[0]).is_some_and(|n| n > 0));
    }
    assert!(found > 6, "{found} of 12 found some pages");
}

/// **The same with random chats over a pool that is too small.** If every pass goes, no found
/// position lacks its pass. If passes are refused or break a position, some do, and none was made
/// with another token than the text has. Chats still run fewer steps than without the cache.
#[test]
fn random_chats_beside_a_network_find_what_their_own_passes_would_make() {
    for sure in [true, false] {
        let (mut with, mut without, mut unmade) = (0, 0, 0);
        for seed in 1..=60 {
            let [a, b] = [false, true].map(|none| random_run_by(seed, none, false, (seed, sure)));
            (with, without, unmade) = (with + a.0 .0, without + b.0 .0, unmade + a.1);
        }
        let said = format!(
            "sure {sure}: {with} steps with the cache, {without} without, {unmade} not made"
        );
        assert!(with * 10 < without * 9 && (unmade > 0) != sure, "{said}");
    }
}

/// **If what the draft network caches does not depend on the next token, prefixes are shared as
/// without speculative decoding**: a request with the same tokens begins after their last full
/// page, and a chat's next question after its answer.
#[test]
fn beside_draft_positions_all_is_shared() {
    for passes in [0, 1] {
        let mut h = Made {
            passes,
            by_positions: true,
            sure: true,
            ..Made::new(40)
        };
        let mut scheduler = h.scheduler().opened(&mut h).expect("the request slots");
        let first = tokens(100, 17);
        serve(&mut h, &mut scheduler, &[(0, first.clone(), 8)]);
        let again = serve(&mut h, &mut scheduler, &[(0, first.clone(), 8)]);
        assert_eq!(
            began(&h, again[0]),
            Some(16),
            "passes {passes}: {:?}",
            h.did
        );
        let next = [first.clone(), story(&first, 8), tokens(1_000, 9)].concat();
        let chat = serve(&mut h, &mut scheduler, &[(0, next, 2)]);
        assert_eq!(began(&h, chat[0]), Some(24), "passes {passes}: {:?}", h.did);
    }
}

/// **A session that cannot keep prefixes refuses the start**, and not the first request.
#[test]
fn a_session_without_a_cache_refuses_the_start() {
    let mut h = Made {
        cannot: true,
        ..Made::new(40)
    };
    assert_eq!(
        h.scheduler().opened(&mut h).err().as_deref(),
        Some("it keeps none")
    );
}

/// Runs random chats, with a session that keeps no prefixes if `none`. Returns the steps that ran,
/// how often room was made, the most requests that had a slot at once, how often broken pages left
/// the cache, and how many states were kept.
fn random_run(seed: u64, none: bool, recurrent_states: bool, passes: u64) -> Counted {
    random_run_by(seed, none, recurrent_states, (passes, false)).0
}

/// See [`random_run`].
type Counted = (u64, usize, usize, usize, usize);

/// [`random_run`]. `sure`: every draft pass goes and leaves good numbers. The last number returned:
/// how many positions no pass had written in the pages that requests found.
fn random_run_by(
    seed: u64,
    none: bool,
    recurrent_states: bool,
    (passes, sure): (u64, bool),
) -> (Counted, usize) {
    let mut r = seed;
    let mut below = |n: u32| {
        r = r
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((r >> 33) % u64::from(n)) as u32
    };
    // In half of the runs with recurrent states a text also keeps states inside its prompt.
    let each = if recurrent_states && seed.is_multiple_of(2) {
        32
    } else {
        0
    };
    // In a third of them a batch could leave the state inside: with draft passes the scheduler
    // does not ask for it.
    let on_the_way = recurrent_states && seed.is_multiple_of(3);
    let mut h = Made {
        none,
        recurrent_states,
        each,
        on_the_way,
        passes,
        sure,
        some_stop: true,
        ..Made::new(18 + below(12) as usize)
    };
    let mut scheduler = h.scheduler();
    let comes: Vec<_> = (0..40)
        .map(|_| {
            let (group, shared) = (below(3), 4 * below(9));
            let mut prompt = tokens(10_000 * (group + 1), shared);
            prompt.extend((0..1 + below(14)).map(|_| 1 + below(900)));
            (below(60) as usize, prompt, 1 + below(16) as usize)
        })
        .collect();
    serve(&mut h, &mut scheduler, &comes);
    front_is_clean(&h);
    let count = |of: fn(&Did) -> bool| h.did.iter().filter(|d| of(d)).count();
    let (rooms, gone) = (
        count(|d| matches!(d, Did::Room(_))),
        count(|d| *d == Did::Invalidate),
    );
    let counted = (
        h.steps,
        rooms,
        scheduler.went().request_slots,
        gone,
        count(|d| matches!(d, Did::Hold(..))),
    );
    (counted, h.unmade)
}

/// **With recurrent states a chat continues after its last question**: its prompt stopped at the
/// last full page, and the state there was kept. The tokens of the answer run again. Their pages
/// replace those that the answer left, so the third question continues after the second.
#[test]
fn a_chat_with_states_goes_on_behind_its_last_question() {
    let mut h = Made {
        recurrent_states: true,
        ..Made::new(40)
    };
    let mut scheduler = h.scheduler();
    let (mut text, mut found) = (vec![], vec![]);
    for (i, new) in [21, 5, 6, 7].into_iter().enumerate() {
        text.extend(tokens(1_000 * (i as u32 + 1), new));
        let q = serve(&mut h, &mut scheduler, &[(0, text.clone(), 5)]);
        let at = h.did.iter().find_map(|d| {
            if let Did::Begin(x, PrefixReuse::Hit(n)) = d {
                (*x == q[0]).then_some(*n)
            } else {
                None
            }
        });
        found.push(at.unwrap_or(0));
        // It stops there and nowhere else, though the cache has the pages of its last answer too: a
        // stop costs one more step of the prompt, for each chat in each round.
        let stops = h.did.iter().filter_map(|d| {
            if let Did::Hold(x, n) = d {
                (*x == q[0]).then_some(*n)
            } else {
                None
            }
        });
        assert_eq!(
            stops.collect::<Vec<_>>(),
            [(text.len() - 1) / PAGE * PAGE],
            "{:?}",
            h.did
        );
        text.extend(story(&text, 5));
    }
    // The last full pages of the prompts of 21, 31 and 42 tokens.
    assert_eq!(found, [0, 20, 28, 40]);
}

/// **Chats that come together and begin with the same tokens run them once**, and each finds its
/// own last question again. The first one runs the shared pages and leaves its state there. The
/// others wait for it and continue after it, and their pages go into the cache. Otherwise each
/// would run the shared pages for itself, and only one request's pages would go in.
#[test]
fn chats_that_begin_together_find_their_own_questions() {
    let mut h = Made {
        recurrent_states: true,
        ..Made::new(120)
    };
    let mut scheduler = h.scheduler();
    let mut texts: Vec<Vec<u32>> = (1..=4)
        .map(|c| [tokens(100, 16), tokens(1_000 * c, 7 + c)].concat())
        .collect();
    for round in 0..3 {
        let comes: Vec<_> = texts.iter().map(|t| (0, t.clone(), 5)).collect();
        let was = h.steps;
        let who = serve(&mut h, &mut scheduler, &comes);
        let last = |t: &Vec<u32>| (t.len() as u32 - 1) / PAGE as u32 * PAGE as u32;
        let from: Vec<u32> = who.iter().map(|q| began(&h, *q).unwrap_or(0)).collect();
        if round == 0 {
            assert_eq!(from, [0, 16, 16, 16]);
        } else {
            // Its last question, before the answer and the new tokens.
            let before: Vec<u32> = texts
                .iter()
                .map(|t| last(&t[..t.len() - 8].to_vec()))
                .collect();
            assert_eq!(from, before, "round {round}");
        }
        // The last token of an answer runs in no step, so an answer of five takes four.
        let all: usize = texts
            .iter()
            .zip(&from)
            .map(|(t, f)| t.len() - *f as usize + 4)
            .sum();
        assert_eq!(h.steps - was, all as u64, "round {round}");
        for (c, t) in (1..).zip(&mut texts) {
            let answer = story(t, 5);
            t.extend(answer);
            t.extend(tokens(5_000 * c + 10 * round, 3));
        }
    }
}

/// A request that waits for another one's tokens goes on by itself if that one leaves before they
/// are in. No request behind it in line waits with it: the third one, which shares nothing, is in
/// the first batch.
#[test]
fn who_waits_for_somebody_that_leaves_goes_on() {
    let mut h = Made {
        recurrent_states: true,
        ..Made::new(120)
    };
    // Twelve prompt tokens a batch, so the shared forty take several.
    h.plans[2] = Some(PlanLimits {
        max_requests: 8,
        max_steps: 12,
        takes_silent_steps: true,
        max_proposed_tokens: 0,
        takes_prompts: true,
        takes_answers: true,
    });
    let (mut scheduler, clients) = (h.scheduler(), Clients::default());
    let [first, second] =
        [1, 2].map(|c| h.ask([tokens(100, 40), tokens(1_000 * c, 7)].concat(), 3));
    let stranger = h.ask(tokens(9_000, 9), 3);
    let mut new = vec![root(first), root(second), root(stranger)];
    let began = |h: &Made, q: u64| {
        h.did
            .iter()
            .any(|d| matches!(d, Did::Begin(x, _) if *x == q))
    };
    for _ in 0..3 {
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
    }
    assert_eq!(
        [first, second, stranger].map(|q| began(&h, q)),
        [true, false, true]
    );
    let _nobody_sleeps = h.end_request(req(first), ServerEndReason::Cancelled);
    let mut gone = vec![req(first)];
    for _ in 0..100 {
        scheduler
            .schedule(&mut h, &clients, vec![], &std::mem::take(&mut gone))
            .expect("the session goes on");
    }
    for q in [second, stranger] {
        let a = &h.asked[&q];
        assert_eq!(
            (a.ended, &a.heard),
            (Some(EndWire::Done), &story(&a.prompt, 3)),
            "request {q}"
        );
    }
}

/// **A request that comes while the first one's batch runs finds its tokens too**: the pages of a
/// batch go in before a request that continues after them gets its slot. Three chats with four
/// pages in common each come an iteration after the one before, in three rounds.
#[test]
fn who_comes_a_batch_later_finds_the_common_tokens() {
    let mut h = Made {
        recurrent_states: true,
        ..Made::new(120)
    };
    let mut scheduler = h.scheduler();
    let mut texts: Vec<Vec<u32>> = (1..=3)
        .map(|c| [tokens(100, 16), tokens(1_000 * c, 7 + c)].concat())
        .collect();
    let mut found = vec![];
    for round in 0..3 {
        let comes: Vec<_> = (0..)
            .zip(&texts)
            .map(|(t, text)| (t, text.clone(), 5))
            .collect();
        let who = serve(&mut h, &mut scheduler, &comes);
        found.push(
            who.iter()
                .map(|q| began(&h, *q).unwrap_or(0))
                .collect::<Vec<_>>(),
        );
        for (c, t) in (1..).zip(&mut texts) {
            let answer = story(t, 5);
            t.extend(answer);
            t.extend(tokens(5_000 * c + 10 * round, 3));
        }
    }
    println!("found by three that come one after the other: {found:?}");
    // The first one had no reason to stop after the common tokens, so the second one runs them
    // again and leaves its state there.
    assert_eq!(found[1].iter().filter(|n| **n > 0).count(), 3, "{found:?}");
    assert!(found[2].iter().all(|n| *n >= 24), "{found:?}");
}

/// **The same without recurrent states**: the second request comes while the batch with the first
/// one's tokens runs, either before the wait for it or during it, and continues after them. That
/// batch is judged first, though the next one is ready and could go without that.
#[test]
fn without_states_who_comes_a_batch_later_finds_the_common_tokens() {
    for comes in [1, 2] {
        let mut h = Made::new(60);
        let mut scheduler = h.scheduler();
        let chat = |c: usize| [tokens(100, 16), tokens(1_000 * (c as u32 + 1), 3)].concat();
        let who = serve(
            &mut h,
            &mut scheduler,
            &[(0, chat(0), 5), (comes, chat(1), 3)],
        );
        assert_eq!(
            who.iter()
                .map(|q| began(&h, *q).unwrap_or(0))
                .collect::<Vec<_>>(),
            [0, 16],
            "{:?}",
            h.did
        );
    }
}

/// The same session with recurrent states, and with batches that take twelve prompt tokens.
fn small_batches(h: Made) -> Made {
    let mut h = Made {
        recurrent_states: true,
        ..h
    };
    h.plans[2] = Some(PlanLimits {
        max_requests: 8,
        max_steps: 12,
        takes_silent_steps: true,
        max_proposed_tokens: 0,
        takes_prompts: true,
        takes_answers: true,
    });
    h
}

/// **A state is kept only where its prompt was to stop.** Batches of twelve tokens cut this prompt
/// three times before its last full page, and the states at those cuts are not kept.
#[test]
fn no_state_stays_where_a_batch_cut_a_prompt() {
    let mut h = small_batches(Made::new(40));
    let mut scheduler = h.scheduler();
    let q = serve(&mut h, &mut scheduler, &[(0, tokens(100, 47), 5)])[0];
    let holds = || {
        h.did
            .iter()
            .enumerate()
            .filter(|(_, d)| matches!(d, Did::Hold(..)))
    };
    assert_eq!(
        holds().map(|(_, d)| d).collect::<Vec<_>>(),
        [&Did::Hold(q, 44)],
        "{:?}",
        h.did
    );
    let before = holds().next().map_or(0, |(i, _)| {
        h.did[..i].iter().filter(|d| **d == Did::Go).count()
    });
    assert!(
        before >= 4,
        "{before} batches ran the tokens before the stop"
    );
}

/// **A request keeps waiting for another one's tokens though older prompts go before that one,
/// however long they are.** The first prompt fills the first batches, and request slots are given
/// in every iteration, since a pass goes after each batch. The third request begins as the second
/// does, waits for it all the same, and continues after their common tokens.
#[test]
fn who_waits_does_not_give_up_while_older_prompts_run() {
    let mut h = small_batches(Made {
        passes: 1,
        sure: true,
        ..Made::new(120)
    });
    let mut scheduler = h.scheduler();
    let comes: Vec<_> = [
        tokens(9_000, 47),
        [tokens(100, 16), tokens(1_000, 7)].concat(),
        [tokens(100, 16), tokens(2_000, 7)].concat(),
    ]
    .map(|p| (0, p, 3))
    .into();
    let who = serve(&mut h, &mut scheduler, &comes);
    assert_eq!(
        who.iter().map(|q| began(&h, *q)).collect::<Vec<_>>(),
        [Some(0), Some(0), Some(16)]
    );
}

/// **A request that waited for another one's tokens is served by its arrival, not by when it got
/// its slot.** Three come at once. The second begins as the first does, so it gets its slot after
/// the third, which is long. It still has its first token before the third.
#[test]
fn who_waited_for_tokens_stands_before_all_that_came_behind_it() {
    let mut h = small_batches(Made::new(120));
    let (mut scheduler, clients) = (h.scheduler(), Clients::default());
    let [first, second] =
        [1, 2].map(|c| h.ask([tokens(100, 40), tokens(1_000 * c, 7)].concat(), 3));
    let long = h.ask(tokens(9_000, 57), 3);
    let who = [first, second, long];
    let (mut new, mut heard) = (who.map(root).to_vec(), [None; 3]);
    for t in 0..100 {
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
        for (at, q) in heard.iter_mut().zip(who) {
            *at = at.or_else(|| (!h.asked[&q].heard.is_empty()).then_some(t));
        }
    }
    assert_eq!(
        began(&h, second),
        Some(40),
        "it waited, and went on behind the common tokens"
    );
    let [first, second, long] = heard.map(|t| t.expect("each hears a token"));
    assert!(
        first <= second && second < long,
        "the first tokens came in iterations {first}, {second} and {long}"
    );
}

/// **A request that arrived early but got its slot late is served beside later ones.** The long one
/// waited for the first one's tokens and then for room, and got its slot when two later requests
/// were in the middle of their answers. The pool is too small for all three whole answers. Pages go
/// by arrival, so if one is lacking a later request gives way, and all come to their end.
#[test]
fn a_later_request_waits_for_the_pages_of_those_before_it() {
    let mut h = Made {
        recurrent_states: true,
        ..Made::new(18)
    };
    h.plans[2] = Some(PlanLimits {
        max_requests: 8,
        max_steps: 20,
        takes_silent_steps: true,
        max_proposed_tokens: 0,
        takes_prompts: true,
        takes_answers: true,
    });
    let mut scheduler = h.scheduler();
    let first = [tokens(100, 24), tokens(1_000, 3)].concat();
    let long = [tokens(100, 24), tokens(2_000, 4)].concat();
    // The long one's prompt has seven pages, and with its answer it has sixteen. The other two come
    // to six pages each.
    let who = serve(
        &mut h,
        &mut scheduler,
        &[
            (0, first, 3),
            (0, long, 36),
            (0, tokens(5_000, 8), 16),
            (0, tokens(7_000, 8), 16),
        ],
    );
    let sat = |q: u64| {
        h.did
            .iter()
            .position(|d| matches!(d, Did::Begin(x, _) if *x == q))
            .expect("it sat down")
    };
    let ran = |n: usize| h.did[..n].iter().filter(|d| **d == Did::Go).count();
    let (late, others) = (sat(who[1]), sat(who[2]).max(sat(who[3])));
    assert!(
        late > others && ran(late) > ran(others) + 3,
        "it sat down in the middle of their answers: {:?}",
        h.did
    );
}

/// **A request that lacks a few pages does not wait until an old one with a long answer is over.**
/// The old one may come to need all that is free, and the three beside it need two pages more each.
/// They get them, end, and give back twelve each.
#[test]
fn nobody_stands_for_the_pages_that_an_old_one_may_need() {
    for recurrent_states in [false, true] {
        let mut h = Made {
            recurrent_states,
            ..Made::new(46)
        };
        let (mut scheduler, clients) = (h.scheduler(), Clients::default());
        let old = h.ask(tokens(9_000, 8), 56);
        let who: Vec<u64> = std::iter::once(old)
            .chain((1..4).map(|c| h.ask(tokens(1_000 * c, 40), 8)))
            .collect();
        let mut new: Vec<_> = who.iter().map(|q| root(*q)).collect();
        let (mut had, mut still, mut most) = (vec![0; 4], vec![0; 4], 0);
        for _ in 0..200 {
            let was = scheduler.went().batches;
            scheduler
                .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
                .expect("the session goes on");
            for (i, q) in who.iter().enumerate() {
                let a = &h.asked[q];
                let stands = a.ended.is_none() && !a.heard.is_empty() && a.heard.len() == had[i];
                still[i] = if stands {
                    still[i] + scheduler.went().batches - was
                } else {
                    0
                };
                (had[i], most) = (a.heard.len(), most.max(still[i]));
            }
        }
        for q in &who {
            let a = &h.asked[q];
            assert_eq!(
                (a.ended, &a.heard),
                (Some(EndWire::Done), &story(&a.prompt, a.outputs)),
                "request {q}"
            );
        }
        assert!(
            most <= 6,
            "states {recurrent_states}: somebody stood for {most} batches"
        );
    }
}

/// **While one request waits for another's tokens, the batches of the others are still ready in
/// time**, all but the one after the common tokens, which the waiting request joins.
#[test]
fn one_held_back_keeps_no_batch_from_being_ready() {
    let mut h = small_batches(Made::new(120));
    let (mut scheduler, clients) = (h.scheduler(), Clients::default());
    let talker = h.ask(tokens(9_000, 5), 40);
    let two = [1, 2].map(|c| h.ask([tokens(100, 40), tokens(1_000 * c, 3)].concat(), 3));
    let mut new = vec![root(talker), root(two[0]), root(two[1])];
    let mut iterations = 0;
    while began(&h, two[1]).is_none() {
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
        iterations += 1;
        assert!(iterations < 50, "it waits for ever");
    }
    let went = scheduler.went();
    assert_eq!(began(&h, two[1]), Some(40));
    assert!(
        went.batches >= 4 && went.ready + 3 >= went.batches,
        "{went:?}"
    );
}

/// **A long line of requests that begin alike costs little before a launch**: with a few request
/// slots free, only a few of a hundred are looked up and compared in an iteration.
#[test]
fn a_long_line_is_not_compared_at_once() {
    let mut h = small_batches(Made::new(200));
    let (mut scheduler, clients) = (h.scheduler(), Clients::default());
    let talker = h.ask(tokens(9_000, 5), 40);
    let line: Vec<u64> = (0..100)
        .map(|c| h.ask([tokens(100, 40), tokens(1_000 * (c + 1), 3)].concat(), 3))
        .collect();
    let new = [talker].iter().chain(&line).map(|q| root(*q)).collect();
    scheduler
        .schedule(&mut h, &clients, new, &[])
        .expect("the session goes on");
    let looks = |h: &Made| {
        h.did
            .iter()
            .take_while(|d| **d != Did::Go)
            .filter(|d| matches!(d, Did::Look(_)))
            .count()
    };
    assert!(
        looks(&h) <= 8 && h.compared.get() <= 12,
        "{} looks, {} compared",
        looks(&h),
        h.compared.get()
    );
    let was = h.compared.get();
    scheduler
        .schedule(&mut h, &clients, vec![], &[])
        .expect("the session goes on");
    assert!(
        h.compared.get() <= was + 4,
        "{} compared, then {}",
        was,
        h.compared.get()
    );
}

/// How many prompts were looked up in front of each launch while nothing ran, beside those that got
/// a slot there, and how many while a batch ran.
fn looks(h: &Made) -> (Vec<usize>, Vec<usize>) {
    let (mut front, mut behind, mut runs, mut n, mut sat) = (vec![], vec![], false, 0, 0);
    for d in &h.did {
        match d {
            Did::Go | Did::Back => {
                if runs {
                    behind.push(n);
                } else {
                    front.push(n - sat.min(n));
                }
                (runs, n, sat) = (*d == Did::Go, 0, 0);
            }
            Did::Look(_) => n += 1,
            Did::Begin(_, at) => sat += usize::from(*at != PrefixReuse::Stale),
            _ => {}
        }
    }
    (front, behind)
}

/// **A hundred waiting requests do not delay a launch**, though the running ones lack pages all the
/// time and the cache has the others. While nothing runs no prompt is looked up except for a free
/// request slot, and after a launch only a few are.
#[test]
fn a_hundred_who_wait_cost_a_launch_nothing() {
    // Two of the long prompts fill the pool, so slots are free that no request can get. With
    // speculative decoding no batch is made ahead, so slots are always given in front of the
    // launch.
    for (recurrent_states, prompt, outputs, passes) in [
        (false, 13, 25, 0),
        (true, 13, 25, 0),
        (false, 54, 7, 0),
        (true, 54, 7, 0),
        (true, 54, 7, 1),
    ] {
        let mut h = Made {
            recurrent_states,
            passes,
            ..Made::new(40)
        };
        let (mut scheduler, clients) = (h.scheduler(), Clients::default());
        // The cache fills the pool first.
        for c in 1..=8 {
            serve(&mut h, &mut scheduler, &[(0, tokens(1_000 * c, 21), 2)]);
        }
        h.did.clear();
        let mut new: Vec<_> = (0..104)
            .map(|c| root(h.ask(tokens(100_000 + 100 * c, prompt), outputs)))
            .collect();
        for t in 0..6_000 {
            scheduler
                .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
                .expect("the session goes on");
            if h.asked.values().all(|a| a.ended.is_some()) {
                break;
            }
            assert!(t < 5_999, "it comes to an end");
        }
        let short = h.did.iter().filter(|d| **d == Did::Short).count();
        let (front, behind) = looks(&h);
        let most = |x: &[usize]| x.iter().copied().max().unwrap_or(0);
        let said = format!(
            "states {recurrent_states}, {prompt} tokens, passes {passes}: {} in front, {} behind, short {short} times",
            most(&front),
            most(&behind)
        );
        // With recurrent states the next ones in line are looked up beside the one that gets a
        // slot.
        assert!(
            most(&front) <= if recurrent_states { AHEAD } else { 0 }
                && front.iter().sum::<usize>() <= 2 * 104
                && most(&behind) <= AHEAD + LOOKS
                && short > 20,
            "{said}"
        );
    }
}

/// `n` chats ask, get an answer, pause and ask again until their text is long, over a pool of
/// `pages` pages. Returns how many tokens they found again, how many they asked with, and the
/// session.
fn chats_go_on(seed: u64, recurrent_states: bool, n: u32, pages: usize) -> (u64, u64, Made) {
    let mut r = seed;
    let mut below = |n: u32| {
        r = r
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((r >> 33) % u64::from(n)) as u32
    };
    let mut h = Made {
        recurrent_states,
        ..Made::new(pages)
    };
    let (mut scheduler, clients) = (h.scheduler(), Clients::default());
    let mut chats: Vec<_> = (0..n)
        .map(|c| {
            (
                tokens(1_000 * (c + 1), 8 + below(16)),
                below(60) as usize,
                None::<u64>,
            )
        })
        .collect();
    let mut asked = 0;
    for t in 0..20_000 {
        let mut new = vec![];
        for (text, at, on) in &mut chats {
            if let Some(q) = on.filter(|q| h.asked[q].ended.is_some()) {
                text.extend(&h.asked[&q].heard);
                text.extend((0..1 + below(6)).map(|_| 1 + below(900)));
                (*at, *on) = (t + below(80) as usize, None);
            }
            if on.is_none() && *at <= t && text.len() <= 52 {
                asked += text.len() as u64;
                let q = h.ask(text.clone(), 2 + below(8) as usize);
                *on = Some(q);
                new.push(root(q));
            }
        }
        h.knocks = !new.is_empty();
        scheduler
            .schedule(&mut h, &clients, new, &[])
            .expect("the session goes on");
        if chats
            .iter()
            .all(|(text, _, on)| on.is_none() && text.len() > 52)
        {
            break;
        }
        assert!(t < 19_999, "they come to an end");
    }
    let found = h
        .did
        .iter()
        .map(|d| {
            if let Did::Begin(_, PrefixReuse::Hit(n)) = d {
                u64::from(*n)
            } else {
                0
            }
        })
        .sum();
    (found, asked, h)
}

/// **The cached texts that a long line waits for stay in the cache, though only a few of the line
/// are looked up at a time**: 60 chats over a pool that holds a fourth of their text. If all are
/// looked up whenever a page goes, they find 34 and 29 of 100 tokens again; if one is looked up
/// after each launch, 12 and 7.
#[test]
fn a_long_line_finds_its_tokens_again() {
    for (recurrent_states, least) in [(false, 30), (true, 25)] {
        let (mut found, mut asked) = (0, 0);
        for seed in 1..=3 {
            let (f, a, _) = chats_go_on(seed, recurrent_states, 60, 240);
            (found, asked) = (found + f, asked + a);
        }
        assert!(
            found * 100 > asked * least,
            "states {recurrent_states}: {found} of {asked} tokens"
        );
    }
}

/// **Without recurrent states two requests that come together run their common beginning once.** It
/// has 40 tokens, and a batch takes twelve. The second one waits until the batch with the last of
/// them is back, and continues after them. The same holds with two batches in flight: while that
/// batch runs its pages are not in the cache yet, so a lookup then would find less. No piece is
/// cut for the second one, so the first one's 47 tokens take four batches.
#[test]
fn without_states_who_waits_goes_on_once_the_batch_is_back() {
    for depth in [1, 2] {
        let mut h = Made {
            depth,
            ..Made::new(120)
        };
        h.plans[2] = Some(PlanLimits {
            max_requests: 8,
            max_steps: 12,
            takes_silent_steps: true,
            max_proposed_tokens: 0,
            takes_prompts: true,
            takes_answers: true,
        });
        let mut scheduler = h.scheduler();
        let chat = |c: u32| [tokens(100, 40), tokens(1_000 * c, 7)].concat();
        let who = serve(&mut h, &mut scheduler, &[(0, chat(1), 3), (1, chat(2), 3)]);
        assert_eq!(
            who.iter()
                .map(|q| began(&h, *q).unwrap_or(0))
                .collect::<Vec<_>>(),
            [0, 40],
            "{:?}",
            h.did
        );
        // The last token of an answer runs in no step.
        assert_eq!(h.steps, 47 + 7 + 2 * 2, "depth {depth}");
    }
}

/// **Without recurrent states no piece of a prompt is cut for a request that waits for it**: the
/// first one has its first token after as many batches as alone. With states it stops after the
/// common tokens.
#[test]
fn without_states_nobody_is_cut_for_who_waits() {
    let batches = |recurrent_states: bool, chats: u32| {
        let mut h = Made {
            recurrent_states,
            ..Made::new(120)
        };
        h.plans[2] = Some(PlanLimits {
            max_requests: 8,
            max_steps: 12,
            takes_silent_steps: true,
            max_proposed_tokens: 0,
            takes_prompts: true,
            takes_answers: true,
        });
        let (mut scheduler, clients) = (h.scheduler(), Clients::default());
        let who: Vec<u64> = (1..=chats)
            .map(|c| h.ask([tokens(100, 28), tokens(1_000 * c, 20)].concat(), 3))
            .collect();
        let mut new: Vec<_> = who.iter().map(|q| root(*q)).collect();
        for _ in 0..100 {
            scheduler
                .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
                .expect("the session goes on");
            if !h.asked[&who[0]].heard.is_empty() {
                return h.did.iter().filter(|d| **d == Did::Go).count();
            }
        }
        panic!("no first token");
    };
    assert_eq!(batches(false, 2), batches(false, 1));
    assert!(
        batches(true, 2) > batches(true, 1),
        "the test sees no piece that is cut"
    );
}

/// **A request that reads a kept state and writes another one goes in a plan that takes prompts**,
/// since the kernel of the other plans writes in place. After the state, a prompt of whole pages
/// has its last page left to run. One with a token more has that token alone, for which a plan of
/// two steps would have room. The first request leaves its state and goes on, and the second begins
/// after it.
#[test]
fn a_state_that_stays_is_read_in_a_plan_with_prompts() {
    for (n, at, left) in [(16, 12, 4), (17, 16, 1)] {
        let mut h = Made {
            recurrent_states: true,
            ..Made::new(40)
        };
        let mut scheduler = h.scheduler();
        let who: Vec<u64> = (0..2)
            .map(|_| serve(&mut h, &mut scheduler, &[(0, tokens(100, n), 3)])[0])
            .collect();
        assert_eq!(
            h.parted,
            [(who[0], at, left), (who[1], at, left)],
            "{n} tokens"
        );
    }
}

/// **Two chats that begin alike**: the second one leaves a state where they part, and the third
/// continues from there.
#[test]
fn a_state_stays_where_two_chats_part() {
    let mut h = Made {
        recurrent_states: true,
        ..Made::new(60)
    };
    let mut scheduler = h.scheduler();
    let chat = |i: u32| [tokens(100, 16), tokens(1_000 * i, 9)].concat();
    let who: Vec<u64> = (1..=3)
        .map(|i| serve(&mut h, &mut scheduler, &[(0, chat(i), 2)])[0])
        .collect();
    assert!(h.did.contains(&Did::Hold(who[1], 16)), "{:?}", h.did);
    assert!(
        h.did.contains(&Did::Begin(who[2], PrefixReuse::Hit(16))),
        "{:?}",
        h.did
    );
}

/// **A request that ends with its first token leaves its prompt to others**, though its slot is
/// given back with the batch that ran it.
#[test]
fn the_last_batch_leaves_its_pages() {
    let mut h = Made::new(40);
    let mut scheduler = h.scheduler();
    let who: Vec<u64> = (0..2)
        .map(|_| serve(&mut h, &mut scheduler, &[(0, tokens(100, 17), 1)])[0])
        .collect();
    assert_eq!(
        (h.cache.len(), began(&h, who[0]), began(&h, who[1])),
        (4, Some(0), Some(16))
    );
}

/// **A state that finds no place is counted**, so that an operator sees why nothing was found: the
/// next request with the same prompt runs it whole, and its tokens are right.
#[test]
fn a_state_that_is_not_kept_is_counted() {
    let mut h = Made {
        recurrent_states: true,
        unkept: BTreeSet::from([1]),
        ..Made::new(40)
    };
    let mut scheduler = h.scheduler();
    let who: Vec<u64> = (0..3)
        .map(|_| serve(&mut h, &mut scheduler, &[(0, tokens(100, 17), 2)])[0])
        .collect();
    assert_eq!(
        who.iter()
            .map(|q| began(&h, *q).unwrap_or(0))
            .collect::<Vec<_>>(),
        [0, 0, 16],
        "{:?}",
        h.did
    );
    let counts = Scheduler::<Made>::counts(&scheduler).expect("a scheduler that counts");
    let line = crate::line(&counts.list(), "a test");
    // The second one found the first one's four pages, but no state after any of them.
    assert!(
        line.contains(
            " states_not_kept=1 states_evicted_without_offload=0 prompt_tokens_recomputed_for_missing_state=16 "
        ),
        "{line}"
    );
}

/// **Only tokens with no state after them anywhere count as run again for want of a state**: those
/// before a state in host memory do not, though there may be no room for them on the device.
#[test]
fn tokens_before_a_state_in_host_memory_do_not_want_one() {
    let of = |reusable_tokens, restorable_tokens, reached| {
        without_state(&PrefixLookup {
            reusable_tokens,
            found: reached,
            reached,
            restorable_tokens,
            device_tokens: 0,
        })
    };
    assert_eq!(
        [of(16, 64, 64), of(16, 0, 64), of(16, 32, 64), of(64, 0, 64)],
        [0, 48, 32, 0]
    );
}

/// **A long prompt leaves a state in each stretch of its text and takes no more batches for it.** A
/// request with that text, cut in the middle, continues from the last state before the cut. This
/// holds with speculative decoding and without.
#[test]
fn a_text_that_was_cut_goes_on_from_a_state_on_its_way() {
    for passes in [0, 1] {
        let mut went = vec![];
        for each in [0, 24] {
            let mut h = small_batches(Made {
                recurrent_states: true,
                each,
                passes,
                sure: true,
                ..Made::new(80)
            });
            let mut scheduler = h.scheduler();
            let first = serve(&mut h, &mut scheduler, &[(0, tokens(100, 61), 2)]);
            went.push(h.did.iter().filter(|d| **d == Did::Go).count());
            let held: Vec<usize> = h
                .did
                .iter()
                .filter_map(|d| {
                    if let Did::Hold(q, at) = d {
                        (*q == first[0]).then_some(*at)
                    } else {
                        None
                    }
                })
                .collect();
            let next = serve(
                &mut h,
                &mut scheduler,
                &[(0, [tokens(100, 40), tokens(1_000, 9)].concat(), 2)],
            );
            let said = format!("each {each}, passes {passes}: {held:?}, {:?}", h.did);
            assert_eq!(held.last(), Some(&60), "{said}");
            // One in each stretch of 24 tokens that ends before the last page, less than a batch
            // in front of the stretch's end.
            let way: Vec<usize> = held[..held.len() - 1]
                .iter()
                .map(|at| at.div_ceil(24))
                .collect();
            assert_eq!(way, if each == 0 { vec![] } else { vec![1, 2] }, "{said}");
            assert!(
                held.iter()
                    .all(|at| *at == 60 || at.next_multiple_of(24) - at < 12),
                "{said}"
            );
            assert_eq!(
                began(&h, next[0]),
                Some(if each == 0 { 0 } else { held[0] as u32 }),
                "{said}"
            );
        }
        assert_eq!(went[0], went[1], "batches, passes {passes}");
    }
}

/// **No piece is cut for a state inside a prompt, and a stretch gets one state**: where no piece
/// ends at a stretch's end, and where two pieces end close before it.
#[test]
fn a_stretch_gets_one_state_and_no_piece_is_cut() {
    let holds = |h: &Made, q: u64| -> Vec<usize> {
        h.did
            .iter()
            .filter_map(|d| {
                if let Did::Hold(x, at) = d {
                    (*x == q).then_some(*at)
                } else {
                    None
                }
            })
            .collect()
    };
    let mut went = vec![];
    for each in [0, 20] {
        let mut h = small_batches(Made {
            recurrent_states: true,
            each,
            ..Made::new(80)
        });
        let mut scheduler = h.scheduler();
        let q = serve(&mut h, &mut scheduler, &[(0, tokens(100, 61), 2)])[0];
        went.push(h.did.iter().filter(|d| **d == Did::Go).count());
        // Pieces of 12 tokens: one ends at 12, before 20, and one at 36, before 40.
        assert_eq!(
            holds(&h, q),
            if each == 0 {
                vec![60]
            } else {
                vec![12, 36, 60]
            },
            "each {each}: {:?}",
            h.did
        );
    }
    assert_eq!(went[0], went[1], "batches");
    // Beside a decoding request a piece has 8 tokens, so 16 and 24 are both within a batch of the
    // stretch's end at 24.
    let mut h = small_batches(Made {
        recurrent_states: true,
        each: 24,
        ..Made::new(80)
    });
    let mut scheduler = h.scheduler();
    let who = serve(
        &mut h,
        &mut scheduler,
        &[(0, tokens(5_000, 3), 40), (1, tokens(100, 61), 2)],
    );
    assert_eq!(holds(&h, who[1]), [16, 40, 60], "{:?}", h.did);
}

/// **A state is kept only for a request of the batch that just went.** One that found no place
/// stays without, even if there is a place by the time another prompt stops. Its page went into the
/// cache long ago, so no lookup would find the state, and its place would be taken until the
/// request ends.
#[test]
fn no_state_is_held_for_who_ran_nothing() {
    let mut h = small_batches(Made {
        recurrent_states: true,
        each: 24,
        ..Made::new(120)
    });
    let (mut scheduler, clients) = (h.scheduler(), Clients::default());
    // Its first 12 tokens have a state.
    serve(&mut h, &mut scheduler, &[(0, tokens(500, 13), 1)]);
    let older = h.ask([tokens(100, 20), tokens(1_000, 41)].concat(), 3);
    let with_it = h.ask([tokens(100, 20), tokens(2_000, 9)].concat(), 3);
    let one = h.ask([tokens(500, 12), tokens(3_000, 49)].concat(), 3);
    h.places = Some(0);
    let mut new = vec![root(older), root(with_it), root(one)];
    // The older one stops after the 20 tokens that the first two have in common, and leaves four
    // steps of that batch to the third. So the third ends its piece at 16, close before 24, and
    // finds no place.
    let mut iterations = 0;
    while !h.did.contains(&Did::Hold(older, 20)) {
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
        iterations += 1;
        assert!(iterations < 50, "{:?}", h.did);
    }
    assert!(
        !h.did
            .iter()
            .any(|d| matches!(d, Did::Hold(q, _) if *q == one)),
        "{:?}",
        h.did
    );
    h.places = None;
    while h.asked.values().any(|a| a.ended.is_none()) {
        scheduler
            .schedule(&mut h, &clients, vec![], &[])
            .expect("the session goes on");
        iterations += 1;
        assert!(iterations < 300, "it goes on for ever");
    }
    assert!(!h.did.contains(&Did::Hold(one, 16)), "{:?}", h.did);
    assert!(
        h.did.contains(&Did::Hold(one, 60)) && h.did.contains(&Did::Hold(older, 60)),
        "{:?}",
        h.did
    );
}

/// A stretch shorter than the prompt tokens of a batch is refused at the start, by the option's
/// name.
#[test]
fn a_stretch_shorter_than_a_piece_is_refused() {
    let mut h = Made {
        recurrent_states: true,
        each: 28,
        ..Made::new(40)
    };
    let why = h.scheduler().opened(&mut h).err().unwrap_or_default();
    assert!(
        why.starts_with("--state-every-tokens 28: ") && why.contains("at the least 32"),
        "{why}"
    );
    let mut h = Made {
        recurrent_states: true,
        each: 32,
        ..Made::new(40)
    };
    assert!(h.scheduler().opened(&mut h).is_ok());
}

/// **No text loses its last state to one inside a prompt**: with no place left none is made for a
/// state inside, and none is counted as lost. The prompt's last state still gets its place.
#[test]
fn a_state_on_the_way_takes_no_place_of_a_last_one() {
    let mut h = small_batches(Made {
        recurrent_states: true,
        each: 24,
        places: Some(0),
        ..Made::new(80)
    });
    let mut scheduler = h.scheduler();
    let q = serve(&mut h, &mut scheduler, &[(0, tokens(100, 61), 2)]);
    let holds: Vec<&Did> = h
        .did
        .iter()
        .filter(|d| matches!(d, Did::Hold(..)))
        .collect();
    assert_eq!(holds, [&Did::Hold(q[0], 60)], "{:?}", h.did);
    let counts = Scheduler::<Made>::counts(&scheduler).expect("a scheduler that counts");
    assert!(crate::line(&counts.list(), "a test").contains(" states_not_kept=0 "));
}

/// **If all places for states are taken, each state that is to be kept still finds one**: the
/// places are made before the batch goes, for as many parts as stop in it, and after the launch no
/// state is evicted. With speculative decoding states are kept after the pass, and by then the next
/// batch has been picked.
#[test]
fn a_full_store_of_states_makes_places_before_the_launch() {
    for passes in [0, 1] {
        let mut h = Made {
            recurrent_states: true,
            places: Some(0),
            passes,
            sure: true,
            ..Made::new(80)
        };
        let mut scheduler = h.scheduler();
        // Two prompts that stop in one batch, and one alone.
        let two = serve(
            &mut h,
            &mut scheduler,
            &[(0, tokens(100, 17), 2), (0, tokens(5_000, 17), 2)],
        );
        let one = serve(&mut h, &mut scheduler, &[(0, tokens(9_000, 17), 2)]);
        let holds = h.did.iter().filter(|d| matches!(d, Did::Hold(..))).count();
        assert_eq!(holds, 3, "passes {passes}: {:?}", h.did);
        for (q, prompt) in [(two[0], 100), (two[1], 5_000), (one[0], 9_000)] {
            let again = serve(&mut h, &mut scheduler, &[(0, tokens(prompt, 17), 2)]);
            assert_eq!(
                began(&h, again[0]),
                Some(16),
                "passes {passes}, behind request {q}: {:?}",
                h.did
            );
        }
        let counts = Scheduler::<Made>::counts(&scheduler).expect("a scheduler that counts");
        assert!(crate::line(&counts.list(), "a test").contains(" states_not_kept=0 "));
    }
}

/// **With speculative decoding the state is kept where a prompt stopped, though the next batch,
/// which ends the prompt, was picked before the pass was over**: a chat's next question continues
/// after the last one.
#[test]
fn with_speculative_decoding_a_chat_goes_on_behind_its_last_question() {
    let mut h = Made {
        recurrent_states: true,
        passes: 1,
        sure: true,
        ..Made::new(40)
    };
    let mut scheduler = h.scheduler();
    let first = serve(&mut h, &mut scheduler, &[(0, tokens(100, 17), 2)]);
    assert!(h.did.contains(&Did::Hold(first[0], 16)), "{:?}", h.did);
    let next = serve(
        &mut h,
        &mut scheduler,
        &[(0, [tokens(100, 17), tokens(1_000, 9)].concat(), 2)],
    );
    assert_eq!(began(&h, next[0]), Some(16), "{:?}", h.did);
}

/// **A pass that only writes its cached positions leaves the host nothing, but did write them**: a
/// chat continues after its last question, as with a pass that proposes draft tokens. If a pass
/// should have left draft tokens and did not, nothing is known of what it wrote, so there the chat
/// runs whole.
#[test]
fn behind_a_pass_that_keeps_positions_and_tells_nothing_a_chat_goes_on() {
    for (says_so, behind) in [(true, Some(16)), (false, None)] {
        let mut h = Made {
            recurrent_states: true,
            passes: 1,
            sure: true,
            silent: Some(says_so),
            ..Made::new(40)
        };
        let mut scheduler = h.scheduler();
        serve(&mut h, &mut scheduler, &[(0, tokens(100, 17), 2)]);
        let next = serve(
            &mut h,
            &mut scheduler,
            &[(0, [tokens(100, 17), tokens(1_000, 9)].concat(), 2)],
        );
        assert_eq!(
            began(&h, next[0]).filter(|n| *n > 0),
            behind,
            "it says so: {says_so}, {:?}",
            h.did
        );
    }
}

/// **A request that waits for another one's tokens gets a slot once the batch that runs them is
/// back**, not as soon as the state is kept: until then the cache has none of those pages. With one
/// batch in flight no batch goes in between without it. With two the next one had already gone.
#[test]
fn who_waits_gets_a_request_slot_once_the_batch_is_back() {
    for depth in [1, 2] {
        let mut h = Made {
            recurrent_states: true,
            depth,
            ..Made::new(80)
        };
        let mut scheduler = h.scheduler();
        let chat = |i: u32| [tokens(100, 16), tokens(1_000 * i, 3)].concat();
        let who = serve(&mut h, &mut scheduler, &[(0, chat(1), 3), (0, chat(2), 3)]);
        let held = h
            .did
            .iter()
            .position(|d| *d == Did::Hold(who[0], 16))
            .expect("its state stays");
        assert_eq!(began(&h, who[1]), Some(16), "depth {depth}: {:?}", h.did);
        let sat = h
            .did
            .iter()
            .position(|d| matches!(d, Did::Begin(q, _) if *q == who[1]))
            .expect("it began");
        let went = h.did[held..sat].iter().filter(|d| **d == Did::Go).count();
        assert_eq!(went, depth - 1, "depth {depth}: {:?}", h.did);
    }
}

/// **A request that is told that it cannot continue from the cache runs whole**, gets its tokens,
/// and is asked about once. The next one continues after what was found.
#[test]
fn who_finds_the_cache_full_runs_whole() {
    let mut h = Made {
        crowded: BTreeSet::from([2]),
        ..Made::new(40)
    };
    let mut scheduler = h.scheduler();
    let who: Vec<u64> = (0..3)
        .map(|_| serve(&mut h, &mut scheduler, &[(0, tokens(100, 17), 2)])[0])
        .collect();
    let of = |q: u64| {
        h.did.iter().filter_map(move |d| {
            if let Did::Begin(x, b) = d {
                (*x == q).then_some(b)
            } else {
                None
            }
        })
    };
    assert_eq!(of(who[1]).collect::<Vec<_>>(), [&PrefixReuse::NotReused]);
    assert_eq!(of(who[2]).collect::<Vec<_>>(), [&PrefixReuse::Hit(16)]);
    assert_eq!(h.steps, 18 + 18 + 2);
}

/// **Two requests that wait for one chat both find it**: both count its pages as used, so another
/// chat's go when some are short.
#[test]
fn two_that_wait_for_one_chat_both_find_it() {
    let mut h = Made::new(30);
    let mut scheduler = h.scheduler();
    let chats: Vec<_> = (1..=3).map(|c| tokens(1_000 * c, 25)).collect();
    for c in &chats {
        serve(&mut h, &mut scheduler, &[(0, c.clone(), 2)]);
    }
    let mut comes: Vec<_> = (0..4)
        .map(|i| (0, tokens(20_000 + 100 * i, 9), 7))
        .collect();
    comes.extend([(1, chats[0].clone(), 1), (1, chats[0].clone(), 1)]);
    let who = serve(&mut h, &mut scheduler, &comes);
    assert!(
        h.did.iter().any(|d| matches!(d, Did::Room(_))),
        "nothing was short"
    );
    assert_eq!([began(&h, who[4]), began(&h, who[5])], [Some(24), Some(24)]);
}

/// Prompts are cut by the measured times, however many tokens stand before them.
const CUTS: Option<NonZeroU32> = Some(NonZeroU32::MAX);

/// **A batch says how many tokens stand before its prompt tokens**, as the mean over these. For a
/// prompt that goes in alone that is all that went in before the piece. A decode-only batch says
/// 0.
#[test]
fn a_batch_knows_how_deep_its_prompt_tokens_stand() {
    let mut h = Made::new(60);
    let mut scheduler = h.scheduler();
    let mut new = vec![root(h.ask(tokens(9_000, 60), 3))];
    let mut seen: BTreeMap<u64, (u64, u32)> = BTreeMap::new();
    for _ in 0..40 {
        scheduler
            .schedule(&mut h, &Clients::default(), std::mem::take(&mut new), &[])
            .expect("the session goes on");
        seen.extend(
            scheduler
                .out
                .iter()
                .map(|o| (o.invocation.0, (o.prompt, o.before))),
        );
    }
    let pieces: Vec<(u64, u64)> = seen
        .values()
        .filter(|x| x.0 > 0)
        .map(|x| (x.0, x.1.into()))
        .collect();
    let ends = pieces
        .iter()
        .scan(0, |at, x| Some(std::mem::replace(at, *at + x.0)))
        .collect::<Vec<_>>();
    assert!(
        pieces.len() > 1 && pieces.iter().map(|x| x.1).eq(ends),
        "{seen:?}"
    );
    assert_eq!(pieces.iter().map(|x| x.0).sum::<u64>(), 60, "{seen:?}");
    assert!(seen.values().any(|x| *x == (0, 0)), "{seen:?}");
}

/// The times of a prompt class are among the counts, whether or not prompts are cut by them, and
/// without a clock there are none. This clock goes on by 5 ms at each look, so each batch takes 5
/// ms.
#[test]
fn the_time_of_a_class_is_shown() {
    let five = || vec![(Some("32".to_string()), 5_000)];
    for (timed, told) in [
        (None, vec![(None, 0)]),
        (Some(None), five()),
        (Some(CUTS), five()),
    ] {
        let mut h = Made::new(40);
        let looks = std::sync::atomic::AtomicU64::new(0);
        let clock = move || {
            Duration::from_millis(5 * looks.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
        };
        let mut scheduler = h.scheduler();
        if let Some(cuts) = timed {
            scheduler = scheduler.timing(clock);
            if let Some(cuts) = cuts {
                scheduler = scheduler.with_policy(Box::new(CutByTimes::new(cuts)));
            }
        }
        let comes: Vec<_> = (0..16).map(|i| (0, tokens(100 * (i + 1), 9), 2)).collect();
        serve(&mut h, &mut scheduler, &comes);
        let all = scheduler.counts().expect("it counts").list();
        let shown: Vec<_> = all
            .into_iter()
            .filter(|c| c.name == "step_us")
            .map(|c| (c.why, c.value))
            .collect();
        assert_eq!(shown, told);
    }
}

/// **A server that only reports its times sends the same batches as one without a clock**, whatever
/// the times are. Control: with prompts cut by the same times some batches differ. The clock goes
/// on by 1 us to a second at each look.
#[test]
fn times_that_are_only_told_change_no_batch() {
    let went = |seed: u64, timed: Option<Option<NonZeroU32>>| {
        let mut h = Made::new(400);
        let of = |steps| {
            h.plans[2].map(|p| PlanLimits {
                max_steps: steps,
                ..p
            })
        };
        let more = [of(16), of(64)];
        h.plans.extend(more);
        let (mut scheduler, looks) = (h.scheduler(), std::sync::Mutex::new((seed, Duration::ZERO)));
        let clock = move || {
            let mut l = looks.lock().expect("no panic held it");
            let (draw, at) = &mut *l;
            *draw = draw
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *at += Duration::from_micros(1 << ((*draw >> 40) % 21));
            *at
        };
        if let Some(cuts) = timed {
            scheduler = scheduler.timing(clock);
            if let Some(cuts) = cuts {
                scheduler = scheduler.with_policy(Box::new(CutByTimes::new(cuts)));
            }
        }
        let comes: Vec<_> = (0..60)
            .map(|i| {
                (
                    2 * i,
                    tokens(100 * (i as u32 + 1), 9 + 7 * (i as u32 % 7)),
                    2,
                )
            })
            .collect();
        serve(&mut h, &mut scheduler, &comes);
        h.went
    };
    let mut cut = 0;
    for seed in 1..=12 {
        let without = went(seed, None);
        assert_eq!(went(seed, Some(None)), without, "seed {seed}");
        cut += usize::from(went(seed, Some(CUTS)) != without);
    }
    assert!(
        cut > 0,
        "no batch was cut by its times, so nothing was asked here"
    );
}

/// **Pages that several requests read are held once**: with a long beginning in common more
/// requests have slots at once than the pool could hold separately.
#[test]
fn a_shared_beginning_is_held_once() {
    let shared = tokens(100, 32);
    let one = |i: u32| {
        let mut p = shared.clone();
        p.extend(tokens(2_000 * i, 3));
        (0, p, 6)
    };
    // Each comes to ten pages, eight of them the same. Four with pages of their own would need
    // forty, and the pool has thirty.
    for (none, active) in [(false, 4), (true, 3)] {
        let mut h = Made {
            none,
            ..Made::new(30)
        };
        let mut scheduler = h.scheduler();
        serve(&mut h, &mut scheduler, &[(0, shared.clone(), 2)]);
        serve(&mut h, &mut scheduler, &[one(1), one(2), one(3), one(4)]);
        assert_eq!(scheduler.went().request_slots, active, "a cache: {}", !none);
    }
}

/// **With a pool too small for all of them, the first in line finds its pages, and the last in line
/// loses its own.**
#[test]
fn the_line_uses_its_pages() {
    // The three chats leave six pages each, and twelve are free: enough for the prompts of the four
    // new requests, four too few for their answers.
    let mut h = Made::new(30);
    let mut scheduler = h.scheduler();
    let chats: Vec<_> = (1..=3).map(|c| tokens(1_000 * c, 25)).collect();
    for c in &chats {
        serve(&mut h, &mut scheduler, &[(0, c.clone(), 2)]);
    }
    // Four new requests take every slot and most pages, while the three chats wait in the order 1,
    // 2, 3.
    let mut comes: Vec<_> = (0..4)
        .map(|i| (0, tokens(20_000 + 100 * i, 9), 7))
        .collect();
    comes.extend(chats.iter().map(|c| (1, c.clone(), 1)));
    let who = serve(&mut h, &mut scheduler, &comes);
    let at = |q: u64| {
        h.did.iter().find_map(|d| {
            if let Did::Begin(x, PrefixReuse::Hit(n)) = d {
                (*x == q).then_some(*n)
            } else {
                None
            }
        })
    };
    let found: Vec<_> = who[4..].iter().map(|q| at(*q).unwrap_or(0)).collect();
    assert!(
        found[0] == 24 && found[1] >= found[2] && found[2] < 24,
        "found by the first, second and third in line: {found:?}"
    );
}

/// How many cached tokens request `q` continued after, when it last began.
fn began(h: &Made, q: u64) -> Option<u32> {
    h.did.iter().rev().find_map(|d| {
        if let Did::Begin(x, PrefixReuse::Hit(n)) = d {
            (*x == q).then_some(*n)
        } else {
            None
        }
    })
}

/// **Room for the next batches is made at once, and no more than that**: with less than a
/// sixty-fourth of the pool free, that much more is made free, and the rest of the cache stays.
#[test]
fn few_free_pages_are_made_up_again() {
    let mut h = Made::new(160);
    let mut scheduler = h.scheduler();
    for c in 1..=25 {
        serve(&mut h, &mut scheduler, &[(0, tokens(1_000 * c, 25), 2)]);
    }
    // The cache has six pages of each chat. One more request comes to eleven.
    assert_eq!((h.cache.len(), h.free_of(0)), (150, 10));
    serve(&mut h, &mut scheduler, &[(0, tokens(50_000, 9), 35)]);
    let rooms: Vec<_> = h
        .did
        .iter()
        .filter_map(|d| if let Did::Room(n) = d { Some(*n) } else { None })
        .collect();
    assert_eq!(rooms, [3, 3], "two times, up to three pages");
}

/// **Requests that come when the cache has filled the pool are in the very next batch**, also
/// three at once: another request decodes all the time, no page is free, and what they lack is
/// evicted in front of that launch.
#[test]
fn a_full_cache_keeps_nobody_out_of_the_next_batch() {
    for recurrent_states in [false, true] {
        let mut h = Made {
            recurrent_states,
            ..Made::new(40)
        };
        let mut scheduler = h.scheduler();
        let clients = Clients::default();
        let talker = h.ask(tokens(9_000, 5), 58);
        let (mut new, mut full, mut passed) = (vec![root(talker)], 0, vec![]);
        for t in 1..=50 {
            scheduler
                .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
                .expect("the session goes on");
            for o in scheduler.ones.iter().flatten().filter(|o| o.pos == 0) {
                passed.push((t, o.req.number));
            }
            if t % 5 == 0 {
                full += usize::from(h.free_of(0) < 9);
                new.extend((0..3).map(|i| root(h.ask(tokens(1_000 * t + 100 * i, 9), 2))));
            }
        }
        assert!(
            full >= 5,
            "states {recurrent_states}: the cache filled the pool {full} times"
        );
        assert_eq!(
            passed,
            [],
            "states {recurrent_states}: a batch went without them (the iteration, and who)"
        );
    }
}

/// **The same with a sliding window**: only the window store is full. What a new request lacks
/// there is evicted in front of the launch, though the other store has room for all.
#[test]
fn a_full_store_behind_a_window_keeps_nobody_out_of_the_next_batch() {
    let mut h = windowed(16, 4, 300);
    let mut scheduler = h.scheduler();
    let clients = Clients::default();
    let talker = h.ask(tokens(9_000, 5), 58);
    let (mut new, mut full, mut passed) = (vec![root(talker)], 0, vec![]);
    for t in 1..=50 {
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
        for o in scheduler.ones.iter().flatten().filter(|o| o.pos == 0) {
            passed.push((t, o.req.number));
        }
        if t % 5 == 0 {
            full += usize::from(h.free_of(1) < 9);
            new.extend((0..3).map(|i| root(h.ask(tokens(1_000 * t + 100 * i, 9), 2))));
        }
    }
    assert!(
        full >= 5,
        "the cache filled the store behind the window {full} times"
    );
    assert!(
        !h.did.iter().any(|d| matches!(d, Did::Room(n) if *n > 0)),
        "the other store was short too"
    );
    assert_eq!(
        passed,
        [],
        "a batch went without them (the iteration, and who)"
    );
}

/// How many batches went after `holds` was first true of the scheduler, and how many of those were
/// ready and went right after the one before. Counted up to the last time that it was true.
fn made_ahead(
    h: &mut Made,
    scheduler: &mut BatchScheduler<Made>,
    mut new: Vec<StepIdWire>,
    holds: impl Fn(&BatchScheduler<Made>) -> bool,
) -> (u64, u64) {
    let (clients, mut from, mut to) = (Clients::default(), None, (0, 0));
    for _ in 0..200 {
        scheduler
            .schedule(h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
        counts_no_page_too_many(h, scheduler, "a script");
        if holds(scheduler) {
            to = (scheduler.went.batches, scheduler.went.ready);
            from = from.or(Some(to));
        }
    }
    assert!(
        h.asked.values().all(|a| a.ended == Some(EndWire::Done)),
        "all are served"
    );
    let from = from.expect("it held");
    (to.0 - from.0, to.1 - from.1)
}

/// **A request that waits for pages does not keep the others' batches from being ready**, though a
/// request slot is free: for the others nothing changes until one ends.
#[test]
fn who_waits_for_pages_beside_a_free_request_slot_stops_no_batch_from_being_ready() {
    for recurrent_states in [false, true] {
        // The second one's prompt of 14 pages never has room beside the first one.
        let mut h = Made {
            recurrent_states,
            ..Made::new(17)
        };
        let mut scheduler = h.scheduler();
        let new = vec![
            root(h.ask(tokens(9_000, 5), 58)),
            root(h.ask(tokens(100, 53), 2)),
        ];
        let (sent, ready) = made_ahead(&mut h, &mut scheduler, new, |t| {
            t.slots_oldest_first.len() == 1 && t.waiting.len() == 1
        });
        println!(
            "states {recurrent_states}: one waits for pages: {ready} of {sent} batches were ready"
        );
        assert!(
            sent > 40 && ready * 100 >= sent * 95,
            "states {recurrent_states}: {ready} of {sent}"
        );
    }
}

/// **A request that lacks pages gets them as soon as the cache has evicted as many as it needs**,
/// though fewer than were asked for.
#[test]
fn fewer_pages_than_were_asked_for_may_do_for_who_is_short() {
    let mut h = Made::new(17);
    let mut scheduler = h.scheduler();
    serve(
        &mut h,
        &mut scheduler,
        &[(0, tokens(100, 4 * PAGE as u32 + 1), 1)],
    );
    // The cache has four pages, and all others are being read.
    h.pool
        .iter_mut()
        .flatten()
        .filter(|p| !p.cached)
        .for_each(|p| p.readers += 1);
    assert_eq!((h.cache.len(), h.free_of(0)), (4, 0));
    let mut gives = |lack, wish| {
        scheduler.marks.lacks_none();
        scheduler.marks.lacks(lack, wish, 0);
        scheduler.makes_room(&mut h);
        scheduler.marks.gives()
    };
    assert_eq!([gives(5, 8), gives(3, 8), gives(4, 4)], [false, true, true]);
}

/// **Pages that are made free for requests still to come do not count as pages for a request that
/// lacks some**: none lacked one when they were asked for.
#[test]
fn pages_kept_free_ahead_are_for_nobody_who_is_short() {
    let mut h = Made::new(130);
    let mut scheduler = h.scheduler();
    serve(
        &mut h,
        &mut scheduler,
        &[(0, tokens(100, 4 * PAGE as u32 + 1), 1)],
    );
    h.pool
        .iter_mut()
        .flatten()
        .filter(|p| !p.cached)
        .for_each(|p| p.readers += 1);
    let rooms = |h: &Made| h.did.iter().filter(|d| matches!(d, Did::Room(_))).count();
    let before = rooms(&h);
    scheduler.out.push_back(Out {
        invocation: InvocationIdWire(1),
        plan: 0,
        prompt: 0,
        before: 0,
        sent_at: None,
    });
    scheduler.marks.lacks_none();
    scheduler.makes_room(&mut h);
    assert_eq!(
        (rooms(&h) - before, scheduler.marks.gives()),
        (1, false),
        "the cache was asked, and for nobody"
    );
    assert!(h.free_of(0) >= 2, "pages went");
}

/// **Pages that come back with the batch in flight are enough for a request that lacks them**,
/// though none is free and the cache has none to evict.
#[test]
fn pages_on_their_way_do_for_who_is_short() {
    let mut h = Made::new(60);
    let mut scheduler = h.scheduler();
    let mut new = vec![root(h.ask(tokens(9_000, 5), 58))];
    while scheduler.out.is_empty() {
        scheduler
            .schedule(&mut h, &Clients::default(), std::mem::take(&mut new), &[])
            .expect("the session goes on");
    }
    // Every page is being read, four of each store by a request that left.
    let free: Vec<Vec<u32>> = (0..STORES)
        .map(|e| {
            (0..60)
                .filter(|p| h.pool[e][*p as usize].readers == 0 && !h.pool[e][*p as usize].cached)
                .collect()
        })
        .collect();
    for (e, free) in free.iter().enumerate() {
        free.iter()
            .for_each(|p| h.pool[e][*p as usize].readers += 1);
    }
    scheduler
        .request_slots
        .as_mut()
        .expect("request slots")
        .left
        .push((u64::MAX, [free[0][..4].to_vec(), free[1][..4].to_vec()]));
    assert_eq!((h.free_of(0), h.free_of(1), h.cache.len()), (0, 0, 0));
    let mut gives = |lack| {
        scheduler.marks.lacks_none();
        scheduler.marks.lacks(lack, lack, 0);
        scheduler.makes_room(&mut h);
        scheduler.marks.gives()
    };
    assert_eq!([gives(2), gives(4), gives(5)], [true, true, false]);
}

/// **The same for pages of the sliding-window store**: those that come back with the batch in
/// flight are enough, though none is free and the cache evicts none.
#[test]
fn pages_on_their_way_behind_the_window_do_for_who_is_short() {
    let mut h = windowed(16, 4, 300);
    let mut scheduler = h.scheduler();
    let mut new = vec![root(h.ask(tokens(9_000, 5), 58))];
    while scheduler.out.is_empty() {
        scheduler
            .schedule(&mut h, &Clients::default(), std::mem::take(&mut new), &[])
            .expect("the session goes on");
    }
    // Every page there is being read, four of them by a request that left.
    let free: Vec<u32> = (0..h.pool[1].len() as u32)
        .filter(|p| h.unread(1, *p) && !h.pool[1][*p as usize].cached)
        .collect();
    free.iter()
        .for_each(|p| h.pool[1][*p as usize].readers += 1);
    scheduler
        .request_slots
        .as_mut()
        .expect("request slots")
        .left
        .push((u64::MAX, [vec![], free[..4].to_vec()]));
    assert_eq!(h.free_of(1), 0);
    let mut gives = |windowed_pages| {
        scheduler.marks.lacks_none();
        scheduler.marks.lacks(0, 0, windowed_pages);
        scheduler.makes_room(&mut h);
        scheduler.marks.gives()
    };
    assert_eq!([gives(2), gives(4), gives(5)], [true, true, false]);
}

/// **A preempted request does not keep the others' batches from being ready**: it waits until the
/// other one ends and gives its pages back.
#[test]
fn who_gave_way_stops_no_batch_from_being_ready() {
    for recurrent_states in [false, true] {
        // Each may come to 16 pages. The younger one is preempted once the pool is full, until the
        // older one is over.
        let mut h = Made {
            recurrent_states,
            ..Made::new(20)
        };
        let mut scheduler = h.scheduler();
        let new = [9_000, 100].map(|c| root(h.ask(tokens(c, 5), 58))).to_vec();
        let gave_way = |t: &BatchScheduler<Made>| {
            t.went.preemptions > 0 && t.slots_oldest_first.len() == 1 && t.waiting.len() == 1
        };
        let (sent, ready) = made_ahead(&mut h, &mut scheduler, new, gave_way);
        println!("states {recurrent_states}: one gave way: {ready} of {sent} batches were ready");
        assert!(
            sent > 15 && ready * 100 >= sent * 90,
            "states {recurrent_states}: {ready} of {sent}"
        );
    }
}

/// **A client that leaves takes nothing out of the cache**: the judged pages of its prompt stay,
/// and the next request with the same tokens finds them.
#[test]
fn who_leaves_leaves_its_pages() {
    let mut h = Made::new(40);
    let mut scheduler = h.scheduler();
    let clients = Clients::default();
    let q = h.ask(tokens(100, 18), 12);
    let mut new = vec![root(q)];
    while h.asked[&q].heard.len() < 3 {
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
    }
    let _nobody_sleeps = h.end_request(req(q), ServerEndReason::Cancelled);
    for gone in [vec![req(q)], vec![], vec![]] {
        scheduler
            .schedule(&mut h, &clients, vec![], &gone)
            .expect("the session goes on");
    }
    assert!(
        (0..STORES).all(|e| h.pool[e].iter().all(|p| p.readers == 0)),
        "a page is still read"
    );
    let who = serve(&mut h, &mut scheduler, &[(0, tokens(100, 18), 2)]);
    assert_eq!(began(&h, who[0]), Some(16));
}

/// **A chat that no waiting request continues loses its pages before all others**, though it was
/// used last.
#[test]
fn a_chat_that_is_away_gives_its_pages_first() {
    let mut h = Made::new(30);
    let mut scheduler = h.scheduler();
    let chats: Vec<_> = (1..=3).map(|c| tokens(1_000 * c, 25)).collect();
    for c in &chats {
        serve(&mut h, &mut scheduler, &[(0, c.clone(), 2)]);
    }
    // The first two wait behind four new requests, whose answers lack four pages. The third is not
    // asked for.
    let mut comes: Vec<_> = (0..4)
        .map(|i| (0, tokens(20_000 + 100 * i, 9), 7))
        .collect();
    comes.extend(chats[..2].iter().map(|c| (1, c.clone(), 1)));
    let who = serve(&mut h, &mut scheduler, &comes);
    assert_eq!([began(&h, who[4]), began(&h, who[5])], [Some(24), Some(24)]);
    let away = serve(&mut h, &mut scheduler, &[(0, chats[2].clone(), 1)]);
    assert!(began(&h, away[0]) < Some(24), "{:?}", began(&h, away[0]));
}

/// **Each client is told how many of its tokens came from the cache**, once its first batch went.
#[test]
fn a_client_is_told_what_was_found() {
    let mut h = Made::new(40);
    let cached = CachedPromptTokens::default();
    let mut scheduler = h.scheduler().with_cached_prompt_tokens(cached.clone());
    let mut told = vec![];
    for label in 0..2 {
        let one = cached.asks(label);
        // `Made::ask` numbers its requests from 1, in their order.
        cached.admitted(label, label + 1);
        serve(&mut h, &mut scheduler, &[(0, tokens(100, 23), 3)]);
        told.push(one.get());
    }
    assert_eq!(told, [Some(0), Some(20)]);
}

/// **A client that does not read keeps no other request from a page**: the request beside it lacks
/// a page that only the cache has, and gets it though the first one's client has no room.
#[test]
fn a_full_client_keeps_nobody_from_the_cache_s_pages() {
    let mut h = Made::new(26);
    let mut scheduler = h.scheduler();
    let clients = Clients::default();
    for c in 1..=3 {
        serve(&mut h, &mut scheduler, &[(0, tokens(1_000 * c, 25), 2)]);
    }
    // The cache has eighteen of the pages. The first client has no room after its first token. The
    // second request needs more than what is free.
    let (slow, quick) = (h.ask(tokens(50_000, 9), 6), h.ask(tokens(60_000, 9), 30));
    h.full = Some(slow);
    let mut new = vec![root(slow), root(quick)];
    for _ in 0..200 {
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
    }
    assert_eq!(
        (h.asked[&quick].ended, h.asked[&slow].ended),
        (Some(EndWire::Done), None),
        "{:?}",
        &h.did[h.did.len() - 9..]
    );
    h.full = None;
    for _ in 0..50 {
        scheduler
            .schedule(&mut h, &clients, vec![], &[])
            .expect("the session goes on");
    }
    assert_eq!(h.asked[&slow].heard, story(&tokens(50_000, 9), 6));
}

/// A session whose second store is read `steps` steps back. That store has as many pages as four
/// request slots may need there and `kept` more, and the first store has `pages`.
fn windowed(steps: u32, kept: u32, pages: usize) -> Made {
    let mut h = Made::new(pages);
    let load = WindowPoolSizing {
        request_slots: 4,
        places: 160,
        ahead: 1,
        batches: 1,
        steps: 32,
        kept,
    };
    let windowed_pages = Window::sized(steps, PAGE as u32, load).pages;
    h.pool[1] = vec![Paper::default(); windowed_pages as usize];
    h.window = Some(steps as usize);
    h
}

/// **A batch asks for the window pages of one batch, however many prompts have a slot.** Its
/// prompt tokens are dealt out again until some request has the pages for them, and each that lacks
/// pages lacks the same number. Eight long prompts have slots, over a store whose other pages are
/// the ends of ten chats that rest. Added up, the eight lack 64 pages, and every end that is kept
/// there would be evicted for a batch that takes eight.
#[test]
fn many_prompts_lack_no_more_than_one_batch_takes() {
    let mut h = Made::new(600);
    let load = WindowPoolSizing {
        request_slots: 8,
        places: 160,
        ahead: 1,
        batches: 1,
        steps: 32,
        kept: 24,
    };
    h.pool[1] =
        vec![Paper::default(); Window::sized(PAGE as u32, PAGE as u32, load).pages as usize];
    h.window = Some(PAGE);
    let mut scheduler = h.scheduler().with_request_slots(8);
    scheduler.most_requests = 8;
    for c in 0..10 {
        serve(
            &mut h,
            &mut scheduler,
            &[(0, tokens(1_000 * (c + 1), 20), 3)],
        );
    }
    h.did.clear();
    let comes: Vec<_> = (0..8)
        .map(|i| (0, tokens(50_000 + 1_000 * i, 150), 2))
        .collect();
    serve(&mut h, &mut scheduler, &comes);
    let asked = h.did.iter().filter_map(|d| {
        if let Did::WindowedRoom(n) = d {
            Some(*n)
        } else {
            None
        }
    });
    let most = asked.max().unwrap_or(0);
    println!("ONE RECORD asked for {most} pages behind the window at the most");
    // 32 prompt tokens are eight pages, and each of eight answers may lack one.
    assert!((1..=16).contains(&most), "{most} pages asked for");
}

/// **With a sliding window a chat's next question continues as far as without one**: its last pages
/// are in both stores, and those before them in the first alone.
#[test]
fn a_second_question_goes_on_behind_a_window() {
    let mut h = windowed(6, 20, 60);
    let mut scheduler = h.scheduler();
    let first = tokens(100, 21);
    serve(&mut h, &mut scheduler, &[(0, first.clone(), 9)]);
    assert_eq!((h.steps, h.cache.len()), (29, 7));
    let mut second = first.clone();
    second.extend(story(&first, 9));
    second.extend(tokens(900, 5));
    serve(&mut h, &mut scheduler, &[(0, second, 2)]);
    // Of its 35 tokens 28 were found, and one of its two output tokens goes in.
    assert_eq!(h.steps, 29 + 7 + 1);
}

/// **A prompt gets the pages of the sliding-window store that its slot is counted with**, though
/// the cache has them all: three long answers leave their old pages to it, and no request reads
/// those. The store has no pages beyond those counted for the slots.
#[test]
fn a_prompt_takes_pages_that_the_cache_keeps_behind_a_window() {
    let mut h = windowed(16, 0, 200);
    let mut scheduler = h.scheduler();
    let long = |c: u32| (0, tokens(1_000 * c, 40), 90);
    serve(
        &mut h,
        &mut scheduler,
        &[long(1), long(2), long(3), (60, tokens(9_000, 60), 10)],
    );
    assert!(
        h.did.iter().any(|d| matches!(d, Did::WindowedRoom(_))),
        "no page was short behind the window"
    );
    assert!(
        h.cache.values().any(|m| m.pages[1] == GONE),
        "no mark lost its page alone"
    );
}

/// **A prompt that needs many pages of the first store evicts none of the sliding-window store**:
/// there it needs few, and what others find there stays.
#[test]
fn a_long_prompt_leaves_the_pages_behind_the_window() {
    let mut h = windowed(6, 40, 44);
    let mut scheduler = h.scheduler();
    for c in 1..=4 {
        serve(&mut h, &mut scheduler, &[(0, tokens(1_000 * c, 33), 2)]);
    }
    assert_eq!(h.cache.len(), 32);
    serve(&mut h, &mut scheduler, &[(0, tokens(9_000, 120), 2)]);
    assert!(
        h.did.iter().any(|d| matches!(d, Did::Room(n) if *n > 0)),
        "no page was short"
    );
    assert!(
        !h.did.iter().any(|d| matches!(d, Did::WindowedRoom(_))),
        "pages were asked for behind the window"
    );
    assert!(
        h.cache.values().all(|m| m.pages[1] != GONE),
        "a mark lost its page behind the window"
    );
}

/// **Whatever pages the cache lost in the sliding-window store, no request reads a page that is
/// gone or is another's**: chats continue again and again in a pool that never has room for all of
/// them. The tokens are checked against each prompt's own, and the pages against what every step
/// reads.
#[test]
fn chats_go_on_behind_a_window_whatever_the_cache_lost_there() {
    for (steps, kept) in [(1, 0), (4, 0), (6, 3), (16, 0), (16, 8), (30, 2)] {
        let mut h = windowed(steps, kept, 90);
        let mut scheduler = h.scheduler();
        let mut chats: Vec<Vec<u32>> = (0..7).map(|c| tokens(1_000 * (c + 1), 9 + 5 * c)).collect();
        for round in 0..5 {
            let outputs = |c: usize| 3 + (c + round) % 6;
            let comes: Vec<_> = chats
                .iter()
                .enumerate()
                .map(|(c, t)| (c * 2, t.clone(), outputs(c)))
                .collect();
            serve(&mut h, &mut scheduler, &comes);
            for (c, chat) in chats.iter_mut().enumerate() {
                let said = story(chat, outputs(c));
                chat.extend(said);
                chat.extend(tokens(50_000 + 100 * (c as u32) + 10 * round as u32, 4));
            }
        }
        let whole: usize = chats.iter().map(Vec::len).sum();
        assert!(h.steps > whole as u64, "{steps} steps, {kept} pages");
    }
}

/// **A draft token gets no page of the sliding-window store while another request lacks some
/// there**: the answer goes without its draft token then, and the pages are for the waiting prompt.
/// As soon as no request lacks one, the same draft token gets its page.
#[test]
fn a_draft_token_takes_no_page_behind_the_window_that_somebody_lacks() {
    let mut h = Made {
        window: Some(16),
        passes: 1,
        sure: true,
        by_positions: true,
        ..Made::new(200)
    };
    h.pool[1] = vec![Paper::default(); 33];
    let mut scheduler = h
        .scheduler()
        .opened(&mut h)
        .expect("draft tokens beside a window");
    let clients = Clients::default();
    let mut new = [(tokens(1_000, 5), 40), (tokens(2_000, 104), 2)]
        .map(|(p, n)| root(h.ask(p, n)))
        .to_vec();
    let mut few = false;
    for _ in 0..200 {
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
        while !scheduler.out.is_empty() {
            scheduler.on(&mut h, &clients).expect("the batch is back");
        }
        let at = |q| {
            scheduler
                .ones
                .iter()
                .position(|o| o.as_ref().is_some_and(|o| o.req == req(q)))
        };
        let (Some(answer), Some(prompt)) = (at(1), at(2)) else {
            continue;
        };
        if scheduler.ones[prompt]
            .as_ref()
            .is_some_and(|o| o.pos == 0 || o.pos >= o.prompt)
        {
            continue;
        }
        if !std::mem::replace(&mut few, true) {
            // From here on another request holds all free pages but two: too few for the prompt's
            // next piece.
            let free = h.free_of(1);
            let of = h.pool[1].iter_mut().filter(|p| p.readers == 0 && !p.cached);
            of.take(free - 2).for_each(|p| p.readers = 1);
            continue;
        }
        let o = scheduler.ones[answer].as_mut().expect("it sits");
        if o.pos + 1 != o.windowed_pages * PAGE as u32 || !scheduler.marks.waits_for_window_pages()
        {
            continue;
        }
        // The next token fills the answer's last page, and its draft token would begin another one.
        o.draft_tokens = vec![7];
        let had = o.windowed_pages;
        assert!(h.free_of(1) > 0, "a page is there for it");
        for (waits, more) in [(true, 0), (false, 1)] {
            scheduler.marks.waits_for_window_pages = waits;
            scheduler
                .may_run(&mut h, true, &mut false)
                .expect("the session goes on");
            let o = scheduler.ones[answer].as_ref().expect("it sits");
            assert_eq!(
                (o.runs, o.windowed_pages),
                (true, had + more),
                "somebody waits: {waits}"
            );
        }
        return;
    }
    panic!("nobody lacked a page while the answer stood at the end of one");
}

/// **Chats also continue with a sliding window beside draft passes** that are sometimes refused or
/// leave nothing: a chat continues after its last answer, and no page that the window has passed is
/// reused too early.
#[test]
fn beside_passes_chats_go_on_behind_a_window() {
    for (steps, kept) in [(1, 0), (4, 0), (6, 3), (16, 0), (16, 8), (30, 2)] {
        // A batch may run a draft token past the last token, so a request slot may need one page
        // more there.
        let mut h = Made {
            passes: 1 + u64::from(steps),
            by_positions: true,
            ..windowed(steps, kept + 4, 90)
        };
        let mut scheduler = h
            .scheduler()
            .opened(&mut h)
            .expect("draft tokens beside a window");
        let mut chats: Vec<Vec<u32>> = (0..7).map(|c| tokens(1_000 * (c + 1), 9 + 5 * c)).collect();
        let mut found = 0;
        for round in 0..5 {
            let outputs = |c: usize| 3 + (c + round) % 6;
            let comes: Vec<_> = chats
                .iter()
                .enumerate()
                .map(|(c, t)| (c * 2, t.clone(), outputs(c)))
                .collect();
            let who = serve(&mut h, &mut scheduler, &comes);
            found += who
                .iter()
                .filter(|q| began(&h, **q).is_some_and(|n| n > 0))
                .count();
            for (c, chat) in chats.iter_mut().enumerate() {
                let said = story(chat, outputs(c));
                chat.extend(said);
                chat.extend(tokens(50_000 + 100 * (c as u32) + 10 * round as u32, 4));
            }
        }
        assert!(
            found > 0,
            "{steps} steps, {kept} pages: nobody went on behind a page of his"
        );
    }
}

/// **A client that holds its output list at the wrong moment loses nothing.** It had room when the
/// scheduler asked, but not when the batch reserved the place for its token, several times in a
/// row. Its request is paused each time, is not ended, and gets its whole answer. So does the one
/// beside it.
#[test]
fn a_client_that_has_its_list_as_its_place_is_taken_is_not_ended() {
    for times in [1, 2, 3, 40] {
        let mut h = Made::new(60);
        let mut scheduler = h.scheduler();
        let clients = Clients::default();
        let (reads, beside) = (h.ask(tokens(50_000, 9), 6), h.ask(tokens(60_000, 9), 6));
        h.has_list = Some((reads, times));
        let mut new = vec![root(reads), root(beside)];
        for _ in 0..200 {
            scheduler
                .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
                .expect("the session goes on");
        }
        for (q, first) in [(reads, 50_000), (beside, 60_000)] {
            assert_eq!(
                h.asked[&q].ended,
                Some(EndWire::Done),
                "{times} times: request {q}"
            );
            assert_eq!(
                h.asked[&q].heard,
                story(&tokens(first, 9), 6),
                "{times} times: request {q}"
            );
        }
        assert_eq!(h.has_list, Some((reads, 0)), "it was refused so often");
    }
}

/// **No request waits for ever for its client**: one whose client never gives its list back is
/// ended after [`STANDS`] looks with nothing else to do, and not before. The next request is
/// served.
#[test]
fn a_client_that_never_gives_its_list_back_is_ended_in_the_end() {
    let mut h = Made::new(60);
    let mut scheduler = h.scheduler();
    let clients = Clients::default();
    let q = h.ask(tokens(50_000, 9), 6);
    h.full = Some(q);
    scheduler
        .schedule(&mut h, &clients, vec![root(q)], &[])
        .expect("the session goes on");
    let mut looks = 0;
    while h.asked[&q].ended.is_none() {
        let next = scheduler
            .schedule(&mut h, &clients, vec![], &[])
            .expect("the session goes on");
        looks += 1;
        assert!(looks <= STANDS + 100, "it stands");
        // The serving loop sleeps between two looks.
        assert!(looks < 10 || matches!(next, NextIteration::After(CLIENT_READ_SLEEP)));
    }
    assert!(
        looks >= STANDS - 10 && h.asked[&q].ended == Some(EndWire::Unserved),
        "{looks} looks, {:?}",
        h.asked[&q].ended
    );
    serve(&mut h, &mut scheduler, &[(0, tokens(1_000, 9), 3)]);
}

/// **A request that lacks a page is not ended because another one's client never reads.** The first
/// of two holds pages, and its client has no room for a token. The second is paused for want of
/// those pages. After [`STANDS`] looks the first is ended, and the second gets its whole answer.
#[test]
fn who_waits_for_the_pages_of_a_silent_client_is_served() {
    // Sixteen pages, as many as the largest request may need. The first one's prompt has seven, and
    // the second one needs twelve to its end.
    let mut h = Made::new(16);
    let mut scheduler = h.scheduler();
    let clients = Clients::default();
    let (silent, short) = (h.ask(tokens(50_000, 25), 6), h.ask(tokens(60_000, 9), 40));
    h.full = Some(silent);
    let mut new = vec![root(silent), root(short)];
    for _ in 0..200 {
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
    }
    let some = h.asked[&short].heard.len();
    assert!(
        (1..40).contains(&some) && h.asked[&short].ended.is_none(),
        "it began and lacks a page: {some} tokens"
    );
    assert!(h.asked[&silent].ended.is_none());
    let mut looks = 0;
    while h.asked[&silent].ended.is_none() || h.asked[&short].ended.is_none() {
        scheduler
            .schedule(&mut h, &clients, vec![], &[])
            .expect("the session goes on");
        looks += 1;
        assert!(looks <= STANDS + 500, "it stands");
    }
    assert_eq!(h.asked[&silent].ended, Some(EndWire::Unserved));
    assert_eq!(
        (h.asked[&short].ended, &h.asked[&short].heard),
        (Some(EndWire::Done), &story(&tokens(60_000, 9), 40))
    );
}

/// **A new prompt goes into the next batch though the cache has filled the pool**: it has its
/// first token after as many batches as on a fresh server, and no launch waits for room to be made,
/// since that was done before. Another request decodes all the while.
#[test]
fn a_newcomer_waits_no_longer_when_the_cache_has_filled_the_pool() {
    let waits = |chats: u32| {
        let mut h = Made::new(512);
        let mut scheduler = h.scheduler();
        for c in 1..=chats {
            serve(&mut h, &mut scheduler, &[(0, tokens(1_000 * c, 25), 2)]);
        }
        let full = h.free_of(0) < 20;
        let clients = Clients::default();
        let writes = h.ask(tokens(900_000, 9), 50);
        let mut new = vec![root(writes)];
        let mut most = 0;
        for c in 1..=4 {
            while h.asked[&writes].heard.len() < 10 * c as usize {
                scheduler
                    .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
                    .expect("the session goes on");
            }
            let q = h.ask(tokens(950_000 + 1_000 * c, 13), 2);
            new.push(root(q));
            let was = h.did.iter().filter(|d| **d == Did::Go).count();
            while h.asked[&q].heard.is_empty() {
                scheduler
                    .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
                    .expect("the session goes on");
            }
            most = most.max(h.did.iter().filter(|d| **d == Did::Go).count() - was);
        }
        (full, most, h.in_front)
    };
    let (fresh, filled) = (waits(0), waits(90));
    assert!(!fresh.0 && filled.0, "{fresh:?}, {filled:?}");
    assert_eq!(
        (fresh.1, 0),
        (filled.1, filled.2),
        "batches that a newcomer waits, and room made in front of a launch"
    );
}

/// **If no page can be evicted, the cache is not asked for room after every launch**: four requests
/// hold the whole pool to their end.
#[test]
fn a_pool_that_is_read_whole_is_not_asked_for_room_again_and_again() {
    let mut h = Made::new(64);
    let mut scheduler = h.scheduler();
    let asks: Vec<_> = (1..=4).map(|c| (0, tokens(1_000 * c, 37), 27)).collect();
    serve(&mut h, &mut scheduler, &asks);
    let rooms = h.did.iter().filter(|d| matches!(d, Did::Room(_))).count();
    assert_eq!(
        rooms, 1,
        "though pages of theirs go into the cache meanwhile"
    );
}

/// **Once pages were evicted all waiting requests are looked up anew**, also the last in line,
/// though not all are looked up to make the room.
#[test]
fn what_was_found_for_those_who_wait_holds_no_longer_once_pages_went() {
    let mut h = Made::new(160);
    let mut scheduler = h.scheduler();
    for c in 1..=25 {
        serve(&mut h, &mut scheduler, &[(0, tokens(1_000 * c, 25), 2)]);
    }
    let clients = Clients::default();
    let new = (1..=12)
        .map(|c| root(h.ask(tokens(100_000 + 1_000 * c, 13), 40)))
        .collect();
    scheduler
        .schedule(&mut h, &clients, new, &[])
        .expect("the session goes on");
    assert!(
        scheduler.waiting.len() > AHEAD && !scheduler.out.is_empty(),
        "{} wait",
        scheduler.waiting.len()
    );
    let seen = scheduler.marks.changes;
    let looked = |o: &mut Box<One>| o.looked_at = Some(seen);
    scheduler.waiting.iter_mut().for_each(looked);
    scheduler.marks.lacks_none();
    let pages = h.cache.len();
    // Another request takes all free pages but one.
    let taken: Vec<usize> = (0..h.pool[0].len())
        .filter(|p| h.pool[0][*p].readers == 0 && !h.pool[0][*p].cached)
        .skip(1)
        .collect();
    taken
        .iter()
        .for_each(|p| (0..STORES).for_each(|e| h.pool[e][*p].readers += 1));
    scheduler.makes_room(&mut h);
    assert!(h.cache.len() < pages, "no page went");
    assert!(scheduler.marks.changes > seen);
}

/// **If a batch can leave the state after a prompt's last whole page and go on, no prompt stops
/// there**: each takes one batch less, and every round of a chat continues after the last page of
/// the round before.
#[test]
fn no_prompt_stops_where_its_state_stays_on_the_way() {
    let rounds: Vec<_> = [17, 23, 29, 35, 41]
        .iter()
        .map(|n| tokens(1_000, *n))
        .collect();
    let of = |on_the_way: bool| {
        let mut h = Made {
            recurrent_states: true,
            on_the_way,
            ..Made::new(60)
        };
        let mut scheduler = h.scheduler();
        let who: Vec<u64> = rounds
            .iter()
            .map(|p| serve(&mut h, &mut scheduler, &[(0, p.clone(), 2)])[0])
            .collect();
        let went = h.did.iter().filter(|d| **d == Did::Go).count();
        (
            went,
            who.iter()
                .map(|q| began(&h, *q).unwrap_or(0))
                .collect::<Vec<_>>(),
        )
    };
    let ((cut, a), (whole, b)) = (of(false), of(true));
    assert_eq!((a, b), (vec![0, 16, 20, 28, 32], vec![0, 16, 20, 28, 32]));
    assert_eq!(
        (cut, whole),
        (15, 10),
        "batches: two tokens a round, and one more where the prompt stops"
    );
}

/// **A state left inside a batch that finds no place is counted too**, and its request gets its
/// tokens. Two requests come at once and leave theirs in one batch, with places for none, one or
/// both.
#[test]
fn a_state_on_the_way_without_a_place_is_counted() {
    for (most, short) in [(0, 2), (1, 1), (2, 0_u32)] {
        let mut h = Made {
            recurrent_states: true,
            on_the_way: true,
            most,
            ..Made::new(60)
        };
        let mut scheduler = h.scheduler();
        let _who = serve(
            &mut h,
            &mut scheduler,
            &[(0, tokens(1_000, 9), 2), (0, tokens(2_000, 9), 2)],
        );
        let line = crate::line(
            &Scheduler::<Made>::counts(&scheduler)
                .expect("a scheduler that counts")
                .list(),
            "a test",
        );
        assert!(
            line.contains(&format!(" states_not_kept={short} ")),
            "{most}: {line}"
        );
        assert_eq!(
            h.did.iter().filter(|d| matches!(d, Did::Hold(..))).count(),
            2 - short as usize,
            "{most}"
        );
    }
}

/// **A session that has fewer places for states than the start counts on is refused as it is
/// opened**, before the first request.
#[test]
fn a_session_with_fewer_places_than_the_start_says_does_not_open() {
    for (places, said, opens) in [
        (80, 80, true),
        (80, 79, true),
        (80, 0, true),
        (16, 80, false),
        (0, 1, false),
    ] {
        let mut h = Made {
            recurrent_states: true,
            on_the_way: true,
            most: places,
            ..Made::new(60)
        };
        let scheduler = h.scheduler().with_places(said);
        let why = scheduler.opened(&mut h).err();
        assert_eq!(why.is_none(), opens, "{places} of {said}: {why:?}");
        assert!(
            why.is_none_or(|w| w.contains(&format!("places for {places} kept states"))),
            "{places} of {said}"
        );
    }
}

/// The same with many requests over random prompts in a pool that is short: every client gets its
/// tokens, and no request keeps more than three states.
#[test]
fn states_on_the_way_change_no_token() {
    let mut r = 5_u64;
    let mut pick = |n: u64| {
        r = r
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (r >> 33) % n
    };
    for _ in 0..60 {
        let mut h = Made {
            recurrent_states: true,
            on_the_way: true,
            ..Made::new(40 + pick(60) as usize)
        };
        let mut scheduler = h.scheduler();
        let mut when = 0;
        let asks: Vec<_> = (0..14)
            .map(|_| {
                when += pick(9) as usize;
                let text = tokens(1_000 * (1 + pick(4) as u32), 1 + pick(50) as u32);
                let most = 64 - text.len() as u64;
                (when, text, 1 + pick(most.min(12)) as usize)
            })
            .collect();
        let who = serve(&mut h, &mut scheduler, &asks);
        for q in who {
            let kept = h
                .did
                .iter()
                .filter(|d| matches!(d, Did::Hold(x, _) if *x == q))
                .count();
            assert!(kept <= 3, "request {q}: {kept} states");
        }
    }
}

/// **A prompt that asks for one token is found again, also with speculative decoding.** There a
/// request has a place more for each draft token, but one token asked for is still one token. A
/// request with the same prompt continues after the last whole page.
#[test]
fn a_prompt_with_one_token_asked_for_is_found_again_with_speculative_decoding() {
    for passes in [0, 1] {
        for more in [1, 2] {
            let mut h = Made {
                recurrent_states: true,
                on_the_way: true,
                passes,
                sure: true,
                ..Made::new(60)
            };
            let mut scheduler = h.scheduler();
            let _who = serve(&mut h, &mut scheduler, &[(0, tokens(1_000, 9), more)]);
            let again = serve(&mut h, &mut scheduler, &[(0, tokens(1_000, 9), more)])[0];
            assert_eq!(
                began(&h, again),
                Some(8),
                "{passes} passes, {more} tokens asked for"
            );
        }
    }
}

/// **If a batch ends just at a prompt's last whole page, the state there is kept by a stop**,
/// since a batch leaves a state inside only where it goes past that page. For each length of a
/// prompt the state that the next round continues from is kept once.
#[test]
fn a_batch_that_ends_at_the_page_keeps_its_state_too() {
    for n in 5..=60_u32 {
        let end = (n - 1) / PAGE as u32 * PAGE as u32;
        let mut h = Made {
            recurrent_states: true,
            on_the_way: true,
            ..Made::new(60)
        };
        h.plans
            .iter_mut()
            .flatten()
            .for_each(|p| p.max_steps = p.max_steps.min(16));
        let mut scheduler = h.scheduler();
        let q = serve(&mut h, &mut scheduler, &[(0, tokens(1_000, n), 2)])[0];
        // One more for the second token of the answer.
        let went = h.did.iter().filter(|d| **d == Did::Go).count() as u32;
        assert!(
            went > n.div_ceil(16),
            "a prompt of {n} tokens went in by {} batches",
            went - 1
        );
        let kept: Vec<_> = h
            .did
            .iter()
            .filter_map(|d| {
                if let Did::Hold(x, at) = d {
                    Some((*x, *at))
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(kept, [(q, end as usize)], "a prompt of {n} tokens");
        let next = serve(&mut h, &mut scheduler, &[(0, tokens(1_000, n + 3), 2)])[0];
        assert_eq!(
            began(&h, next),
            Some(end),
            "a prompt of {n} tokens, the next round"
        );
    }
}

/// **A request for one token leaves the state of its prompt's last whole page too.** No batch
/// comes after its last one, with which its pages would go into the cache. So its prompt stops
/// there, and the next round continues from it. A request for two tokens needs no stop.
#[test]
fn who_asks_for_one_token_stops_at_the_page() {
    for n in 5..=60_u32 {
        let end = (n - 1) / PAGE as u32 * PAGE as u32;
        for asks in [1, 2] {
            let mut h = Made {
                recurrent_states: true,
                on_the_way: true,
                ..Made::new(60)
            };
            let mut scheduler = h.scheduler();
            let _first = serve(&mut h, &mut scheduler, &[(0, tokens(1_000, n), asks)]);
            let went = h.did.iter().filter(|d| **d == Did::Go).count();
            // A prompt of up to 32 tokens could go in as one piece here.
            assert!(
                n > 32 || went == 2,
                "a prompt of {n} tokens, {asks} asked: {went} batches"
            );
            // The next round brings one new token, or three.
            for more in [1, 3] {
                let next = serve(
                    &mut h,
                    &mut scheduler,
                    &[(0, tokens(1_000, n + more), asks)],
                )[0];
                let from = began(&h, next);
                assert!(
                    from >= Some(end),
                    "a prompt of {n} tokens, {asks} asked, and one with {more} more: from {from:?}"
                );
            }
        }
    }
}

#[path = "deep_tests.rs"]
mod deep;
#[path = "ahead_tests.rs"]
mod ahead;
#[path = "host_offload_tests.rs"]
mod host_offload;
#[path = "way_tests.rs"]
mod way;
#[path = "admission_order_tests.rs"]
mod admission_order;
#[path = "first_in_line_tests.rs"]
mod first_in_line;
#[path = "cut_tests.rs"]
mod cut;
#[path = "greedy_tests.rs"]
mod greedy;
