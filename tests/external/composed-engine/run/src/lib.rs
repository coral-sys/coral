//! **The composed engine at work**: `external_composed_engine::start` opens it for a tiny model on
//! Coral's simulated CPU device, and requests run through it from the prompt to the last token. The
//! scheduler is this engine's own ([`scheduler::ByLength`]) or, for a comparison, Coral's
//! `BatchScheduler`. **A test run**: the kernels run on the CPU, and what they are declared to be
//! is made up.
//!
//! The loop here is the test's, one thread and no clock, so that what comes in and what runs has
//! one order. A server has Coral's `ServedEngine` in its place.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test's own library fails the test loudly"
)]
pub mod card;
pub mod config;
pub mod deadline;
pub mod paged;
pub mod scheduler;
pub mod tiny;

use card::{Host, OneCpu};
use config::Opens;
use coral_server_scheduling_policy::Knobs;
use coral_runtime_execution::session::control::PageReusePolicy;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_format_tensor::safetensors::Safetensors;
use coral_kernel_host::fill::FillKernel;
use coral_kernel_host::kernel::HostSliceKernel;
use coral_plan_ir::plugin::decode::DecodeAt;
use coral_plan_ir::plugin::Library;
use coral_server_worker::wire::tensor::{of_u32s, words};
use coral_server_worker::wire::{
    EndWire, NamedTensorWire, PlanLimits, ReqIdWire, RequestWire, ServerEndReason, StatesKept,
    StreamItemWire,
};
use coral_server_worker::{BatchScheduler, BatchExecutor, Clients, Scheduler};
use coral_runtime_serving::RequestStream;
use coral_runtime_plugin::plugin::backend::HostKernelIn;
use coral_runtime_plugin::plugin::StepRule;
use coral_test_plans::made_up;
use external_composed_engine::claims::{answer_alone, ask, vouch};
use external_composed_engine::parts::{Engine, Rule};
use external_composed_engine::{start, NoPrefixes, Refused, Running};
use scheduler::ByLength;
use std::sync::atomic::Ordering;
use tiny::{Case, Tiny};

/// This engine's library, with the declarations that a test makes up.
pub type Parts = Engine<made_up::Kernels>;
/// The session that runs, with the prefix cache `P`.
pub type Session<L, R, P = NoPrefixes> = Running<L, R, Safetensors, OneCpu, Host, P>;

/// Who says what runs next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// This engine's own scheduler: the shortest request that waits.
    Shortest,
    /// Coral's `BatchScheduler`: the request that came first.
    Arrival,
}

/// **This engine's scheduler, named here alone.** [`run`] goes by it.
pub const CHOSEN: Order = Order::Shortest;

/// Opens an engine with library `L`, rule `R` and the prefix cache `P`, made from `cache`, on what
/// `opens` holds.
///
/// # Errors
/// What Coral's start refuses.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is built once, when the engine starts, and ends it"
)]
pub fn open<L: SessionLibrary, R: StepRule<L::Ops>, P: PageReusePolicy, I, J: 'static>(
    opens: Opens,
    cache: Option<P::Config>,
) -> Result<Session<L, R, P>, Refused>
where
    <L as Library>::Decodes: DecodeAt<L::Ops, R, I>,
    Host: HostKernelIn<coral_simulated_backend::backend::CpuBackend, L::Ops, L::Codecs, J>,
{
    let kernel = Host {
        first: HostSliceKernel,
        second: FillKernel,
    };
    start::<L, R, Safetensors, OneCpu, Host, P, I, J>(
        opens.open,
        OneCpu,
        kernel,
        opens.session,
        cache,
    )
}

/// What became of a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Received {
    /// Its tokens.
    pub tokens: Vec<u32>,
    /// It ended as its rule says, and not by a fault or a stop.
    pub done: bool,
}

impl Received {
    fn of(tokens: Vec<u32>, end: Option<EndWire>) -> Self {
        Received {
            tokens,
            done: end == Some(EndWire::Done),
        }
    }

    /// What a client is given that has the reference's tokens and a right end.
    pub fn right(c: &Case) -> Self {
        Received {
            tokens: c.tokens.clone(),
            done: true,
        }
    }
}

/// What became of the requests of one run.
pub struct Ran {
    /// Of each request what its client was given, in the order in which they were asked.
    pub received: Vec<Received>,
    /// The places of the requests in that order, in the order in which they ended.
    pub ended: Vec<usize>,
    /// The records that went, by the scheduler's count.
    pub records: u64,
    /// The tokens of prompts that the prefix cache had, so that nobody ran them, by the same count.
    pub cached: u64,
}

struct Client {
    stream: RequestStream,
    tokens: Vec<u32>,
    end: Option<EndWire>,
}

impl Client {
    fn read(&mut self) {
        while let Some(item) = self.stream.try_next() {
            take_in(&item, &mut self.tokens, &mut self.end);
        }
    }
}

fn take_in(item: &StreamItemWire, all: &mut Vec<u32>, end: &mut Option<EndWire>) {
    match item {
        StreamItemWire::Chunk(x) => {
            all.extend(
                words(&x.data)
                    .expect("words")
                    .map(|w| u32::try_from(w).expect("a word")),
            );
        }
        StreamItemWire::End(e) => *end = Some(*e),
    }
}

/// The store of pages of a model that keeps some.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pages {
    /// The rows of a page.
    pub(crate) rows: u32,
    /// The pages.
    pub(crate) all: u32,
    /// Whether Coral's scheduler is told to look for equal beginnings. It has to be told, and
    /// refuses to begin where the session has no cache for them; this engine's own asks whatever
    /// session it has.
    pub(crate) shares: bool,
}

/// The scheduler that `order` says, over `session`.
fn scheduler<S: BatchExecutor + 'static>(
    order: Order,
    session: &mut S,
    plans: Vec<Option<PlanLimits>>,
    slots: u16,
    pages: Option<Pages>,
) -> Result<Box<dyn Scheduler<S>>, String> {
    if order == Order::Shortest {
        return Ok(Box::new(ByLength::new(session, plans, slots)?));
    }
    let places = u32::try_from(session.model_info().ok_or("no session")?.max_request_tokens)
        .map_err(|e| e.to_string())?;
    // Without a store of pages the scheduler still counts pages: it gets so many that they never
    // run out.
    let pages = pages.unwrap_or(Pages {
        rows: 4,
        all: u32::from(slots) * places.div_ceil(4),
        shares: false,
    });
    // One token of a prompt a record, one record at a time, as this engine's own does.
    let knobs = Knobs {
        chunk: 1,
        page: pages.rows,
        grain: 1,
        steps_per_batch: 1,
        pages_at_once: 8,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places,
        pages: pages.all,
        window: None,
    };
    let mut corals = BatchScheduler::new(plans, knobs, slots)?;
    if pages.shares {
        corals = corals.with_prefix_cache(
            false,
            StatesKept {
                tokens_between_states: 0,
                lookback: 0,
                max_pages_searched: 0,
                prompt_ends_offloaded: false,
            },
        );
    }
    Ok(Box::new(corals.opened(session)?))
}

/// Requests that ask together.
pub struct Wave {
    /// Before which iteration of the scheduler, from 0 on.
    pub before: usize,
    /// The prompts, each with as many tokens as it asks for.
    pub cases: Vec<Case>,
}

fn named(name: &str, w: &[u32]) -> NamedTensorWire {
    NamedTensorWire {
        name: name.into(),
        data: of_u32s(w),
    }
}

/// The request for `c`. It takes the likeliest token each time, as the reference does.
pub fn request(c: &Case) -> RequestWire {
    let params = vec![
        named("max_new", &[c.tokens.len() as u32]),
        named("sampling", &[0, 0, 1f32.to_bits(), 0]),
    ];
    RequestWire {
        inputs: vec![named("prompt", &c.prompt)],
        params,
        rule: 0,
        label: 0,
    }
}

/// **Runs `waves` on the engine**, with `slots` request slots, under its own scheduler
/// ([`CHOSEN`]). At the end the engine vouches for what each client read, and closes.
///
/// # Panics
/// Where the engine does not start, a request is refused, or one has no end.
pub fn run(tiny: &Tiny, waves: &[Wave], slots: u16) -> Ran {
    run_under(CHOSEN, tiny, waves, slots)
}

/// The same under the scheduler that `order` says, to compare.
///
/// # Panics
/// As [`run`].
pub fn run_under(order: Order, tiny: &Tiny, waves: &[Wave], slots: u16) -> Ran {
    let opens = config::opens(tiny, slots);
    let plans = opens.plans.clone();
    let session = open::<Parts, Rule, NoPrefixes, _, _>(opens, Some(()));
    let session = session.unwrap_or_else(|e| panic!("no start: {:?}", e.why));
    drive(session, order, plans, slots, None, waves)
}

/// Runs `waves` on `session` under the scheduler that `order` says, to the last token of all.
pub(crate) fn drive<L, R, P>(
    mut session: Session<L, R, P>,
    order: Order,
    plans: Vec<Option<PlanLimits>>,
    slots: u16,
    pages: Option<Pages>,
    waves: &[Wave],
) -> Ran
where
    L: SessionLibrary + 'static,
    R: StepRule<L::Ops> + 'static,
    P: PageReusePolicy + 'static,
{
    let scheduler = scheduler(order, &mut session, plans, slots, pages);
    let mut scheduler = scheduler.unwrap_or_else(|e| panic!("the scheduler: {e}"));
    let nobody_sleeps = Clients::default();
    let all: usize = waves.iter().map(|w| w.cases.len()).sum();
    let (mut clients, mut live, mut ended): (Vec<Client>, Vec<ReqIdWire>, Vec<usize>) =
        (vec![], vec![], vec![]);
    for iteration in 0..2_000 {
        let mut new = vec![];
        for c in waves
            .iter()
            .filter(|w| w.before == iteration)
            .flat_map(|w| &w.cases)
        {
            let (answer, let_in) = ask(&mut session, request(c));
            let stream = answer
                .expect("there is room")
                .unwrap_or_else(|e| panic!("a request is refused: {e:?}"));
            clients.push(Client {
                stream,
                tokens: vec![],
                end: None,
            });
            new.extend(let_in.roots());
        }
        let (on, gone): (Vec<_>, Vec<_>) = live.into_iter().partition(|q| session.is_live(*q));
        live = on;
        live.extend(
            new.iter()
                .map(|root| session.request_of(*root).expect("a request")),
        );
        scheduler
            .schedule(&mut session, &nobody_sleeps, new, &gone)
            .unwrap_or_else(|e| panic!("an iteration: {e}"));
        for (at, c) in clients
            .iter_mut()
            .enumerate()
            .filter(|(_, c)| c.end.is_none())
        {
            c.read();
            if c.end.is_some() {
                ended.push(at);
            }
        }
        if ended.len() == all {
            break;
        }
    }
    assert_eq!(ended.len(), all, "some request has no end");
    for c in &clients {
        assert!(
            vouch(&session, &c.stream).is_some(),
            "the engine's state is there"
        );
    }
    let counts = scheduler.counts().expect("both schedulers count");
    let [records, cached] =
        [&counts.sent, &counts.cached_prompt_tokens].map(|n| n.load(Ordering::Relaxed));
    close(session);
    let received = clients
        .into_iter()
        .map(|c| Received::of(c.tokens, c.end))
        .collect();
    Ran {
        received,
        ended,
        records,
        cached,
    }
}

/// Each of `cases` alone, one after another, by `answer_alone`: the loop that Verus has checked
/// from the question to the last token, with no scheduler.
///
/// # Panics
/// Where the engine does not start, or a request has no answer.
pub fn run_alone(tiny: &Tiny, cases: &[Case]) -> Vec<Received> {
    let opens = config::opens(tiny, 1);
    let plan = opens
        .plans
        .iter()
        .position(Option::is_some)
        .expect("a plan that serves") as u32;
    let session = open::<Parts, Rule, NoPrefixes, _, _>(opens, Some(()));
    let mut session = session.unwrap_or_else(|e| panic!("no start: {:?}", e.why));
    let mut active = session
        .new_active_requests(1, 1, 1, scheduler::CELLS)
        .expect("a request slot");
    let mut received = vec![];
    for c in cases {
        let records = c.prompt.len() + c.tokens.len();
        let answer = answer_alone(&mut session, &mut active, request(c), plan, records);
        let (_stream, items) = answer.expect("an answer that the engine vouches for");
        let (mut tokens, mut end) = (vec![], None);
        items
            .iter()
            .for_each(|item| take_in(item, &mut tokens, &mut end));
        received.push(Received::of(tokens, end));
    }
    close(session);
    received
}

fn close<L: SessionLibrary, R: StepRule<L::Ops>, P: PageReusePolicy>(
    mut session: Session<L, R, P>,
) {
    session.shutdown(ServerEndReason::Stopped);
    assert!(session.close().is_ok(), "the close");
}
