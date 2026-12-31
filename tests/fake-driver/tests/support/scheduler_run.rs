//! **The server's batch scheduler over the whole session, on fake GPUs** ([`Serves`]): scripts of
//! requests that come, read and leave, one script after the other as a server goes on for days. A
//! test names `served_session`, `random_runs` and `two_gpus` at its root.
#![allow(dead_code, reason = "each test uses part of it")]
use crate::random_runs::{hears, Asked, Faults, Heard};
use crate::served_session::{self, request, sizes, Settings, Spied, PAGE};
use crate::two_gpus::story::{self, end_in_a_fault, spoil, Spoil};
use crate::two_gpus::{small_and_config, small_and_config_in_every_class, Small, LAYERS, PAGES};
use coral_server_scheduling_policy::{Knobs, Window};
use coral_fake_driver::all_without_loader_variables;
use coral_ffi_fakes::gpu_time::{self, Blocks, Takes};
use coral_plan_schema::open::OpenConfig;
use coral_server_worker::{
    Executor, Clients, Scheduler, BatchExecutor, BatchScheduler, SchedulerCounts,
};
use coral_server_startup::states_kept;
use coral_runtime_requests::{EndWire, ReqIdWire, ServerEndReason, StoreIdWire, StreamItemWire};
use std::sync::{LazyLock, Mutex, PoisonError};
use std::time::Duration;

/// The small model and what opens it, made once: its weights are hashed.
pub static ONE: LazyLock<(Small, OpenConfig)> = LazyLock::new(|| {
    let (small, c) = small_and_config(1, LAYERS).unwrap_or_else(|e| panic!("{e}"));
    (small, c)
});

/// The same with every step size that a target of this model has: a record of running requests and
/// prompt tokens can be made larger or smaller.
pub static EVERY_SIZE: LazyLock<(Small, OpenConfig)> =
    LazyLock::new(|| small_and_config_in_every_class(1, LAYERS).unwrap_or_else(|e| panic!("{e}")));

/// The fakes are the process's, so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

/// Runs `body` with the process's fakes to itself, and without the loader's variables.
pub fn alone(name: &str, body: impl FnOnce()) {
    if all_without_loader_variables(name).unwrap_or_else(|e| panic!("{e}")) {
        let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        // A control that ended before it took its fault out would leave it to the next test.
        let _left = spoil(Spoil::Nothing);
        body();
    }
}

/// The request slots of the server's loop. The table of the small model has as many rows.
pub const REQUEST_SLOTS: u16 = 32;

/// The scheduler with the knobs of a server.
pub fn scheduler_of<S: BatchExecutor>(small: &Small, s: &S) -> BatchScheduler<S> {
    scheduler_with(small, s, |k| k)
}

/// The same with other knobs.
pub fn scheduler_with<S: BatchExecutor>(
    small: &Small,
    s: &S,
    other: impl FnOnce(Knobs) -> Knobs,
) -> BatchScheduler<S> {
    let sizes = sizes(small);
    let places = u32::try_from(s.model_info().expect("a session").max_request_tokens)
        .expect("the most rows");
    let chunk = u32::try_from(
        sizes
            .iter()
            .flatten()
            .map(|s| s.max_steps)
            .max()
            .expect("a plan"),
    )
    .expect("steps");
    let pages = u32::try_from(PAGES).expect("a pool");
    let stores = s.shape().expect("a session").stores;
    let knobs = Knobs {
        chunk,
        page: PAGE,
        grain: PAGE,
        steps_per_batch: 1,
        pages_at_once: 8,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places,
        pages,
        window: Window::of(&stores, PAGE).expect("pages of one size"),
    };
    BatchScheduler::new(sizes, other(knobs), REQUEST_SLOTS).expect("the plans take input")
}

/// [`Asked::every`] of a client that never reads: nobody waits for its end.
pub const NEVER: usize = usize::MAX;

/// Lets the clients of the script come, read and leave, as the server's loop has it, and gives what
/// each heard. `waiting`: they ask after the turn's look at who came, so the turn that waits for
/// its record finds that somebody waits, and the next one lets them in.
fn drive<S: BatchExecutor>(
    s: &mut S,
    loop_: &mut BatchScheduler<S>,
    asked: &[Asked],
    waiting: bool,
) -> Vec<Heard> {
    let clients = Clients::default();
    let mut heard: Vec<Heard> = asked.iter().map(|_| (vec![], None)).collect();
    let mut streams: Vec<_> = asked.iter().map(|_| None).collect();
    let mut served: Vec<ReqIdWire> = vec![];
    let mut answers = vec![];
    for turn in 0..2_000 {
        // As the server's loop has it: who left goes first, then who asks is let in.
        let (on, gone): (Vec<_>, Vec<_>) = served.drain(..).partition(|q| s.is_live(*q));
        for q in &gone {
            let _nobody_sleeps = s.end_request(*q, ServerEndReason::Cancelled);
        }
        served = on;
        let queue = s.intake().expect("a queue");
        let ask = |i: usize| {
            let a = &asked[i];
            (
                i,
                coral_server_worker::RequestQueue::ask(&queue, request(&a.prompt, a.most, a.stop)),
            )
        };
        let now = || (0..asked.len()).filter(|i| asked[*i].at == turn).map(ask);
        if !waiting {
            answers.extend(now());
        }
        let new = s.admit_waiting().roots();
        assert_eq!(new.len(), answers.len(), "all are let in");
        let let_in = std::mem::take(&mut answers);
        if waiting {
            answers.extend(now());
        }
        served.extend(
            new.iter()
                .map(|root| s.request_of(*root).expect("a request")),
        );
        let _next = loop_
            .schedule(s, &clients, new, &gone)
            .expect("the session goes on");
        for (i, mut a) in let_in {
            streams[i] = Some(
                coral_server_worker::PendingAdmission::take(&mut a)
                    .expect("an answer")
                    .expect("it is let in"),
            );
        }
        for ((a, h), stream) in asked.iter().zip(&mut heard).zip(&mut streams) {
            if (turn + 1).is_multiple_of(a.every) {
                while let Some(x) = stream
                    .as_mut()
                    .and_then(coral_server_worker::ItemStream::try_next)
                {
                    match x {
                        StreamItemWire::Chunk(x) => {
                            let tokens =
                                coral_runtime_requests::tensor::words(&x.data).expect("tokens");
                            h.0.extend(tokens.map(|w| i64::try_from(w).expect("a token")));
                        }
                        StreamItemWire::End(e) => h.1 = Some(e),
                    }
                }
            }
            if a.leaves.is_some_and(|n| h.0.len() >= n) && h.1.is_none() {
                *stream = None;
            }
        }
        let over = |((a, h), s): ((&Asked, &Heard), &Option<_>)| {
            h.1.is_some()
                || a.at + usize::from(waiting) <= turn && (s.is_none() || a.every == NEVER)
        };
        if asked.iter().zip(&heard).zip(&streams).all(over) {
            break;
        }
    }
    let waits: Vec<usize> = (0..asked.len())
        .filter(|i| heard[*i].1.is_none() && streams[*i].is_some() && asked[*i].every != NEVER)
        .collect();
    assert!(waits.is_empty(), "still waiting after all turns: {waits:?}");
    // Who is still there leaves, whatever is on its way. The server's loop takes one turn for that
    // and then sleeps, since nobody is there: no other turn gives anything back.
    let gone = std::mem::take(&mut served);
    if !gone.is_empty() {
        for q in &gone {
            let _nobody_sleeps = s.end_request(*q, ServerEndReason::Cancelled);
        }
        let _next = loop_
            .schedule(s, &clients, vec![], &gone)
            .expect("the session goes on");
    }
    heard
}

/// Whose the pages are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pages {
    /// The request slots', which get them back by themselves.
    OwnedByRequests,
    /// The same, and the prefix cache keeps the full ones for whoever comes with the same tokens.
    Cached,
}
/// A session with the scheduler over it, which serves one script after the other, as a server goes
/// on for days.
pub struct Serves {
    pub s: Spied,
    pub scheduler: BatchScheduler<Spied>,
    pages: Pages,
    /// The requests that came so far: the number of the next one.
    came: u64,
}

impl Serves {
    pub fn open(on: &'static (Small, OpenConfig), pages: Pages) -> Self {
        Self::open_with(on, pages, |k| k)
    }

    /// The same, whose scheduler has other knobs.
    pub fn open_with(
        on: &'static (Small, OpenConfig),
        pages: Pages,
        other: impl FnOnce(Knobs) -> Knobs,
    ) -> Self {
        Self::open_unread(on, pages, other, 4)
    }

    /// The same, where a client may leave so many tokens `unread`.
    pub fn open_unread(
        on: &'static (Small, OpenConfig),
        pages: Pages,
        other: impl FnOnce(Knobs) -> Knobs,
        unread: u64,
    ) -> Self {
        Self::open_at(on, pages, (1, 0, unread), other)
    }

    /// The same with `depth` records on their way at the most. With a `depth` over one, `on` is a
    /// model whose plans take a token on the GPU, and the test gives the fake its kernel for that
    /// (`two_gpus::feed`). `spare`: so many request slots more than a record has rows.
    pub fn open_deep(
        on: &'static (Small, OpenConfig),
        pages: Pages,
        depth: usize,
        spare: u16,
    ) -> Self {
        Self::open_at(on, pages, (depth, spare, 4), |k| Knobs {
            depth,
            token_from_gpu: depth > 1,
            ..k
        })
    }

    /// The same: so many records on their way, request slots beside a record's rows, and tokens
    /// that a client may leave unread.
    pub fn open_at(
        on: &'static (Small, OpenConfig),
        pages: Pages,
        (depth, spare, unread): (usize, u16, u64),
        other: impl FnOnce(Knobs) -> Knobs,
    ) -> Self {
        let how = Settings {
            queue: unread,
            live: 64,
            request_slots: (REQUEST_SLOTS + spare).into(),
        };
        let s = served_session::open_at(&on.0, on.1.clone(), &how, depth as u64);
        story::install();
        let scheduler =
            scheduler_with::<Spied>(&on.0, &s, other).with_request_slots(REQUEST_SLOTS + spare);
        let scheduler = if pages == Pages::Cached {
            scheduler.with_prefix_cache(false, states_kept(0, false))
        } else {
            scheduler
        };
        Self {
            s,
            scheduler,
            pages,
            came: 0,
        }
    }

    /// Runs the script and gives what each client heard. Nobody has a page any more then. `slow`: a
    /// record is still at work when the host looks for the first time.
    pub fn hears(&mut self, asked: &[Asked], faults: &Faults, slow: bool) -> Vec<Heard> {
        self.hears_who(asked, faults, slow, false)
    }

    /// The same with clients who ask while the scheduler waits for its record.
    pub fn hears_who_wait(&mut self, asked: &[Asked], faults: &Faults) -> Vec<Heard> {
        self.hears_who(asked, faults, false, true)
    }

    fn hears_who(
        &mut self,
        asked: &[Asked],
        faults: &Faults,
        slow: bool,
        waiting: bool,
    ) -> Vec<Heard> {
        let us = Duration::from_micros;
        let takes = Takes {
            graph: us(5),
            call: us(0),
            blocks: Blocks::Never,
            copy: us(1),
        };
        gpu_time::set(slow.then_some(takes));
        end_in_a_fault(faults.clone());
        // Requests get their numbers in the order in which they come.
        let mut order: Vec<usize> = (0..asked.len()).collect();
        order.sort_by_key(|i| asked[*i].at);
        (self.came..)
            .zip(order)
            .for_each(|(q, i)| self.s.pages.expects(q, &asked[i].prompt));
        let heard = drive(&mut self.s, &mut self.scheduler, asked, waiting);
        self.came += asked.len() as u64;
        match self.pages {
            // What is not free is the cache's. That nothing more is lost the next scripts say,
            // which the pool is just enough for.
            Pages::Cached => {}
            Pages::OwnedByRequests => {
                let free = BatchExecutor::free_page_count(&self.s, StoreIdWire(0));
                assert_eq!(
                    free,
                    Some(usize::try_from(PAGES).expect("a pool")),
                    "pages that nobody can have"
                );
            }
        }
        gpu_time::set(None);
        heard
    }

    /// The same where nobody may be ended for want of anything, and no record of this session was
    /// refused so far.
    pub fn all_served(&mut self, asked: &[Asked], faults: &Faults, slow: bool) -> Vec<Heard> {
        let heard = self.hears(asked, faults, slow);
        assert!(
            heard.iter().all(|h| h.1 != Some(EndWire::Unserved)),
            "one was ended for want of something: {heard:?}"
        );
        // A record sent once more hides a refusal behind right tokens.
        let told = self.told();
        assert!(
            told.contains(" records_refused=0 "),
            "a batch was refused: {told}"
        );
        // A record that was ready may have a row of a request whose token just turned out to be a
        // fault, so its request slot has no token for the step. The record is put off and picked
        // anew, once for each fault at the most.
        let anew = told
            .split_once(" records_put_off[RowNotReady]=")
            .map(|(_, n)| {
                n.split(' ')
                    .next()
                    .unwrap_or(n)
                    .parse::<usize>()
                    .expect("a number of batches")
            });
        let faults = self.s.pages.saw.faults;
        assert!(
            anew.unwrap_or(0) <= faults,
            "records were picked anew, and {faults} tokens were faults: {told}"
        );
        assert!(
            self.s.pages.wrong.is_empty(),
            "pages with another text: {:#?}",
            self.s.pages.wrong
        );
        heard
    }

    /// The same while the session refuses as `how` says, which is told the number of the first
    /// request.
    pub fn refused(&mut self, asked: &[Asked], how: impl Fn(&mut Spied, u64)) -> Vec<Heard> {
        how(&mut self.s, self.came);
        let heard = self.hears(asked, &Faults::new(), false);
        assert!(self.s.refuses.is_none(), "nothing was refused");
        (self.s.refuses_each, self.s.full, self.s.refuses_after) = (None, None, 0);
        heard
    }

    /// The counters, as the server's closing line says them.
    pub fn told(&self) -> String {
        let counts = Scheduler::<Spied>::counts(&self.scheduler).expect("a scheduler that counts");
        coral_server_worker::line(&counts.list(), "a test")
    }

    pub fn close(mut self) -> SchedulerCounts {
        let _wake = self.s.shutdown(ServerEndReason::Stopped);
        self.s.close().expect("the close");
        self.scheduler.went()
    }
}

/// Five requests with prompts of their own, for thirty tokens each.
pub fn five() -> Vec<Asked> {
    let prompt = |c: u32| (0..5 + 20 * c).map(|i| 300 * (c + 1) + i).collect();
    (0..5)
        .map(|c| Asked {
            at: 0,
            prompt: prompt(c),
            most: 30,
            stop: None,
            leaves: None,
            every: 1,
        })
        .collect()
}

/// Those of `these` heard all the tokens that follow from their prompts.
pub fn hear_all(
    asked: &[Asked],
    heard: &[Heard],
    these: impl IntoIterator<Item = usize>,
    when: &str,
) {
    for i in these {
        let (tokens, end) = hears(&asked[i], &Faults::new());
        assert_eq!(
            (&heard[i].0, heard[i].1),
            (&tokens, Some(end)),
            "{when}: request {i}"
        );
    }
}
