//! **A step that hangs while the server serves, on two fake GPUs** (compiled only with
//! `--cfg coral_fake_driver`): the server's loop and scheduler over the whole session, as
//! `coral serve` puts them together, and three clients. From one record on, GPU 0 does nothing
//! more, so no GPU's all-reduce ends, as when a GPU is lost. The server is told to stop. What has
//! to be so then:
//!
//! 1. Every client hears its end, one that asks only now too, within [`LIMIT`].
//! 2. No client hears a token of the hung record. The fake sampler has written them all by then:
//!    they are the wrong tokens that a real collective leaves when it is aborted, and its event
//!    says success then.
//! 3. A GPU's memory is freed once its work is over, or never.
//! 4. The loop's thread ends within [`LIMIT`], so that the process can.
//! 5. The reason that the server keeps says what the wait failed with, whose word that is and on
//!    which GPU.
//!
//! What it does not show: how a vendor's library behaves. The fake does what was measured on real
//! GPUs, and only that.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

extern crate coral_kernel_host as real_host;

use coral_fake_driver::without_loader_variables;
use coral_ffi_fakes::rccl::hang::{gone_at_work, hang_next, hung, is_waited_for, set_aborts, Aborts};
use coral_ffi_fakes::rccl::{set_grace, set_grace_once};
use coral_frontend_traits::{EngineClient, OutputStream};
use coral_plan_schema::open::OpenConfig;
use coral_server_worker::{standard_engine, ServedEngine};
use coral_runtime_requests::{EndWire, StreamItemWire, SubmitErrorWire};
use scheduler_run::{scheduler_of, REQUEST_SLOTS};
use served_session::{open, request, RequestSender, Settings, Spied};
use std::sync::{mpsc, Arc, LazyLock, Mutex, PoisonError};
use std::time::{Duration, Instant};
use two_gpus::{pick, small_and_config, Small, LAYERS};

#[path = "support/fill.rs"]
mod fill;
#[path = "support/random_runs.rs"]
mod random_runs;
#[path = "support/scheduler_run.rs"]
mod scheduler_run;
#[path = "support/served_session.rs"]
mod served_session;
#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

/// The limit of a wait for a step in these tests. The one that ships is 60 s; no test here waits
/// for it.
const STEP: u32 = 2;
/// The longest that a hung step may keep the server: [`STEP`], a drain after an abort (10 s), and
/// room.
const LIMIT: Duration = Duration::from_secs(20);
/// A wait for a half that never comes does not end by itself, as on a GPU.
const NEVER: Duration = Duration::from_secs(3600);
/// NCCL's way to abort.
const LATE: Aborts = Aborts::Nccl(Duration::from_millis(100));
/// How long the vendor's wait lasts where it gives up by itself.
const GIVES_UP: Duration = Duration::from_secs(1);
/// NCCL's way, and slower than [`GIVES_UP`]: the close waits for the GPUs longer than the wait
/// lasted that ended the session.
const LATER: Aborts = Aborts::Nccl(Duration::from_millis(1500));
/// The requests at once.
const CLIENTS: u32 = 3;
/// The tokens that a client may leave unread.
const UNREAD: u64 = 4;

/// The small model and what opens it, made once: its weights are hashed.
static TWO: LazyLock<(Small, OpenConfig)> = LazyLock::new(|| {
    let (small, c) = small_and_config(2, LAYERS).unwrap_or_else(|e| panic!("{e}"));
    (
        small,
        OpenConfig {
            step_limit_secs: STEP,
            ..c
        },
    )
});

/// A session that hangs for good is not over when its test fails, and the fakes are the process's.
/// So each test has a process of its own; where nobody set the loader's variables they take turns
/// in one.
static TURN: Mutex<()> = Mutex::new(());

fn alone(name: &str, body: impl FnOnce()) {
    if without_loader_variables(name).unwrap_or_else(|e| panic!("{e}")) {
        let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        set_grace(NEVER);
        body();
    }
}

/// What one client heard.
#[derive(Debug, Default)]
struct Heard {
    tokens: Vec<i64>,
    end: Option<EndWire>,
}

fn serve() -> ServedEngine<RequestSender> {
    let s = open(
        &TWO.0,
        TWO.1.clone(),
        &Settings {
            queue: UNREAD,
            live: 16,
            request_slots: REQUEST_SLOTS.into(),
        },
    );
    let scheduler = scheduler_of::<Spied>(&TWO.0, &s);
    ServedEngine::start(8, |handle| standard_engine(s, scheduler, handle))
        .unwrap_or_else(|why| panic!("it does not serve: {why}"))
}

/// A client's stream, with what it heard so far.
type Client<S> = (S, Heard);

/// The requests, each of a few steps' input and `most` tokens. Nobody reads yet, so each gets
/// [`UNREAD`] tokens at the most and the loop then waits, however late this thread is: the fake
/// sampler has tokens for [`pick::STEPS`] steps alone, and refuses the next one.
fn ask(engine: &ServedEngine<RequestSender>, most: u32) -> Vec<Client<impl OutputStream>> {
    let ask = |i| {
        engine
            .submit(request(&[7 + i, 8, 9], most, None))
            .expect("it is let in")
    };
    (0..CLIENTS).map(|i| (ask(i), Heard::default())).collect()
}

/// Reads what lies in every stream.
fn read(clients: &mut [Client<impl OutputStream>]) {
    for (s, h) in clients {
        while let Some(x) = s.try_next() {
            match x {
                StreamItemWire::Chunk(x) => {
                    let tokens = coral_runtime_requests::tensor::words(&x.data).expect("tokens");
                    h.tokens
                        .extend(tokens.map(|w| i64::try_from(w).expect("a token")));
                }
                StreamItemWire::End(e) => h.end = Some(e),
            }
        }
    }
}

/// Reads every stream until all have ended, for at most [`LIMIT`].
fn hear(mut clients: Vec<Client<impl OutputStream>>) -> Vec<Heard> {
    let since = Instant::now();
    while clients.iter().any(|(_, h)| h.end.is_none()) && since.elapsed() < LIMIT {
        read(&mut clients);
        std::thread::sleep(Duration::from_millis(1));
    }
    clients.into_iter().map(|(_, h)| h).collect()
}

/// The steps whose tokens the clients heard. Each token is one of rank 0's sampler.
fn steps(heard: &[Heard]) -> Vec<u64> {
    let step = |w: &i64| match pick::whose(*w) {
        Some((0, step, _)) => step,
        other => panic!("the token {w} is of {other:?}"),
    };
    heard.iter().flat_map(|h| &h.tokens).map(step).collect()
}

/// Stops the server on a thread of its own, as the process does at its end. It says when the loop's
/// thread is over.
fn stop(engine: Arc<ServedEngine<RequestSender>>) -> mpsc::Receiver<Instant> {
    let (over, when) = mpsc::channel();
    std::thread::spawn(move || {
        engine.shutdown();
        // Whoever still asks holds it too, and the last one waits for the thread.
        while Arc::strong_count(&engine) > 1 {
            std::thread::sleep(Duration::from_millis(1));
        }
        drop(engine);
        over.send(Instant::now())
    });
    when
}

/// The watch threads of this process.
fn watches() -> usize {
    let tasks = std::fs::read_dir("/proc/self/task").expect("this process's threads");
    tasks
        .filter(|t| {
            t.as_ref().is_ok_and(|t| {
                std::fs::read(t.path().join("comm")).is_ok_and(|n| n == b"step-watch\n")
            })
        })
        .count()
}

/// The same run without a hang, so that what is asked of the other is no more than a right server
/// does.
#[test]
fn without_a_hang_every_client_has_its_tokens() {
    alone("without_a_hang_every_client_has_its_tokens", no_hang);
}

fn no_hang() {
    let freed = gone_at_work().len();
    let engine = Arc::new(serve());
    let heard = hear(ask(&engine, 6));
    assert!(
        heard
            .iter()
            .all(|h| h.end == Some(EndWire::Done) && h.tokens.len() == 6),
        "{heard:?}"
    );
    assert!(!steps(&heard).is_empty());
    assert_eq!(watches(), 1, "both GPUs are of one session, with one watch");
    stop(engine)
        .recv_timeout(LIMIT)
        .expect("the loop's thread ends");
    assert_eq!(
        gone_at_work().len(),
        freed,
        "memory or a graph went at work"
    );
}

/// In each of four ways: at once, and where an abort takes its time and does not come back before
/// the graphs are gone, as NCCL's on several H100s; and what comes after the wait alone, where the
/// vendor's wait gives up by itself with an error, which a real one never does: that one wait
/// alone, so what the close waits for ends by the aborts or not at all.
#[test]
fn a_hung_step_ends_every_client_and_the_server() {
    let name = "a_hung_step_ends_every_client_and_the_server";
    alone(name, || hangs(Aborts::AtOnce, NEVER));
}

#[test]
fn a_hung_step_ends_where_an_abort_waits_for_the_graphs() {
    let name = "a_hung_step_ends_where_an_abort_waits_for_the_graphs";
    alone(name, || hangs(LATE, NEVER));
}

#[test]
fn a_wait_that_fails_ends_every_client_and_the_server() {
    let name = "a_wait_that_fails_ends_every_client_and_the_server";
    alone(name, || hangs(Aborts::AtOnce, GIVES_UP));
}

#[test]
fn a_wait_that_fails_ends_all_where_an_abort_waits_for_the_graphs() {
    let name = "a_wait_that_fails_ends_all_where_an_abort_waits_for_the_graphs";
    alone(name, || hangs(LATER, GIVES_UP));
}

/// `gives_up`: how long the vendor's wait lasts that ends the session.
fn hangs(aborts: Aborts, gives_up: Duration) {
    set_aborts(aborts);
    set_grace_once(gives_up);
    let (freed, stood) = (gone_at_work().len(), hung());
    let engine = Arc::new(serve());
    let reason = engine.stop_reason();
    let mut clients = ask(&engine, 40);
    // GPU 0 samples after all collectives of its record, so all of this step is done, and the next
    // record hangs. The clients read only from here on, so the steps up to it are still to come.
    let last = pick::after(0, 3, || hang_next(0)).expect("the sampler");
    let since = Instant::now();
    // The server is told to stop once its loop stands in the wait for that record. An iteration
    // ends after a launch, so an earlier token would close the server before it met the hang, and
    // there would be no reason to tell.
    while (hung() == stood || !is_waited_for()) && since.elapsed() < LIMIT {
        read(&mut clients);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_ne!(hung(), stood, "no GPU stands still");
    assert!(
        is_waited_for(),
        "nobody waits for the GPU that stands still"
    );
    let late = Arc::clone(&engine);
    let late = std::thread::spawn(move || late.submit(request(&[9, 9], 4, None)).map(|_stream| ()));
    let over = stop(engine);
    let heard = hear(clients);
    let ends: Vec<_> = heard.iter().map(|h| h.end).collect();
    assert!(
        ends.iter().all(Option::is_some),
        "1. after {:?} the clients' ends are {ends:?}",
        since.elapsed()
    );
    assert!(
        ends.iter()
            .all(|e| matches!(e, Some(EndWire::Fault | EndWire::Shutdown))),
        "1. {ends:?}"
    );
    let steps = steps(&heard);
    assert!(
        steps.iter().all(|s| *s <= last),
        "2. tokens of steps {steps:?}, and the one after {last} hung"
    );
    assert!(
        steps.contains(&last),
        "2. the tokens before the hang are heard: {steps:?}, not {last}"
    );
    let left = LIMIT.saturating_sub(since.elapsed());
    assert!(
        over.recv_timeout(left).is_ok(),
        "4. the loop's thread is not over after {:?}",
        since.elapsed()
    );
    let late = late.join().expect("no panic");
    assert!(matches!(late, Err(SubmitErrorWire::Faulted)), "1. {late:?}");
    assert_eq!(
        gone_at_work().len(),
        freed,
        "3. memory or a graph went at work"
    );
    let why = reason.get().expect("whoever runs it is told why");
    // The cause of the wait that ended the session, and the GPU that was waited for: the driver's
    // word if its wait gave up, else the backend's.
    let cause = if gives_up == NEVER {
        "the backend gave a device up: call after an abort began in the handle's group, on device "
    } else {
        "a device failed: the driver gave an error, code 999, on device "
    };
    assert!(why.starts_with(cause), "5. {why}");
    assert!(
        !why.contains("did not come to rest"),
        "3. the aborts end all work here, so the GPUs are given back: {why}"
    );
}
