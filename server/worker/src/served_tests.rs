//! The served engine with the batch scheduler, over a session that computes nothing
//! ([`crate::fake`]), with real clients on threads of their own.
use crate::clients::Clients;
use crate::scheduler::{NextIteration, Scheduler};
use crate::BatchScheduler;
use crate::cached::CachedPromptTokens;
use coral_runtime_executor::Executor;
use crate::engine::ServedEngine;
use crate::labels::RequestReports;
use crate::record_log::RecordLog;
use crate::fake::{first_token, Fake, FakeQueue, LOST, LOST_SAYS, PAGE, PANICS};
use coral_server_scheduling_policy::{Knobs, Mix};
use coral_frontend_traits::{EngineClient, Health, OutputStream, WakeOn};
use coral_runtime_requests::tensor::{of_u32s, words};
use coral_runtime_requests::{
    EndWire, NamedTensorWire, PlanLimits, ReqIdWire, RequestWire, StepIdWire, StreamItemWire,
    SubmitErrorWire,
};
use std::sync::{mpsc, Arc};
use std::task::{Wake, Waker};
use std::time::Duration;

/// Longer than any answer takes.
const LONG: Duration = Duration::from_secs(20);

/// How the engine is set up.
#[derive(Clone, Default)]
struct How {
    mix: Option<Mix>,
    log: Option<RecordLog>,
    cached: Option<CachedPromptTokens>,
}

/// Serves the fake session `s`, with a pool of 64 pages and requests of at most 64 positions.
fn served(s: &Fake) -> ServedEngine<FakeQueue> {
    served_with(s, 64, 64)
}

/// The same, with a pool of `pages` pages and requests of at most `places` positions, which the
/// session reports too.
fn served_with(s: &Fake, pages: u32, places: u32) -> ServedEngine<FakeQueue> {
    served_by(s, pages, places, How::default())
}

/// The same, set up by `how`.
fn served_by(s: &Fake, pages: u32, places: u32, how: How) -> ServedEngine<FakeQueue> {
    let knobs = Knobs {
        chunk: 8,
        page: PAGE,
        grain: PAGE,
        steps_per_batch: 1,
        pages_at_once: 1,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places,
        pages,
        window: None,
    };
    s.lock().limit = Some(places.into());
    let plans = [(1, 1), (4, 4), (4, 8), (4, 16), (4, 32)]
        .map(|(requests, steps)| {
            Some(PlanLimits {
                max_requests: requests,
                max_steps: steps,
                takes_silent_steps: requests != steps,
                max_proposed_tokens: 0,
                takes_prompts: true,
                takes_answers: true,
            })
        })
        .to_vec();
    let s = s.clone();
    let mut t: BatchScheduler<Fake> =
        BatchScheduler::new(plans, knobs, 4).expect("the plans take input");
    if let Some(mix) = how.mix {
        t = t.with_policy(Box::new(crate::policies_for_tests::Mixed(
            mix,
            Default::default(),
        )));
    }
    if let Some(log) = &how.log {
        t = t.with_record_log(log.clone());
    }
    if let Some(cached) = &how.cached {
        t = t.with_cached_prompt_tokens(cached.clone());
    }
    let reports = RequestReports {
        log: how.log,
        cached: how.cached,
        own_text: None,
        greedy: None,
    };
    ServedEngine::start_reporting(100, reports, |handle| crate::standard_engine(s, t, handle))
        .expect("a thread")
}

fn request(prompt: &[u32], outputs: u32) -> RequestWire {
    let named = |name: &str, w: &[u32]| NamedTensorWire {
        name: name.into(),
        data: of_u32s(w),
    };
    RequestWire {
        inputs: vec![named("prompt", prompt)],
        params: vec![named("max_new", &[outputs])],
        rule: 0,
        label: 0,
    }
}

/// Whether `what` becomes true within 10,000 looks, 2 ms apart.
fn comes_true(mut what: impl FnMut() -> bool) -> bool {
    (0..10_000).any(|_| {
        let yes = what();
        if !yes {
            std::thread::sleep(Duration::from_millis(2));
        }
        yes
    })
}

/// A client that sleeps on a channel.
struct ChannelWaker(mpsc::Sender<()>);

impl Wake for ChannelWaker {
    fn wake(self: Arc<Self>) {
        // The client may be gone.
        let _sent = self.0.send(());
    }
}

/// Reads a stream to its end. Returns the number of outputs, and the end.
fn read(stream: impl OutputStream + WakeOn<Waker>) -> (usize, EndWire) {
    let (items, end) = items(stream, usize::MAX, Duration::ZERO);
    (items.len(), end.expect("read to the end"))
}

/// Reads up to `most` outputs of a stream, or to its end, as a frontend does: it looks, leaves its
/// waker, looks again and sleeps. After each output it pauses for `rest`. Returns the outputs, each
/// with the position that it reports, and the end, if it came.
fn items(
    mut stream: impl OutputStream + WakeOn<Waker>,
    most: usize,
    rest: Duration,
) -> (Vec<(u64, Vec<i128>)>, Option<EndWire>) {
    let (tx, woken) = mpsc::channel();
    let waker = Waker::from(Arc::new(ChannelWaker(tx)));
    let mut got = Vec::new();
    while got.len() < most {
        let item = stream.try_next().or_else(|| {
            stream.wake_on(waker.clone());
            stream.try_next()
        });
        match item {
            Some(StreamItemWire::Chunk(c)) => {
                got.push((c.at, words(&c.data).expect("tokens").collect()));
                if !rest.is_zero() {
                    std::thread::sleep(rest);
                }
            }
            Some(StreamItemWire::End(e)) => return (got, Some(e)),
            None => woken
                .recv_timeout(LONG)
                .expect("a client that sleeps is woken"),
        }
    }
    (got, None)
}

/// **Every client gets its own outputs**: each one once, in order, none of another client's, and
/// then the end. There are 48 clients at once, each on a thread of its own and all woken by the
/// numbers that the session gives back. The tokens of an answer depend on its prompt, and no two
/// prompts are equal, though many have the same length. A third of the clients read slowly, and the
/// session holds only two unread outputs for a client. Another third leave in the middle, and what
/// they had read by then is theirs too.
#[test]
fn many_clients_get_their_own_answers() {
    // Once with every batch as full as possible, and once with fewer prompt tokens beside running
    // requests.
    const FEW: Mix = Mix {
        most: 8,
        from: 1,
        saves: 1,
        least: 8,
    };
    for mix in [None, Some(FEW)] {
        many_clients(How {
            mix,
            ..How::default()
        });
    }
}

fn many_clients(how: How) {
    const CLIENTS: u32 = 48;
    let prompt = |i: u32| -> Vec<u32> { (0..1 + i % 7).map(|_| 1).chain([1000 + i]).collect() };
    let mut firsts: Vec<u32> = (0..CLIENTS).map(|i| first_token(&prompt(i))).collect();
    firsts.sort_unstable();
    assert!(
        firsts.windows(2).all(|w| w[1] - w[0] > 64),
        "each prompt has tokens of its own"
    );

    let s = Fake::new(64);
    s.lock().unread = 2;
    let engine = served_by(&s, 64, 64, how);
    std::thread::scope(|t| {
        for i in 0..CLIENTS {
            let engine = &engine;
            t.spawn(move || {
                let outputs = 5 + i % 11;
                let own = |n: u32| -> Vec<(u64, Vec<i128>)> {
                    (0..n)
                        .map(|k| (k.into(), vec![(first_token(&prompt(i)) + k).into()]))
                        .collect()
                };
                let stream = engine.submit(request(&prompt(i), outputs)).expect("let in");
                let (most, rest) = match i % 3 {
                    0 => (usize::MAX, Duration::ZERO),
                    1 => (usize::MAX, Duration::from_millis(3)),
                    _ => (3, Duration::ZERO),
                };
                let (got, end) = items(stream, most, rest);
                if most == 3 {
                    assert_eq!((got, end), (own(3), None), "client {i}, who left");
                } else {
                    assert_eq!(
                        (got, end),
                        (own(outputs), Some(EndWire::Done)),
                        "client {i}"
                    );
                }
            });
        }
    });
    assert!(
        comes_true(|| s.idle() && s.lock().is_empty()),
        "a request of a client that left still runs"
    );
    assert_eq!(engine.health(), Health::Serving);
    drop(engine);
    assert!(s.closed());
}

/// With a pool of 6 pages, a request for one position more is refused at submit, with both numbers,
/// and nothing of it reaches the scheduler. A request for the whole pool runs to its end, and the
/// server goes on.
#[test]
fn a_request_that_can_never_fit_is_refused_at_submit() {
    let s = Fake::new(6);
    let engine = served_with(&s, 6, 6 * PAGE);
    let over = engine.submit(request(&[1; 20], 6)).map(drop);
    assert_eq!(
        over,
        Err(SubmitErrorWire::TooLarge {
            asked: 25,
            limit: 24
        })
    );
    {
        let w = s.lock();
        assert_eq!((w.batches(), w.free, w.is_empty()), (0, [6; 2], true));
    }
    assert_eq!(
        read(engine.submit(request(&[1; 20], 5)).expect("let in")),
        (5, EndWire::Done)
    );
    assert_eq!(engine.health(), Health::Serving);
}

/// If a client does not say how long its answer may be, the frontend asks for the rest of the
/// session's limit, which here is the size of the pool. The request is admitted and gets all of it,
/// whatever the length of the prompt.
#[test]
fn a_request_for_the_rest_of_the_limit_is_served() {
    let s = Fake::new(6);
    let engine = served_with(&s, 6, 6 * PAGE);
    let limit = s.model_info().expect("it runs").max_request_tokens as u32;
    for tokens in 1..limit {
        let prompt = vec![1; tokens as usize];
        let got = engine.submit(request(&prompt, limit - tokens)).map(read);
        assert_eq!(
            got,
            Ok(((limit - tokens) as usize, EndWire::Done)),
            "{tokens} tokens"
        );
    }
    assert_eq!(engine.health(), Health::Serving);
}

/// One client's thread panics when it asks, and another one while it holds its stream. The
/// session's thread goes on, the request that was running ends, and others are served.
#[test]
fn a_client_that_panics_ends_its_own_request_alone() {
    let s = Fake::new(64);
    let engine = served(&s);
    std::thread::scope(|t| {
        let asks = t.spawn(|| engine.submit(request(&[PANICS], 1)).map(drop));
        assert!(asks.join().is_err());
        let holds = t.spawn(|| {
            let _stream = engine.submit(request(&[1; 9], 50)).expect("let in");
            panic!("told to panic");
        });
        assert!(holds.join().is_err());
    });
    assert_eq!(
        read(engine.submit(request(&[1, 2], 3)).expect("let in")),
        (3, EndWire::Done)
    );
    assert_eq!(
        (engine.health(), engine.stop_reason().get()),
        (Health::Serving, None)
    );
    assert!(
        comes_true(|| s.idle() && s.lock().is_empty()),
        "the request of the client that panicked still runs"
    );
}

/// The session stops by itself: every client that reads is woken and told, the reason is reported,
/// and later requests are refused.
#[test]
fn a_session_that_stops_tells_every_client() {
    let s = Fake::new(64);
    s.lock().stops_at = Some(12);
    let engine = served(&s);
    std::thread::scope(|t| {
        for _ in 0..4 {
            t.spawn(|| match engine.submit(request(&[1; 6], 40)) {
                Ok(stream) => assert_eq!(read(stream).1, EndWire::Fault),
                Err(e) => assert_eq!(e, SubmitErrorWire::Faulted),
            });
        }
    });
    assert!(matches!(
        engine.submit(request(&[1], 1)),
        Err(SubmitErrorWire::Faulted)
    ));
    assert_eq!(
        engine.stop_reason().get().as_deref(),
        Some(format!("{LOST_SAYS} (a batch)").as_str())
    );
    assert_eq!((engine.health(), s.broken()), (Health::Failed, Some(LOST)));
}

/// When told to stop, it ends every stream, wakes the client and closes the session.
#[test]
fn a_shutdown_ends_every_stream() {
    let s = Fake::new(64);
    let engine = served(&s);
    let mut stream = engine.submit(request(&[1; 6], 50)).expect("let in");
    while stream.try_next().is_none() {
        std::thread::yield_now();
    }
    std::thread::scope(|t| {
        // The request may have finished before the stop.
        t.spawn(|| assert!(matches!(read(stream).1, EndWire::Shutdown | EndWire::Done)));
        engine.shutdown();
    });
    assert!(engine.stop_reason().get().is_none());
    drop(engine);
    assert!(s.closed());
}

/// **Clients that leave leave nothing in the record log**: 8 threads send 1,000 requests. Most
/// streams are dropped as soon as they are there, and some requests are refused. Every admitted
/// request has its line, and the log holds nothing in the end.
#[test]
fn clients_that_leave_leave_nothing_in_the_record_log() {
    let s = Fake::new(64);
    let said = Arc::<std::sync::Mutex<Vec<u8>>>::default();
    let log = RecordLog::to(|b| [b[0]; 32], Said(Arc::clone(&said)));
    let engine = served_by(
        &s,
        64,
        64,
        How {
            log: Some(log.clone()),
            ..How::default()
        },
    );
    let let_in: usize = std::thread::scope(|t| {
        let one = |k: u32| {
            let engine = &engine;
            t.spawn(move || {
                let asks = |i: u32| {
                    engine.submit(request(
                        &[1 + i % 7; 5],
                        if i % 10 == 9 { 1_000 } else { 9 },
                    ))
                };
                (0..125).filter(|i| asks(k * 125 + i).is_ok()).count()
            })
        };
        let all: Vec<_> = (0..8).map(one).collect();
        all.into_iter().map(|c| c.join().expect("no panic")).sum()
    });
    assert!(
        (800..1_000).contains(&let_in),
        "{let_in} of 1,000 were let in"
    );
    assert!(comes_true(|| log.held() == 0), "{} are left", log.held());
    log.flush(LONG);
    let said = String::from_utf8(said.lock().expect("no panic").clone()).expect("text");
    assert_eq!(
        said.lines().filter(|l| l.starts_with("REQ ")).count(),
        let_in
    );
    assert!(!said.contains("LOST"), "{said}");
}

/// Serves `asks`, each a prompt and how many outputs it wants, over a pool of `pages` pages. They
/// ask in that order, and nobody is let in before all have asked. Returns the numbers under which
/// the session let them in, what each was told of the cache, and the lines of the log.
fn asked_in_order(
    pages: u32,
    asks: &[(&[u32], u32)],
) -> (Vec<Option<u64>>, Vec<Option<u32>>, String) {
    let (s, said) = (
        Fake::new(pages),
        Arc::<std::sync::Mutex<Vec<u8>>>::default(),
    );
    // Each digest is the prompt's first byte, 32 times.
    let log = RecordLog::to(|b| [b[0]; 32], Said(Arc::clone(&said)));
    let how = How {
        log: Some(log.clone()),
        cached: Some(CachedPromptTokens::default()),
        ..How::default()
    };
    // No request may be longer than the pool.
    let engine = served_by(&s, pages, (pages * PAGE).min(64), how);
    let streams = std::thread::scope(|t| {
        s.lock().holds_queue = true;
        let (mut clients, mut in_line) = (Vec::new(), true);
        for (prompt, outputs) in asks {
            let engine = &engine;
            clients.push(t.spawn(move || engine.submit(request(prompt, *outputs))));
            in_line &= comes_true(|| s.queued() == clients.len());
        }
        s.lock().holds_queue = false;
        engine.handle().signals().notify();
        // After the release, so that a failure leaves no client waiting.
        assert!(in_line, "a request did not reach the queue");
        clients
            .into_iter()
            .map(|c| c.join().expect("no panic").ok())
            .collect::<Vec<_>>()
    });
    let numbers = streams
        .iter()
        .map(|s| s.as_ref().map(|s| s.items.number()))
        .collect();
    let told = streams
        .into_iter()
        .map(|stream| {
            let stream = stream?;
            let receiver = stream.cached.clone().expect("this server says it");
            assert_eq!(read(stream).1, EndWire::Done);
            receiver.get()
        })
        .collect();
    log.flush(LONG);
    let said = said.lock().expect("no panic").clone();
    (numbers, told, String::from_utf8(said).expect("text"))
}

/// The `REQ` lines of `said`, as numbers and first bytes.
fn digests(said: &str) -> Vec<(u64, String)> {
    let line = |l: &str| {
        let mut words = l.strip_prefix("REQ ")?.split(' ');
        Some((words.next()?.parse().ok()?, words.next()?[..2].to_string()))
    };
    said.lines().filter_map(line).collect()
}

/// **A refused request shifts nobody**: of four that ask, the second is refused, and each of the
/// others has the digest of its own prompt under its own number.
#[test]
fn behind_a_refused_request_each_one_has_its_own_line() {
    let asks: [(&[u32], u32); 4] = [
        (&[0x11; 5], 3),
        (&[0x22; 5], 1_000),
        (&[0x33; 5], 3),
        (&[0x44; 5], 3),
    ];
    let (numbers, told, said) = asked_in_order(64, &asks);
    assert!(numbers[1].is_none(), "the second asks for too much");
    let mut want: Vec<_> = [(0, "11"), (2, "33"), (3, "44")]
        .map(|(i, digest)| (numbers[i].expect("let in"), digest.to_string()))
        .into();
    let mut got = digests(&said);
    want.sort_unstable();
    got.sort_unstable();
    assert_eq!(got, want, "{said}");
    assert_eq!(told, [Some(0), None, Some(0), Some(0)]);
}

/// **Two requests with the same text are two**: each has its line and its report.
#[test]
fn two_requests_with_the_same_text_are_told_apart() {
    let (numbers, told, said) = asked_in_order(64, &[(&[0x11; 5], 3), (&[0x11; 5], 3)]);
    let mut want: Vec<_> = numbers
        .iter()
        .map(|n| (n.expect("let in"), "11".to_string()))
        .collect();
    let mut got = digests(&said);
    want.sort_unstable();
    got.sort_unstable();
    assert_eq!(got, want, "{said}");
    assert_ne!(numbers[0], numbers[1]);
    assert_eq!(told, [Some(0), Some(0)]);
}

/// **A request that is preempted and comes back keeps its number and its one line.** Each of the
/// two needs nine pages in the end, and the pool has ten.
#[test]
fn one_that_is_preempted_and_comes_back_is_the_same_request() {
    let (numbers, told, said) = asked_in_order(10, &[(&[0x11; 5], 30), (&[0x22; 5], 30)]);
    let mut want = [(0, "11"), (1, "22")]
        .map(|(i, digest)| (numbers[i].expect("let in"), digest.to_string()))
        .to_vec();
    let mut got = digests(&said);
    want.sort_unstable();
    got.sort_unstable();
    assert_eq!(got, want, "{said}");
    assert!(said.contains("ASIDE "), "nobody gave way: {said}");
    assert_eq!(told, [Some(0), Some(0)]);
}

/// **A client is told how many tokens of its prompt came from the cache**, if the server was set up
/// to report it: here 0, since this session keeps no prefixes. Otherwise a stream reports nothing.
#[test]
fn a_client_is_told_how_many_tokens_came_from_the_cache() {
    let prompt: Vec<u32> = (1..=2 * PAGE + 2).collect();
    let ask = |engine: &ServedEngine<FakeQueue>| {
        let mut stream = engine.submit(request(&prompt, 5)).expect("let in");
        let mut tokens = Vec::new();
        let end = loop {
            match stream.try_next() {
                Some(StreamItemWire::Chunk(c)) => tokens.push((c.at, c.data)),
                Some(StreamItemWire::End(e)) => break e,
                None => std::thread::yield_now(),
            }
        };
        assert_eq!(end, EndWire::Done);
        (stream.cached(), tokens)
    };
    let silent = served(&Fake::new(64));
    assert_eq!((ask(&silent).0, ask(&silent).0), (None, None));
    // Cache hits are tested in `batch_scheduler/marks_tests.rs`.
    let cached = CachedPromptTokens::default();
    let how = How {
        cached: Some(cached.clone()),
        ..How::default()
    };
    let request_slots = served_by(&Fake::new(64), 64, 64, how);
    assert_eq!(
        (ask(&request_slots).0, ask(&request_slots).0),
        (Some(0), Some(0))
    );
    assert!(
        comes_true(|| cached.held() == 0),
        "{} are left",
        cached.held()
    );
}

/// **Clients that leave leave no report behind**: 8 threads send 1,000 requests, of which some are
/// refused and most leave at once. No client is told more tokens than the whole pages before its
/// prompt's last token, and each thread's prompts have a length of their own.
#[test]
fn clients_that_leave_leave_no_number_behind() {
    let s = Fake::new(64);
    let cached = CachedPromptTokens::default();
    let engine = served_by(
        &s,
        64,
        64,
        How {
            cached: Some(cached.clone()),
            ..How::default()
        },
    );
    std::thread::scope(|t| {
        for k in 0..8u32 {
            let engine = &engine;
            t.spawn(move || {
                // Prompts of 5 to 40 tokens. A cache could have at most the whole pages before the
                // last one.
                let long = 5 * (k + 1);
                for i in 0..125 {
                    let prompt: Vec<u32> = (0..long).map(|w| 1 + (k + w) % 7).collect();
                    let asked =
                        engine.submit(request(&prompt, if i % 10 == 9 { 1_000 } else { 3 }));
                    let Ok(mut stream) = asked else { continue };
                    if i % 4 != 0 {
                        continue;
                    }
                    while !matches!(stream.try_next(), Some(StreamItemWire::End(_))) {
                        std::thread::yield_now();
                    }
                    let most = (long - 1) / PAGE * PAGE;
                    let cached = stream.cached();
                    assert!(cached.is_some_and(|n| n <= most), "{cached:?} of {long}");
                }
            });
        }
    });
    assert!(
        comes_true(|| cached.held() == 0),
        "{} are left",
        cached.held()
    );
}

/// **A server that stops lets go of the clients that wait for an answer**, whether its
/// session stops by itself or it is told to: 8 clients ask until they are refused, and all of them
/// return. An answer that ended well has its number of cached tokens.
#[test]
fn a_server_that_stops_holds_no_client_back() {
    for stops_at in (0..20).map(|n| (n % 4 != 3).then_some(3 * n + 1)) {
        let s = Fake::new(64);
        s.lock().stops_at = stops_at;
        let cached = CachedPromptTokens::default();
        let engine = served_by(
            &s,
            64,
            64,
            How {
                cached: Some(cached.clone()),
                ..How::default()
            },
        );
        std::thread::scope(|t| {
            for _ in 0..8 {
                t.spawn(|| {
                    while let Ok(stream) = engine.submit(request(&[1; 6], 3)) {
                        let slot = stream.cached.clone().expect("this server says it");
                        let end = read(stream).1;
                        assert!(
                            end != EndWire::Done || slot.get().is_some(),
                            "a good end without a number"
                        );
                    }
                });
            }
            if stops_at.is_none() {
                std::thread::sleep(Duration::from_millis(5));
                engine.shutdown();
            }
        });
    }
}

/// Collects what a log writes.
struct Said(Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for Said {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().expect("no panic").extend(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// A scheduler whose launch lasts until the test lets it end. It runs nothing.
struct HeldLaunch {
    begun: mpsc::Sender<()>,
    ends: mpsc::Receiver<()>,
}

impl Scheduler<Fake> for HeldLaunch {
    fn schedule(
        &mut self,
        _: &mut Fake,
        _: &Clients,
        new: Vec<StepIdWire>,
        _: &[ReqIdWire],
    ) -> Result<NextIteration, String> {
        if !new.is_empty() {
            self.begun.send(()).map_err(|e| e.to_string())?;
            self.ends.recv().map_err(|e| e.to_string())?;
        }
        Ok(NextIteration::Now)
    }

    fn may_have_in_flight_work(&self) -> bool {
        false
    }
}

/// **A request is counted once from the call of its client on**: while it waits to be let in, and
/// while the launch that it was let in for goes on. Its client is told only behind that launch, so
/// all that time the client still waits for its answer.
#[test]
fn a_request_that_is_let_in_is_counted_once() {
    let s = Fake::new(64);
    let ((begun, begins), (end, ends)) = (mpsc::channel(), mpsc::channel());
    let scheduler = HeldLaunch { begun, ends };
    let session = s.clone();
    let engine = ServedEngine::start(100, |handle| {
        crate::standard_engine(session, scheduler, handle)
    })
    .expect("a thread");
    let inside = || {
        let m = engine.metrics();
        m.running + m.waiting
    };
    s.lock().holds_queue = true;
    std::thread::scope(|t| {
        let client = t.spawn(|| engine.submit(request(&[1], 1)).map(drop));
        assert!(comes_true(|| inside() == 1), "it waits to be let in");
        s.lock().holds_queue = false;
        engine.handle().signals().notify();
        begins.recv_timeout(LONG).expect("the launch begins");
        assert!(!client.is_finished(), "its client was told already");
        let during = inside();
        end.send(()).expect("the scheduler waits");
        assert_eq!(during, 1, "during the launch");
        assert_eq!(client.join().expect("no panic"), Ok(()));
    });
    assert!(comes_true(|| inside() == 0), "it is over");
}
