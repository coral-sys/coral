//! The loop over a scripted session: what it calls, in which order, and what it reports when
//! something fails.
use super::*;
use crate::clients::Clients;
use crate::session_signals::SessionSignals;
use crate::scheduler::NextIteration;
use crate::engine::tests::{run_again, Refuses};
use crate::fake::{LOST, LOST_SAYS};
use coral_runtime_requests::{
    AdmittedRequestWire, AdmittedWire, FaultWire, ModelInfo, StepIdWire, WaitingClient,
};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use std::task::{Wake, Waker};
use std::time::Duration;

/// What happened, in order: the session's calls, and the clients that were woken.
type Log = Arc<Mutex<Vec<String>>>;

fn note(log: &Log, what: impl Into<String>) {
    log.lock().expect("no panic held it").push(what.into());
}

/// A client that logs, when it is woken, what the reason and `/health` say.
struct Client {
    log: Log,
    handle: SessionHandle,
}

impl Wake for Client {
    fn wake(self: Arc<Self>) {
        note(
            &self.log,
            format!(
                "woken, reason {:?}, {:?}",
                self.handle.reason().get(),
                self.handle.signals().health()
            ),
        );
    }
}

fn step(n: u64) -> StepIdWire {
    StepIdWire {
        session: 1,
        slot: n,
        generation: 0,
    }
}

fn req(n: u64) -> ReqIdWire {
    ReqIdWire {
        session: 1,
        number: n,
    }
}

/// The number by which the session knows its one client.
const SLEEPER: WaitingClient = WaitingClient(7);

/// Where the session panics.
#[derive(Clone, Copy, PartialEq)]
enum Panics {
    Never,
    AtClose,
    AtShutdown,
}

/// A session in which each entry of `waits` is a request, and a request is live until it is in
/// `left`.
struct Fake {
    log: Log,
    waits: VecDeque<u64>,
    left: Vec<u64>,
    broken: Option<FaultWire>,
    closes: bool,
    /// Its close waits until a client was woken, and logs whether one was.
    slow: bool,
    /// A device fails while it admits requests.
    breaks: bool,
    panics: Panics,
    /// How many requests it holds at most, those that it holds, and those that it refused.
    room: usize,
    held: Vec<u64>,
    refused: Vec<u64>,
    /// Between the loop's check for clients that left and the next admission, the clients of the
    /// first requests leave and the second ones ask.
    between: Option<(Vec<u64>, Vec<u64>)>,
    /// How often it still says that tokens wait because a client holds its list. When they go out,
    /// the server is told to stop.
    kept: Option<u32>,
    handle: Option<SessionHandle>,
}

impl Fake {
    fn new(log: &Log, waits: &[u64]) -> Self {
        let (log, waits) = (log.clone(), waits.iter().copied().collect());
        let (left, held, refused) = (Vec::new(), Vec::new(), Vec::new());
        let (broken, closes, slow, breaks, panics) = (None, true, false, false, Panics::Never);
        Fake {
            log,
            waits,
            left,
            broken,
            closes,
            slow,
            breaks,
            panics,
            room: usize::MAX,
            held,
            refused,
            between: None,
            kept: None,
            handle: None,
        }
    }
}

impl Executor for Fake {
    no_batches!();

    type Client = Refuses;
    type Closed = ();

    fn intake(&self) -> Option<Refuses> {
        None
    }

    fn model_info(&self) -> Option<ModelInfo> {
        None
    }

    fn admit_waiting(&mut self) -> AdmittedWire {
        if self.broken.is_some() {
            note(&self.log, "asked after it stopped");
        }
        if self.breaks {
            self.broken = Some(LOST);
        }
        if self.held.len() >= 4 {
            let (gone, new) = self.between.take().unwrap_or_default();
            self.left.extend(gone);
            self.waits.extend(new);
        }
        let mut requests = Vec::new();
        for q in std::mem::take(&mut self.waits) {
            if self.held.len() < self.room {
                self.held.push(q);
                requests.push(AdmittedRequestWire {
                    root: step(q),
                    label: q,
                });
            } else {
                self.refused.push(q);
            }
        }
        AdmittedWire {
            requests,
            wake: Vec::new(),
        }
    }

    fn request_of(&self, root: StepIdWire) -> Option<ReqIdWire> {
        Some(req(root.slot))
    }

    fn is_live(&self, q: ReqIdWire) -> bool {
        !self.left.contains(&q.number)
    }

    fn end_request(&mut self, q: ReqIdWire, _: ServerEndReason) -> Option<WaitingClient> {
        note(&self.log, format!("end {}", q.number));
        self.held.retain(|h| *h != q.number);
        // A request that was ended is no longer live.
        self.left.push(q.number);
        None
    }

    fn deliver_tokens(&mut self, wake: &mut Vec<WaitingClient>) -> bool {
        match self.kept.take() {
            None => true,
            Some(0) => {
                wake.push(SLEEPER);
                self.handle.iter().for_each(|l| l.signals().stop());
                true
            }
            Some(n) => {
                note(&self.log, "tokens wait");
                self.kept = Some(n - 1);
                false
            }
        }
    }

    fn broken(&self) -> Option<FaultWire> {
        self.broken
    }

    fn give_up(&mut self) {
        note(&self.log, "give up");
        self.broken = Some(FaultWire::GivenUp);
    }

    fn shutdown(&mut self, why: ServerEndReason) -> Vec<WaitingClient> {
        assert!(self.panics != Panics::AtShutdown, "told to panic");
        assert_eq!(why, ServerEndReason::Stopped);
        note(
            &self.log,
            if self.broken.is_some() {
                "shutdown with a fault"
            } else {
                "shutdown"
            },
        );
        vec![SLEEPER]
    }

    fn close(self) -> Result<(), FaultWire> {
        assert!(self.panics != Panics::AtClose, "told to panic");
        if self.slow {
            let woken = || {
                self.log
                    .lock()
                    .expect("no panic held it")
                    .iter()
                    .any(|l| l.starts_with("woken"))
            };
            let since = std::time::Instant::now();
            while !woken() && since.elapsed() < Duration::from_secs(5) {
                std::thread::sleep(Duration::from_millis(5));
            }
            note(
                &self.log,
                if woken() {
                    "a client was woken before the close"
                } else {
                    "nobody was woken before the close"
                },
            );
        }
        note(&self.log, "close");
        if self.closes {
            Ok(())
        } else {
            Err(LOST)
        }
    }
}

/// What an iteration of [`Does`] returns: when the next one should come or why there can be none,
/// and the requests that it began.
type IterationResult = (Result<NextIteration, String>, Option<Vec<ReqIdWire>>);

/// A scheduler that does what a test says.
struct Does<F> {
    schedule: F,
    /// Whether it says that a batch is in flight.
    runs: bool,
    begun: Option<Vec<ReqIdWire>>,
}

impl<F: FnMut(&mut Fake, &Clients, Vec<StepIdWire>, &[ReqIdWire]) -> IterationResult>
    Scheduler<Fake> for Does<F>
{
    fn schedule(
        &mut self,
        s: &mut Fake,
        clients: &Clients,
        new: Vec<StepIdWire>,
        gone: &[ReqIdWire],
    ) -> Result<NextIteration, String> {
        let next;
        (next, self.begun) = (self.schedule)(s, clients, new, gone);
        next
    }

    fn may_have_in_flight_work(&self) -> bool {
        self.runs
    }

    fn begun(&mut self) -> Option<Vec<ReqIdWire>> {
        self.begun.take()
    }
}

/// Runs the server's loop over the standard engine of session `s`, with `schedule` as its
/// scheduler.
fn drive(
    handle: &SessionHandle,
    s: Fake,
    schedule: impl FnMut(&mut Fake, &Clients, Vec<StepIdWire>, &[ReqIdWire]) -> IterationResult,
) {
    crate::run::run(
        standard_engine(
            s,
            Does {
                schedule,
                runs: true,
                begun: None,
            },
            handle.clone(),
        ),
        handle,
    );
}

/// Runs the loop over a session that `made` sets up, with `schedule` as its scheduler. Returns the
/// log and the reason.
fn run(
    made: impl FnOnce(&mut Fake),
    schedule: impl FnMut(
        &SessionSignals,
        &mut Fake,
        Vec<u64>,
        &[ReqIdWire],
    ) -> Result<NextIteration, String>,
) -> (Vec<String>, Option<String>) {
    let (handle, log) = (
        SessionHandle::new(100, std::thread::current(), Default::default()),
        Log::default(),
    );
    handle.count(9, 9);
    let mut s = Fake::new(&log, &[1]);
    s.handle = Some(handle.clone());
    made(&mut s);
    let mut schedule = schedule;
    handle.clients().put(
        SLEEPER,
        Waker::from(Arc::new(Client {
            log: log.clone(),
            handle: handle.clone(),
        })),
    );
    let slots = |new: Vec<StepIdWire>| new.into_iter().map(|t| t.slot).collect();
    drive(&handle, s, |s, _, new, gone| {
        (schedule(handle.signals(), s, slots(new), gone), None)
    });
    handle.signals().wait_closed();
    assert_eq!(handle.counts(), (0, 0));
    let events = log.lock().expect("no panic held it").clone();
    (events, handle.reason().get())
}

/// A scheduler without requests whose last copy fails, which stops the session.
struct Fails;

impl Scheduler<Fake> for Fails {
    fn schedule(
        &mut self,
        _: &mut Fake,
        _: &Clients,
        _: Vec<StepIdWire>,
        _: &[ReqIdWire],
    ) -> Result<NextIteration, String> {
        Err("an iteration with nobody served".into())
    }

    fn has_unfinished_copies(&mut self, s: &mut Fake) -> bool {
        s.give_up();
        false
    }
}

/// **A copy that fails while no request is left is reported at once**, not when the next client
/// comes: the loop does not go to sleep with a stopped session.
#[test]
fn a_copy_that_fails_while_idle_is_reported_at_once() {
    let (handle, log) = (
        SessionHandle::new(100, std::thread::current(), Default::default()),
        Log::default(),
    );
    let s = Fake::new(&log, &[]);
    std::thread::scope(|t| {
        let reported = t.spawn(|| {
            std::thread::sleep(Duration::from_millis(200));
            let reason = handle.reason().get();
            handle.signals().stop();
            handle.signals().wait_closed();
            reason
        });
        crate::run::run(standard_engine(s, Fails, handle.clone()), &handle);
        assert!(
            reported.join().expect("the other thread").is_some(),
            "nothing was reported"
        );
    });
}

/// A scheduler without requests whose copies are over after `left` looks.
struct Copies {
    left: u64,
    looks: Arc<AtomicU64>,
}

impl Scheduler<Fake> for Copies {
    fn schedule(
        &mut self,
        _: &mut Fake,
        _: &Clients,
        _: Vec<StepIdWire>,
        _: &[ReqIdWire],
    ) -> Result<NextIteration, String> {
        Err("an iteration with nobody served".into())
    }

    fn has_unfinished_copies(&mut self, _: &mut Fake) -> bool {
        self.looks.fetch_add(1, Ordering::AcqRel);
        self.left = self.left.saturating_sub(1);
        self.left > 0
    }
}

/// **With no request left, the loop asks for the copies in flight until they are over, and only
/// then sleeps for good.** One look is not enough: a session of two GPUs asks the second one only
/// after the first is done, and a copy there would otherwise stay open until the next client comes.
#[test]
fn with_nobody_there_the_loop_asks_until_the_copies_are_over() {
    for left in [1, 4] {
        let (handle, log) = (
            SessionHandle::new(100, std::thread::current(), Default::default()),
            Log::default(),
        );
        let (s, looks) = (Fake::new(&log, &[]), Arc::new(AtomicU64::new(0)));
        std::thread::scope(|t| {
            t.spawn(|| {
                // A busy machine may take long for the looks, so the test waits for them. A look
                // too many then has 200 ms to show.
                let start = std::time::Instant::now();
                while looks.load(Ordering::Acquire) < left
                    && start.elapsed() < Duration::from_secs(20)
                {
                    std::thread::sleep(Duration::from_millis(5));
                }
                std::thread::sleep(Duration::from_millis(200));
                let asked = looks.load(Ordering::Acquire);
                handle.signals().stop();
                handle.signals().wait_closed();
                assert_eq!(
                    asked, left,
                    "so many looks until all are over, and none behind"
                );
            });
            let scheduler = Copies {
                left,
                looks: Arc::clone(&looks),
            };
            crate::run::run(standard_engine(s, scheduler, handle.clone()), &handle);
        });
        assert_eq!(handle.reason().get(), None);
    }
}

/// A scheduler that keeps only the requests that a test lets it keep.
struct Has {
    has: Vec<ReqIdWire>,
    keeps: fn(u64) -> bool,
    /// In each of the first twenty iterations another request comes, and the one before it ends.
    busy: bool,
    iterations: u32,
    counts: Arc<crate::SchedulerMetrics>,
}

impl Scheduler<Fake> for Has {
    fn schedule(
        &mut self,
        s: &mut Fake,
        _: &Clients,
        new: Vec<StepIdWire>,
        gone: &[ReqIdWire],
    ) -> Result<NextIteration, String> {
        self.has.extend(
            new.iter()
                .map(|t| req(t.slot))
                .filter(|q| (self.keeps)(q.number)),
        );
        self.has.retain(|q| !gone.contains(q));
        self.iterations += 1;
        if self.busy && self.iterations < 20 {
            s.left
                .extend(self.has.iter().map(|q| q.number).filter(|n| *n >= 100));
            s.waits.push_back(100 + u64::from(self.iterations));
        }
        // At last the requests that it has end. After that the loop has none, unless one was lost.
        if self.iterations == 20 {
            s.left.extend(self.has.iter().map(|q| q.number));
        }
        if self.iterations == 40 {
            s.handle.iter().for_each(|l| l.signals().stop());
        }
        Ok(NextIteration::Now)
    }

    fn has(&self) -> Option<usize> {
        Some(self.has.len())
    }

    fn has_one(&self, q: ReqIdWire) -> bool {
        self.has.contains(&q)
    }

    fn counts(&self) -> Option<Arc<crate::SchedulerMetrics>> {
        Some(Arc::clone(&self.counts))
    }
}

/// **A request that the scheduler lost is ended, and the loop goes on for the others and then
/// sleeps.** Otherwise it would go round while the client waits, and the test would see forty
/// iterations.
#[test]
fn a_request_that_the_planner_lost_is_ended() {
    let served = |keeps: fn(u64) -> bool, busy: bool| {
        let (handle, log) = (
            SessionHandle::new(100, std::thread::current(), Default::default()),
            Log::default(),
        );
        let mut s = Fake::new(&log, &[1, 2, 3]);
        s.handle = Some(handle.clone());
        let counts = Arc::<crate::SchedulerMetrics>::default();
        let scheduler = Has {
            has: vec![],
            keeps,
            busy,
            iterations: 0,
            counts: Arc::clone(&counts),
        };
        let stop = handle.clone();
        // Stops a loop that sleeps. One that goes round stops at its fortieth iteration.
        let late = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            stop.signals().stop();
        });
        crate::run::run(standard_engine(s, scheduler, handle.clone()), &handle);
        late.join().expect("it stops the loop");
        let ends: Vec<_> = log
            .lock()
            .expect("no panic held it")
            .iter()
            .filter(|l| l.starts_with("end"))
            .cloned()
            .collect();
        (ends, counts.lost.load(Ordering::Relaxed))
    };
    // The loop also ends every request that is no longer live, as it does when a client left.
    let (ends, lost) = served(|_| true, false);
    assert_eq!((ends.join(", ").as_str(), lost), ("end 1, end 2, end 3", 0));
    let (ends, lost) = served(|q| q != 2, false);
    assert_eq!((ends[0].as_str(), lost), ("end 2", 1), "{ends:?}");
    // While a request ends in each iteration and the scheduler still counts it, the lost one is not
    // noticed. Later it is, and no other one is taken for lost.
    let (ends, lost) = served(|q| q != 2, true);
    assert!(
        ends.iter().any(|l| l == "end 2") && lost == 1,
        "{lost} lost: {ends:?}"
    );
    let (_, lost) = served(|_| true, true);
    assert_eq!(lost, 0);
}

/// When told to stop, it ends the streams, wakes the clients and closes, in this order, and there
/// is no reason to report.
#[test]
fn a_stop_ends_the_streams_then_closes() {
    let (log, why) = run(
        |_| {},
        |signals, _, _, _| {
            signals.stop();
            Ok(NextIteration::Now)
        },
    );
    assert_eq!(
        (log, why),
        (
            vec![
                "shutdown".into(),
                "woken, reason None, Draining".into(),
                "close".into()
            ],
            None
        )
    );
}

/// The clients are woken before the devices are closed, however long the close takes: this one goes
/// on only once a client was woken.
#[test]
fn the_clients_are_woken_before_a_slow_close() {
    let (log, why) = run(
        |s| s.slow = true,
        |signals, _, _, _| {
            signals.stop();
            Ok(NextIteration::Now)
        },
    );
    assert_eq!(
        log[1..],
        [
            "woken, reason None, Draining",
            "a client was woken before the close",
            "close"
        ]
    );
    assert_eq!((log[0].as_str(), why), ("shutdown", None));
}

/// Devices that do not come to rest are reported, though everything before went well.
#[test]
fn a_failed_close_is_a_reason() {
    let (log, why) = run(
        |s| s.closes = false,
        |signals, _, _, _| {
            signals.stop();
            Ok(NextIteration::Now)
        },
    );
    assert_eq!(log.last().map(String::as_str), Some("close"));
    assert!(why.is_some_and(|w| w.contains("did not come to rest")));
}

/// The session stops in an iteration. Whatever the scheduler returned, the loop reports the
/// session's own reason before any client is woken, and the fault of the close comes after it.
#[test]
fn a_stopped_session_reports_its_own_error() {
    for hides in [false, true] {
        let (log, why) = run(
            |s| s.closes = false,
            |_, s, _, _| {
                s.broken = Some(LOST);
                if hides {
                    Ok(NextIteration::Now)
                } else {
                    Err("a batch".into())
                }
            },
        );
        let says = if hides {
            LOST_SAYS.to_string()
        } else {
            format!("{LOST_SAYS} (a batch)")
        };
        assert_eq!(
            log,
            [
                "shutdown with a fault".into(),
                format!("woken, reason Some({says:?}), Failed"),
                "close".into()
            ]
        );
        assert!(why.is_some_and(|w| w.starts_with(&format!("{says}; then the devices did not"))));
    }
}

/// A session without requests stops while it looks for new ones: the loop ends at once, without a
/// scheduler iteration, and does not go to sleep.
#[test]
fn an_idle_session_that_stops_ends_the_loop() {
    let (tx, ended) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let idle = |s: &mut Fake| (s.breaks, s.waits) = (true, VecDeque::new());
        let _sent = tx.send(run(idle, |_, _, _, _| {
            Err("an iteration with nobody served".into())
        }));
    });
    let (log, why) = ended
        .recv_timeout(Duration::from_secs(20))
        .expect("the loop ends");
    assert_eq!(
        log,
        [
            "shutdown with a fault".into(),
            format!("woken, reason Some({LOST_SAYS:?}), Failed"),
            "close".into()
        ]
    );
    assert_eq!(why.as_deref(), Some(LOST_SAYS));
}

/// A scheduler that gives up, though the session works, ends every stream with a fault. Only the
/// session can do that, so it is told to give up.
#[test]
fn a_controller_that_fails_stops_the_session() {
    let (log, why) = run(|_| {}, |_, _, _, _| Err("nothing can go on".into()));
    assert_eq!(
        log,
        [
            "give up",
            "shutdown with a fault",
            "woken, reason Some(\"nothing can go on\"), Failed",
            "close"
        ]
    );
    assert_eq!(why.as_deref(), Some("nothing can go on"));
}

/// The scheduler is told once of a request whose client left, and the session was told to end it
/// before that.
#[test]
fn a_client_that_leaves_is_reported_once() {
    let mut iterations = Vec::new();
    let (log, why) = run(
        |_| {},
        |signals, s, new, gone| {
            iterations.push((new, gone.iter().map(|q| q.number).collect::<Vec<_>>()));
            match iterations.len() {
                1 => s.left.push(1),
                2 => s.waits.push_back(2),
                _ => signals.stop(),
            }
            Ok(NextIteration::Now)
        },
    );
    assert_eq!(
        iterations,
        [(vec![1], vec![]), (vec![], vec![1]), (vec![2], vec![])]
    );
    assert_eq!((log[0].as_str(), why), ("end 1", None));
}

/// With no request the loop runs no scheduler iteration and sleeps, and a notification wakes it. A
/// scheduler that returns [`NextIteration::After`] gets no iteration before that time, unless
/// somebody notifies the loop.
#[test]
fn it_sleeps_with_nothing_to_do() {
    let (handle, log) = (
        SessionHandle::new(100, std::thread::current(), Default::default()),
        Log::default(),
    );
    let iterations = AtomicU64::new(0);
    let s = Fake::new(&log, &[]);
    std::thread::scope(|t| {
        t.spawn(|| {
            std::thread::sleep(Duration::from_millis(100));
            let early = iterations.load(Ordering::Acquire);
            handle.signals().stop();
            handle.signals().wait_closed();
            assert_eq!(early, 0, "an iteration with nobody served");
        });
        drive(&handle, s, |s, _, _, _| {
            iterations.fetch_add(1, Ordering::AcqRel);
            s.left.clear();
            (Ok(NextIteration::After(Duration::from_secs(20))), None)
        });
    });
    // One request, and a scheduler that wants its next iteration much later: there is one iteration
    // until somebody notifies the loop.
    let (handle, log) = (
        SessionHandle::new(100, std::thread::current(), Default::default()),
        Log::default(),
    );
    let s = Fake::new(&log, &[1]);
    let done = |n: u64| {
        while iterations.load(Ordering::Acquire) < n {
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    std::thread::scope(|t| {
        t.spawn(|| {
            done(1);
            std::thread::sleep(Duration::from_millis(100));
            let early = iterations.load(Ordering::Acquire);
            handle.signals().notify();
            done(2);
            handle.signals().stop();
            assert_eq!(early, 1);
        });
        drive(&handle, s, |_, _, _, _| {
            iterations.fetch_add(1, Ordering::AcqRel);
            (Ok(NextIteration::After(Duration::from_secs(20))), None)
        });
    });
}

/// **Clients that asked are answered before the iteration if a batch is in flight, and after it if
/// none is**: then the devices wait for that iteration's launch. Every iteration answers them once.
#[test]
fn who_asked_is_answered_behind_a_launch_that_the_devices_wait_for() {
    for (runs, answered) in [(true, [1, 2, 3]), (false, [0, 1, 2])] {
        let (handle, log) = (
            SessionHandle::new(4, std::thread::current(), Default::default()),
            Log::default(),
        );
        let mut seen = vec![];
        let schedule = |_: &mut Fake, _: &Clients, _: Vec<StepIdWire>, _: &[ReqIdWire]| {
            seen.push(handle.signals().answers());
            if seen.len() == 3 {
                handle.signals().stop();
            }
            (Ok(NextIteration::Now), None)
        };
        let scheduler = Does {
            schedule,
            runs,
            begun: None,
        };
        crate::run::run(
            standard_engine(Fake::new(&log, &[1]), scheduler, handle.clone()),
            &handle,
        );
        assert_eq!(seen, answered, "a batch runs: {runs}");
    }
}

/// Runs the loop with 100 requests, of which the scheduler works on the first. The client of
/// request 90 leaves in iteration 3, and one more request comes in iteration `asks`. `most`: how
/// many requests the engine serves at once. Returns the iterations in which 90 was gone and in
/// which 200, the new one, came.
fn with_100_waiting(most: usize, asks: usize) -> (Option<usize>, Option<usize>) {
    let (handle, log) = (
        SessionHandle::new(most, std::thread::current(), Default::default()),
        Log::default(),
    );
    let s = Fake::new(&log, &(0..100).collect::<Vec<_>>());
    let (mut iteration, mut went, mut came) = (0, None, None);
    drive(&handle, s, |s: &mut Fake, _, new, gone| {
        iteration += 1;
        went = went.or(gone.contains(&req(90)).then_some(iteration));
        came = came.or(new.contains(&step(200)).then_some(iteration));
        if iteration == 3 {
            s.left.push(90);
        }
        if iteration == asks {
            s.waits.push_back(200);
        }
        if iteration == 40 {
            handle.signals().stop();
        }
        (
            Ok(NextIteration::Now),
            Some(if iteration == 1 { vec![req(0)] } else { vec![] }),
        )
    });
    (went, came)
}

/// An iteration checks 16 of the waiting requests. So with 99 of them, one whose client left is
/// gone within 7 iterations, and not in the very next one, which would mean that all are checked.
#[test]
fn a_waiting_client_that_left_goes_within_its_iterations() {
    let (went, _) = with_100_waiting(1000, 0);
    assert!(
        went.is_some_and(|t| (5..=3 + 99_usize.div_ceil(LOOKS)).contains(&t)),
        "{went:?}"
    );
}

/// If as many requests are there as are served at once, the loop checks all of them before it
/// admits any: the one that left has made room when the next one comes.
#[test]
fn with_every_place_taken_who_left_goes_before_the_next_comes() {
    assert_eq!(with_100_waiting(100, 3), (Some(4), Some(4)));
}

/// **A session that holds [`crate::live_for`] requests refuses none, even if every client
/// leaves right after the loop's check** and as many others come in the same iteration. The control
/// holds only as many as the frontend serves, and refuses all of the new ones.
#[test]
fn clients_that_come_as_others_leave_are_not_refused() {
    let refused = |room: usize| {
        let (handle, log) = (
            SessionHandle::new(4, std::thread::current(), Default::default()),
            Log::default(),
        );
        let mut s = Fake::new(&log, &[0, 1, 2, 3]);
        (s.room, s.between) = (room, Some((vec![0, 1, 2, 3], vec![10, 11, 12, 13])));
        let (mut iteration, mut refused) = (0, vec![]);
        drive(&handle, s, |s: &mut Fake, _, _, _| {
            iteration += 1;
            refused = s.refused.clone();
            if iteration == 3 {
                handle.signals().stop();
            }
            (Ok(NextIteration::Now), None)
        });
        refused
    };
    assert_eq!(refused(crate::live_for(4)), [0; 0]);
    assert_eq!(
        refused(4),
        [10, 11, 12, 13],
        "control: no room beside those that left"
    );
}

/// Set in the child process that the next test starts, to how the state is lost.
const CHILD: &str = "CORAL_TEST_LOST_STATE";

/// Loses the state as `how` says. A client waits for its answer all the while, and nothing in this
/// process would ever wake it.
fn lose_the_state(how: &str) {
    let signals = SessionSignals::new(std::thread::current());
    std::thread::scope(|t| {
        t.spawn(|| signals.wait_answer(|| None::<u32>));
        let mut iterations = 0;
        run(
            |s| {
                s.panics = match how {
                    "at close" => Panics::AtClose,
                    "at shutdown" => Panics::AtShutdown,
                    _ => Panics::Never,
                }
            },
            |loop_signals, s, _, _| {
                iterations += 1;
                if iterations > 1 {
                    // The loop went on. This has an exit code of its own, since a later iteration
                    // could still end in the abort.
                    std::process::exit(3);
                }
                if s.panics != Panics::Never {
                    loop_signals.stop();
                    return Ok(NextIteration::Now);
                }
                assert!(how != "by the controller", "told to panic");
                s.broken = Some(FaultWire::Panicked);
                assert!(how != "thrown", "a call that panics");
                Ok(NextIteration::Now)
            },
        );
        std::process::exit(4);
    });
}

/// The session's thread panics, in the scheduler or in a call of the session, or a call's panic was
/// caught and its state is lost. Then nobody can end the clients' streams or wake those that wait,
/// so the process aborts, which closes every connection. No panic hook is set here: this tests the
/// second safeguard, which works without one. The child process runs this same test, and it is the
/// one that aborts.
#[test]
fn a_lost_state_aborts_the_process() {
    if let Ok(how) = std::env::var(CHILD) {
        return lose_the_state(&how);
    }
    for how in [
        "by the controller",
        "thrown",
        "caught",
        "at shutdown",
        "at close",
    ] {
        let status = run_again(
            "step_loop::tests::a_lost_state_aborts_the_process",
            CHILD,
            how,
        );
        let status =
            status.unwrap_or_else(|| panic!("{how}: the process hangs, and its clients with it"));
        assert_eq!(
            std::os::unix::process::ExitStatusExt::signal(&status),
            Some(6),
            "{how}: {status:?}"
        );
    }
}

/// A scheduler names a request twice, one that it began before, and one that nobody knows. Each
/// request begins once.
#[test]
fn a_request_begins_once() {
    let (handle, log) = (
        SessionHandle::new(100, std::thread::current(), Default::default()),
        Log::default(),
    );
    let s = Fake::new(&log, &[1, 2, 3]);
    let (mut iteration, mut seen) = (0, Vec::new());
    drive(&handle, s, |_: &mut Fake, _, _, _| {
        iteration += 1;
        seen.push(handle.counts());
        if iteration == 3 {
            handle.signals().stop();
        }
        (Ok(NextIteration::Now), Some([1, 1, 2, 9].map(req).into()))
    });
    assert_eq!(seen, [(0, 3), (2, 1), (2, 1)]);
}

/// **A noted wake-up is not lost when no iteration follows**: at a stop, when the scheduler fails,
/// and before the loop goes to sleep without requests. The client's output is in its stream
/// already, and nobody else would wake it.
#[test]
fn an_owed_wake_is_not_lost() {
    for ends in ["stop", "error", "sleep"] {
        let (handle, log) = (
            SessionHandle::new(100, std::thread::current(), Default::default()),
            Log::default(),
        );
        let clients = handle.clients();
        const OWED: WaitingClient = WaitingClient(8);
        clients.put(
            OWED,
            Waker::from(Arc::new(Client {
                log: log.clone(),
                handle: handle.clone(),
            })),
        );
        clients.put(SLEEPER, Waker::noop().clone());
        let woken = || {
            log.lock()
                .expect("no panic held it")
                .iter()
                .filter(|l| l.starts_with("woken"))
                .count()
        };
        let s = Fake::new(&log, if ends == "sleep" { &[] } else { &[1] });
        if ends == "sleep" {
            clients.owe([OWED]);
        }
        std::thread::scope(|t| {
            if ends == "sleep" {
                t.spawn(|| {
                    std::thread::sleep(Duration::from_millis(100));
                    let early = woken();
                    handle.signals().stop();
                    assert_eq!(early, 1, "before it sleeps");
                });
            }
            drive(&handle, s, |_, clients, _, _| {
                clients.owe([OWED]);
                handle.signals().stop();
                (
                    if ends == "stop" {
                        Ok(NextIteration::Now)
                    } else {
                        Err("told to fail".into())
                    },
                    None,
                )
            });
        });
        assert_eq!(woken(), 1, "{ends}");
    }
}

/// The last request is over, and its client held its list when the last tokens came: the loop
/// returns until they are out, and does not sleep before that.
#[test]
fn the_last_tokens_of_the_last_request_are_not_left_behind() {
    let (tx, ended) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _sent = tx.send(run(
            |_| {},
            |_, s, _, gone| {
                match gone {
                    [] => s.left.push(1),
                    _ => s.kept = Some(3),
                }
                Ok(NextIteration::Now)
            },
        ));
    });
    let (log, why) = ended
        .recv_timeout(Duration::from_secs(20))
        .expect("the tokens go out, and the loop ends");
    assert_eq!(
        log[..5],
        [
            "end 1",
            "tokens wait",
            "tokens wait",
            "tokens wait",
            "woken, reason None, Draining"
        ]
    );
    assert_eq!(why, None);
}

/// **A client's thread that is suspended while it holds its list does not hold up the server's
/// end**: the engine tries 2,000 times, a millisecond apart, and then the devices are closed
/// without it. A client that gives its list back is told of its end, and the tries stop. The test
/// counts the tries, since the time that a busy machine takes for them says nothing.
#[test]
fn a_client_that_never_gives_its_list_back_holds_up_no_end() {
    for (asked, waits, least) in [(3, 3, 0), (u32::MAX, 2_000, 1_900)] {
        let since = std::time::Instant::now();
        let (tx, ended) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _sent = tx.send(run(
                move |s| s.kept = Some(asked),
                |signals, _, _, _| {
                    signals.stop();
                    Ok(NextIteration::Now)
                },
            ));
        });
        let (log, why) = ended
            .recv_timeout(Duration::from_secs(60))
            .expect("the devices close without it");
        // It really pauses between the tries.
        let ms = since.elapsed().as_millis();
        assert!(ms >= least, "{asked}: {ms} ms");
        assert_eq!(log.iter().filter(|l| *l == "tokens wait").count(), waits);
        assert_eq!((log.last().map(String::as_str), why), (Some("close"), None));
    }
}
