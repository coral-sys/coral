//! The served engine over sessions that admit nobody: how it starts and ends, and what a panic
//! does. Each engine has a thread of its own.
use super::*;
use crate::clients::Clients;
use crate::fake::{LOST, LOST_SAYS};
use crate::scheduler::{NextIteration, Scheduler};
use crate::standard_engine;
use coral_runtime_executor::{Executor, ItemStream};
use coral_frontend_traits::{Frontend, Listen, OutputStream, ServeFault, Stopped, WakeOn};
use coral_runtime_requests::tensor::of_u32s;
use coral_runtime_requests::{
    AdmittedWire, FaultWire, IntKind, NamedTensorWire, ReqIdWire, RuleInfo, ServerEndReason,
    StepIdWire, StreamItemWire, TensorCodecWire, TensorDataWire, WaitingClient,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::Waker;
use std::time::Duration;

/// Longer than any answer takes.
const LONG: Duration = Duration::from_secs(20);

/// The decode rule that the sessions here serve.
const RULE: &str = "test/one";
/// A prompt that begins with this token makes the asking thread panic.
const PANICS: u32 = 66;
/// A prompt that begins with this token never gets an answer.
const SILENT: u32 = 67;

/// A queue that refuses every request as busy, at once. It records what it was asked if there is a
/// probe.
pub(crate) struct Refuses(Option<Arc<QuietProbe>>);

/// The refusal. `None`: no answer.
pub(crate) struct Refusal(Option<SubmitErrorWire>);

/// The stream of an admitted request. There is none here.
pub(crate) enum Never {}

impl RequestQueue for Refuses {
    type Answer = Refusal;

    fn ask(&self, r: RequestWire) -> Refusal {
        let first =
            coral_runtime_requests::tensor::words(&r.inputs[0].data).and_then(|mut w| w.next());
        assert!(first != Some(PANICS.into()), "told to panic");
        if let Some(probe) = &self.0 {
            probe.asked.lock().expect("no panic held it").push(r);
        }
        Refusal((first != Some(SILENT.into())).then_some(SubmitErrorWire::Busy))
    }
}

impl PendingAdmission for Refusal {
    type Stream = Never;

    fn take(&mut self) -> Option<Result<Never, SubmitErrorWire>> {
        self.0.take().map(Err)
    }

    fn give_up(self) {}
}

impl ItemStream for Never {
    fn try_next(&mut self) -> Option<StreamItemWire> {
        match *self {}
    }

    fn wake_on(&mut self, _: WaitingClient) {
        match *self {}
    }

    fn stop(self, _: u32) {
        match self {}
    }
}

/// What a test tells a session, and what the session tells the test.
#[derive(Default)]
struct QuietProbe {
    /// The requests that its queue was asked, as they arrived.
    asked: Mutex<Vec<RequestWire>>,
    /// A device fails: the session reports it from then on.
    fails: AtomicBool,
    closed: AtomicBool,
    /// Its devices do not come to rest when it closes.
    stuck: AtomicBool,
    /// While `hangs` is set, the call that admits requests does not return, and `hanging` says that
    /// it was made.
    hangs: AtomicBool,
    hanging: AtomicBool,
    /// While this is set it closes and does not get to the end.
    closes: AtomicBool,
}

/// A session without requests.
struct Quiet(Arc<QuietProbe>);

fn info() -> ModelInfo {
    ModelInfo {
        name: b"m".to_vec(),
        rules: vec![RuleInfo {
            id: RULE.into(),
            words: vec![],
        }],
        max_request_tokens: 64,
        width: 1,
    }
}

impl Executor for Quiet {
    no_batches!();

    type Client = Refuses;
    type Closed = ();

    fn intake(&self) -> Option<Refuses> {
        Some(Refuses(Some(Arc::clone(&self.0))))
    }

    fn model_info(&self) -> Option<ModelInfo> {
        Some(info())
    }

    fn admit_waiting(&mut self) -> AdmittedWire {
        while self.0.hangs.load(Ordering::Acquire) {
            self.0.hanging.store(true, Ordering::Release);
            std::thread::sleep(Duration::from_millis(1));
        }
        self.0.hanging.store(false, Ordering::Release);
        AdmittedWire {
            requests: Vec::new(),
            wake: Vec::new(),
        }
    }

    fn request_of(&self, _: StepIdWire) -> Option<ReqIdWire> {
        None
    }

    fn is_live(&self, _: ReqIdWire) -> bool {
        false
    }

    fn end_request(&mut self, _: ReqIdWire, _: ServerEndReason) -> Option<WaitingClient> {
        None
    }

    fn deliver_tokens(&mut self, _: &mut Vec<WaitingClient>) -> bool {
        true
    }

    fn broken(&self) -> Option<FaultWire> {
        self.0.fails.load(Ordering::Acquire).then_some(LOST)
    }

    fn give_up(&mut self) {}

    fn shutdown(&mut self, _: ServerEndReason) -> Vec<WaitingClient> {
        Vec::new()
    }

    fn close(self) -> Result<(), FaultWire> {
        while self.0.closes.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }
        self.0.closed.store(true, Ordering::Release);
        match self.0.stuck.load(Ordering::Acquire) {
            true => Err(LOST),
            false => Ok(()),
        }
    }
}

/// A scheduler that does nothing.
struct Idle;

impl<S> Scheduler<S> for Idle {
    fn schedule(
        &mut self,
        _: &mut S,
        _: &Clients,
        _: Vec<StepIdWire>,
        _: &[ReqIdWire],
    ) -> Result<NextIteration, String> {
        Ok(NextIteration::Now)
    }
}

fn quiet() -> (Arc<QuietProbe>, ServedEngine<Refuses>) {
    quiet_reporting(RequestReports::default())
}

fn quiet_reporting(reports: RequestReports) -> (Arc<QuietProbe>, ServedEngine<Refuses>) {
    let probe = Arc::<QuietProbe>::default();
    (
        Arc::clone(&probe),
        ServedEngine::start_reporting(1, reports, |handle| {
            standard_engine(Quiet(probe), Idle, handle)
        })
        .expect("a thread"),
    )
}

fn request(first: u32) -> RequestWire {
    let prompt = NamedTensorWire {
        name: "prompt".into(),
        data: of_u32s(&[first]),
    };
    RequestWire {
        inputs: vec![prompt],
        params: vec![],
        rule: 0,
        label: 0,
    }
}

/// Why a request was refused, as its client reads it.
type Got = SubmitErrorWire;

/// A client's request, and where its handler puts the answer.
type Ask = (RequestWire, mpsc::Sender<Got>);

/// A frontend without a network: it takes requests from a channel and handles each on a thread of
/// its own, as the HTTP frontend handles its connections. It ends when nobody can ask any more.
struct Desk(mpsc::Receiver<Ask>);

impl Frontend for Desk {
    fn serve<E: EngineClient + 'static>(self, engine: E, _: Listen) -> Result<Stopped, ServeFault>
    where
        E::Stream: WakeOn<Waker> + 'static,
    {
        let engine = Arc::new(engine);
        for (r, reply) in self.0 {
            let engine = Arc::clone(&engine);
            std::thread::spawn(move || {
                let got = engine
                    .submit(r)
                    .map(|mut s| s.try_next())
                    .expect_err("nobody is let in");
                // The client may be gone.
                let _sent = reply.send(got);
            });
        }
        Ok(Stopped::Finished)
    }
}

const NOWHERE: Listen = Listen {
    host: [127, 0, 0, 1],
    port: 0,
};

/// What the client of a prompt that begins with `first` gets. `None`: its handler died.
fn ask(desk: &mpsc::Sender<Ask>, first: u32) -> Option<Got> {
    let (reply, got) = mpsc::channel();
    desk.send((request(first), reply)).ok()?;
    got.recv_timeout(LONG).ok()
}

/// **A request reaches the session's queue exactly as the frontend made it**: every input and
/// parameter with its name, number format, shape and bytes, in order, and the decode rule. Only the
/// label is the server's. This
/// also holds when the server writes a record log, which reads the inputs on the way.
#[test]
fn a_request_reaches_the_session_whole() {
    let of = |codec, shape: &[u64], bytes: &[u8]| TensorDataWire {
        codec,
        shape: shape.into(),
        bytes: bytes.into(),
    };
    let named = |name: &str, data| NamedTensorWire {
        name: name.into(),
        data,
    };
    // No two fields are equal, so none can pass for another.
    let asked = |n: u8| RequestWire {
        inputs: vec![
            named("prompt", of_u32s(&[5, 6, 7 + u32::from(n)])),
            named(
                "image",
                of(TensorCodecWire::Table(3), &[2, 1, 3], &[n, 1, 2, 3, 4, 5]),
            ),
        ],
        params: vec![
            named("max_new", of_u32s(&[9])),
            named(
                "sampling",
                of(TensorCodecWire::Table(1), &[2], &[0, 0, 0, 63, n, 7, 8, 9]),
            ),
            named(
                "seed",
                of(
                    TensorCodecWire::Int(IntKind::U64),
                    &[],
                    &[1, 2, 3, 4, 5, 6, 7, n],
                ),
            ),
            named("stop", of_u32s(&[])),
        ],
        rule: 40 + u64::from(n),
        // The server gives its own, counted from 0.
        label: u64::from(n) - 1,
    };
    for logged in [false, true] {
        let log = logged.then(|| RecordLog::to(|_| [0; 32], std::io::sink()));
        let (probe, engine) = quiet_reporting(RequestReports {
            log,
            ..RequestReports::default()
        });
        for n in 1..=2 {
            let asked = RequestWire {
                label: 77,
                ..asked(n)
            };
            assert_eq!(
                engine.submit(asked).err(),
                Some(SubmitErrorWire::Busy),
                "logged {logged}"
            );
        }
        assert_eq!(
            *probe.asked.lock().expect("no panic held it"),
            [1, 2].map(asked),
            "logged {logged}"
        );
    }
}

/// **A panic in a handler does not end the server.** The handler of one request panics inside its
/// call of the engine. Its client gets nothing, and the clients before and after it get their
/// answers. The server ends when the frontend does, and closes the session.
#[test]
fn a_panic_in_a_handler_does_not_end_the_server() {
    let (probe, engine) = quiet();
    let (desk, asks) = mpsc::channel();
    let server = std::thread::spawn(move || engine.serve(Desk(asks), NOWHERE));
    assert_eq!(
        [1, PANICS, 2].map(|w| ask(&desk, w)),
        [Some(Got::Busy), None, Some(Got::Busy)]
    );
    drop(desk);
    assert_eq!(
        server.join().expect("the server's thread"),
        Ok(Stopped::Finished)
    );
    assert!(probe.closed.load(Ordering::Acquire));
}

/// **That a server serves no more is told before its session has closed**: here the close goes on
/// only once it was told, so a server that tells it behind the close never ends.
#[test]
fn a_server_tells_that_it_stopped_before_it_has_closed() {
    let (probe, engine) = quiet();
    probe.closes.store(true, Ordering::Release);
    let (desk, asks) = mpsc::channel();
    let (tx, ended) = mpsc::channel();
    let of_close = Arc::clone(&probe);
    std::thread::spawn(move || {
        let told = |why: &Stopped| {
            assert_eq!(*why, Stopped::Finished);
            assert!(!of_close.closed.load(Ordering::Acquire));
            of_close.closes.store(false, Ordering::Release);
        };
        let _told = tx.send(engine.serve_telling(Desk(asks), NOWHERE, told));
    });
    drop(desk);
    let ended = ended.recv_timeout(LONG);
    // So that the engine's thread ends in any case.
    probe.closes.store(false, Ordering::Release);
    assert_eq!(ended, Ok(Ok(Stopped::Finished)));
    assert!(probe.closed.load(Ordering::Acquire));
}

/// **If the session stops by itself, the server ends**, though its frontend does not: a client that
/// waits for its answer is told, the session is closed, and `serve` returns the reason.
#[test]
fn a_session_that_stops_ends_the_server() {
    let (probe, engine) = quiet();
    let (desk, asks) = mpsc::channel();
    let (tx, server) = mpsc::channel();
    std::thread::spawn(move || {
        let _told = tx.send(engine.serve(Desk(asks), NOWHERE));
    });
    assert_eq!(ask(&desk, 1), Some(Got::Busy));
    probe.fails.store(true, Ordering::Release);
    assert_eq!(ask(&desk, SILENT), Some(Got::Faulted));
    let ended = server.recv_timeout(LONG).expect("the server ends");
    assert_eq!(ended, Err(LOST_SAYS.into()));
    assert!(probe.closed.load(Ordering::Acquire));
}

/// Its drop never returns, as a session's may not while half of an exchange between two devices is
/// outstanding.
struct NeverReturns;

impl Drop for NeverReturns {
    fn drop(&mut self) {
        loop {
            std::thread::park();
        }
    }
}

/// A session whose first call takes its state and panics.
struct Panics(Option<NeverReturns>);

impl Executor for Panics {
    no_batches!();

    type Client = Refuses;
    type Closed = ();

    fn intake(&self) -> Option<Refuses> {
        Some(Refuses(None))
    }

    fn model_info(&self) -> Option<ModelInfo> {
        Some(info())
    }

    fn admit_waiting(&mut self) -> AdmittedWire {
        let _state = self.0.take();
        panic!("told to panic");
    }

    fn request_of(&self, _: StepIdWire) -> Option<ReqIdWire> {
        None
    }

    fn is_live(&self, _: ReqIdWire) -> bool {
        false
    }

    fn end_request(&mut self, _: ReqIdWire, _: ServerEndReason) -> Option<WaitingClient> {
        None
    }

    fn deliver_tokens(&mut self, _: &mut Vec<WaitingClient>) -> bool {
        true
    }

    fn broken(&self) -> Option<FaultWire> {
        self.0.is_none().then_some(FaultWire::Panicked)
    }

    fn give_up(&mut self) {}

    fn shutdown(&mut self, _: ServerEndReason) -> Vec<WaitingClient> {
        Vec::new()
    }

    fn close(self) -> Result<(), FaultWire> {
        Ok(())
    }
}

/// Set in the child process that the next test starts.
const CHILD: &str = "CORAL_TEST_PANIC_IN_A_CALL";

/// **A panic in a call of the session ends the process at once**, though the drop of the session's
/// state never returns. The client that waits for its answer then loses its connection. The child
/// process runs this same test, and it is the one that aborts.
#[test]
fn a_panic_in_a_call_ends_the_process_before_its_state_is_dropped() {
    if std::env::var_os(CHILD).is_some() {
        let engine = ServedEngine::start(1, |handle| {
            standard_engine(Panics(Some(NeverReturns)), Idle, handle)
        });
        let engine = engine.expect("a thread");
        // This is never answered.
        drop(engine.submit(request(SILENT)));
        std::process::exit(4);
    }
    let status = run_again(
        "engine::tests::a_panic_in_a_call_ends_the_process_before_its_state_is_dropped",
        CHILD,
        "1",
    );
    let status = status.expect("the process hangs in the drop of the session's state");
    assert_eq!(
        std::os::unix::process::ExitStatusExt::signal(&status),
        Some(6),
        "{status:?}"
    );
}

/// Runs only the test `name` of this program, in a child process in which `var` is set to `value`.
/// `None`: it had not ended after 10,000 looks, 2 ms apart, and was killed.
pub(crate) fn run_again(name: &str, var: &str, value: &str) -> Option<std::process::ExitStatus> {
    run_with(name, var, value, std::process::Stdio::inherit())
}

/// [`run_again`], with a standard error that nobody reads.
pub(crate) fn run_unread(name: &str, var: &str, value: &str) -> Option<std::process::ExitStatus> {
    run_with(name, var, value, std::process::Stdio::piped())
}

fn run_with(
    name: &str,
    var: &str,
    value: &str,
    errors: std::process::Stdio,
) -> Option<std::process::ExitStatus> {
    let mut child =
        std::process::Command::new(std::env::current_exe().expect("this test's program"))
            .args(["--exact", name, "--nocapture"])
            .env(var, value)
            .stderr(errors)
            .spawn()
            .expect("a process");
    for _ in 0..10_000 {
        if let Some(status) = child.try_wait().expect("its state") {
            return Some(status);
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    child.kill().and_then(|()| child.wait()).expect("it ends");
    None
}

/// Whether `what` becomes true within 10,000 looks, 2 ms apart.
fn comes_true(what: impl Fn() -> bool) -> bool {
    (0..10_000).any(|_| what() || (std::thread::sleep(Duration::from_millis(2)), false).1)
}

/// What `engine` says of its health, asked on a thread of its own. `None`: it did not answer in
/// time.
fn health_of(engine: &Arc<ServedEngine<Refuses>>) -> Option<Health> {
    let (engine, (said, probe)) = (Arc::clone(engine), mpsc::channel());
    std::thread::spawn(move || said.send(engine.health()).is_ok());
    probe.recv_timeout(LONG).ok()
}

/// **`health` answers while the session's thread hangs in a step, and says that the engine failed
/// once the step is late.** If the step ends well after all, the engine serves again, as on one
/// GPU, where nothing is aborted. A late step counts for more than a stop. The control is an engine
/// that was not told how to ask for a late step: it says all the while that it serves.
#[test]
fn health_is_told_while_a_step_hangs() {
    let (probe, engine) = quiet();
    let late = Arc::new(AtomicBool::new(false));
    let asks = Arc::clone(&late);
    let engine = Arc::new(engine.with_late_step(move || asks.load(Ordering::Acquire)));
    let (other, control) = quiet();
    let control = Arc::new(control);
    for (probe, engine) in [(&probe, &engine), (&other, &control)] {
        probe.hangs.store(true, Ordering::Release);
        // The request wakes the loop, which then hangs.
        assert_eq!(
            engine.submit(request(1)).map(drop),
            Err(SubmitErrorWire::Busy)
        );
        assert!(comes_true(|| probe.hanging.load(Ordering::Acquire)));
        assert_eq!(
            health_of(engine),
            Some(Health::Serving),
            "a step within its limit"
        );
    }
    late.store(true, Ordering::Release);
    assert_eq!(
        (health_of(&engine), health_of(&control)),
        (Some(Health::Failed), Some(Health::Serving))
    );
    // The step ends well.
    probe.hangs.store(false, Ordering::Release);
    late.store(false, Ordering::Release);
    assert!(comes_true(|| !probe.hanging.load(Ordering::Acquire)));
    assert_eq!(health_of(&engine), Some(Health::Serving));
    // The next one is late while the server is told to stop.
    probe.hangs.store(true, Ordering::Release);
    assert_eq!(
        engine.submit(request(1)).map(drop),
        Err(SubmitErrorWire::Busy)
    );
    assert!(comes_true(|| probe.hanging.load(Ordering::Acquire)));
    engine.shutdown();
    assert_eq!(health_of(&engine), Some(Health::Draining));
    late.store(true, Ordering::Release);
    assert_eq!(health_of(&engine), Some(Health::Failed));
    probe.hangs.store(false, Ordering::Release);
    other.hangs.store(false, Ordering::Release);
}

/// `health` tells a requested stop from a failure: a device that fails, and devices that do not
/// come to rest at the close.
#[test]
fn health_tells_a_drain_from_a_failure() {
    let (_, engine) = quiet();
    assert_eq!(engine.health(), Health::Serving);
    engine.shutdown();
    assert_eq!(engine.health(), Health::Draining, "at once");
    let (probe, engine) = quiet();
    probe.fails.store(true, Ordering::Release);
    assert_eq!(
        engine.submit(request(1)).map(drop),
        Err(SubmitErrorWire::Busy)
    );
    assert!(comes_true(|| engine.health() == Health::Failed));
    let (probe, engine) = quiet();
    probe.stuck.store(true, Ordering::Release);
    engine.shutdown();
    assert!(comes_true(|| engine.health() == Health::Failed));
}

/// A session that is not served is closed all the same: when no thread can be started, and when the
/// session had stopped before. The error also has the fault of the close.
#[test]
fn a_session_that_is_not_served_is_closed() {
    let probe = || Arc::new(QuietProbe::default());
    // No system gives a stack of this size.
    let thread = || std::thread::Builder::new().stack_size(1 << 60);
    for closes in [true, false] {
        let t = probe();
        t.stuck.store(!closes, Ordering::Release);
        let made = ServedEngine::start_on(thread(), 1, RequestReports::default(), |handle| {
            standard_engine(Quiet(Arc::clone(&t)), Idle, handle)
        });
        let not = made.err().expect("no such thread");
        assert_eq!(not.not_at_rest, !closes, "{not:?}");
        let why = not.why;
        assert!(why.starts_with("no thread for the loop: "), "{why}");
        assert_eq!(
            why.ends_with(&format!("; then the session did not close: {LOST_SAYS}")),
            !closes,
            "{why}"
        );
        assert!(t.closed.load(Ordering::Acquire));
    }
    for (not_at_rest, why) in [
        (false, LOST_SAYS.into()),
        (
            true,
            format!("{LOST_SAYS}; then the session did not close: {LOST_SAYS}"),
        ),
    ] {
        let t = probe();
        t.fails.store(true, Ordering::Release);
        t.stuck.store(not_at_rest, Ordering::Release);
        let not = ServedEngine::start(1, |handle| {
            standard_engine(Quiet(Arc::clone(&t)), Idle, handle)
        })
        .err();
        assert_eq!(not, Some(NoLoop { why, not_at_rest }));
        assert!(t.closed.load(Ordering::Acquire));
    }
}

/// An engine that turns out after the start not to be servable says why, and then what went wrong
/// as the session closed.
#[test]
fn a_session_that_is_not_served_after_all_is_closed_and_heard() {
    for (stuck, more) in [
        (false, String::new()),
        (
            true,
            format!("; then the devices did not come to rest when the session closed: {LOST_SAYS}"),
        ),
    ] {
        let (probe, engine) = quiet();
        probe.stuck.store(stuck, Ordering::Release);
        let reason = engine.stop_reason();
        assert_eq!(
            engine.refuse("the port is taken".into()),
            format!("the port is taken{more}")
        );
        assert_eq!(reason.not_at_rest(), stuck);
        assert!(probe.closed.load(Ordering::Acquire));
    }
}
