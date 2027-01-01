//! The clients' end of an engine that runs on a thread of its own. It knows the engine only as an
//! [`Engine`], whoever wrote it.
use crate::clients::{ClientStream, Place};
use crate::counts::EngineCounts;
use crate::session_handle::SessionHandle;
use coral_runtime_executor::{PendingAdmission, RequestQueue, Engine};
use crate::labels::RequestReports;
use crate::record_log::RecordLog;
use crate::run::run;
use crate::stop_reason::{words, StopReason};
use coral_frontend_traits::{EngineCount, EngineClient, ProposedTokens, Health, Metrics};
use coral_runtime_requests::{ModelInfo, RequestWire, ServerEndReason, SubmitErrorWire};
use std::sync::mpsc;
use std::thread::JoinHandle;

/// A served engine: a thread of its own owns the engine and polls it, and frontends send their
/// requests here. Dropping it stops the engine and waits for that thread, but for one that
/// [`ServedEngine::serve`] gave to a frontend: there `serve` waits. `Q` is the queue that the
/// engine gives its clients.
///
/// A panic on the engine's thread aborts the process: nobody could tell the waiting clients that
/// their streams ended, and an abort closes every connection. A panic on another thread, such as a
/// frontend's, ends only the request that it was handling.
pub struct ServedEngine<Q> {
    queue: Q,
    /// What it shares with the engine's thread.
    handle: SessionHandle,
    info: ModelInfo,
    pub(crate) thread: Option<JoinHandle<()>>,
    /// Whether a step has run past its time limit.
    late: Box<dyn Fn() -> bool + Send + Sync>,
    /// The version of the devices' driver, if the server was not tested on it.
    untested_driver: Option<String>,
}

/// An answer that a client waits for. If the client stops waiting, also by a panic, this gives the
/// answer up, so that no request runs without a client.
struct Waits<A: PendingAdmission>(Option<A>);

impl<A: PendingAdmission> Waits<A> {
    fn take(&mut self) -> Option<Result<A::Stream, SubmitErrorWire>> {
        let answered = self.0.as_mut()?.take()?;
        self.0 = None;
        Some(answered)
    }
}

impl<A: PendingAdmission> Drop for Waits<A> {
    fn drop(&mut self) {
        if let Some(a) = self.0.take() {
            a.give_up();
        }
    }
}

/// Why an engine is not served. It has been closed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoLoop {
    /// The reason, followed by the fault of the close if that failed.
    pub why: String,
    /// The close failed: the devices did not come to rest. The same as [`StopReason::not_at_rest`]
    /// for an engine that was served.
    pub not_at_rest: bool,
}

impl std::fmt::Display for NoLoop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.why)
    }
}

/// Closes an engine that will not be served, because of `why`.
fn refused(engine: impl Engine, why: &str) -> NoLoop {
    match engine.close(ServerEndReason::Stopped) {
        Ok(_at_rest) => NoLoop {
            why: why.into(),
            not_at_rest: false,
        },
        Err(fault) => NoLoop {
            why: format!("{why}; then the session did not close: {}", words(fault)),
            not_at_rest: true,
        },
    }
}

/// **How many requests a session must be able to hold so that it refuses none from a frontend that
/// has at most `most` in it.** Twice as many: a client that leaves frees its place in the frontend
/// at once, but its request stays in the session until the loop next checks it. If the session
/// holds `most` requests or more, the loop checks all of them, so at most `most` remain, and at
/// most `most` others can come from the frontend in the same iteration. If it holds fewer, those
/// others fit beside them.
pub const fn live_for(most: usize) -> usize {
    most.saturating_mul(2)
}

impl<Q: RequestQueue> ServedEngine<Q> {
    /// Serves the engine that `make` returns, on a thread of its own: a
    /// [`standard_engine`](crate::standard_engine) around a session, or an engine of another
    /// design, which wakes its clients through the [`SessionHandle`] that `make` gets.
    ///
    /// `most` is how many requests may be in the engine at once, those that wait among them
    /// ([`ServedEngine::most`]); the frontend refuses further ones. The engine must be able to hold
    /// [`live_for`]`(most)` requests, or it refuses some that the frontend let in.
    ///
    /// `Err`: the thread cannot be started, or the engine has already stopped or names no model.
    /// The engine is closed then, and the error says whether that failed too.
    pub fn start<E>(most: usize, make: impl FnOnce(SessionHandle) -> E) -> Result<Self, NoLoop>
    where
        E: Engine<Client = Q> + Send + 'static,
    {
        Self::start_reporting(most, RequestReports::default(), make)
    }

    /// [`ServedEngine::start`], for a server that reports its requests in `reports`.
    pub fn start_reporting<E>(
        most: usize,
        reports: RequestReports,
        make: impl FnOnce(SessionHandle) -> E,
    ) -> Result<Self, NoLoop>
    where
        E: Engine<Client = Q> + Send + 'static,
    {
        Self::start_on(std::thread::Builder::new(), most, reports, make)
    }

    /// [`ServedEngine::start`], on a thread that `thread` makes.
    fn start_on<E>(
        thread: std::thread::Builder,
        most: usize,
        reports: RequestReports,
        make: impl FnOnce(SessionHandle) -> E,
    ) -> Result<Self, NoLoop>
    where
        E: Engine<Client = Q> + Send + 'static,
    {
        crate::guard::watch();
        // The thread starts before the engine is made, since the engine's handle needs the thread
        // that it wakes. The engine is handed over once it is made: if there is no thread, it is
        // still here to be closed. If no engine comes, the thread ends.
        let (give, take) = mpsc::sync_channel::<(E, SessionHandle)>(1);
        let thread = thread
            .name(crate::guard::SESSION_THREAD.into())
            .spawn(move || {
                let Ok((engine, handle)) = take.recv() else {
                    return;
                };
                run(engine, &handle);
            });
        let handle = SessionHandle::new(
            most,
            thread
                .as_ref()
                .map_or_else(|_| std::thread::current(), |t| t.thread().clone()),
            reports,
        );
        let engine = make(handle.clone());
        let queue = match engine.client() {
            Ok(queue) => queue,
            Err(why) => return Err(refused(engine, &words(why))),
        };
        let Some(info) = engine.model_info() else {
            return Err(refused(engine, "the engine gives no model"));
        };
        let thread = match thread {
            Ok(t) => t,
            Err(e) => return Err(refused(engine, &format!("no thread for the loop: {e}"))),
        };
        if let Err(mpsc::SendError((engine, _))) = give.send((engine, handle.clone())) {
            return Err(refused(engine, "the loop's thread ended before it began"));
        }
        Ok(ServedEngine {
            queue,
            handle,
            info,
            thread: Some(thread),
            late: Box::new(|| false),
            untested_driver: None,
        })
    }

    /// Has the engine tell its clients, and its record log first of all, that it runs on a driver
    /// of this version, which the server was not tested on. `None`: there is nothing to tell.
    pub fn with_untested_driver(mut self, version: Option<String>) -> Self {
        self.untested_driver = version;
        self
    }

    /// Has [`EngineClient::health`] ask `late` whether a step has run past its time limit. Whoever
    /// enforces the limit knows that while the engine's thread still waits for the step. `late`
    /// must answer at once and take no lock that the engine's thread may hold. Without it, a step
    /// that hangs is not noticed until its wait ends.
    pub fn with_late_step(mut self, late: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        self.late = Box::new(late);
        self
    }

    /// Tells the frontend that a request has at most `longest` tokens. The session may have more
    /// positions than that: it keeps some for the draft tokens that are verified with a request's
    /// last step.
    pub fn with_longest(mut self, longest: u64) -> Self {
        self.info.max_request_tokens = self.info.max_request_tokens.min(longest);
        self
    }

    /// Closes an engine that will not be served after all, because of `why`. Returns `why`,
    /// followed by what went wrong with the engine, such as devices that did not come to rest.
    pub fn refuse(self, why: String) -> String {
        let reason = self.stop_reason();
        drop(self);
        match reason.get() {
            Some(more) => format!("{why}; then {more}"),
            None => why,
        }
    }

    /// Where the reason appears if the engine stops by itself or its devices do not come to rest.
    /// It can be watched, and read after the engine is gone.
    pub fn stop_reason(&self) -> StopReason {
        self.handle.reason().clone()
    }

    /// The engine's counters, to read while it serves and after it was closed.
    pub fn tally(&self) -> EngineCounts {
        EngineCounts(self.handle.clone())
    }

    /// The most requests that may be in the engine, those that wait among them: a frontend refuses
    /// further ones.
    pub fn most(&self) -> usize {
        self.handle.most()
    }

    /// The registered ids of all decode rules in the session's deployment, in its order: a request
    /// names a rule by its index there.
    pub fn rules(&self) -> Vec<&str> {
        self.info.rules.iter().map(|r| r.id.as_str()).collect()
    }

    pub(crate) fn handle(&self) -> &SessionHandle {
        &self.handle
    }

    pub(crate) fn record_log(&self) -> Option<RecordLog> {
        self.handle.labels().record_log().cloned()
    }
}

impl<Q: RequestQueue> ServedEngine<Q> {
    /// Puts `r` into the session's queue and waits for the answer.
    fn asks(
        &self,
        mut r: RequestWire,
        own_text: bool,
    ) -> Result<ClientStream<<Q::Answer as PendingAdmission>::Stream>, SubmitErrorWire> {
        let labeled = self.handle.labels().label(&mut r, own_text);
        let mut answer = Waits(Some(self.queue.ask(r)));
        labeled.asked();
        self.handle.signals().notify();
        let answered = self
            .handle
            .signals()
            .wait_answer(|| answer.take())
            .unwrap_or(Err(SubmitErrorWire::Faulted));
        let items = answered?;
        let cached = labeled.admitted();
        let place = Place::new(self.handle.places());
        // The standard engine published its scheduler's counters when it was made, before any
        // client could ask.
        let counts = if self.handle.uses_speculative_decoding() {
            self.handle.scheduler_counts()
        } else {
            None
        };
        Ok(ClientStream {
            items,
            place,
            cached,
            counts,
            draft_counts: None,
            draft_usage: ProposedTokens::default(),
        })
    }
}

impl<Q: RequestQueue> EngineClient for ServedEngine<Q> {
    type Stream = ClientStream<<Q::Answer as PendingAdmission>::Stream>;

    /// Waits for the engine's answer. The standard engine answers between two iterations of its
    /// scheduler. The request gets the server's own label, whatever `r` has.
    fn submit(&self, r: RequestWire) -> Result<Self::Stream, SubmitErrorWire> {
        self.asks(r, false)
    }

    fn submit_own_text(&self, r: RequestWire) -> Result<Self::Stream, SubmitErrorWire> {
        self.asks(r, true)
    }

    fn model_info(&self) -> ModelInfo {
        self.info.clone()
    }

    fn health(&self) -> Health {
        if (self.late)() {
            return Health::Failed;
        }
        self.handle.signals().health()
    }

    fn untested_driver(&self) -> Option<&str> {
        self.untested_driver.as_deref()
    }

    /// `running`: the requests that the engine works on. `waiting`: those that it admitted and has
    /// not begun, and those that no iteration has admitted yet. No request is counted twice. One
    /// that is admitted just now may be missing for a moment: the loop takes it out of those that
    /// wait before it publishes its own counts, so those are read first here.
    fn metrics(&self) -> Metrics {
        let (running, waiting) = self.handle.counts();
        Metrics {
            running,
            waiting: waiting + self.handle.labels().queued(),
        }
    }

    fn counts(&self) -> Vec<EngineCount> {
        self.handle.list()
    }

    fn shutdown(&self) {
        self.handle.signals().stop();
    }
}

impl<Q> Drop for ServedEngine<Q> {
    fn drop(&mut self) {
        self.handle.signals().stop();
        if let Some(t) = self.thread.take() {
            // The loop reports its own faults, and aborts the process when it cannot.
            drop(t.join());
        }
    }
}

#[cfg(test)]
#[path = "engine_tests.rs"]
pub(crate) mod tests;
