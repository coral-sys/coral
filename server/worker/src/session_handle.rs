//! What a served engine shares with its server: where the clients wait, and what the server reports
//! about the engine.
use crate::clients::Clients;
use crate::counts::{one, SchedulerMetrics};
use crate::labels::{Labels, RequestReports};
use crate::session_signals::SessionSignals;
use crate::shared::{Notify, Published};
use crate::stop_reason::StopReason;
use coral_frontend_traits::EngineCount;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::Thread;

/// **What one engine shares with its server**: where its clients wait, its health, its counts, and
/// why it stopped. [`ServedEngine::start`](crate::ServedEngine::start) makes it and gives a handle
/// to whoever makes the engine, so no engine has another server's.
///
/// An engine, whoever wrote it, wakes its clients here. If it does not, they sleep until it is
/// closed, and then the server wakes them. No lock in here is held while a device works or a
/// client's code runs.
#[derive(Clone)]
pub struct SessionHandle(Arc<Inside>);

struct Inside {
    signals: Arc<SessionSignals>,
    clients: Arc<Clients>,
    counts: Counts,
    labels: Labels,
    reason: StopReason,
    /// The most requests that are served at once.
    most: usize,
}

/// How many requests the engine works on, and how many wait.
#[derive(Default)]
struct Counts {
    running: AtomicU64,
    waiting: AtomicU64,
    /// Requests that wait for a place in the frontend. The engine has not seen them.
    outside: AtomicU64,
    /// The most requests that ran at once.
    running_most: AtomicU64,
    /// The most requests that waited at once, in the engine and for a place in the frontend
    /// together.
    waiting_most: AtomicU64,
    /// The scheduler's own counters.
    scheduler: Published<PublishedCounts>,
    /// Whether the scheduler uses speculative decoding. Set once, together with `scheduler`, so
    /// that reading it takes no lock.
    speculative_decoding: AtomicBool,
}

/// The scheduler's counters, once the engine is made. `None` until then, or if the scheduler has
/// none.
#[derive(Default)]
struct PublishedCounts(Option<Arc<SchedulerMetrics>>);

impl Notify for PublishedCounts {
    type Message = Option<Arc<SchedulerMetrics>>;

    fn notify(&mut self, counts: Self::Message) {
        self.0 = counts;
    }
}

impl SessionHandle {
    /// For an engine that serves at most `most` requests at once, whose loop runs on `thread`, and
    /// whose server reports its requests in `reports`.
    pub(crate) fn new(most: usize, thread: Thread, reports: RequestReports) -> Self {
        let signals = Arc::new(SessionSignals::new(thread));
        let clients = Arc::new(Clients::of(&signals));
        let (counts, reason) = Default::default();
        SessionHandle(Arc::new(Inside {
            signals,
            clients,
            counts,
            labels: Labels::new(reports),
            reason,
            most,
        }))
    }

    /// The most requests that are served at once. The frontend lets no more in, but the engine may
    /// still have some beside them whose client left ([`live_for`](crate::live_for)).
    pub fn most(&self) -> usize {
        self.0.most
    }

    /// **Wakes the clients that wait for an answer to their request**, so that they look. Call it
    /// once the answers are in place: a client that finds none sleeps on.
    pub fn answered(&self) {
        self.0.signals.answered();
    }

    /// The clients that sleep on their streams, each under the number that its stream was given
    /// ([`ItemStream::wake_on`](crate::ItemStream::wake_on)). Wake one once an item is in its
    /// stream.
    pub fn clients(&self) -> &Clients {
        &self.0.clients
    }

    /// Sets how many requests the engine works on, and how many it has admitted and not begun.
    /// `/metrics` reports both.
    pub fn count(&self, running: usize, waiting: usize) {
        let c = &self.0.counts;
        // A request that begins leaves `waiting` first, and `counts` reads in the other order, so
        // nobody sees it in both.
        c.waiting.store(waiting as u64, Ordering::Release);
        c.running.store(running as u64, Ordering::Release);
        c.running_most.fetch_max(running as u64, Ordering::Relaxed);
        self.waits();
    }

    /// Counts one more request, or one fewer, that waits for a place in the frontend.
    pub(crate) fn outside(&self, more: bool) {
        let outside = &self.0.counts.outside;
        let _before = if more {
            outside.fetch_add(1, Ordering::Relaxed)
        } else {
            outside.fetch_sub(1, Ordering::Relaxed)
        };
        self.waits();
    }

    fn waits(&self) {
        let c = &self.0.counts;
        let all = c.waiting.load(Ordering::Relaxed) + c.outside.load(Ordering::Relaxed);
        c.waiting_most.fetch_max(all, Ordering::Relaxed);
    }

    /// The counters of the engine's scheduler, once they were given.
    pub(crate) fn scheduler_counts(&self) -> Option<Arc<SchedulerMetrics>> {
        self.0.counts.scheduler.read().0.clone()
    }

    /// Whether the engine's scheduler uses speculative decoding. `false` until its counters were
    /// given. Takes no lock.
    pub(crate) fn uses_speculative_decoding(&self) -> bool {
        self.0.counts.speculative_decoding.load(Ordering::Acquire)
    }

    /// Gives the counters of the engine's scheduler, as the engine is made.
    pub(crate) fn publish_scheduler_counts(&self, scheduler: Option<Arc<SchedulerMetrics>>) {
        let speculative_decoding = scheduler
            .as_ref()
            .is_some_and(|c| c.uses_speculative_decoding());
        self.0.counts.scheduler.say(scheduler);
        self.0
            .counts
            .speculative_decoding
            .store(speculative_decoding, Ordering::Release);
    }

    /// Every count by its name.
    pub(crate) fn list(&self) -> Vec<EngineCount> {
        let c = &self.0.counts;
        let mut all = vec![
            one(
                "requests_running_most",
                "The most requests that ran at once.",
                c.running_most.load(Ordering::Relaxed),
            ),
            one(
                "requests_waiting_most",
                "The most requests that waited at once.",
                c.waiting_most.load(Ordering::Relaxed),
            ),
        ];
        let scheduler = c.scheduler.read().0.clone();
        all.extend(scheduler.iter().flat_map(|p| p.list()));
        all
    }

    /// Says that the engine cannot go on, for `why`, which tells more than the fault that its poll
    /// returns. `/health` reports it from then on. Only the standard engine calls this: its poll
    /// then returns a fault, which ends the loop. Any other engine reports its fault by its poll
    /// alone.
    pub(crate) fn failed(&self, why: &str) {
        self.0.signals.fail();
        self.0.reason.add(why);
    }

    /// Says that every stream has ended and no more answers come. An engine whose close takes long
    /// calls this as soon as it is true. Otherwise the server does, once the engine is closed.
    pub fn over(&self) {
        self.0.signals.over();
    }

    pub(crate) fn signals(&self) -> &SessionSignals {
        &self.0.signals
    }

    /// Which client asked for which request.
    pub(crate) fn labels(&self) -> &Labels {
        &self.0.labels
    }

    /// The same clients, for their streams to take places among them.
    pub(crate) fn places(&self) -> &Arc<Clients> {
        &self.0.clients
    }

    pub(crate) fn reason(&self) -> &StopReason {
        &self.0.reason
    }

    /// What [`SessionHandle::count`] said last: running requests, and waiting ones together with
    /// those that wait for a place in the frontend.
    pub(crate) fn counts(&self) -> (u64, u64) {
        let c = &self.0.counts;
        let running = c.running.load(Ordering::Acquire);
        let waiting = c.waiting.load(Ordering::Acquire) + c.outside.load(Ordering::Relaxed);
        (running, waiting)
    }
}
