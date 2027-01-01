//! **Which client asked for which request.** Each request gets a label from a counter as its client
//! asks, the session gives the label back when it lets the request in, and the step loop says then
//! which number the request has. So whoever reports about a request by its number reaches the
//! client that asked for it, in whichever order clients ask and get their answers.
use crate::cached::{CachedCountReceiver, CachedPromptTokens};
use crate::request_notes::RequestNotes;
use crate::record_log::RecordLog;
use crate::shared::{Notify, Published};
use coral_runtime_requests::RequestWire;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// What each client that asked left, a `T`: under its label until the session let its request in,
/// and under the request's number from then on.
pub(crate) struct ByLabel<T> {
    asked: HashMap<u64, T>,
    admitted: HashMap<u64, T>,
}

impl<T> Default for ByLabel<T> {
    fn default() -> Self {
        ByLabel {
            asked: HashMap::new(),
            admitted: HashMap::new(),
        }
    }
}

impl<T> ByLabel<T> {
    /// A client is about to ask with `label`, and leaves `t`.
    pub(crate) fn asks(&mut self, label: u64, t: T) {
        self.asked.insert(label, t);
    }

    /// The request of `label` was let in as `number`.
    pub(crate) fn admitted(&mut self, label: u64, number: u64) {
        if let Some(t) = self.asked.remove(&label) {
            self.admitted.insert(number, t);
        }
    }

    /// The request of `label` was refused, or its client is gone.
    pub(crate) fn refused(&mut self, label: u64) {
        self.asked.remove(&label);
    }

    /// Takes out what the client of request `number` left.
    pub(crate) fn take(&mut self, number: u64) -> Option<T> {
        self.admitted.remove(&number)
    }

    /// How many entries are held.
    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        self.asked.len() + self.admitted.len()
    }
}

/// **What a server reports of its requests, and what it hears of them beside their words**, for
/// [`ServedEngine::start_reporting`](crate::ServedEngine::start_reporting). The scheduler gets the
/// same values.
#[derive(Clone, Default)]
pub struct RequestReports {
    /// Where each request is logged, to compare runs
    /// ([`BatchScheduler::with_record_log`](crate::BatchScheduler::with_record_log)). `None`: no
    /// log was asked for.
    pub log: Option<RecordLog>,
    /// Where each client learns how many tokens of its prompt came from the prefix cache
    /// ([`BatchScheduler::with_cached_prompt_tokens`](crate::BatchScheduler::with_cached_prompt_tokens)).
    /// `None`: that is not reported.
    pub cached: Option<CachedPromptTokens>,
    /// Which requests asked for draft tokens from their own text alone
    /// ([`BatchScheduler::own_text_only`](crate::BatchScheduler::own_text_only)). `None`: the
    /// answers of others are searched for no request.
    pub own_text: Option<RequestNotes>,
    /// How to see of a request that nothing is drawn for it, and where that is noted
    /// ([`BatchScheduler::with_greedy_twins`](crate::BatchScheduler::with_greedy_twins)). `None`:
    /// no plan is for such requests alone.
    pub greedy: Option<GreedyRequests>,
}

/// How to see of a request that nothing is drawn for it, and where that is noted.
#[derive(Clone)]
pub struct GreedyRequests {
    /// Whether it is so for this request.
    pub is: fn(&RequestWire) -> bool,
    /// The notes of those for which it is.
    pub notes: RequestNotes,
}

/// How far the request of a client that waits for its answer is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    /// Not in the session's queue yet, as far as its client's thread has said.
    Asks,
    Queued,
    LetIn,
}

/// The clients that wait for an answer, by the labels of their requests.
#[derive(Default)]
struct Asking(HashMap<u64, Stage>);

impl Asking {
    /// The request of `label` is in the queue. The loop may have let it in already.
    fn queued(&mut self, label: u64) {
        if let Some(stage) = self.0.get_mut(&label).filter(|s| **s == Stage::Asks) {
            *stage = Stage::Queued;
        }
    }
}

impl Notify for Asking {
    /// The label of a request that was let in. Its client may be gone.
    type Message = u64;

    fn notify(&mut self, label: u64) {
        if let Some(stage) = self.0.get_mut(&label) {
            *stage = Stage::LetIn;
        }
    }
}

/// The labels of one server, and what it reports by them.
pub(crate) struct Labels {
    next: AtomicU64,
    asking: Published<Asking>,
    reports: RequestReports,
}

impl Labels {
    pub(crate) fn new(reports: RequestReports) -> Self {
        Labels {
            next: AtomicU64::new(0),
            asking: Published::default(),
            reports,
        }
    }

    pub(crate) fn record_log(&self) -> Option<&RecordLog> {
        self.reports.log.as_ref()
    }

    /// Gives `r` a label that no other request of this server has. Must be called before `r` is put
    /// in the session's queue, so that the label is known when the session gives it back.
    /// `own_text`: it asks for draft tokens from its own text alone.
    pub(crate) fn label(&self, r: &mut RequestWire, own_text: bool) -> Labeled<'_> {
        r.label = self.next.fetch_add(1, Ordering::Relaxed);
        self.asking.read().0.insert(r.label, Stage::Asks);
        if let Some(log) = &self.reports.log {
            log.asks(r);
        }
        let own_text = self.reports.own_text.as_ref().filter(|_| own_text);
        if let Some(own_text) = own_text {
            own_text.asks(r.label);
        }
        if let Some(greedy) = self.reports.greedy.as_ref().filter(|g| (g.is)(r)) {
            greedy.notes.asks(r.label);
        }
        Labeled {
            of: self,
            label: r.label,
            cached: self.reports.cached.as_ref().map(|c| c.asks(r.label)),
            admitted: false,
        }
    }

    /// The session let the request of `label` in as `number`. The step loop calls this before the
    /// scheduler has the request.
    pub(crate) fn admitted(&self, label: u64, number: u64) {
        self.asking.say(label);
        if let Some(log) = &self.reports.log {
            log.admitted(label, number);
        }
        if let Some(cached) = &self.reports.cached {
            cached.admitted(label, number);
        }
        if let Some(own_text) = &self.reports.own_text {
            own_text.admitted(label, number);
        }
        if let Some(greedy) = &self.reports.greedy {
            greedy.notes.admitted(label, number);
        }
    }

    /// How many requests are in the session's queue and were not let in. A request leaves this
    /// count when it is let in, not when its client's thread runs again: that may be a whole step
    /// later, and until then the engine's own counts would have the same request a second time.
    pub(crate) fn queued(&self) -> u64 {
        let asking = self.asking.read();
        asking.0.values().filter(|s| **s == Stage::Queued).count() as u64
    }
}

/// A client that asks. If it is dropped before [`Labeled::admitted`], its request was refused or
/// the client is gone, as by a panic, and nothing is held for it.
pub(crate) struct Labeled<'a> {
    of: &'a Labels,
    label: u64,
    cached: Option<CachedCountReceiver>,
    admitted: bool,
}

impl Labeled<'_> {
    /// Its request is in the session's queue, and counts from now on: not sooner, for the system
    /// may stop this thread in between, and whoever reads the count takes the request for one that
    /// the next step can have.
    pub(crate) fn asked(&self) {
        self.of.asking.read().queued(self.label);
    }

    /// The session let its request in. Returns where the report about it will be.
    pub(crate) fn admitted(mut self) -> Option<CachedCountReceiver> {
        self.admitted = true;
        self.cached.take()
    }
}

impl Drop for Labeled<'_> {
    fn drop(&mut self) {
        self.of.asking.read().0.remove(&self.label);
        if self.admitted {
            return;
        }
        if let Some(log) = &self.of.reports.log {
            log.refused(self.label);
        }
        if let Some(cached) = &self.of.reports.cached {
            cached.refused(self.label);
        }
        if let Some(own_text) = &self.of.reports.own_text {
            own_text.refused(self.label);
        }
        if let Some(greedy) = &self.of.reports.greedy {
            greedy.notes.refused(self.label);
        }
    }
}

#[cfg(test)]
#[path = "labels_tests.rs"]
mod tests;
