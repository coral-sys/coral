//! Where threads sleep: the loop's until there is something to do, and a client's until its answer
//! may be there. No lock in here is held while a device works or a session is called. The loop's
//! sleep takes no lock at all, so a client's thread that the system has suspended holds up neither
//! its waking nor its end.
use crate::shared::Shared;
use coral_frontend_traits::Health;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, MutexGuard, PoisonError};
use std::thread::Thread;
use std::time::{Duration, Instant};

/// What the loop tells the clients. Each client reads it before it sleeps, so it misses nothing
/// said earlier.
#[derive(Debug, Default)]
struct WakeState {
    /// How many times the loop has answered waiting clients.
    answered: u64,
    /// No more answers come.
    over: bool,
}

#[derive(Debug)]
pub(crate) struct SessionSignals {
    /// The loop's thread, which is unparked to wake it.
    sleeper: Thread,
    wake_state: Shared<WakeState>,
    for_clients: Condvar,
    /// Something came for the loop since it last slept.
    notified: AtomicBool,
    /// The loop was told to end. `health` reads this and `failed` without a lock, so it answers
    /// even while the loop's thread hangs.
    stop_requested: AtomicBool,
    /// The session stopped by itself, or its devices did not close.
    failed: AtomicBool,
    /// The loop runs no more iterations: nothing is served from here on, and the session closes.
    served: AtomicBool,
    /// The loop's thread is done with the session, its devices included. Read without a lock, so
    /// whoever waits for the end waits for no client.
    closed: AtomicBool,
    /// [`SessionSignals::over`] was called before. Only its first call tries for long.
    ended: AtomicBool,
}

/// How often [`SessionSignals::wait_closed`] looks.
const LOOKS_FOR_THE_END: Duration = Duration::from_millis(2);

impl SessionSignals {
    /// For the loop that runs on thread `sleeper`.
    pub(crate) fn new(sleeper: Thread) -> Self {
        let (wake_state, for_clients, notified, stop_requested, failed, served, closed, ended) =
            Default::default();
        SessionSignals {
            sleeper,
            wake_state,
            for_clients,
            notified,
            stop_requested,
            failed,
            served,
            closed,
            ended,
        }
    }

    fn lock(&self) -> MutexGuard<'_, WakeState> {
        self.wake_state.wait_for()
    }

    /// Tells the loop that something came. The caller must have put it where the loop looks before
    /// this call.
    pub(crate) fn notify(&self) {
        self.notified.store(true, Ordering::Release);
        self.sleeper.unpark();
    }

    /// Tells the loop to end.
    pub(crate) fn stop(&self) {
        self.stop_requested.store(true, Ordering::Release);
        self.sleeper.unpark();
    }

    /// Whether the loop was told to end. The loop asks this in each iteration, so it takes no lock.
    pub(crate) fn stopping(&self) -> bool {
        self.stop_requested.load(Ordering::Acquire)
    }

    /// Notes that the session stopped by itself, or that its devices did not close.
    pub(crate) fn fail(&self) {
        self.failed.store(true, Ordering::Release);
    }

    /// Whether requests can come. It takes no lock.
    pub(crate) fn health(&self) -> Health {
        match (
            self.failed.load(Ordering::Acquire),
            self.stop_requested.load(Ordering::Acquire),
        ) {
            (true, _) => Health::Failed,
            (false, true) => Health::Draining,
            (false, false) => Health::Serving,
        }
    }

    /// Puts the loop to sleep until somebody notifies it or tells it to stop, or for at most
    /// `most`. Returns whether somebody notified it, and returns at once if that was since it last
    /// slept. Only the loop's own thread may call this, since that is the one that is unparked. No
    /// notification and no stop is lost: the loop looks before each park, and a thread that is
    /// unparked before it parks does not sleep.
    pub(crate) fn sleep(&self, most: Option<Duration>) -> bool {
        let until = most.and_then(|t| Instant::now().checked_add(t));
        loop {
            if self.notified.swap(false, Ordering::AcqRel) {
                return true;
            }
            if self.stopping() {
                return false;
            }
            match until {
                None => std::thread::park(),
                Some(until) => {
                    let left = until.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        return false;
                    }
                    std::thread::park_timeout(left);
                }
            }
        }
    }

    /// Tells the clients that the loop has answered what waited, so that they look.
    pub(crate) fn answered(&self) {
        self.lock().answered += 1;
        self.for_clients.notify_all();
    }

    /// As [`SessionSignals::answered`], for a thread that waits for no client. `false`: a client
    /// has the lock just now, so nobody was told.
    pub(crate) fn try_notify_answered(&self) -> bool {
        let Some(mut wake_state) = self.wake_state.soon() else {
            return false;
        };
        wake_state.answered += 1;
        drop(wake_state);
        self.for_clients.notify_all();
        true
    }

    /// How many times the loop has answered waiting clients.
    #[cfg(test)]
    pub(crate) fn answers(&self) -> u64 {
        self.lock().answered
    }

    /// Tells every client that no more answers come.
    pub(crate) fn over(&self) {
        // Only the first call tries for long. A client that held the lock for all that time is not
        // told; the process ends, and its connection with it.
        let wake_state = if self.ended.swap(true, Ordering::AcqRel) {
            self.wake_state.soon()
        } else {
            self.wake_state.at_the_end()
        };
        if let Some(mut wake_state) = wake_state {
            wake_state.over = true;
        }
        self.for_clients.notify_all();
    }

    /// Notes that the loop runs no more iterations.
    pub(crate) fn note_served(&self) {
        self.served.store(true, Ordering::Release);
    }

    /// Sleeps until the loop runs no more iterations. The session may take long to close after
    /// that.
    pub(crate) fn wait_served(&self) {
        while !self.served.load(Ordering::Acquire) && !self.closed.load(Ordering::Acquire) {
            std::thread::sleep(LOOKS_FOR_THE_END);
        }
    }

    /// Notes that the loop's thread is done.
    pub(crate) fn close(&self) {
        self.over();
        self.closed.store(true, Ordering::Release);
    }

    /// Sleeps until the loop's thread is done.
    pub(crate) fn wait_closed(&self) {
        while !self.closed.load(Ordering::Acquire) {
            std::thread::sleep(LOOKS_FOR_THE_END);
        }
    }

    /// Sleeps until `take` returns something. `None`: no more answers come. `take` is called
    /// without the lock.
    pub(crate) fn wait_answer<T>(&self, mut take: impl FnMut() -> Option<T>) -> Option<T> {
        loop {
            // Read before `take` looks: an answer that comes after that look raises the count, so
            // the sleep ends at once.
            let before = self.lock().answered;
            if let Some(x) = take() {
                return Some(x);
            }
            let s = self
                .for_clients
                .wait_while(self.lock(), |s| s.answered == before && !s.over);
            if s.unwrap_or_else(PoisonError::into_inner).over {
                return take();
            }
        }
    }
}

#[cfg(test)]
#[path = "session_signals_tests.rs"]
mod tests;
