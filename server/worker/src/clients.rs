//! The wakers of the clients that sleep. The session knows each client by a number, and gives the
//! number back when that client should look again. The waker stays here, so no caller's code runs
//! inside a session's call.
use crate::cached::{CachedCountReceiver, DraftCounts};
use crate::counts::SchedulerMetrics;
use crate::session_signals::SessionSignals;
use crate::shared::Shared;
use coral_runtime_executor::ItemStream;
use coral_frontend_traits::{ProposedTokens, OutputStream, WakeOn};
use coral_runtime_requests::{ChunkWire, StreamItemWire, WaitingClient};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, MutexGuard};
use std::task::Waker;
use std::time::{Duration, Instant};

/// The wakers of the sleeping clients, each under the number of its stream.
#[derive(Debug, Default)]
pub struct Clients {
    next: AtomicU64,
    /// How many streams clients hold.
    streams: AtomicU64,
    asleep: Shared<HashMap<WaitingClient, Waker>>,
    /// The numbers of the clients still to be woken ([`Clients::owe`]). Only threads of the engine
    /// take this lock, each for a few instructions, so none waits for a client here.
    owed: Shared<Vec<WaitingClient>>,
    /// Some of `owed` could not be woken when they should have been, since a client held the map.
    /// The server's loop wakes them ([`Clients::wake_missed`]).
    missed: AtomicBool,
    /// Where that loop sleeps. `None`: no loop runs, as in the tests of a scheduler alone.
    signals: Option<Arc<SessionSignals>>,
}

impl Clients {
    /// The clients of an engine whose loop sleeps at `signals`.
    pub(crate) fn of(signals: &Arc<SessionSignals>) -> Self {
        Clients {
            signals: Some(Arc::clone(signals)),
            ..Clients::default()
        }
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<WaitingClient, Waker>> {
        self.asleep.wait_for()
    }

    /// Holds the map, as a client does that the system puts to sleep while it stores its waker.
    #[cfg(test)]
    pub(crate) fn hold_the_list(&self) -> impl Drop + '_ {
        self.lock()
    }

    /// Stores `w` under `number`, in place of any waker there.
    pub(crate) fn put(&self, number: WaitingClient, w: Waker) {
        let before = self.lock().insert(number, w);
        drop(before);
    }

    /// Wakes the client that sleeps under this number, which a call of the session gave back. Does
    /// nothing if nobody sleeps under it. It never waits for a client: if one holds the map just
    /// then, the server's loop wakes this one behind the engine's poll. Any thread of an engine may
    /// call it.
    pub fn wake(&self, number: WaitingClient) {
        self.wake_all([number]);
    }

    /// Waits until no client holds a stream, for at most `most`. Returns whether none does.
    pub(crate) fn wait_gone(&self, most: Duration) -> bool {
        let since = Instant::now();
        while self.streams.load(Ordering::Acquire) > 0 {
            if since.elapsed() >= most {
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        true
    }

    /// Wakes the clients with these numbers, as [`Clients::wake`]. If a client holds the map just
    /// then, all numbers that are left are kept for the server's loop.
    pub fn wake_all(&self, numbers: impl IntoIterator<Item = WaitingClient>) {
        if !self.wake_now(numbers) {
            // The caller may be another thread than the loop's, and the loop asleep.
            self.signals.iter().for_each(|s| s.notify());
        }
    }

    /// Does what [`Clients::wake_all`] does, without telling the loop. `false`: some are left, and
    /// noted for [`Clients::wake_missed`].
    fn wake_now(&self, numbers: impl IntoIterator<Item = WaitingClient>) -> bool {
        let mut numbers = numbers.into_iter();
        while let Some(number) = numbers.next() {
            let Some(mut asleep) = self.asleep.soon() else {
                self.owe(std::iter::once(number).chain(numbers));
                // Set after the numbers are noted, so whoever reads it finds them.
                self.missed.store(true, Ordering::Release);
                return false;
            };
            let w = asleep.remove(&number);
            drop(asleep);
            w.into_iter().for_each(Waker::wake);
        }
        true
    }

    /// How many streams clients hold now.
    pub(crate) fn reading(&self) -> u64 {
        self.streams.load(Ordering::Acquire)
    }

    /// Wakes every sleeping client, at the server's end. `false`: a client held the map the whole
    /// time, and nobody was woken.
    pub(crate) fn wake_everybody(&self) -> bool {
        let Some(mut asleep) = self.asleep.at_the_end() else {
            return false;
        };
        let all = std::mem::take(&mut *asleep);
        drop(asleep);
        all.into_values().for_each(Waker::wake);
        true
    }

    /// Notes clients for the next [`Clients::wake_owed`] to wake. What they wait for is in their
    /// streams already.
    pub(crate) fn owe(&self, numbers: impl IntoIterator<Item = WaitingClient>) {
        self.owed.wait_for().extend(numbers);
    }

    /// Wakes the clients that were noted. `false`: some could not be woken, so call it again before
    /// the thread sleeps.
    pub(crate) fn wake_owed(&self) -> bool {
        // Cleared before the numbers are taken: one that is missed from here on sets it again.
        self.missed.store(false, Ordering::Release);
        let mut owed = std::mem::take(&mut *self.owed.wait_for());
        let _all = self.wake_now(owed.drain(..));
        // Keep the list's allocation for the next ones, unless some were noted meanwhile.
        let mut now = self.owed.wait_for();
        if now.capacity() == 0 {
            *now = owed;
        }
        now.is_empty()
    }

    /// Wakes the clients that [`Clients::wake_all`] could not wake. The server's loop calls it
    /// after each poll of its engine. `false`: some could not be woken now either. If none was
    /// missed it only reads a flag. What a scheduler noted by [`Clients::owe`] waits for the time
    /// that the scheduler chose.
    pub(crate) fn wake_missed(&self) -> bool {
        !self.missed.load(Ordering::Acquire) || self.wake_owed()
    }
}

/// A stream's place among the sleepers: a number of its own for as long as it lives.
pub(crate) struct Place {
    clients: Arc<Clients>,
    number: WaitingClient,
}

impl Place {
    pub(crate) fn new(clients: &Arc<Clients>) -> Self {
        clients.streams.fetch_add(1, Ordering::AcqRel);
        Place {
            clients: Arc::clone(clients),
            number: WaitingClient(clients.next.fetch_add(1, Ordering::Relaxed)),
        }
    }

    /// Stores `w`, then has the session keep the number. The order matters: the session may give
    /// the number back at once, and the waker must be there by then.
    pub(crate) fn sleep(&self, w: Waker, keep: impl FnOnce(WaitingClient)) {
        self.clients.put(self.number, w);
        keep(self.number);
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        let left = self.clients.lock().remove(&self.number);
        drop(left);
        self.clients.streams.fetch_sub(1, Ordering::AcqRel);
    }
}

/// One request's stream, as a frontend reads it.
pub struct ClientStream<S> {
    pub(crate) items: S,
    pub(crate) place: Place,
    /// Where the report about this request's cached prompt tokens will be. `None`: this server
    /// makes none.
    pub(crate) cached: Option<CachedCountReceiver>,
    /// Server-wide speculative decoding counters, when enabled.
    pub(crate) counts: Option<Arc<SchedulerMetrics>>,
    /// The submitted draft token counts of the output that the client has not read yet. Taken from
    /// `cached` at the first decode chunk.
    pub(crate) draft_counts: Option<DraftCounts>,
    /// What became of the draft tokens in the output that the client has read.
    pub(crate) draft_usage: ProposedTokens,
}

impl<S> ClientStream<S> {
    /// Counts the draft tokens of chunk `c`. A settled decode chunk has one more token than
    /// accepted draft tokens. The chunk at place 0 comes from prefill and has none.
    fn reads(&mut self, c: &ChunkWire) {
        let Some(counts) = &self.counts else { return };
        if c.at == 0 || !c.settled {
            return;
        }
        let accepted = c
            .data
            .shape
            .first()
            .map_or(0, |n| n.saturating_sub(1))
            .try_into()
            .unwrap_or(u32::MAX);
        counts.record_accepted_drafts(accepted);
        if self.draft_counts.is_none() {
            self.draft_counts = self
                .cached
                .as_ref()
                .and_then(CachedCountReceiver::take_draft_counts);
        }
        if let Some(draft_counts) = &self.draft_counts {
            self.draft_usage.kept += u64::from(accepted);
            self.draft_usage.refused += u64::from(draft_counts.read().saturating_sub(accepted));
        }
    }
}

impl<S: ItemStream> OutputStream for ClientStream<S> {
    fn try_next(&mut self) -> Option<StreamItemWire> {
        let item = self.items.try_next();
        if let Some(StreamItemWire::Chunk(c)) = &item {
            self.reads(c);
        }
        item
    }

    fn stop(self, k: u32) {
        self.items.stop(k);
    }

    fn cached(&self) -> Option<u32> {
        self.cached.as_ref()?.get()
    }

    fn proposed_tokens(&self) -> Option<ProposedTokens> {
        self.counts.as_ref()?;
        let reports_drafts =
            self.draft_counts.is_some() || self.cached.as_ref()?.uses_speculative_decoding();
        reports_drafts.then_some(self.draft_usage)
    }
}

impl<S: ItemStream> WakeOn<Waker> for ClientStream<S> {
    fn wake_on(&mut self, w: Waker) {
        let items = &mut self.items;
        self.place.sleep(w, |n| items.wake_on(n));
    }
}

#[cfg(test)]
#[path = "clients_tests.rs"]
mod tests;
