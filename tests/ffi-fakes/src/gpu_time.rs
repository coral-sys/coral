//! **A fake GPU that takes time, on a clock of its own**, once a test says how much ([`set`]): each
//! stream works its calls off one after the other, and an event has the time at which its stream
//! comes to it, which `hipEventElapsedTime` then reads. So a program that measures a GPU can be
//! tried on times whose answer is known.
//!
//! The clock is not the machine's: it moves only when the host waits, works ([`work`]), launches a
//! graph with a collective or finds by a query that an event is not over yet, so a test reads the
//! same times on a full machine as on an empty one. A program under test takes the host's time from
//! it too ([`now`]). Until [`set`] is called every call is done at once and no event has a time.
use crate::test_support::current_device;
use coral_driver_ffi::Handle;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_int;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// What the host's call that launches a graph waits for before it does its work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blocks {
    /// Nothing: it queues the graph.
    Never,
    /// Until its stream is free.
    ForTheGpu,
    /// For the event recorded last on its stream, if one was after a copy since the graph before.
    ForItsEvent,
}

/// How long things take.
#[derive(Clone, Copy, Debug)]
pub struct Takes {
    /// A graph, on its stream.
    pub graph: Duration,
    /// The host's call that launches a graph with a collective in it. The graph is on its stream
    /// only when the call returns.
    pub call: Duration,
    /// What that call waits for first.
    pub blocks: Blocks,
    /// A copy, on its stream.
    pub copy: Duration,
}

/// A stream, by its device and its handle.
type Stream = (c_int, u64);

struct Clock {
    takes: Option<Takes>,
    now: Duration,
    /// When each stream has worked off its calls.
    free: BTreeMap<Stream, Duration>,
    /// The time of each event.
    events: BTreeMap<u64, Duration>,
    /// The streams with a copy since their last graph, and the event recorded last after it.
    copied: BTreeSet<Stream>,
    last: BTreeMap<Stream, Duration>,
}

static CLOCK: Mutex<Clock> = Mutex::new(Clock::new(None));

fn clock() -> MutexGuard<'static, Clock> {
    CLOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// From now on things take `takes`, and the clock starts at 0; `None`: no time. The times of
/// earlier events are forgotten.
pub fn set(takes: Option<Takes>) {
    *clock() = Clock::new(takes);
}

/// The clock.
pub fn now() -> Duration {
    clock().now
}

/// The host works for `d`.
pub fn work(d: Duration) {
    clock().now += d;
}

impl Clock {
    const fn new(takes: Option<Takes>) -> Self {
        Clock {
            takes,
            now: Duration::ZERO,
            free: BTreeMap::new(),
            events: BTreeMap::new(),
            copied: BTreeSet::new(),
            last: BTreeMap::new(),
        }
    }
    fn free_at(&self, s: Stream) -> Duration {
        self.free.get(&s).map_or(self.now, |t| self.now.max(*t))
    }
    fn works(&mut self, s: Stream, d: Duration) {
        let end = self.free_at(s) + d;
        self.free.insert(s, end);
    }
    fn until(&mut self, t: Duration) {
        self.now = self.now.max(t);
    }
}

/// `stream` copies.
pub(crate) fn copies(stream: u64) {
    let mut c = clock();
    if let Some(t) = c.takes {
        let s = (current_device(), stream);
        c.works(s, t.copy);
        c.copied.insert(s);
    }
}

/// The host launches a graph on `stream`; `collective`: one is in it.
pub(crate) fn replays(stream: u64, collective: bool) {
    let s = (current_device(), stream);
    let mut c = clock();
    let Some(t) = c.takes else { return };
    let event = c.last.remove(&s);
    c.copied.remove(&s);
    if collective {
        let free = c.free_at(s);
        match t.blocks {
            Blocks::Never => {}
            Blocks::ForTheGpu => c.until(free),
            Blocks::ForItsEvent => c.until(event.unwrap_or_default()),
        }
        c.now += t.call;
    }
    c.works(s, t.graph);
}

/// Event `e` stands on `stream`.
pub(crate) fn stamp(e: u64, stream: u64) {
    let s = (current_device(), stream);
    let mut c = clock();
    if c.takes.is_some() {
        let at = c.free_at(s);
        c.events.insert(e, at);
        if c.copied.contains(&s) {
            c.last.insert(s, at);
        }
    }
}

/// Whether the GPU has not come to event `e` yet. A look that finds it so takes a microsecond: a
/// host that looks again and again gets there.
pub(crate) fn is_pending(e: u64) -> bool {
    let mut c = clock();
    let runs = c.events.get(&e).is_some_and(|t| *t > c.now);
    if runs {
        c.now += Duration::from_micros(1);
    }
    runs
}

/// The host waits until the GPU comes to event `e`.
pub(crate) fn wait(e: u64) {
    let mut c = clock();
    if let Some(t) = c.events.get(&e).copied() {
        c.until(t);
    }
}

/// `hipEventElapsedTime`: milliseconds from event `a` to event `b`. An event with no time: 0, or
/// refused while the GPU takes time.
pub(crate) unsafe extern "C" fn elapsed(out: *mut f32, a: Handle, b: Handle) -> c_int {
    let c = clock();
    let at = |e: Handle| c.events.get(&(e as u64)).copied();
    let ms = match (at(a), at(b)) {
        (Some(a), Some(b)) if b >= a => (b - a).as_secs_f32() * 1e3,
        (Some(a), Some(b)) => (a - b).as_secs_f32() * -1e3,
        _ if c.takes.is_none() => 0.0,
        _ => return 1,
    };
    // SAFETY: the runtime passes one writable number.
    unsafe { *out = ms };
    0
}
