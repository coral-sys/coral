//! **A fake GPU that takes time on the machine's own clock, and what the host does beside it**
//! ([`begin`], [`steps`]): how long the GPU stands idle between two graphs, how long the thread
//! that launches them works, and how often it asks the heap. The program under test has no line for
//! this, so any host path that calls the driver is measured alike.
//!
//! A graph is on its stream for as long as the test says, from the call that launches it and at
//! least until that call is back; copies and kernels take none. An event is over when its stream
//! has come to it, and the host's wait for it takes until then. The time and the heap requests
//! inside this fake's own calls are left out of the thread's, and so is a loop that looks at an
//! event which is not over yet. [`crate::gpu_time`] is the other fake that takes time: its clock is
//! made up and moves only as the program under test calls.
use crate::test_support::current_device;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_int;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// What the host did from the launch of one graph to the launch of the next, by the thread that
/// made both.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Step {
    /// How long the GPU stood idle until the thread gave it anything: a copy, an event, a kernel, a
    /// graph.
    pub first: Duration,
    /// How long it stood idle until the graph.
    pub graph: Duration,
    /// From launch to launch.
    pub whole: Duration,
    /// The processor time of the thread.
    pub worked: Duration,
    /// Its heap requests.
    pub asked: u64,
    /// Its calls of the driver.
    pub calls: u32,
    /// The part of the last two after the wait: what stands between the end of a step and the
    /// launch of the next one. `None`: no wait lasted between the two launches.
    pub after_wait: Option<AfterWait>,
}

/// **What the thread did from the return of the last wait that lasted to the launch**, while the
/// GPU stood idle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AfterWait {
    /// Its heap requests.
    pub asked: u64,
    /// Its calls of the driver, the launch among them.
    pub calls: u32,
}

/// A stream, by its device and its handle.
type Stream = (c_int, u64);

struct Gpu {
    takes: Duration,
    /// How often the thread that calls this has asked the heap.
    asked: fn() -> u64,
    /// When each stream has worked off its graphs, and has come to the events of others that it
    /// waits for.
    free: BTreeMap<Stream, Instant>,
    events: BTreeMap<u64, Instant>,
    steps: Vec<Step>,
    /// If each graph lasts until the host waits for it: the ends of those that it has not waited
    /// for yet.
    unseen: Option<BTreeSet<Instant>>,
}

/// How long a graph still takes when the host comes to wait for it, if it was to be over by then
/// ([`each_step_waits`]).
const LEAST: Duration = Duration::from_micros(100);

impl Gpu {
    /// The host comes to wait until `t`, or to look whether that is over. When the graph that ends
    /// then lasts until the host waits, and should be over by now, it ends a little later, with all
    /// that stands behind it: the new time.
    fn waits(&mut self, t: Instant) -> Option<Instant> {
        let unseen = self.unseen.as_mut()?;
        let first = unseen.remove(&t);
        unseen.retain(|end| *end > t);
        let now = Instant::now();
        if !first || now < t {
            return None;
        }
        let end = now + LEAST;
        self.free
            .values_mut()
            .chain(self.events.values_mut())
            .filter(|at| **at == t)
            .for_each(|at| *at = end);
        Some(end)
    }
}

static ON: AtomicBool = AtomicBool::new(false);
static GPU: Mutex<Option<Gpu>> = Mutex::new(None);

/// The thread's own counts since the last graph.
#[derive(Default)]
struct Host {
    /// At the entry of the call that runs: the time, the thread's processor time, its heap
    /// requests.
    at: Option<(Instant, Duration, u64)>,
    /// The same at the last graph's launch.
    since: Option<(Instant, Duration, u64)>,
    /// What was spent in the fake's own calls since then.
    away: (Duration, u64),
    /// The processor time when an event was last found not to be over.
    looks: Option<Duration>,
    first: Option<Instant>,
    calls: u32,
    /// The call that runs waited for the GPU, and the GPU was not there yet.
    waited: bool,
    /// An event was found not to be over, and nobody has seen it over since.
    polled: bool,
    /// At the return of the last wait that lasted: the thread's heap requests, and those spent in
    /// the fake's own calls.
    back: Option<(u64, u64)>,
    /// The calls since then.
    calls_since_wait: u32,
    /// The stream of the graph that the call launches, whose nodes the fake itself still goes
    /// through.
    launches: Option<Stream>,
}

thread_local! {
    static HOST: RefCell<Host> = RefCell::new(Host::default());
}

/// `struct timespec` of a 64-bit Linux. What this clock says is never negative.
#[repr(C)]
struct Timespec {
    s: u64,
    ns: u64,
}

/// The processor time of this thread.
fn worked() -> Duration {
    unsafe extern "C" {
        fn clock_gettime(clock: c_int, at: *mut Timespec) -> c_int;
    }
    const THREAD: c_int = 3;
    let mut t = Timespec { s: 0, ns: 0 };
    // SAFETY: a place for one answer.
    let status = unsafe { clock_gettime(THREAD, &mut t) };
    assert_eq!(status, 0, "the clock of a thread");
    Duration::from_secs(t.s) + Duration::from_nanos(t.ns)
}

fn gpu() -> MutexGuard<'static, Option<Gpu>> {
    GPU.lock().unwrap_or_else(PoisonError::into_inner)
}

/// From now on a graph takes `takes`. `asked` says how often the thread that calls it has asked the
/// heap; a program without a count gives 0.
pub fn begin(takes: Duration, asked: fn() -> u64) {
    *gpu() = Some(Gpu {
        takes,
        asked,
        free: BTreeMap::new(),
        events: BTreeMap::new(),
        steps: Vec::new(),
        unseen: None,
    });
    ON.store(true, Ordering::Release);
}

/// From now on no graph is over before the host waits for it, or looks for the first time whether
/// it is: so each step has a wait that lasts, also where the host is slower than the time that
/// [`begin`] says. For counts of what is done behind the wait; how long the GPU stood idle says
/// nothing then.
pub fn each_step_waits() {
    if let Some(g) = gpu().as_mut() {
        g.unseen = Some(BTreeSet::new());
    }
}

/// Whether the fake GPU takes time. If it does, a test that otherwise puts its own event waits,
/// queries and stream waits in place of the fake's must leave the fake's.
pub fn on() -> bool {
    ON.load(Ordering::Acquire)
}

/// What the host did between all graphs since [`begin`], in the order of their launches. The first
/// launch has nothing before it and is not in it.
pub fn steps() -> Vec<Step> {
    gpu().as_ref().map(|g| g.steps.clone()).unwrap_or_default()
}

/// A call of the driver while it runs.
pub(crate) struct Inside {
    asked: fn() -> u64,
}

/// A call of the driver begins. `gives`: it gives the GPU something, and does not only ask or wait.
pub(crate) fn inside(gives: bool) -> Option<Inside> {
    if !ON.load(Ordering::Acquire) {
        return None;
    }
    let now = Instant::now();
    let (cpu, g) = (worked(), gpu());
    let g = g.as_ref()?;
    let asked = (g.asked)();
    HOST.with_borrow_mut(|h| {
        if let Some(looked) = h.looks.take() {
            h.away.0 += cpu - looked;
        }
        h.at = Some((now, cpu, asked));
        h.calls += 1;
        h.calls_since_wait += 1;
        if gives && h.first.is_none() && g.free.values().all(|t| *t <= now) {
            h.first = Some(now);
        }
    });
    Some(Inside { asked: g.asked })
}

impl Drop for Inside {
    fn drop(&mut self) {
        // No GPU has worked off a graph before the call that launches it is back.
        if let Some(s) = HOST.with_borrow_mut(|h| h.launches.take()) {
            let now = Instant::now();
            if let Some(g) = gpu().as_mut() {
                if let Some(free) = g.free.get_mut(&s) {
                    *free = (*free).max(now);
                    let end = *free;
                    g.unseen.iter_mut().for_each(|unseen| {
                        unseen.insert(end);
                    });
                }
            }
        }
        HOST.with_borrow_mut(|h| {
            if let Some((_, cpu, asked)) = h.at.take() {
                h.away.0 += worked() - cpu;
                h.away.1 += (self.asked)() - asked;
            }
            if std::mem::take(&mut h.waited) {
                (h.back, h.calls_since_wait) = (Some(((self.asked)(), h.away.1)), 0);
            }
        });
    }
}

/// The call that runs launches a graph on `stream`.
pub(crate) fn launches(stream: u64) {
    if !ON.load(Ordering::Acquire) {
        return;
    }
    let mut g = gpu();
    let Some(g) = g.as_mut() else { return };
    HOST.with_borrow_mut(|h| {
        let Some((now, cpu, asked)) = h.at else {
            return;
        };
        let s = (current_device(), stream);
        let free = g.free.get(&s).copied();
        if let (Some((t, c, a)), Some(free)) = (h.since, free) {
            g.steps.push(Step {
                first: h.first.unwrap_or(now).saturating_duration_since(free),
                graph: now.saturating_duration_since(free),
                whole: now - t,
                worked: (cpu - c).saturating_sub(h.away.0),
                asked: (asked - a).saturating_sub(h.away.1),
                calls: h.calls,
                after_wait: h.back.map(|(then, away)| AfterWait {
                    asked: (asked - then).saturating_sub(h.away.1 - away),
                    calls: h.calls_since_wait,
                }),
            });
        }
        g.free.insert(s, free.map_or(now, |f| f.max(now)) + g.takes);
        h.launches = Some(s);
        (h.since, h.away, h.first, h.calls) =
            (Some((now, cpu, asked)), Default::default(), None, 0);
        (h.back, h.calls_since_wait) = (None, 0);
    });
}

/// Event `e` stands on `stream`.
pub(crate) fn stamp(e: u64, stream: u64) {
    if let Some(g) = gpu().as_mut() {
        let at = g
            .free
            .get(&(current_device(), stream))
            .copied()
            .unwrap_or_else(Instant::now);
        g.events.insert(e, at);
    }
}

/// `stream` waits for event `e` before it goes on.
pub(crate) fn stream_waits(stream: u64, e: u64) {
    if let Some(g) = gpu().as_mut() {
        let Some(at) = g.events.get(&e).copied() else {
            return;
        };
        let free = g.free.entry((current_device(), stream)).or_insert(at);
        *free = (*free).max(at);
    }
}

fn until(at: Option<Instant>) {
    let later = at.and_then(|t| gpu().as_mut().and_then(|g| g.waits(t)));
    let (at, mut lasts) = (later.or(at), later.is_some());
    while at.is_some_and(|t| Instant::now() < t) {
        lasts = true;
        std::hint::spin_loop();
    }
    HOST.with_borrow_mut(|h| h.waited |= lasts);
}

/// The host waits until the GPU comes to event `e`.
pub(crate) fn wait(e: u64) {
    let at = gpu().as_ref().and_then(|g| g.events.get(&e).copied());
    until(at);
}

/// The host waits until `stream` is worked off.
pub(crate) fn wait_stream(stream: u64) {
    let at = gpu()
        .as_ref()
        .and_then(|g| g.free.get(&(current_device(), stream)).copied());
    until(at);
}

/// Whether the GPU has not come to event `e` yet. The host's own work until it calls again is a
/// part of its wait then.
pub(crate) fn is_pending(e: u64) -> bool {
    let runs = gpu().as_mut().is_some_and(|g| {
        let at = g.events.get(&e).copied();
        at.is_some_and(|t| g.waits(t).is_some() || Instant::now() < t)
    });
    HOST.with_borrow_mut(|h| {
        if runs {
            (h.looks, h.polled) = (Some(worked()), true);
        } else if std::mem::take(&mut h.polled) {
            // The loop that looked at it ends here: that was the wait.
            h.waited = true;
        }
    });
    runs
}
