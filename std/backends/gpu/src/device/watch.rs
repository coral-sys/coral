//! **The watch of a session** ([`SessionAbort`]): a thread beside the vendor's calls that may hang.
//! A call that hangs would hold the session's thread forever, and every client with it.
//!
//! **What the watch reads of one GPU** ([`Watched`]). A call that may hang goes in through it
//! ([`Gpu::watched`](super::Gpu::watched), [`Watched::drains`]) and comes out however it ends; a
//! panic drops the handle, and its `Watched` with it. That costs two atomic stores and no lock:
//! before the call a number that no call of this GPU had before, with the kind of its limit in its
//! two lowest bits, and after it 0. So the watch never judges one call by another's limit. It
//! counts a call's time from the look that first saw its number: a call is found late up to two
//! looks after its limit, never before it.
//!
//! **A late call in a session with communicators**: the watch begins every abort of the session
//! ([`SessionAbort::abort_all`]). An abort ends a collective that misses a half, so its event
//! completes, the vendor's call comes back, and the handle, which reads the session's flag after
//! it, refuses. A handle's own [`abort_comm`](super::Gpu::abort_comm) goes the same way, so a
//! session ends once. Aborts are all that the watch begins; the next paragraph is about a hang that
//! no abort ends, such as one inside a library that has none.
//!
//! **A late call that no abort brings back** (a kernel that never ends; one GPU has no
//! communicator): the session's thread will never return, so nothing can close in order. Once the
//! abort's limit has passed too, the process says so in one line and ends with exit code 4
//! ([`NOT_AT_REST`]) by [`end_at_once`], which runs no library's exit code. Every client's
//! connection closes without an end message: no answer that was running is complete.
//!
//! An abort touches no other session of the process: a communicator belongs to one session, and no
//! two sessions share a GPU.
use std::sync::atomic::{fence, AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use coral_driver_ffi::process_end::{end_at_once, last_words, NOT_AT_REST};
use coral_driver_ffi::{Teardown, VendorError};

use super::own_refusal;
use crate::backend::{REFUSED_ABORTED, REFUSED_NO_WATCH};

/// What [`a_step_is_late`] reads: the calls of all sessions that are late now, those that ended a
/// session which still lives, and one for each session that gave a GPU up, for good.
static LATE_WAITS: AtomicU32 = AtomicU32::new(0);

/// **Whether this process is unhealthy**: a call of any session is past its limit, a session that
/// ended by one is not closed yet, or a session gave a GPU up, whose work may still run. It is one
/// atomic read, so it can answer while the session's thread still waits. On one GPU a step may
/// still end well after its limit, and then this is false again. No proof reads it, and no token
/// that is served rests on it.
pub fn a_step_is_late() -> bool {
    LATE_WAITS.load(Ordering::Acquire) != 0
}

/// **How long this session's calls may take.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaitLimits {
    /// A call that waits for a step, sends work or replays.
    pub step: Duration,
    /// The end of a drain, both ends of a capture, a graph's destruction, a GPU's close.
    pub drain: Duration,
    /// How long after the session's aborts began a call may still take.
    pub aborts: Duration,
}

impl WaitLimits {
    /// The limits of a GPU outside a session.
    pub const DEFAULT: WaitLimits = WaitLimits {
        step: super::comm::STEP_LIMIT,
        drain: super::comm::DRAIN_LIMIT,
        aborts: super::comm::ABORT_LIMIT,
    };

    /// How long the watch waits between two looks: a 64th of the shortest limit, but at least a
    /// millisecond and at most a second.
    fn look(&self) -> Duration {
        let shortest = self.step.min(self.drain).min(self.aborts);
        (shortest / 64).clamp(Duration::from_millis(1), Duration::from_secs(1))
    }
}

/// Which limit a call has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// [`WaitLimits::step`].
    Step = 0,
    /// [`WaitLimits::drain`].
    Drain = 1,
    /// A GPU's close, and a drain's own poll: [`WaitLimits::drain`], also once the session's aborts
    /// began. Every session of several GPUs ends by aborts, a clean one too, and the close frees
    /// all of the GPU's memory, which may take longer than the end of an abort.
    Close = 2,
}

/// The bits of a call's number that hold its [`Kind`].
const KIND_BITS: u32 = 2;

/// **One way to end a call that hangs**, such as a communicator's abort.
pub(super) trait EndsWait: Send + Sync {
    /// Marks what it ends as lost, without waiting.
    fn announce(&self);
    /// Begins the end, once however many ask, on a thread of its own, without waiting.
    fn begin(&self, raised: &Raised);
}

/// **Proof that the session's flag is up**: only this module makes one, right after it raised the
/// flag.
pub(super) struct Raised(());

/// **One session's end by abort, and its watch.** Its GPUs share it, and it knows no other session.
pub struct SessionAbort {
    shared: Arc<Shared>,
    watch: Mutex<Option<JoinHandle<()>>>,
}

struct Shared {
    limits: WaitLimits,
    /// When the aborts began: written before `over`, so whoever sees `over` set finds it.
    over_at: Mutex<Option<Instant>>,
    /// Set before any abort begins, and never cleared.
    over: AtomicBool,
    ways: Mutex<Vec<Arc<dyn EndsWait>>>,
    /// One for each GPU.
    places: Box<[Place]>,
    /// What this session's late calls added to [`LATE_WAITS`].
    counted: AtomicU32,
    gave_up: AtomicBool,
    stop: Mutex<bool>,
    stopped: Condvar,
}

/// One GPU's place, as the watch reads it.
#[derive(Default)]
struct Place {
    /// The number of the call that is in, 0 when none is.
    number: AtomicU64,
    /// The GPU's ordinal, for the watch's messages.
    ordinal: AtomicI32,
}

/// Locks `m`, also after a holder panicked: no holder here leaves a half-made value.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl SessionAbort {
    /// The abort state of a session over `gpus` GPUs. Its watch is not started.
    #[must_use]
    pub fn new(limits: WaitLimits, gpus: usize) -> Arc<SessionAbort> {
        let shared = Shared {
            limits,
            over_at: Mutex::new(None),
            over: AtomicBool::new(false),
            ways: Mutex::default(),
            places: (0..gpus).map(|_| Place::default()).collect(),
            counted: AtomicU32::new(0),
            gave_up: AtomicBool::new(false),
            stop: Mutex::new(false),
            stopped: Condvar::new(),
        };
        Arc::new(SessionAbort {
            shared: Arc::new(shared),
            watch: Mutex::new(None),
        })
    }

    /// **Starts the watch**, unless it runs. This comes after the last step of device
    /// initialization that sets an environment variable, since the watch is a thread.
    ///
    /// # Errors
    /// `REFUSED_NO_WATCH` when the thread did not start.
    pub fn start_watch(&self) -> Result<(), VendorError> {
        let mut watch = lock(&self.watch);
        if watch.is_none() {
            let shared = Arc::clone(&self.shared);
            let named = std::thread::Builder::new().name("step-watch".into());
            *watch = Some(
                named
                    .spawn(move || shared.watch())
                    .map_err(|_| own_refusal(REFUSED_NO_WATCH))?,
            );
        }
        Ok(())
    }

    /// This session's limits.
    pub(super) fn limits(&self) -> WaitLimits {
        self.shared.limits
    }

    /// Whether the session's aborts began.
    pub(super) fn over(&self) -> bool {
        self.shared.over.load(Ordering::Acquire)
    }

    /// **Whether the session's aborts began before the driver gave the answer just read.** The
    /// fence keeps this read after the driver's read of the event: an event that an abort completed
    /// is never seen as done with the flag still down.
    pub(super) fn over_by_now(&self) -> bool {
        fence(Ordering::SeqCst);
        self.over()
    }

    /// **Begins every abort of the session, without waiting**: the one way that they begin. Gives
    /// how many there are.
    pub(super) fn abort_all(&self) -> usize {
        self.shared.abort_all()
    }

    /// **Adds one more way to end a call: that of a communicator that joined.**
    ///
    /// # Errors
    /// `REFUSED_ABORTED` when the session ended while the communicator was starting: `way` has
    /// begun then.
    pub(super) fn add_way(&self, way: Arc<dyn EndsWait>) -> Result<(), VendorError> {
        let mut ways = lock(&self.shared.ways);
        ways.push(Arc::clone(&way));
        // `over` changes only under this lock: `abort_all` either went through the list before this
        // push, and `over` is up here, or will find `way` in it.
        if self.over() {
            way.announce();
            way.begin(&Raised(()));
            return Err(own_refusal(REFUSED_ABORTED));
        }
        Ok(())
    }

    /// **One of the session's GPUs is given up**: every abort begins, since a peer may wait for it,
    /// and the process stays unhealthy.
    pub(super) fn note_gave_up(&self) {
        self.abort_all();
        if !self.shared.gave_up.swap(true, Ordering::AcqRel) {
            LATE_WAITS.fetch_add(1, Ordering::AcqRel);
        }
    }
}

impl Drop for SessionAbort {
    /// No GPU of the session is left, so no call is in: the watch ends, and what it counted is
    /// taken back. The count for a GPU that was given up stays.
    fn drop(&mut self) {
        *lock(&self.shared.stop) = true;
        self.shared.stopped.notify_all();
        if let Some(watch) = lock(&self.watch).take() {
            // A watch that panicked has ended as well.
            let _ended = watch.join().is_ok();
        }
        LATE_WAITS.fetch_sub(
            self.shared.counted.load(Ordering::Acquire),
            Ordering::AcqRel,
        );
    }
}

/// What the watch knows of one GPU.
#[derive(Clone, Copy)]
struct Seen {
    /// The call that was in at the last look, 0 for none.
    number: u64,
    since: Instant,
    /// When the watch found it late.
    late: Option<Instant>,
    /// Whether its lateness ended the session, so that its count stays until the session is
    /// dropped.
    ended: bool,
}

impl Shared {
    fn abort_all(&self) -> usize {
        let ways = lock(&self.ways);
        lock(&self.over_at).get_or_insert_with(Instant::now);
        self.over.store(true, Ordering::SeqCst);
        // Every group's own flag is up before any abort can let a call of its group come back.
        ways.iter().for_each(|w| w.announce());
        let raised = Raised(());
        ways.iter().for_each(|w| w.begin(&raised));
        ways.len()
    }

    /// The watch, until the session is dropped.
    fn watch(&self) {
        let none = Seen {
            number: 0,
            since: Instant::now(),
            late: None,
            ended: false,
        };
        let mut seen = vec![none; self.places.len()];
        let mut stop = lock(&self.stop);
        while !*stop {
            drop(stop);
            for (place, seen) in self.places.iter().zip(&mut seen) {
                self.look(place, seen);
            }
            stop = lock(&self.stop);
            if !*stop {
                stop = self
                    .stopped
                    .wait_timeout(stop, self.limits.look())
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
        }
    }

    /// One look at `place`.
    fn look(&self, place: &Place, seen: &mut Seen) {
        let number = place.number.load(Ordering::Acquire);
        if number != seen.number {
            // The late call is back. When nothing was aborted for it the session goes on.
            if seen.late.is_some() && !seen.ended {
                self.counted.fetch_sub(1, Ordering::AcqRel);
                LATE_WAITS.fetch_sub(1, Ordering::AcqRel);
            }
            *seen = Seen {
                number,
                since: Instant::now(),
                late: None,
                ended: false,
            };
        }
        if number == 0 {
            return;
        }
        // Read `over` before `over_at`, the reverse of the order in which `abort_all` writes them.
        let over = self.over.load(Ordering::Acquire);
        if !over && seen.late.is_none() && seen.since.elapsed() >= self.limit_of(number) {
            self.late(place, seen);
            return;
        }
        let ends = if over {
            *lock(&self.over_at)
        } else {
            seen.late
        };
        let Some(from) = ends else { return };
        let still = if number & 3 == Kind::Close as u64 {
            self.limits.drain.max(self.limits.aborts)
        } else {
            self.limits.aborts
        };
        if from.max(seen.since).elapsed() >= still && place.number.load(Ordering::Acquire) == number
        {
            let gpu = place.ordinal.load(Ordering::Acquire);
            last_words(format!(
                "coral-backend-simt: GPU {gpu}: a call has not ended {still:?} after its limit or the session's aborts: the process ends, and no \
                 answer of the requests that were running is complete"
            ));
            end_at_once(NOT_AT_REST);
        }
    }

    /// The call that `seen` names is past its limit. A call that came back meanwhile is not late.
    ///
    /// One that comes back between this check and the first flag was right. Its tokens still go to
    /// nobody unless the host had read them before the flag, since the host asks the flag again
    /// after its read (`Gpu::none_began_by_now`, which `HostSide::run_host_read` asks by
    /// `DeviceStream::no_abort_yet`). The session is aborted all the same, which costs a server
    /// whose step took the whole limit.
    fn late(&self, place: &Place, seen: &mut Seen) {
        if place.number.load(Ordering::Acquire) != seen.number {
            return;
        }
        seen.late = Some(Instant::now());
        self.counted.fetch_add(1, Ordering::AcqRel);
        LATE_WAITS.fetch_add(1, Ordering::AcqRel);
        seen.ended = !lock(&self.ways).is_empty();
        let aborts = if seen.ended { self.abort_all() } else { 0 };
        let gpu = place.ordinal.load(Ordering::Acquire);
        last_words(format!(
            "coral-backend-simt: GPU {gpu}: a call has not ended after {:?}; communicators asked to abort: {aborts}",
            self.limit_of(seen.number)
        ));
    }

    /// The limit of call `number`, by its kind.
    fn limit_of(&self, number: u64) -> Duration {
        if number & 3 == Kind::Step as u64 {
            self.limits.step
        } else {
            self.limits.drain
        }
    }
}

/// **One GPU's place in its session.**
pub(super) struct Watched {
    session: Arc<SessionAbort>,
    at: usize,
    /// How many calls went in.
    calls: u64,
    /// Whether the session's watch runs, so that a call after the first takes no lock.
    watch_runs: bool,
    /// Whether a call is in.
    inside: bool,
    /// The runtime of a close that is in: once this value drops, after the close, it says how the
    /// close ended.
    close: Option<Teardown>,
}

impl Watched {
    /// GPU `ordinal` as number `at` of `session`; `None` for a session without that many GPUs.
    pub(super) fn of(session: &Arc<SessionAbort>, at: usize, ordinal: i32) -> Option<Watched> {
        session
            .shared
            .places
            .get(at)?
            .ordinal
            .store(ordinal, Ordering::Release);
        Some(Watched {
            session: Arc::clone(session),
            at,
            calls: 0,
            watch_runs: false,
            inside: false,
            close: None,
        })
    }

    /// The place of GPU `ordinal` outside a session: in a session of its own.
    pub(super) fn alone(limits: WaitLimits, ordinal: i32) -> Watched {
        let session = SessionAbort::new(limits, 1);
        session.shared.places[0]
            .ordinal
            .store(ordinal, Ordering::Release);
        Watched {
            session,
            at: 0,
            calls: 0,
            watch_runs: false,
            inside: false,
            close: None,
        }
    }

    /// Its session.
    pub(super) fn session(&self) -> &Arc<SessionAbort> {
        &self.session
    }

    /// **A call goes in**, until [`Watched::come_out`]. One that goes in while another is in leaves
    /// that one's number: the outer call's limit holds for both. Gives whether this call is the one
    /// that has to come out.
    ///
    /// # Errors
    /// `REFUSED_NO_WATCH` when the watch did not start: no call that waits for a step goes without
    /// a limit.
    pub(super) fn go_in(&mut self, kind: Kind) -> Result<bool, VendorError> {
        if self.inside {
            return Ok(false);
        }
        if !self.watch_runs {
            self.session.start_watch()?;
            self.watch_runs = true;
        }
        self.number(kind);
        Ok(true)
    }

    /// The call that went in has come back.
    pub(super) fn come_out(&mut self) {
        self.inside = false;
        self.tell(0);
    }

    /// **Runs `call` under the drain's limit.** Without a watch it runs all the same, since a close
    /// is never left out because a thread is missing: what a close waits for was polled before,
    /// with a limit of its own.
    pub(super) fn under_drain_limit<T>(&mut self, call: impl FnOnce() -> T) -> T {
        self.under(Kind::Drain, call)
    }

    /// **Runs `call`, a poll with a clock of its own, under the close's limit.** It records its
    /// events first, and a record is a send, which may hang behind a hung GPU before the clock is
    /// read. After the aborts the poll ends itself at their limit; this limit is longer, so the
    /// process does not end beside it.
    pub(super) fn under_close_limit<T>(&mut self, call: impl FnOnce() -> T) -> T {
        self.under(Kind::Close, call)
    }

    fn under<T>(&mut self, kind: Kind, call: impl FnOnce() -> T) -> T {
        let ours = self.go_in(kind).unwrap_or(false);
        let r = call();
        if ours {
            self.come_out();
        }
        r
    }

    /// **The GPU's close goes in**, and comes out with this value's own drop. A call that a panic
    /// left in is over: the close has its whole limit.
    pub(super) fn go_in_to_the_end(&mut self, runtime: Teardown) {
        self.close = Some(runtime);
        self.inside = false;
        let _watched = self.go_in(Kind::Close).is_ok();
    }

    fn number(&mut self, kind: Kind) {
        self.inside = true;
        self.calls += 1;
        self.tell(self.calls << KIND_BITS | kind as u64);
    }

    fn tell(&self, number: u64) {
        if let Some(place) = self.session.shared.places.get(self.at) {
            place.number.store(number, Ordering::Release);
        }
    }
}

impl Drop for Watched {
    fn drop(&mut self) {
        self.tell(0);
        // A runtime that did not come to rest gave its GPU up, however its handle was dropped.
        if self
            .close
            .take()
            .is_some_and(|runtime| runtime.came_to_rest().is_err())
        {
            self.session.note_gave_up();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A way that remembers what it was asked, and whether the session's flag was up as it was.
    struct Way(Mutex<Vec<&'static str>>, Arc<Shared>);
    impl Way {
        fn of(s: &SessionAbort) -> Arc<Way> {
            Arc::new(Way(Mutex::default(), Arc::clone(&s.shared)))
        }
        fn asked(&self, what: &'static str) {
            let up = self.1.over.load(Ordering::Acquire) && lock(&self.1.over_at).is_some();
            lock(&self.0).push(if up { what } else { "before the flag" });
        }
    }
    impl EndsWait for Way {
        fn announce(&self) {
            self.asked("announce");
        }
        fn begin(&self, _: &Raised) {
            self.asked("begin");
        }
    }

    const FAR: Duration = Duration::from_secs(600);

    fn session(gpus: usize) -> Arc<SessionAbort> {
        SessionAbort::new(
            WaitLimits {
                step: FAR,
                drain: FAR,
                aborts: FAR,
            },
            gpus,
        )
    }

    /// The session's flag is up before any way hears of the end, and every way hears of it before
    /// any begins. One that joins after the end begins at once and is refused.
    #[test]
    fn a_way_that_comes_after_the_end_begins_and_is_refused() {
        let s = session(2);
        let (a, b, late) = (Way::of(&s), Way::of(&s), Way::of(&s));
        assert_eq!(
            [s.add_way(a.clone()), s.add_way(b.clone())],
            [Ok(()), Ok(())]
        );
        assert!(!s.over() && lock(&a.0).is_empty(), "control: nothing began");
        assert_eq!(s.abort_all(), 2);
        assert_eq!([&*lock(&a.0), &*lock(&b.0)], [&["announce", "begin"]; 2]);
        assert_eq!(s.add_way(late.clone()), Err(own_refusal(REFUSED_ABORTED)));
        assert_eq!(*lock(&late.0), ["announce", "begin"]);
    }

    /// Whichever comes first, the end or the join, the way begins.
    #[test]
    fn no_way_is_missed_when_a_join_meets_the_end() {
        for _ in 0..1000 {
            let s = session(1);
            let way = Way::of(&s);
            std::thread::scope(|t| {
                t.spawn(|| s.abort_all());
                let _joined = s.add_way(way.clone()).is_ok();
            });
            assert!(lock(&way.0).contains(&"begin"));
        }
    }

    /// A call that is back at the second look is not late; one that is still in is, by the limit of
    /// its own kind.
    #[test]
    fn a_call_is_late_by_its_own_limit_and_only_while_it_is_in() {
        let s = SessionAbort::new(
            WaitLimits {
                step: Duration::ZERO,
                drain: FAR,
                aborts: FAR,
            },
            1,
        );
        let (shared, now) = (&s.shared, Instant::now());
        let mut seen = Seen {
            number: 0,
            since: now,
            late: None,
            ended: false,
        };
        let place = &shared.places[0];
        let goes_in = |call: u64, kind: Kind| {
            place
                .number
                .store(call << KIND_BITS | kind as u64, Ordering::Release)
        };
        goes_in(1, Kind::Drain);
        shared.look(place, &mut seen);
        assert!(seen.late.is_none(), "a drain has the drain's limit");
        goes_in(2, Kind::Step);
        let mut old = Seen {
            number: 3 << KIND_BITS,
            ..seen
        };
        shared.late(place, &mut old);
        assert!(old.late.is_none(), "another call is in by now");
        shared.look(place, &mut seen);
        assert!(
            seen.late.is_some() && !seen.ended,
            "a step past its limit, with no way to end it"
        );
        assert_eq!(shared.counted.load(Ordering::Acquire), 1);
        place.number.store(0, Ordering::Release);
        shared.look(place, &mut seen);
        assert_eq!(
            shared.counted.load(Ordering::Acquire),
            0,
            "it came back and nothing was aborted: the session goes on"
        );
    }

    /// A call that goes in while another is in leaves the outer one's number, and does not end its
    /// watch.
    #[test]
    fn a_call_inside_another_does_not_end_the_outer_ones_watch() {
        let mut gpu = Watched::alone(
            WaitLimits {
                step: FAR,
                drain: FAR,
                aborts: FAR,
            },
            0,
        );
        let now = |s: &Watched| s.session.shared.places[0].number.load(Ordering::Acquire);
        assert_eq!(gpu.go_in(Kind::Step), Ok(true));
        let outer = now(&gpu);
        gpu.under_drain_limit(|| ());
        assert_eq!(now(&gpu), outer);
        gpu.come_out();
        assert_eq!(now(&gpu), 0);
    }
}
