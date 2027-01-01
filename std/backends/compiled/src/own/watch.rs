//! **The watch** ([`WatchThread`]): a thread beside every call of the driver. A call that hangs
//! would hold the device's thread, and every client with it, for ever, and nothing in that thread
//! could say so. The owner knows it as a [`Watch`], which promises nothing.
//!
//! **Two limits.** After the first the device is not usable any more, and [`OwnerHealth`] says so
//! at once. If the call still comes back, the owner gives up its arrays. If it does not come back
//! within the second, the process has to end: the thread will never run on, so nothing can close in
//! order.
//!
//! **A call is late or in time, never both.** Its number stands in one atomic word while it is in.
//! The watch marks a late call by putting [`LATE`] there in place of that very number, and the call
//! takes out what stands there as it comes back. A call costs a few atomic writes and no lock. The
//! watch counts from the look that first saw the call, so it finds a call late at most two looks
//! after its limit, and never before it.
use coral_driver_ffi::process_end::{end_at_once, last_words, NOT_AT_REST};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::words::OwnerLimits;
#[cfg(verus_keep_ghost)]
use super::DeviceOwner;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::driver::ProgramDriver;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::KeepsCalls;
use vstd::prelude::*;

verus! {

/// Which function of the driver is called.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatchedCall {
    /// It loads a program.
    Load = 0,
    /// It sends host bytes to a chip.
    ToDevice = 1,
    /// It sends an execution.
    Execute = 2,
    /// It asks for an end.
    Ready = 3,
    /// It waits for an end.
    Wait = 4,
    /// It begins a read-back.
    Read = 5,
    /// It gives the bytes of a read-back.
    Bytes = 6,
    /// It frees an array.
    Free = 7,
    /// It unloads a program.
    Unload = 8,
    /// It closes the device.
    Close = 9,
}

impl WatchedCall {
    /// The function's name.
    pub fn name(self) -> &'static str {
        match self {
            WatchedCall::Load => "load",
            WatchedCall::ToDevice => "to_device",
            WatchedCall::Execute => "execute",
            WatchedCall::Ready => "ready",
            WatchedCall::Wait => "wait",
            WatchedCall::Read => "read",
            WatchedCall::Bytes => "bytes",
            WatchedCall::Free => "free",
            WatchedCall::Unload => "unload",
            WatchedCall::Close => "close",
        }
    }
}

} // verus!
/// In the order of their numbers.
const CALLS: [WatchedCall; 10] = [
    WatchedCall::Load,
    WatchedCall::ToDevice,
    WatchedCall::Execute,
    WatchedCall::Ready,
    WatchedCall::Wait,
    WatchedCall::Read,
    WatchedCall::Bytes,
    WatchedCall::Free,
    WatchedCall::Unload,
    WatchedCall::Close,
];

/// The bits of a call's number that say which function it is.
const CALL_BITS: u32 = 4;

/// Stands in place of a call's number once it is late. No call has this number.
const LATE: u64 = u64::MAX;

verus! {

/// What the watch and the device's thread share.
#[derive(Debug)]
struct Shared {
    /// The number of the call that is in, [`LATE`], or 0 when none is.
    inside: AtomicU64,
    /// Never set again once it is `false`.
    usable: AtomicBool,
    stop: AtomicBool,
}

impl Shared {
    /// Of these three words. Nothing is promised of what they hold.
    fn of(inside: AtomicU64, usable: AtomicBool, stop: AtomicBool) -> Shared {
        Shared { inside, usable, stop }
    }
}

} // verus!
/// **The health of a device**, for other threads than its own: it answers while a call of the
/// driver stands still.
#[derive(Clone, Debug)]
pub struct OwnerHealth {
    shared: Arc<Shared>,
}

impl OwnerHealth {
    /// Whether the device may still be used. Once `false`, it stays so.
    pub fn usable(&self) -> bool {
        self.shared.usable.load(Ordering::Acquire)
    }
}

verus! {

/// **Who watches the calls of a driver, and has the clock.** It promises nothing: whatever it
/// answers, an owner that believes it only waits longer or shorter, or ends.
pub trait Watch {
    /// A call that is in. When it is dropped without [`leave`](Self::leave), as by a panic of the
    /// driver, the call is out as well.
    type Inside;

    /// A time.
    type Moment;

    /// Starts the watch by these limits. `None`: there is none.
    fn start(limits: OwnerLimits) -> Option<Self> where Self: Sized;

    /// A call goes in.
    fn enter(&self, which: WatchedCall) -> Self::Inside;

    /// It came back. Gives whether it was late.
    fn leave(&self, inside: Self::Inside) -> bool;

    /// The owner has given its arrays up.
    fn not_usable(&self);

    /// `limit` from now on.
    fn after(&self, limit: Duration) -> Self::Moment;

    /// How long it is until `then`.
    fn left(&self, then: &Self::Moment) -> Duration;
}

} // verus!
verus! {

/// **What runs beside the device's thread**: the watch's own thread, and its clock. Verus knows
/// neither `JoinHandle` nor `Instant`, so they stand behind this trait, which promises nothing.
/// When it is dropped the thread ends.
trait RunsBeside: Send {
    /// How long ago the watch began.
    fn since_start(&self) -> Duration;
}

/// **The device's side of the watch.** Checked code names this type and gets no promise of it: all
/// that it does is plain, and no proof rests on it.
///
/// Verus takes the plain `impl Watch for WatchThread` only while it knows every field here and both
/// types that the impl names.
pub struct WatchThread {
    shared: Arc<Shared>,
    /// How many calls went in. The device's thread alone counts.
    calls: AtomicU64,
    beside: Box<dyn RunsBeside>,
}

impl WatchThread {
    /// Of its parts. Nothing is promised of them.
    fn of(shared: Arc<Shared>, calls: AtomicU64, beside: Box<dyn RunsBeside>) -> WatchThread {
        WatchThread { shared, calls, beside }
    }
}

/// **Verus has the plain `impl Watch for WatchThread`**: for this very type it opens a definition
/// of the owner. Without that impl it would say nothing, and only this proof, or one of a caller
/// far away, would fail.
proof fn lemma_watch_is_known<D: ProgramDriver>(owner: DeviceOwner<D, WatchThread>)
    ensures
        owner.calls() == owner.view().calls,
{
}

/// A call that is in. It comes out however it ends. After a panic of the driver the device is not
/// used any more.
pub struct CallInside {
    shared: Arc<Shared>,
}

impl CallInside {
    /// Of the watch that shares this. Nothing is promised of it.
    fn of(shared: Arc<Shared>) -> CallInside {
        CallInside { shared }
    }
}

} // verus!
/// The watch's thread, until it is dropped, and when it began.
struct Beside {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    began: Instant,
}

impl RunsBeside for Beside {
    fn since_start(&self) -> Duration {
        self.began.elapsed()
    }
}

impl Drop for CallInside {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.shared.usable.store(false, Ordering::Release);
        }
        self.shared.inside.store(0, Ordering::Release);
    }
}

/// **Ends the process**, on the thread of the watch, with the line that the operator has to read
/// and the exit code of a device that did not come to rest. It runs no exit code of any library:
/// one of them holds the call that hangs.
fn end_process(line: String) {
    last_words(line);
    end_at_once(NOT_AT_REST)
}

impl WatchThread {
    /// Starts the watch, which calls `end` with its last line. `None` when the thread did not
    /// start. Only a test gives another end than [`end_process`].
    pub(super) fn start_with(
        limits: OwnerLimits,
        end: impl Fn(String) + Send + 'static,
    ) -> Option<WatchThread> {
        let (inside, usable, stop) = (
            AtomicU64::new(0),
            AtomicBool::new(true),
            AtomicBool::new(false),
        );
        let shared = Arc::new(Shared::of(inside, usable, stop));
        let own = Arc::clone(&shared);
        let look = (limits.call.min(limits.end) / 64)
            .clamp(Duration::from_millis(1), Duration::from_secs(1));
        let thread = std::thread::Builder::new()
            .name("device-watch".into())
            .spawn(move || {
                let mut seen = LastLook::nothing(Instant::now());
                while !own.stop.load(Ordering::Acquire) {
                    if let Some(line) = seen.look(&own, &limits, Instant::now()) {
                        end(line);
                    }
                    std::thread::park_timeout(look);
                }
            })
            .ok()?;
        let share = Arc::clone(&shared);
        let beside = Box::new(Beside {
            shared,
            thread: Some(thread),
            began: Instant::now(),
        });
        Some(WatchThread::of(share, AtomicU64::new(0), beside))
    }

    /// The device's health, for other threads.
    pub fn health(&self) -> OwnerHealth {
        OwnerHealth {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl Watch for WatchThread {
    type Inside = CallInside;
    /// Counted from the start of the watch.
    type Moment = Duration;

    fn start(limits: OwnerLimits) -> Option<WatchThread> {
        WatchThread::start_with(limits, end_process)
    }

    fn enter(&self, which: WatchedCall) -> CallInside {
        let calls = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
        let number = calls << CALL_BITS | which as u64;
        self.shared.inside.store(number, Ordering::Release);
        CallInside::of(Arc::clone(&self.shared))
    }

    fn leave(&self, inside: CallInside) -> bool {
        inside.shared.inside.swap(0, Ordering::AcqRel) == LATE
    }

    fn not_usable(&self) {
        self.shared.usable.store(false, Ordering::Release);
    }

    fn after(&self, limit: Duration) -> Duration {
        // A limit that no clock can hold is a day.
        let limit = match Instant::now().checked_add(limit) {
            Some(_) => limit,
            None => Duration::from_secs(86_400),
        };
        self.beside.since_start() + limit
    }

    fn left(&self, then: &Duration) -> Duration {
        then.saturating_sub(self.beside.since_start())
    }
}

impl Drop for Beside {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            thread.thread().unpark();
            // One that panicked has ended as well.
            let _ended = thread.join().is_ok();
        }
    }
}

/// What the watch saw at its last look.
struct LastLook {
    /// The call that was in, 0 for none.
    number: u64,
    /// When it was first seen.
    since: Instant,
    /// When it was found late.
    late: Option<Instant>,
    /// Whether its second limit passed too.
    told: bool,
}

impl LastLook {
    fn nothing(now: Instant) -> LastLook {
        LastLook {
            number: 0,
            since: now,
            late: None,
            told: false,
        }
    }

    /// One look, at `now`. Gives the last line of the process when a late call is past its second
    /// limit, once for each call.
    fn look(&mut self, shared: &Shared, limits: &OwnerLimits, now: Instant) -> Option<String> {
        let number = shared.inside.load(Ordering::Acquire);
        if number == LATE {
            let late = self.late?;
            if self.told || now.saturating_duration_since(late) < limits.end {
                return None;
            }
            self.told = true;
            return Some(format!(
                "coral-backend-compiled: the driver's {} has not come back {:?} after its limit of {:?}: the process ends, and no answer of the \
                 requests that were running is complete",
                name_of(self.number),
                limits.end,
                limit_of(self.number, limits),
            ));
        }
        if number != self.number || self.late.is_some() {
            *self = LastLook {
                number,
                ..LastLook::nothing(now)
            };
        }
        if number != 0
            && now.saturating_duration_since(self.since) >= limit_of(number, limits)
            && shared
                .inside
                .compare_exchange(number, LATE, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            shared.usable.store(false, Ordering::Release);
            self.late = Some(now);
        }
        None
    }
}

fn name_of(number: u64) -> &'static str {
    let which = number & ((1 << CALL_BITS) - 1);
    usize::try_from(which)
        .ok()
        .and_then(|which| CALLS.get(which))
        .map_or("call", |call| call.name())
}

/// The first limit of call `number`: one that was told to wait has that time as well.
fn limit_of(number: u64, limits: &OwnerLimits) -> Duration {
    if number & ((1 << CALL_BITS) - 1) == WatchedCall::Wait as u64 {
        limits.call.saturating_add(limits.wait)
    } else {
        limits.call
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: Duration = Duration::from_secs(1);

    fn limits() -> OwnerLimits {
        OwnerLimits {
            steps_in_flight: 1,
            wait: 5 * S,
            call: 10 * S,
            end: 3 * S,
        }
    }

    fn shared() -> Shared {
        Shared {
            inside: AtomicU64::new(0),
            usable: AtomicBool::new(true),
            stop: AtomicBool::new(false),
        }
    }

    fn goes_in(shared: &Shared, call: u64, which: WatchedCall) {
        shared
            .inside
            .store(call << CALL_BITS | which as u64, Ordering::Release);
    }

    #[test]
    fn the_names_stand_at_their_calls_numbers() {
        let all = [
            (WatchedCall::Load, "load"),
            (WatchedCall::ToDevice, "to_device"),
            (WatchedCall::Execute, "execute"),
            (WatchedCall::Ready, "ready"),
            (WatchedCall::Wait, "wait"),
            (WatchedCall::Read, "read"),
            (WatchedCall::Bytes, "bytes"),
            (WatchedCall::Free, "free"),
            (WatchedCall::Unload, "unload"),
            (WatchedCall::Close, "close"),
        ];
        for (call, name) in all {
            assert_eq!(name_of(7 << CALL_BITS | call as u64), name);
        }
    }

    /// The first limit makes the device unusable, and the second one gives the line, once.
    #[test]
    fn a_call_is_late_after_its_first_limit_and_ends_the_process_after_its_second() {
        let (shared, limits, start) = (shared(), limits(), Instant::now());
        let mut seen = LastLook::nothing(start);
        goes_in(&shared, 1, WatchedCall::Execute);
        assert_eq!(seen.look(&shared, &limits, start), None);
        assert_eq!(seen.look(&shared, &limits, start + 9 * S), None);
        assert!(shared.usable.load(Ordering::Acquire), "still in time");
        assert_eq!(seen.look(&shared, &limits, start + 10 * S), None);
        assert!(!shared.usable.load(Ordering::Acquire));
        assert_eq!(seen.look(&shared, &limits, start + 12 * S), None);
        let line = seen
            .look(&shared, &limits, start + 13 * S)
            .expect("the end");
        assert!(
            line.contains("the driver's execute has not come back 3s after its limit of 10s"),
            "{line}"
        );
        assert_eq!(
            seen.look(&shared, &limits, start + 20 * S),
            None,
            "told once"
        );
    }

    /// A call that comes after another gets its whole time, also when no look fell between the two.
    #[test]
    fn a_call_is_not_judged_by_the_time_of_the_one_before() {
        let (shared, limits, start) = (shared(), limits(), Instant::now());
        let mut seen = LastLook::nothing(start);
        goes_in(&shared, 1, WatchedCall::Execute);
        assert_eq!(seen.look(&shared, &limits, start), None);
        goes_in(&shared, 2, WatchedCall::Execute);
        assert_eq!(seen.look(&shared, &limits, start + 11 * S), None);
        assert!(shared.usable.load(Ordering::Acquire));
        assert_eq!(seen.look(&shared, &limits, start + 21 * S), None);
        assert!(
            !shared.usable.load(Ordering::Acquire),
            "control: now it is late"
        );
    }

    /// A late call came back and the close went in: the close has both its limits.
    #[test]
    fn the_call_after_a_late_one_has_its_whole_time() {
        let (shared, limits, start) = (shared(), limits(), Instant::now());
        let mut seen = LastLook::nothing(start);
        goes_in(&shared, 1, WatchedCall::Execute);
        assert_eq!(seen.look(&shared, &limits, start), None);
        assert_eq!(seen.look(&shared, &limits, start + 10 * S), None);
        goes_in(&shared, 2, WatchedCall::Close);
        for at in [14, 23, 25, 27] {
            assert_eq!(seen.look(&shared, &limits, start + at * S), None, "{at}");
        }
        let line = seen.look(&shared, &limits, start + 28 * S);
        assert!(line.is_some_and(|line| line.contains("the driver's close")));
    }

    #[test]
    fn a_wait_has_the_time_that_it_was_told_to_wait_as_well() {
        let (shared, limits, start) = (shared(), limits(), Instant::now());
        let mut seen = LastLook::nothing(start);
        goes_in(&shared, 1, WatchedCall::Wait);
        assert_eq!(seen.look(&shared, &limits, start), None);
        assert_eq!(seen.look(&shared, &limits, start + 14 * S), None);
        assert!(shared.usable.load(Ordering::Acquire));
        assert_eq!(seen.look(&shared, &limits, start + 15 * S), None);
        assert!(!shared.usable.load(Ordering::Acquire));
    }
}
