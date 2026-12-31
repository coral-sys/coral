//! **Work that never ends on one fake GPU** ([`hang_next`]), for any vendor: the next launch,
//! library product or graph launch that a test's GPU is given goes in like any other, and never
//! comes back. Every event recorded after it, on its stream or on one that waited for such an
//! event, does not come: a query says "not ready" each time, and a host wait does not return. A
//! kernel queued behind it has no body run. What ends it is said when it is planted ([`Until`]):
//! the abort of a communicator of that GPU, after which the events read as done though the work was
//! never made, as was measured with NCCL on an H100; or the test alone ([`release`]).
//!
//! It differs from a collective that misses a half ([`crate::rccl`]): that wait fails by name after
//! a grace, since it is a fault of the caller; this one is a GPU that is gone, which no library
//! reports. Copies after it still move their bytes.
use crate::test_support::current_device;
use std::collections::BTreeMap;
use std::ffi::c_int;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// What ends work that hangs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Until {
    /// The abort of a communicator of its GPU once that call is made, or [`release`].
    Abort,
    /// [`release`] alone: a kernel that never ends.
    Released,
}

/// The GPU of the work that hangs, and what ends it.
type Hung = (c_int, Until);

struct State {
    /// The GPUs whose next work hangs.
    next: BTreeMap<c_int, Until>,
    streams: BTreeMap<u64, Hung>,
    /// The events whose last record stands behind work that hangs.
    events: BTreeMap<u64, Hung>,
    /// The host waits that are inside the vendor's call now.
    waits: usize,
}

static STATE: Mutex<State> = Mutex::new(State {
    next: BTreeMap::new(),
    streams: BTreeMap::new(),
    events: BTreeMap::new(),
    waits: 0,
});

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// **The next launch, product or graph launch on GPU `device` hangs**, on whichever stream it is
/// made.
pub fn hang_next(device: c_int, until: Until) {
    state().next.insert(device, until);
}

/// The GPUs told to hang whose next work has not come yet. A test asks this, so that a hang that
/// never was is no pass.
pub fn left() -> Vec<c_int> {
    state().next.keys().copied().collect()
}

/// How many host waits stand behind work that hangs, inside the vendor's call.
pub fn waits() -> usize {
    state().waits
}

/// **Ends all that hangs on GPU `device`**, planted or running: a test's clean-up, which no GPU
/// offers.
pub fn release(device: c_int) {
    state().next.remove(&device);
    end(|on| on.0 == device);
}

/// A communicator of GPU `device` was aborted.
pub(crate) fn aborted(device: c_int) {
    end(|on| *on == (device, Until::Abort));
}

fn end(which: impl Fn(&Hung) -> bool) {
    let mut s = state();
    s.streams.retain(|_, on| !which(on));
    s.events.retain(|_, on| !which(on));
}

/// Work is queued on `stream` by the thread's current GPU: it hangs if that was planted.
pub(crate) fn queued(stream: u64) {
    let device = current_device();
    let mut s = state();
    if let Some(until) = s.next.remove(&device) {
        s.streams.insert(stream, (device, until));
    }
}

/// Whether work on `stream` stands behind work that hangs, or is it.
pub(crate) fn blocked_by_hang(stream: u64) -> bool {
    state().streams.contains_key(&stream)
}

/// Event `e` is recorded on `stream`.
pub(crate) fn on_record(e: u64, stream: u64) {
    let mut s = state();
    match s.streams.get(&stream).copied() {
        Some(on) => s.events.insert(e, on),
        None => s.events.remove(&e),
    };
}

/// `stream` waits for event `e`.
pub(crate) fn on_stream_wait(stream: u64, e: u64) {
    let mut s = state();
    if let Some(on) = s.events.get(&e).copied() {
        s.streams.entry(stream).or_insert(on);
    }
}

/// Whether event `e` does not come.
pub(crate) fn event(e: u64) -> bool {
    state().events.contains_key(&e)
}

/// A host wait for event `e`: it returns once the event is no longer behind work that hangs.
pub(crate) fn wait_event(e: u64) {
    wait(|s| s.events.contains_key(&e));
}

/// A host wait for `stream`, likewise.
pub(crate) fn wait_stream(stream: u64) {
    wait(|s| s.streams.contains_key(&stream));
}

fn wait(hangs: impl Fn(&State) -> bool) {
    let mut s = state();
    if !hangs(&s) {
        return;
    }
    s.waits += 1;
    while hangs(&s) {
        drop(s);
        std::thread::sleep(Duration::from_millis(1));
        s = state();
    }
    s.waits -= 1;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recorder::recording_syms;
    use crate::test_support::set_current_device;
    use coral_driver_ffi::{CoreSyms, Handle};

    /// `cudaErrorNotReady` and `hipErrorNotReady`.
    const NOT_READY: c_int = 600;

    struct Gpu {
        s: CoreSyms,
        streams: [Handle; 2],
        events: [Handle; 2],
    }

    /// GPU `device` with two streams and two events, current on this thread.
    fn gpu(device: c_int) -> Gpu {
        set_current_device(device);
        let s = recording_syms();
        let null = std::ptr::null_mut();
        let (mut streams, mut events) = ([null; 2], [null; 2]);
        for i in 0..2 {
            // SAFETY: each out-pointer is a live local.
            let made = unsafe {
                (
                    (s.stream_create_with_flags)(&mut streams[i], 1),
                    (s.event_create_with_flags)(&mut events[i], 0),
                )
            };
            assert_eq!(made, (0, 0));
        }
        Gpu { s, streams, events }
    }

    impl Gpu {
        /// A launch on stream `i`, then event `i` after it.
        fn work(&self, i: usize) {
            let null = std::ptr::null_mut();
            // SAFETY: the fake reads no argument of a kernel whose sizes nobody registered.
            let r = unsafe {
                (self.s.launch_kernel)(
                    null,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    0,
                    self.streams[i],
                    null.cast(),
                    null.cast(),
                )
            };
            assert_eq!((r, self.record(i, i)), (0, 0));
        }
        fn record(&self, e: usize, on: usize) -> c_int {
            // SAFETY: the fake compares the handles alone.
            unsafe { (self.s.event_record)(self.events[e], self.streams[on]) }
        }
        fn query(&self, e: usize) -> c_int {
            // SAFETY: as above.
            unsafe { (self.s.event_query)(self.events[e]) }
        }
    }

    /// The thread's current GPU joins a group and aborts its communicator.
    fn abort_a_communicator() {
        let (id, mut comm) = ([81u8; 128], std::ptr::null_mut());
        // SAFETY: a live out-pointer and 128 readable bytes.
        let r = unsafe {
            (
                crate::rccl::comm_init_rank(&mut comm, 2, id.as_ptr(), 0),
                crate::rccl::comm_abort(comm),
            )
        };
        assert_eq!(r, (0, 0));
    }

    /// The planted work alone hangs, with what is behind it on its stream and on one that waits for
    /// it; other GPUs go on. An abort on another GPU ends nothing, and one on its own GPU only what
    /// was said to end by it.
    #[test]
    fn what_stands_behind_the_hung_work_does_not_come() {
        // GPUs that no other test of this process uses: the state is the process's.
        let other = gpu(82);
        for (until, by_abort) in [(Until::Abort, 0), (Until::Released, NOT_READY)] {
            let g = gpu(81);
            g.work(0);
            assert_eq!(g.query(0), 0, "control: nothing was planted");
            hang_next(81, until);
            set_current_device(82);
            other.work(0);
            // `left` lists every GPU of the process, those of the tests beside this one too.
            assert_eq!(
                (other.query(0), left().contains(&81)),
                (0, true),
                "the other GPU's work is not it"
            );
            set_current_device(81);
            g.work(0);
            assert_eq!((g.query(0), left().contains(&81)), (NOT_READY, false));
            assert_eq!(
                (g.record(1, 1), g.query(1)),
                (0, 0),
                "stream 1 does not wait for it yet"
            );
            // SAFETY: the fake compares the handles alone.
            assert_eq!(
                unsafe { (g.s.stream_wait_event)(g.streams[1], g.events[0], 0) },
                0
            );
            assert_eq!((g.record(1, 1), g.query(1)), (0, NOT_READY), "now it does");
            set_current_device(82);
            abort_a_communicator();
            assert_eq!(g.query(0), NOT_READY, "another GPU's abort");
            set_current_device(81);
            abort_a_communicator();
            assert_eq!([g.query(0), g.query(1)], [by_abort; 2], "{until:?}");
            release(81);
            assert_eq!([g.query(0), g.query(1)], [0, 0]);
        }
    }

    /// The kernel that hangs and those queued behind it write nothing, also after the abort that
    /// ends them; one queued later does.
    #[test]
    fn no_kernel_after_it_runs() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static RAN: AtomicUsize = AtomicUsize::new(0);
        crate::bodies::give_body("hang_tests_counted", |_| {
            RAN.fetch_add(1, Ordering::SeqCst);
            Ok(())
        });
        let g = gpu(84);
        let (null, mut f): (Handle, Handle) = (std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: a live local and a C string.
        assert_eq!(
            unsafe { (g.s.module_get_function)(&mut f, null, c"hang_tests_counted".as_ptr()) },
            0
        );
        // SAFETY: the kernel has no parameter registered.
        let launch = || unsafe {
            (g.s.launch_kernel)(
                f,
                1,
                1,
                1,
                1,
                1,
                1,
                0,
                g.streams[0],
                null.cast(),
                null.cast(),
            )
        };
        assert_eq!((launch(), RAN.load(Ordering::SeqCst)), (0, 1), "control");
        hang_next(84, Until::Abort);
        assert_eq!((launch(), launch()), (0, 0));
        abort_a_communicator();
        assert_eq!(RAN.load(Ordering::SeqCst), 1, "neither ran");
        assert_eq!(
            (launch(), RAN.load(Ordering::SeqCst)),
            (0, 2),
            "the stream goes on"
        );
    }

    /// Both host waits stay in the vendor's call until the hang ends, and return success then.
    #[test]
    fn a_host_wait_after_it_does_not_return() {
        let g = gpu(83);
        hang_next(83, Until::Released);
        g.work(0);
        let (s, event, stream) = (g.s, g.events[0] as u64, g.streams[0] as u64);
        // SAFETY: the fake compares the handles alone.
        let waits = [
            std::thread::spawn(move || unsafe { (s.event_synchronize)(event as Handle) }),
            std::thread::spawn(move || unsafe { (s.stream_synchronize)(stream as Handle) }),
        ];
        let limit = std::time::Instant::now() + Duration::from_secs(10);
        while super::waits() < 2 {
            assert!(
                std::time::Instant::now() < limit,
                "{} of two waits came",
                super::waits()
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(20));
        assert!(waits.iter().all(|w| !w.is_finished()));
        release(83);
        assert_eq!(waits.map(|w| w.join().expect("the waiting thread")), [0, 0]);
        assert_eq!(super::waits(), 0);
    }
}
