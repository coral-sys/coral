//! **A drain has a limit**, on fake GPUs (compiled only with `--cfg coral_fake_driver`): the
//! abort's after a close of two GPUs, through the engine runner's one teardown, since every close
//! begins with the aborts; its own (`device::comm::DRAIN_LIMIT`) where no abort began.
//!
//! - A caller that stops between the two halves of a collective by its own decision may close,
//!   whether it said that the session is over (`Sides::end`) or not: the close begins both aborts
//!   before it waits, so the lone half ends at once.
//! - Work that no abort ends gives a fault at the abort's limit, and nothing is destroyed or freed.
//! - One GPU in no group has no abort: its drain gives its own fault at the drain's limit.
//! - A clean close, and one behind slow work that ends within the limit, are as without a limit.
//!   The vendor's blocking wait is made only once the work is done.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_fake_driver::says;
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use coral_backend_gpu::backend::{REFUSED_ABORT_UNFINISHED, REFUSED_DRAIN_UNFINISHED};
use coral_fake_driver::fake_device_with;
use coral_ffi_fakes::recorder::Call;
use two_ranks::{alone, ends, session_on, the_teardown, within, Closed, Session, LIMIT};

mod support;
#[path = "support/two_ranks.rs"]
mod two_ranks;

/// The drain's limit in these tests: far under the time a run may take.
const SHORT: Duration = Duration::from_millis(300);

/// The calls that end or free something: graphs, device memory, slots.
fn freed(c: &Closed) -> usize {
    c.calls
        .iter()
        .filter(|c| {
            matches!(
                c,
                Call::GraphDestroy { .. } | Call::Free(_) | Call::HostFree(_)
            )
        })
        .count()
}

/// The GPUs whose communicator was asked to end, each once, in order.
fn asked(c: &Closed) -> Vec<i32> {
    let mut gpus = ends(&c.calls);
    gpus.sort_unstable();
    gpus
}

#[test]
fn a_close_after_half_a_collective_ends_at_once() {
    let _alone = alone();
    assert!(SHORT * 5 < LIMIT);
    for gpu in [0, 1] {
        for over in [false, true] {
            let c = within("a close behind half a collective", move || {
                let mut s = session_on([1, 1], |_| {}, |dev| dev.set_drain_limit(SHORT));
                assert_eq!(s.half(gpu), Ok(()));
                if over {
                    s.sides.end();
                }
                s.closed(the_teardown)
            });
            println!(
                "GPU {gpu}'s half alone, session over: {over}: {:?} after {:?}",
                c.got, c.took
            );
            assert_eq!(asked(&c), [0, 1], "both ranks were asked to abort");
            assert_eq!(
                (c.got, &c.given_up[..]),
                (Ok(()), &[false, false][..]),
                "the aborts end the half"
            );
            assert!(
                freed(&c) > 0 && c.took < SHORT,
                "{} freed after {:?}",
                freed(&c),
                c.took
            );
        }
    }
}

/// When the work of the slow GPUs ends, and whether the vendor's blocking wait was made before
/// that.
static ENDS_AT: Mutex<Option<Instant>> = Mutex::new(None);
static BLOCKED: AtomicBool = AtomicBool::new(false);
/// `hipErrorNotReady`.
const NOT_READY: c_int = 600;

/// Nothing runs yet, and no blocking wait was made: a test that ran before may have left work that
/// ends in an hour, and a session that is only being made may wait.
fn nothing_runs() {
    *ENDS_AT.lock().unwrap_or_else(PoisonError::into_inner) = None;
    BLOCKED.store(false, Ordering::SeqCst);
}

fn running() -> bool {
    ENDS_AT
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .is_some_and(|at| Instant::now() < at)
}

extern "C" fn slow_query(_: *mut c_void) -> c_int {
    if running() {
        NOT_READY
    } else {
        0
    }
}

extern "C" fn slow_sync(_: *mut c_void) -> c_int {
    BLOCKED.fetch_or(running(), Ordering::SeqCst);
    0
}

/// A close of a session with every half in place, whose work ends `work` after the close began.
fn a_close_after(work: Duration, limit: Duration) -> Closed {
    nothing_runs();
    within("a close behind slow work", move || {
        let slow = |s: &mut coral_driver_ffi::CoreSyms| {
            (s.event_query, s.stream_synchronize) = (slow_query, slow_sync);
        };
        let s: Session = session_on([1, 1], slow, |dev| dev.set_abort_limit(limit)).work();
        s.closed(|parts| {
            *ENDS_AT.lock().unwrap_or_else(PoisonError::into_inner) = Some(Instant::now() + work);
            the_teardown(parts)
        })
    })
}

#[test]
fn work_that_ends_within_the_limit_is_waited_for() {
    let _alone = alone();
    let long = SHORT * 5;
    for work in [Duration::ZERO, SHORT] {
        let c = a_close_after(work, long);
        assert_eq!(
            (c.got, &c.given_up[..], asked(&c)),
            (Ok(()), &[false, false][..], vec![0, 1]),
            "work of {work:?}"
        );
        assert!(
            c.took >= work && c.took < long,
            "work of {work:?}: the close took {:?}",
            c.took
        );
        assert!(
            freed(&c) > c.memory.len(),
            "the graphs, the memory and the slots are gone"
        );
        assert!(
            !BLOCKED.load(Ordering::SeqCst),
            "a blocking wait behind work that still ran"
        );
    }
    let c = a_close_after(long, SHORT);
    assert_eq!(
        (c.got, freed(&c)),
        (Err(says(REFUSED_ABORT_UNFINISHED)), 0),
        "control: the same work past the limit"
    );
    assert!(c.took >= SHORT && c.took < long && !BLOCKED.load(Ordering::SeqCst));
}

#[test]
fn one_gpu_in_no_group_has_the_drains_own_limit() {
    let _alone = alone();
    let drained = |work: Duration| {
        nothing_runs();
        within("a drain of one GPU", move || {
            let slow: fn(&mut coral_driver_ffi::CoreSyms) =
                |s| (s.event_query, s.stream_synchronize) = (slow_query, slow_sync);
            let mut dev = fake_device_with(0, slow).expect("a GPU");
            dev.set_drain_limit(SHORT);
            let from = Instant::now();
            *ENDS_AT.lock().unwrap_or_else(PoisonError::into_inner) = Some(from + work);
            let got = dev.drain().map(|_| ()).map_err(|e| e.code().cast_signed());
            let took = from.elapsed();
            dev.abandon();
            (got, took)
        })
    };
    let (got, took) = drained(SHORT / 3);
    assert_eq!(got, Ok(()), "work within the limit is waited for");
    assert!(
        took >= SHORT / 3 && !BLOCKED.load(Ordering::SeqCst),
        "it took {took:?}"
    );
    // Work that ends in an hour: that the drain comes back at all is its limit.
    let (got, took) = drained(Duration::from_secs(3600));
    assert_eq!(got, Err(REFUSED_DRAIN_UNFINISHED), "work past it");
    assert!(
        took >= SHORT && !BLOCKED.load(Ordering::SeqCst),
        "it took {took:?}"
    );
}
