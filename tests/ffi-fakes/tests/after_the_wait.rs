//! **What a thread does between the end of a step and the next launch is counted, and nothing
//! else** (`host_time::AfterWait`). A program of its own, since the fake GPU's clock is one for the
//! whole process.
#![allow(clippy::unwrap_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_driver_ffi::{CoreSyms, Handle};
use coral_ffi_fakes::host_time::{begin, each_step_waits, steps};
use coral_ffi_fakes::recorder::{instantiate, recording_syms};
use std::cell::Cell;
use std::time::Duration;

thread_local! {
    static ASKED: Cell<u64> = const { Cell::new(0) };
}

/// The thread asks the heap `n` times.
fn asks(n: u64) {
    ASKED.set(ASKED.get() + n);
}

const STREAM: Handle = 1 as Handle;
const EVENT: Handle = 5 as Handle;

/// How the host waits: by one call, or by a loop that looks.
#[derive(Clone, Copy)]
enum Waits {
    Sleeps,
    Looks,
}

/// A step: work beside the GPU, the wait, what `then` does, the launch.
fn step(s: &CoreSyms, graph: Handle, waits: Waits, then: impl FnOnce()) {
    asks(7);
    // SAFETY: the fake takes any handle, and follows none.
    unsafe {
        assert_eq!((s.event_record)(EVENT, STREAM), 0);
        match waits {
            Waits::Sleeps => assert_eq!((s.event_synchronize)(EVENT), 0),
            Waits::Looks => {
                while (s.event_query)(EVENT) != 0 {
                    asks(1);
                }
            }
        }
        then();
        assert_eq!((s.graph_launch)(graph, STREAM), 0);
    }
}

/// **One heap request more after the wait is seen, and one call of the driver more; what stands in
/// front of the wait is not.** A launch without a wait before it says nothing.
#[test]
fn what_is_done_after_the_wait_is_counted_and_nothing_else() {
    let s = recording_syms();
    let (mut captured, mut graph, mut none): (Handle, Handle, Handle) = (
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    );
    // SAFETY: as in `step`, and each `&mut` is a place for one handle.
    unsafe {
        assert_eq!((s.stream_begin_capture)(STREAM, 0), 0);
        assert_eq!((s.stream_end_capture)(STREAM, &mut captured), 0);
        assert_eq!(
            instantiate(&mut graph, captured, &mut none, std::ptr::null_mut(), 0),
            0
        );
    }
    // So long that a host which takes this thread off for a moment does not outlast the step.
    begin(Duration::from_millis(200), || ASKED.get());
    // SAFETY: as in `step`.
    let launch = || unsafe { assert_eq!((s.graph_launch)(graph, STREAM), 0) };
    launch();
    for waits in [Waits::Sleeps, Waits::Looks] {
        step(&s, graph, waits, || ());
        step(&s, graph, waits, || asks(1));
        // SAFETY: as in `step`.
        step(&s, graph, waits, || unsafe {
            assert_eq!((s.event_record)(EVENT, STREAM), 0)
        });
    }
    launch();
    let counted = || {
        steps()
            .iter()
            .map(|s| s.after_wait.map(|b| (b.asked, b.calls)))
            .collect::<Vec<_>>()
    };
    let each = [Some((0, 1)), Some((1, 1)), Some((0, 2))];
    assert_eq!(counted(), [&each[..], &each[..], &[None]].concat());
    // A host slower than the step: when it comes to wait the GPU is done, and no step has a number.
    // With `each_step_waits` each has the same as above.
    for holds in [false, true] {
        begin(Duration::ZERO, || ASKED.get());
        if holds {
            each_step_waits();
        }
        launch();
        for waits in [Waits::Sleeps, Waits::Looks] {
            for more in [0, 1] {
                std::thread::sleep(Duration::from_millis(2));
                step(&s, graph, waits, || asks(more));
            }
        }
        launch();
        let number = |asked| holds.then_some((asked, 1));
        assert_eq!(
            counted(),
            [number(0), number(1), number(0), number(1), None]
        );
    }
}
