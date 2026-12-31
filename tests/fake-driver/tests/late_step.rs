//! **What a process says of its late steps** (`device::a_step_is_late`), which `GET /health` reads
//! (compiled only with `--cfg coral_fake_driver`, on the recording fake vendor and the fake RCCL).
//! It speaks for the whole process, so this file has one test: false before any step is late; true
//! while a step on one GPU is past its limit, and false again once that step ended well, as nothing
//! was aborted; true once a step of two GPUs was aborted, until that session is closed whole; and
//! true for good once a session gave a GPU up, whose work may still run.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use coral_backend_hip::{HipBackend, HipGpu};
use coral_backend_gpu::backend::REFUSED_ABORTED;
use coral_backend_gpu::device::a_step_is_late;
use coral_fake_driver::{fake_device_beside, says, told};
use coral_ffi_fakes::rccl::set_failing_aborts;
use coral_runtime_plugin::plugin::backend::{DeviceStream, DevRange};
use two_ranks::{none, session_on, the_teardown, within, LEN};
use vstd::prelude::{Ghost, Tracked};

mod support;
#[path = "support/two_ranks.rs"]
mod two_ranks;

/// A step's limit here, and how long the watch then waits for the aborts: longer than this test
/// looks.
const SHORT: Duration = Duration::from_millis(100);
const ABORTS: Duration = Duration::from_secs(20);

/// Whether the vendor's wait goes on.
static HELD: AtomicBool = AtomicBool::new(true);

extern "C" fn held(_: *mut c_void) -> c_int {
    while HELD.load(Ordering::Acquire) {
        std::thread::sleep(Duration::from_millis(1));
    }
    0
}

fn aborts(dev: &mut HipGpu) {
    dev.set_step_limit(SHORT);
    dev.set_abort_limit(ABORTS);
}

/// Looks every millisecond, 10,000 times at most, whether a step is late or not, as `want`.
fn comes(want: bool) -> bool {
    (0..10_000).any(|_| {
        let is = a_step_is_late() == want;
        if !is {
            std::thread::sleep(Duration::from_millis(1));
        }
        is
    })
}

#[test]
fn a_late_step_is_told_until_it_ends_well_or_its_session_closed_and_for_good_once_a_gpu_was_given_up(
) {
    assert!(!a_step_is_late());
    let one = std::thread::spawn(|| {
        let mut dev = fake_device_beside(0, |s| s.event_synchronize = held).expect("a fake device");
        aborts(&mut dev);
        let mut g = support::given_alone(dev, (0, 9), &[LEN], &[LEN]).expect("given");
        let (mut b, slot): (HipBackend, _) = (g.devs.remove(0), g.slots.remove(0));
        let to = DevRange::new(0, g.buffers[0].base_addr(), LEN);
        let t = b
            .upload(0, Ghost::assume_new(), slot, &to, &none())
            .map_err(|(f, _)| f)
            .expect("an upload");
        b.host_wait(&t)
            .map(|_: Tracked<_>| ())
            .map_err(|f| told(&f))
    });
    let late = comes(true);
    HELD.store(false, Ordering::Release);
    assert!(late, "a step past its limit was not told");
    assert_eq!(one.join().expect("no panic"), Ok(()));
    assert!(
        comes(false),
        "the step ended well, and the process still says that it is late"
    );

    // Half a collective, waited for past its limit, and the close.
    let hung = || {
        within("a wait for half a collective", || {
            let mut s = session_on([1, 1], |_| {}, aborts);
            assert_eq!(s.half(0), Ok(()));
            let got = s
                .sides
                .observe(0, &s.tickets[0], true)
                .map(|_| ())
                .map_err(|f| told(&f));
            assert_eq!((got, a_step_is_late()), (Err(says(REFUSED_ABORTED)), true));
            s.closed(the_teardown).got
        })
    };
    assert_eq!(hung(), Ok(()));
    assert!(
        comes(false),
        "the session closed whole, and the process still says that it is late"
    );

    // Rank 1's abort is the one that fails, since the fake ends rank 0's wait by rank 0's own
    // abort.
    set_failing_aborts(&[1]);
    assert!(hung().is_err(), "an abort that fails gives both GPUs up");
    // Longer than the watch's next looks.
    std::thread::sleep(SHORT);
    assert!(
        a_step_is_late(),
        "two GPUs were given up, and the process says that it is healthy"
    );
}
