//! **A close that fails gives its fault back, and frees nothing** (compiled only with
//! `--cfg coral_fake_driver`, on the recording fake vendor and the fake RCCL).
//!
//! `close_devices` over two joined GPUs, when the end of a communicator fails: the vendor's own
//! abort fails (`set_failing_aborts`), on the first GPU, on the second or on both. The fault comes
//! back, and both handles are given up, also the one whose communicator had ended well: its memory
//! may still be the peer's operand. Verus cannot see a failed end that is ignored, since
//! `Backend::end_comms` says the same of the handle on `Ok` and on `Err`. So this test is what
//! holds it.
//!
//! A wait that fails on either GPU does the same: its own code comes back, and both are given up.
//!
//! What a handle given up means here: no vendor call frees a byte on either GPU. Control: a clean
//! close frees all of it.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]

use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use coral_backend_hip::HipBackend;
use coral_backend_gpu::backend::REFUSED_ABORT_UNFINISHED;
use coral_fake_driver::{fake_collectives, fake_device_beside, says, told, Says};
use coral_driver_ffi::CoreSyms;
use coral_ffi_fakes::rccl::{set_failing_aborts, ABORT_FAILED};
use coral_ffi_fakes::test_support::current_device;
use coral_runtime_plugin::plugin::joined::SealedCommunicators;
use coral_runtime_plugin::plugin::close::close_devices;
use support::device_table::given;
use support::opened_pair;

mod support;

/// RCCL's code for a bf16, and the host's row.
const BF16: i32 = 9;
const HOST: u64 = 9;

/// One test at a time: the planted failure and the count of frees are the process's.
static ALONE: Mutex<()> = Mutex::new(());

fn alone() -> MutexGuard<'static, ()> {
    ALONE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The vendor frees made, device and host.
static FREES: AtomicUsize = AtomicUsize::new(0);

extern "C" fn count_free(_: *mut c_void) -> c_int {
    FREES.fetch_add(1, Ordering::SeqCst);
    0
}

/// The GPU whose waits fail, or none, and the code they give: hipErrorLaunchFailure.
static FAILS_ON: AtomicI32 = AtomicI32::new(NONE);
const NONE: c_int = -1;
const LOST: c_int = 719;

/// A wait for a stream or an event of the thread's current GPU. No test here queues work, so there
/// is nothing to wait for.
extern "C" fn wait(_: *mut c_void) -> c_int {
    if current_device() == FAILS_ON.load(Ordering::SeqCst) {
        LOST
    } else {
        0
    }
}

fn edit(s: &mut CoreSyms) {
    (s.free, s.host_free) = (count_free, count_free);
    (s.stream_synchronize, s.event_synchronize, s.event_query) = (wait, wait, wait);
}

/// Two handles joined to one group, each with one buffer, and their communicators; the ranks
/// `failing` cannot abort.
fn pair(failing: &[u32]) -> (Vec<HipBackend>, SealedCommunicators<HipBackend>) {
    set_failing_aborts(failing);
    let c = Arc::new(fake_collectives().expect("the fake RCCL"));
    let id = c.unique_id().expect("an id");
    let gpus = [0, 1].map(|d| fake_device_beside(d, edit).expect("a fake device"));
    let p = opened_pair(gpus, (&c, &id), &[(0, BF16)], HOST).expect("opened");
    let g = given(
        p.session,
        (p.devs, p.comms, p.hosts),
        &[(0, 512), (1, 512)],
        &[],
    )
    .expect("given");
    FREES.store(0, Ordering::SeqCst);
    (g.devs, g.comms)
}

/// What the close of `x` gives, a fault by its GPU's place and what it says, and the frees made.
fn close(
    (devs, comms): (Vec<HipBackend>, SealedCommunicators<HipBackend>),
) -> (Result<(), (usize, Says)>, usize) {
    let r = close_devices(devs, comms)
        .map(|_closed| ())
        .map_err(|x| (x.device, told(&x.fault)));
    (r, FREES.load(Ordering::SeqCst))
}

#[test]
fn a_communicator_that_does_not_end_fails_the_close_and_gives_both_gpus_up() {
    let _alone = alone();
    assert_eq!(
        close(pair(&[])),
        (Ok(()), 2),
        "control: a clean close frees both buffers"
    );
    for failing in [&[0][..], &[1], &[0, 1]] {
        let (got, frees) = close(pair(failing));
        // Each abort runs on a thread of its own. Whichever is heard first: that it failed, or that
        // it has not ended.
        let may = [says(ABORT_FAILED), says(REFUSED_ABORT_UNFINISHED)];
        assert!(
            got.is_err_and(|(_place, f)| may.contains(&f)) && frees == 0,
            "the aborts of ranks {failing:?} fail: {got:?}, {frees} frees"
        );
    }
    set_failing_aborts(&[]);
}

/// The first fault is the one told, by its own code. A communicator may not end after work
/// that may still run, so none does, and the GPU that was waited for well is given up too.
#[test]
fn a_wait_that_fails_on_one_gpu_fails_the_close_and_gives_both_up() {
    let _alone = alone();
    for (place, gpu) in [(0, 0), (1, 1)] {
        let x = pair(&[]);
        FAILS_ON.store(gpu, Ordering::SeqCst);
        let got = close(x);
        FAILS_ON.store(NONE, Ordering::SeqCst);
        assert_eq!(
            got,
            (Err((place, says(LOST))), 0),
            "the wait of GPU {gpu} fails"
        );
    }
    assert_eq!(close(pair(&[])), (Ok(()), 2), "control: no wait fails");
}
