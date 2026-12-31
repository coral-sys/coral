//! **How the engine of `graph_order` waits for a GPU** (`graph_order/engine/waits.rs`; compiled
//! only with `--cfg coral_fake_driver`, on the recording fake vendor):
//!
//! - What a launch writes late is there when the wait is over. Planted: the same read without the
//!   wait finds the old bytes.
//! - A fault is told with the name of what was sent, in the words that the backend's own wait gives
//!   for it: one that the question about the event meets, and one that the vendor's blocking wait
//!   alone tells.
//! - Work that does not end is given up at the drain's limit, by name, and the process goes on.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]

use coral_backend_hip::HipGpu;
use coral_fake_driver::fake_device_beside;
use coral_driver_ffi::{CoreSyms, RawAddr};
use std::ffi::{c_int, c_void};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use waits::waited;

#[path = "graph_order/engine/waits.rs"]
mod waits;

/// `hipErrorNotReady`, and `hipErrorLaunchFailure`.
const NOT_READY: c_int = 600;
const FAULT: c_int = 719;
const BYTES: usize = 256;

/// What the launch before still has to write, and when: the first question after that time finds it
/// written.
static LATE: Mutex<Option<(Instant, u64)>> = Mutex::new(None);
/// The tests share that.
static ALONE: Mutex<()> = Mutex::new(());

fn locked<T>(x: &'static Mutex<T>) -> MutexGuard<'static, T> {
    x.lock().unwrap_or_else(PoisonError::into_inner)
}

extern "C" fn late(_: *mut c_void) -> c_int {
    let mut left = locked(&LATE);
    match *left {
        Some((at, _)) if Instant::now() < at => NOT_READY,
        Some((_, to)) => {
            let to = std::ptr::with_exposed_provenance_mut::<u8>(
                usize::try_from(to).expect("an address"),
            );
            // SAFETY: the test's own device memory, `BYTES` long, which nobody else reads or writes meanwhile.
            unsafe { to.write_bytes(7, BYTES) };
            *left = None;
            0
        }
        None => 0,
    }
}

extern "C" fn never(_: *mut c_void) -> c_int {
    NOT_READY
}

extern "C" fn faulty(_: *mut c_void) -> c_int {
    FAULT
}

fn device(edit: fn(&mut CoreSyms)) -> HipGpu {
    fake_device_beside(0, edit).expect("a fake device")
}

/// The bytes that are read after a launch that writes 7 over 1, 50 ms after it was sent.
fn read_after_a_late_launch(wait: fn(&mut HipGpu) -> Result<(), String>) -> Vec<u8> {
    let mut dev = device(|s| s.event_query = late);
    let (at, slot) = (
        dev.alloc(BYTES).expect("memory"),
        dev.alloc_host(BYTES).expect("a slot"),
    );
    let (at, host) = (RawAddr::Device(at), RawAddr::MappedHost(slot.addr()));
    dev.write_host(&slot, 0, &[1; BYTES]).expect("written");
    dev.copy(0, &[(at, host, BYTES)], true).expect("sent");
    let RawAddr::Device(to) = at else {
        return vec![];
    };
    *locked(&LATE) = Some((Instant::now() + Duration::from_millis(50), to));
    wait(&mut dev).expect("no fault");
    dev.copy(0, &[(host, at, BYTES)], false).expect("read");
    let mut got = vec![0; BYTES];
    dev.read_host(&slot, 0, &mut got).expect("the bytes");
    *locked(&LATE) = None;
    got
}

#[test]
fn what_a_launch_writes_late_is_there_after_the_wait() {
    let _alone = locked(&ALONE);
    assert_eq!(
        read_after_a_late_launch(|dev| waited(dev, "a launch")),
        [7; BYTES]
    );
    assert_eq!(
        read_after_a_late_launch(|_| Ok(())),
        [1; BYTES],
        "planted: nobody waits, and the old bytes are read"
    );
}

#[test]
fn a_fault_is_told_by_name_as_the_drain_tells_it() {
    let _alone = locked(&ALONE);
    let faults: [(&str, fn(&mut CoreSyms)); 2] = [
        ("the question", |s| s.event_query = faulty),
        ("the blocking wait", |s| {
            (s.event_synchronize, s.stream_synchronize) = (faulty, faulty)
        }),
    ];
    for (who, edit) in faults {
        let mut dev = device(edit);
        let own = waited(&mut dev, "a launch").expect_err(who);
        let drains = dev.drain().expect_err(who);
        assert_eq!(own, format!("a launch: {drains:?}"), "{who}");
        assert_eq!(drains.code(), 719, "{who}");
    }
}

#[test]
fn work_that_does_not_end_is_given_up_at_the_drains_limit() {
    let _alone = locked(&ALONE);
    let limit = Duration::from_millis(100);
    let mut dev = device(|s| s.event_query = never);
    dev.set_drain_limit(limit);
    let from = Instant::now();
    assert_eq!(
        waited(&mut dev, "a launch"),
        Err("a launch: not done after 100ms".into())
    );
    let took = from.elapsed();
    assert!((limit..limit * 20).contains(&took), "{took:?}");
    assert!(
        dev.drain().is_err(),
        "the backend's own wait gives it up too"
    );
}
