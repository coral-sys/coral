//! **A call that panics with GPU work in flight frees no memory before both streams of its GPU have
//! ended** (compiled only with `--cfg coral_fake_driver`, on the recording fake vendor). The call
//! owns what the session holds of the GPU, so the unwinding stack drops it: the slots first, then
//! the handle. Memory freed at a slot's drop could still be read or written by the copy that runs.
//!
//! - The work ends: both streams are waited for, then the buffer and the slots are freed, each
//!   once.
//! - The wait fails: work may still run, so nothing is ever freed.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::ffi::{c_int, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use coral_backend_hip::HipBackend;
use coral_backend_gpu::backend::SimtSlot;
use coral_fake_driver::fake_device_beside;
use coral_driver_ffi::CoreSyms;
use coral_runtime_plugin::plugin::backend::{DeviceStream, DevRange, Waits};
use support::device_table::all;
use support::given_alone;
use vstd::prelude::{Ghost, Tracked};

mod support;

/// A vendor call that this test looks at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Did {
    /// A host wait for all work of the stream.
    Wait(usize),
    /// A device free.
    Free,
    /// A free of pinned host memory.
    HostFree,
}

/// The calls made, in order.
static DID: Mutex<Vec<Did>> = Mutex::new(Vec::new());
/// What the vendor's wait for a stream returns.
static WAIT_GIVES: AtomicI32 = AtomicI32::new(0);

fn did() -> MutexGuard<'static, Vec<Did>> {
    DID.lock().unwrap_or_else(PoisonError::into_inner)
}

extern "C" fn wait(stream: *mut c_void) -> c_int {
    did().push(Did::Wait(stream.addr()));
    WAIT_GIVES.load(Ordering::SeqCst)
}

extern "C" fn free(_: *mut c_void) -> c_int {
    did().push(Did::Free);
    0
}

extern "C" fn host_free(_: *mut c_void) -> c_int {
    did().push(Did::HostFree);
    0
}

/// What a session holds of its GPU. The fields drop in this order, so the memory goes first.
struct Held {
    slots: Vec<SimtSlot>,
    buffer: DevRange,
    gpu: HipBackend,
}

/// Takes the state, starts an upload, and panics before anything has waited for it.
fn a_call_that_panics(mut held: Held) {
    let none = Waits {
        device: &[],
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    };
    let slot = held.slots.remove(0);
    let ticket = held
        .gpu
        .upload(0, Ghost::assume_new(), slot, &held.buffer, &none);
    assert!(ticket.is_ok(), "the upload is queued");
    assert!(
        did().is_empty(),
        "nothing waited for it, and nothing is freed"
    );
    panic!("planted");
}

/// The vendor's calls while the stack of [`a_call_that_panics`] unwinds, when its wait for a stream
/// returns `wait_gives`.
fn unwound(wait_gives: c_int) -> Vec<Did> {
    let edit: fn(&mut CoreSyms) =
        |s| (s.stream_synchronize, s.free, s.host_free) = (wait, free, host_free);
    let g = given_alone(
        fake_device_beside(0, edit).expect("a fake GPU"),
        (0, 1),
        &[256],
        &[256, 256],
    )
    .expect("given");
    let ([gpu], [buffer]) = (all(g.devs), all(g.buffers));
    let held = Held {
        slots: g.slots,
        buffer,
        gpu,
    };
    WAIT_GIVES.store(wait_gives, Ordering::SeqCst);
    did().clear();
    let why =
        catch_unwind(AssertUnwindSafe(|| a_call_that_panics(held))).expect_err("the call panics");
    assert_eq!(
        why.downcast_ref::<&str>(),
        Some(&"planted"),
        "it panics where planted"
    );
    std::mem::take(&mut *did())
}

/// One test, as both halves share the list of calls.
#[test]
fn a_panic_with_work_in_flight_frees_nothing_before_the_streams_have_ended() {
    let calls = unwound(0);
    let (waits, frees) = calls.split_at(2.min(calls.len()));
    assert!(
        matches!(waits, [Did::Wait(a), Did::Wait(b)] if a != b),
        "both streams are waited for first: {calls:?}"
    );
    let count = |d| frees.iter().filter(|x| **x == d).count();
    // Both slots lie in one block.
    assert_eq!(
        (count(Did::Free), count(Did::HostFree), frees.len()),
        (1, 1, 2),
        "then each is freed once: {calls:?}"
    );

    let calls = unwound(900);
    assert!(
        matches!(calls[..], [Did::Wait(_), Did::Wait(_)]),
        "a wait that failed: nothing is freed: {calls:?}"
    );
}
