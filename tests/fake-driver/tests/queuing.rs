//! **A queuing call the vendor reports failed is taken as possibly in flight; simt's own refusal is
//! not** (compiled only with `--cfg coral_fake_driver`, on the recording fake vendor of
//! tests/ffi-fakes, opened through `HipGpu::open_fake`). The fake queues the call (records it; a
//! copy moves its bytes) and then returns an error, as a vendor may for a queued call or for
//! earlier work: the launch reports `in_flight`, and the backend's readback (a copy into a staging
//! slot) and stream wait answer `MaybeEnqueued`, so the trait's `pushed` leaves the handle unusable
//! and the session ends. Controls: the same calls without the error succeed, and simt's own refusal
//! before the vendor (packed sizes other than the kernel's) reaches no vendor call and is not in
//! flight.
#![cfg(coral_fake_driver)]

use std::ffi::c_int;

use coral_backend_hip::{HipBackend, HipGpu};
use coral_backend_gpu::pack::{kernel_args, Slot};
use coral_fake_driver::fake_device_beside;
use coral_driver_ffi::Handle;
use coral_ffi_fakes::recorder::{fail_next, take_calls, Call};
use coral_runtime_plugin::plugin::backend::{DeviceStream, FaultKind, Waits};
use vstd::prelude::{Ghost, Tracked};
use support::device_table::all;
use support::given_alone;

mod support;

/// A kernel of one 8-byte parameter (HIP gives no parameter info; the fake runtime takes it from
/// here).
unsafe extern "C" fn one_word(_: Handle, i: usize, off: *mut usize, size: *mut usize) -> c_int {
    if i > 0 {
        return 1;
    }
    // SAFETY: the runtime passes two writable sizes.
    unsafe { (*off, *size) = (0, 8) };
    0
}

/// A device on the recording fake vendor.
fn device() -> Result<HipGpu, String> {
    fake_device_beside(0, |syms| syms.func_get_param_info = Some(one_word))
}

/// The tests share the recorder's call list and its fail switch, so they run as one.
#[test]
fn a_failed_queuing_call_is_in_flight_and_simts_own_refusal_is_not() {
    // A kernel launch, at the device.
    let mut dev = device().expect("a fake device");
    let code = b"ptx\0";
    let id = dev
        .load(code, &coral_tcb::digest::sha256(code), c"k", [1, 1, 1], 0)
        .expect("the fake kernel");
    let args = kernel_args(&[Slot::Null], &[8]).expect("one null word");
    take_calls();
    fail_next(700);
    let f = dev
        .launch(0, id, &args, [1, 1, 1])
        .expect_err("the vendor's error");
    assert!(
        f.in_flight && f.err.code() == 700,
        "a launch the vendor queued and then failed is in flight: {f:?}"
    );
    assert!(
        take_calls()
            .iter()
            .any(|c| matches!(c, Call::Launch { .. })),
        "the fake queued it"
    );
    assert!(
        dev.launch(0, id, &args, [1, 1, 1]).is_ok(),
        "control: the same launch without the error"
    );
    let two = kernel_args(&[Slot::Null, Slot::Null], &[8, 8]).expect("two null words");
    take_calls();
    fail_next(700);
    let f = dev
        .launch(0, id, &two, [1, 1, 1])
        .expect_err("simt's own refusal");
    assert!(
        !f.in_flight && f.err.code().cast_signed() < 0,
        "control: simt refused before the vendor: {f:?}"
    );
    assert!(
        !take_calls()
            .iter()
            .any(|c| matches!(c, Call::Launch { .. })),
        "control: no vendor call"
    );
    fail_next(0);

    // A readback (a copy into a staging slot of host row 1), at the backend.
    let none = Waits {
        device: &[],
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    };
    let open = || {
        let g = given_alone(
            device().expect("a fake device"),
            (0, 1),
            &[256],
            &[256, 256],
        )
        .expect("given");
        (all(g.devs), all(g.buffers), all(g.slots))
    };
    let ([mut b], [x], [s, second]): ([HipBackend; 1], [_; 1], [_; 2]) = open();
    // Each ticket is kept: it holds its slot, whose bytes could otherwise come back as the next
    // slot while still listed.
    let held = b.read_into(0, Ghost::assume_new(), &x, s, &none);
    assert!(held.is_ok(), "control: a readback without the error");
    fail_next(700);
    let (f, back) = b
        .read_into(0, Ghost::assume_new(), &x, second, &none)
        .err()
        .expect("the vendor's error");
    assert!(
        matches!(f.kind, FaultKind::MaybeEnqueued),
        "a readback the vendor queued and then failed: {f:?}"
    );
    assert!(
        back.is_none(),
        "a readback that may be in flight keeps its slot"
    );

    // A stream wait before an upload, at the backend.
    let ([mut b], [x], [s, second]) = open();
    let t = b
        .read_into(0, Ghost::assume_new(), &x, s, &none)
        .unwrap_or_else(|(f, _)| panic!("a readback's ticket: {f:?}"));
    let tickets = [&t];
    let after = Waits {
        device: &tickets,
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    };
    take_calls();
    fail_next(700);
    let (f, _) = b
        .upload(1, Ghost::assume_new(), second, &x, &after)
        .err()
        .expect("the wait's error");
    assert!(
        matches!(f.kind, FaultKind::MaybeEnqueued),
        "a stream wait the vendor queued and then failed: {f:?}"
    );
    assert!(
        take_calls()
            .iter()
            .any(|c| matches!(c, Call::StreamWait(..))),
        "the fake queued the wait"
    );
}
