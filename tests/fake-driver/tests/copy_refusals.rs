//! **The backend's own refusals, each on the fake, by name and before any vendor call** (compiled
//! only with `--cfg coral_fake_driver`, on the recording fake vendor): an upload onto another
//! device (`REFUSED_COPY_DEVICE`), and a device allocation the driver hands back off the 256-byte
//! alignment (`REFUSED_ALIGN`, a fake whose `malloc` shifts its base by 16 bytes). Controls: the
//! same upload onto this device runs; an aligned allocation is given. No call of the backend's
//! traits copies within one device, so the overlap refusal (`REFUSED_COPY_OVERLAP`) is reached only
//! by `copy_pairs`'s own unit test. The read-back chain check in `vendor::capture`
//! (`chain_and_range`) has no control here: `HipGpu::capture`'s read-back check refuses every
//! read-back it would, first (tests/capture_collective.rs plants one).
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::ffi::c_int;

use coral_backend_hip::HipBackend;
use coral_backend_gpu::backend::{refused_at, REFUSED_ALIGN, REFUSED_COPY_DEVICE};
use coral_fake_driver::{fake_device_beside, says, told};
use coral_driver_ffi::{CoreSyms, Handle};
use coral_ffi_fakes::recorder::{recording_syms, take_calls, Call};
use coral_runtime_plugin::plugin::backend::{DeviceStream, DevRange, FaultKind, Waits};
use vstd::prelude::{Ghost, Tracked};
use coral_runtime_plugin::plugin::arena::{ArenaRefused, ArenaRefusedAndClosed};
use support::device_table::{all, FrozenSession};
use support::given_alone;

mod support;

/// A handle on a fake device changed by `edit`, with a buffer of 1024 bytes and two slots of 256.
fn handle(edit: fn(&mut CoreSyms)) -> Result<FrozenSession<HipBackend>, ArenaRefusedAndClosed> {
    given_alone(
        fake_device_beside(0, edit).expect("a fake device"),
        (0, 1),
        &[1024],
        &[256, 256],
    )
}

/// The recorder's `malloc`, with the base shifted 16 bytes (the allocation is never freed: a test's
/// leak).
unsafe extern "C" fn off_by_16(p: *mut Handle, len: usize) -> c_int {
    // SAFETY: the recorder's malloc writes one pointer to `p`.
    let s = unsafe { (recording_syms().malloc)(p, len + 64) };
    // SAFETY: `*p` is a live allocation of `len + 64` bytes, so 16 bytes in is inside it.
    unsafe { *p = (*p).cast::<u8>().add(16).cast() };
    s
}

#[test]
fn the_backends_own_refusals_are_named_on_the_fake() {
    let none = Waits {
        device: &[],
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    };
    let g = handle(|_| {}).expect("control: an aligned allocation");
    let ([mut b], [x], [first, second]) = (all(g.devs), all(g.buffers), all(g.slots));
    let upload = |b: &mut HipBackend, slot, dst: DevRange| {
        take_calls();
        let r = b.upload(0, Ghost::assume_new(), slot, &dst, &none);
        // An upload waits for others until the GPU is asked for something else.
        assert!(b.drain().is_ok(), "a drain");
        let copied = take_calls()
            .iter()
            .any(|c| matches!(c, Call::Copy { .. } | Call::Upload { .. }));
        (r.map_err(|(f, _)| f), copied)
    };
    // `held` keeps the ticket, and so the slot, to the end of the test: a dropped slot's bytes
    // could be given out again while the recorder still lists this upload.
    let (held, copied) = upload(
        &mut b,
        first,
        DevRange::new(x.device_id(), x.base_addr(), 256),
    );
    assert!(
        held.is_ok() && copied,
        "control: an upload onto this device runs: {:?}",
        held.as_ref().err()
    );
    let (r, copied) = upload(&mut b, second, DevRange::new(7, x.base_addr() + 512, 256));
    let f = r.err().expect("an upload onto another device: refused");
    assert!(
        matches!(f.kind, FaultKind::NotEnqueued)
            && told(&f) == told(&refused_at(REFUSED_COPY_DEVICE, 0)),
        "{f:?}"
    );
    assert!(!copied, "refused before the vendor");

    let off = handle(|s| s.malloc = off_by_16)
        .err()
        .expect("a base off the 256-byte alignment is refused");
    let (ArenaRefused::Failed { fault: f }, _) = off else {
        panic!("another refusal: {off:?}")
    };
    assert!(
        matches!(f.kind, FaultKind::Device) && told(&f) == says(REFUSED_ALIGN),
        "{f:?}"
    );
}
