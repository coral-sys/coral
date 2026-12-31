//! **The pretend driver pins no more than so many buffers at once** (`MOST_PINNED`), on both
//! vendors' tables. A process of its own, as every pinned buffer of the process counts.
#![allow(clippy::unwrap_used, reason = "a test: it fails loudly")]

use coral_driver_ffi::{CoreSyms, Handle};
use coral_ffi_fakes::recorder::{recording_syms, MOST_PINNED};

/// One pinned buffer of 256 bytes, or the driver's code.
fn pin(syms: &CoreSyms) -> Result<Handle, i32> {
    let mut at = std::ptr::null_mut();
    // SAFETY: one writable pointer.
    match unsafe { (syms.host_alloc)(&mut at, 256, 2) } {
        0 => Ok(at),
        code => Err(code),
    }
}

/// The last one that fits is given and the next is refused with code 2, "out of memory" on both
/// vendors; one that is freed makes room for one.
#[test]
fn the_65_000th_pinned_buffer_is_refused() {
    let amd = recording_syms();
    let nvidia = coral_ffi_fakes::cuda::recording_syms();
    let mut held: Vec<Handle> = (1..MOST_PINNED).map(|_| pin(&amd).unwrap()).collect();
    held.push(pin(&nvidia).unwrap());
    assert_eq!(
        (held.len(), pin(&amd), pin(&nvidia)),
        (64_999, Err(2), Err(2))
    );
    // SAFETY: a buffer that `pin` gave, freed once.
    assert_eq!(unsafe { (amd.host_free)(held.pop().unwrap()) }, 0);
    assert!(pin(&nvidia).is_ok(), "there is room for one");
    assert_eq!(pin(&amd), Err(2));
}
