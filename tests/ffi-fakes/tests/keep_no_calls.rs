//! **A program can tell the recorder to keep no call**, and then what it uploads costs no memory.
//! In a file of its own: the switch is for the whole process.
#![allow(clippy::unwrap_used, reason = "a test: it fails loudly")]

use coral_ffi_fakes::recorder::{keep_no_calls, recording_syms, take_calls, Call};

#[test]
fn a_program_that_never_asks_for_the_calls_keeps_none() {
    let syms = recording_syms();
    let one_allocation = || {
        let mut at = std::ptr::null_mut();
        // SAFETY: the fake writes its out-pointer alone.
        assert_eq!(unsafe { (syms.malloc)(&raw mut at, 4096) }, 0);
        at as u64
    };
    let first = one_allocation();
    assert_eq!(take_calls(), [Call::Malloc(first, 4096)]);
    // One that lies there is dropped too, and the call after it still does its work.
    one_allocation();
    keep_no_calls();
    let last = one_allocation();
    assert!(last != 0 && last != first);
    assert_eq!(take_calls(), []);
}
