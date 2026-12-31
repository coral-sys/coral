//! **The fake-driver constructor in a real build** (compiled only with `--cfg coral_fake_driver`),
//! as the HIP driver's test of the same name: `LiveCudaFfi::with_syms` over the fake NVIDIA driver
//! makes a runtime whose device calls reach the recorder.
#![cfg(coral_fake_driver)]

use coral_driver_cuda::LiveCudaFfi;
use coral_driver_ffi::LoadedLibrary;
use coral_ffi_fakes::cuda::{instantiate, recording_syms};
use coral_ffi_fakes::recorder::{take_calls, Call};

#[test]
fn a_fake_runtime_reaches_the_recorder() {
    let lib = LoadedLibrary::open("libm.so.6").expect("a system library to hold");
    // SAFETY: the fake's entry points have the CUDA signatures and write only their out-pointers.
    let rt = unsafe { LiveCudaFfi::with_syms(lib, recording_syms(), instantiate, 0) }
        .expect("the fake runtime");
    assert_eq!(rt.device_target(), [9, 0, 0]);
    take_calls();
    let b = rt.malloc(4096).expect("a device allocation");
    let calls = take_calls();
    assert!(
        calls.iter().any(|c| matches!(c, Call::Malloc(_, 4096))),
        "{calls:?}"
    );
    drop(b);
}

/// **This binary, which reaches the constructor, holds the marker** by which the served build's
/// guard refuses it. The marker is written backwards here, so that the test does not find its own
/// text.
#[test]
fn the_served_builds_guard_finds_the_marker() {
    let marker: Vec<u8> = b"!dliub-revird-ekaf-laroc".iter().rev().copied().collect();
    let me = std::fs::read(std::env::current_exe().expect("this binary")).expect("its bytes");
    assert!(me.windows(marker.len()).any(|w| w == marker));
}
