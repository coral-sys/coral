//! **An upload without an event is refused before any vendor call** (`Gpu::copy`; compiled only
//! with `--cfg coral_fake_driver`, on the recording fake vendor): one without `record`, and one
//! together with a second pair. A copy to the host or on the GPU may go without its event. That
//! each upload of a served step has its event is `path.rs`.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]

use coral_backend_gpu::backend::REFUSED_BARE_UPLOAD;
use coral_fake_driver::fake_device_with;
use coral_driver_ffi::RawAddr;
use coral_ffi_fakes::recorder::{event_flags, take_calls, Call};

#[test]
fn an_upload_without_its_event_is_refused() {
    let mut dev = fake_device_with(0, |_| {}).expect("a fake device");
    let slot = dev.alloc_host_mem(512).expect("a staging slot");
    let [a, b] = [0, 1].map(|_| RawAddr::Device(dev.alloc(256).expect("memory")));
    let host = |at: u64| RawAddr::MappedHost(slot.dev_addr() + at);
    let _startup_calls = take_calls();
    let bare: [&[_]; 4] = [
        &[(a, host(0), 256)],
        &[(b, a, 256), (a, host(0), 256)],
        &[(a, host(0), 256), (b, host(256), 256)],
        &[(host(256), b, 256), (a, host(0), 256)],
    ];
    for (i, pairs) in bare.into_iter().enumerate() {
        for record in [false, true] {
            if pairs.len() == 1 && record {
                continue;
            }
            let why = dev
                .copy(0, pairs, record)
                .expect_err("a bare upload went out");
            assert_eq!(
                (why.err.code().cast_signed(), why.enqueued),
                (REFUSED_BARE_UPLOAD, 0),
                "case {i}, {record}"
            );
        }
    }
    assert!(
        take_calls().is_empty(),
        "a refused upload asks the GPU for nothing"
    );

    // Controls: an upload with its event, and copies that are none without.
    let up = dev
        .copy(0, &[(a, host(0), 256)], true)
        .expect("an upload")
        .expect("its ticket");
    assert_eq!(dev.query(&up), Ok(true));
    let calls = take_calls();
    let [Call::Upload { .. }, Call::Copy { .. }, Call::EventRecord(e, _), Call::EventQuery { .. }] =
        calls.as_slice()
    else {
        unreachable!("an upload, then its event, then the question: {calls:?}")
    };
    assert_eq!(event_flags(*e), Some(0));
    assert_eq!(
        dev.copy(0, &[(b, a, 256), (host(256), b, 256)], false)
            .expect("two copies"),
        None
    );
}
