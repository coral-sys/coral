//! **The fake device of the library** (`fake_device`, compiled only with
//! `--cfg coral_fake_driver`): it opens on the recording fake vendor with a hipBLASLt handle over
//! the listed files' pinned tree, and refuses a file off its pin. A second device takes its handle
//! from the first's library (`HipGpu::open_blaslt_like`), made with the second current.
#![cfg(coral_fake_driver)]

use coral_backend_gpu::device::{MatrixLibraryFiles, MatrixLibraryRefusal};
use coral_fake_driver::{fake_device, fake_device_beside, fake_device_with, without_loader_variables};
use coral_ffi_fakes::recorder::lt::created_on;
use coral_ffi_fakes::test_support::current_device;

fn file(path: &str, bytes: &[u8]) -> (String, Vec<u8>, [u8; 32]) {
    (
        path.to_string(),
        bytes.to_vec(),
        coral_tcb::digest::sha256(bytes),
    )
}

#[test]
fn the_fake_device_opens_with_its_library_and_refuses_a_file_off_its_pin() {
    // The pinned tree is refused while a loader variable is set, as for a real open.
    let name = "the_fake_device_opens_with_its_library_and_refuses_a_file_off_its_pin";
    if !without_loader_variables(name).expect("the child passes") {
        return;
    }
    let files = [
        file("rocm/libhipblaslt.so.1", b"a stand-in library"),
        file("rocm/hipblaslt/library/a.dat", b"one"),
    ];
    let dev = fake_device(0, &files).expect("the fake device");
    assert!(
        dev.blaslt_digest().is_some(),
        "the device is opened with its hipBLASLt tree"
    );
    // The second device: a handle of its own on the first's library, created while the second is
    // current.
    let mut second = fake_device_with(1, |_| {}).expect("the second fake device");
    assert_eq!(second.blaslt_digest(), None);
    let bare = fake_device_beside(0, |_| {}).expect("a device with no library");
    assert!(
        matches!(
            second.open_blaslt_like(&bare),
            Err(MatrixLibraryRefusal::FirstNotOpen)
        ),
        "nothing to take it from"
    );
    // `bare` was opened last, so device 0 is current: an open, here of no real library, first makes
    // its own device current.
    assert_eq!(current_device(), 0);
    let refused = second.open_blaslt(MatrixLibraryFiles::Tree {
        files: &[],
        so: "libhipblaslt.so.1",
    });
    assert!(
        refused.is_err() && current_device() == 1,
        "{refused:?}, device {}",
        current_device()
    );
    let _bare_again = fake_device_beside(0, |_| {}).expect("device 0 is current again");
    assert_eq!(current_device(), 0);
    let before = created_on().len();
    second.open_blaslt_like(&dev).expect("the first's library");
    assert_eq!(
        second.blaslt_digest(),
        dev.blaslt_digest(),
        "the same library, so the same picks"
    );
    assert_eq!(
        created_on()[before..],
        [1],
        "one handle, made with device 1 current"
    );
    assert!(
        matches!(
            second.open_blaslt_like(&dev),
            Err(MatrixLibraryRefusal::AlreadyOpen)
        ),
        "once a device"
    );
    let mut off = files.clone();
    off[1].1 = b"two".to_vec();
    drop(dev);
    match fake_device(0, &off) {
        Err(e) => assert!(e.contains("fake hipBLASLt"), "named: {e}"),
        Ok(_) => panic!("a file off its pin was accepted"),
    }
}
