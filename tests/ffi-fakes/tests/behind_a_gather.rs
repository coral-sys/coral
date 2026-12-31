//! **What stands behind a gather on a GPU's stream has the bytes of every rank** (`rccl::behind`),
//! though the host queues all that one GPU does before it queues anything on the other. A program
//! of its own, since the choice is one for the whole process. The control comes first: without the
//! choice the first GPU's copies move what lay there before.
#![allow(clippy::unwrap_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_driver_ffi::{Handle};
use coral_ffi_fakes::bodies::{read, write};
use coral_ffi_fakes::rccl::behind::work_waits_for_gathers;
use coral_ffi_fakes::rccl::{all_gather, comm_init_rank, get_unique_id, move_gathers};
use coral_ffi_fakes::recorder::recording_syms;
use coral_ffi_fakes::test_support::set_current_device;
use std::ffi::c_int;

/// `ncclInt`.
const INT32: c_int = 2;
/// A copy whose memory the driver finds out.
const ANY: c_int = 4;

/// One GPU: its communicator, the number that it sends, what it gathers, and where it keeps the
/// first round's numbers.
struct Gpu {
    device: c_int,
    comm: Handle,
    sends: u64,
    gathered: u64,
    kept: u64,
}

fn gpus() -> [Gpu; 2] {
    let mut id = [0u8; 128];
    // SAFETY: 128 writable bytes.
    assert_eq!(unsafe { get_unique_id(id.as_mut_ptr()) }, 0);
    [0, 1].map(|device| {
        set_current_device(device);
        let mut comm: Handle = std::ptr::null_mut();
        // SAFETY: one writable handle and 128 readable bytes.
        assert_eq!(
            unsafe { comm_init_rank(&mut comm, 2, id.as_ptr(), device) },
            0
        );
        let room = |len: usize| {
            let mut p: Handle = std::ptr::null_mut();
            // SAFETY: one writable pointer.
            assert_eq!(unsafe { (recording_syms().malloc)(&mut p, len) }, 0);
            p as u64
        };
        Gpu {
            device,
            comm,
            sends: room(4),
            gathered: room(8),
            kept: room(8),
        }
    })
}

/// Two rounds on one GPU, all queued at once: a gather, the pair of it kept, the OTHER GPU's number
/// sent on, and a gather again.
fn two_rounds(g: &Gpu) {
    set_current_device(g.device);
    let stream = (7 + g.device.unsigned_abs() as usize) as Handle;
    let gather = || {
        // SAFETY: the fake checks both operands against the live allocations.
        let status = unsafe {
            all_gather(
                g.sends as Handle,
                g.gathered as Handle,
                1,
                INT32,
                g.comm,
                stream,
            )
        };
        assert_eq!(status, 0);
    };
    let copy = |to: u64, from: u64, len: usize| {
        let copy = recording_syms().memcpy;
        // SAFETY: both ranges are live fake GPU memory.
        let status = unsafe { copy(to as Handle, from as Handle, len, ANY, stream) };
        assert_eq!(status, 0);
    };
    gather();
    copy(g.kept, g.gathered, 8);
    let other = 4 * (1 - u64::from(g.device.unsigned_abs()));
    copy(g.sends, g.gathered + other, 4);
    gather();
}

/// What each GPU has kept of the first round, and what it gathered in the second, where they begin
/// with the numbers 5 and 9.
fn run() -> [[Vec<u8>; 2]; 2] {
    let all = gpus();
    for (g, n) in all.iter().zip([5u32, 9]) {
        write(g.device, g.sends, &n.to_le_bytes()).unwrap();
    }
    all.iter().for_each(two_rounds);
    all.map(|g| {
        [
            read(g.device, g.kept, 8).unwrap(),
            read(g.device, g.gathered, 8).unwrap(),
        ]
    })
}

fn pair(a: u32, b: u32) -> Vec<u8> {
    [a.to_le_bytes(), b.to_le_bytes()].concat()
}

#[test]
fn the_first_gpu_waits_for_the_seconds_half() {
    move_gathers(INT32);
    let [first, _] = run();
    assert_eq!(first[0], pair(0, 0), "the control: nothing waits");

    work_waits_for_gathers();
    let want = [pair(5, 9), pair(9, 5)];
    assert_eq!(run(), [want.clone(), want]);
}
