//! **A slot or ticket of another handle is refused by name** (compiled only with
//! `--cfg coral_fake_driver`, on the recording fake vendor). Handle B, of the same device index as
//! handle A (another number, over another fake GPU) or of another one, is given A's slot to upload
//! from and to read back into, and the ticket of A's upload to wait on and to query. Each is
//! refused before any vendor call (`NotEnqueued`, `REFUSED_OTHER_DEVICE`); a refused upload or
//! read-back hands the slot back. A's ticket in B's waits is refused at the device wait
//! (`REFUSED_TICKET`), also with the same index. B given A's slot to free keeps its memory, since A
//! still lists the address; B given A's ticket to recycle gives none of its own events back.
//! Controls: the same calls on A run. **One GPU has one open handle**: a second one is refused
//! while the first is open, and also after it closed while a slot or ticket of it is left: so no
//! handle is ever given one of an earlier handle on its own GPU.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::sync::Mutex;

use coral_backend_hip::{HipBackend, HipGpu};
use coral_backend_gpu::backend::{SimtSlot, REFUSED_OTHER_DEVICE, REFUSED_TICKET};
use coral_fake_driver::{fake_device_beside, fake_device_with, says, told};
use coral_ffi_fakes::recorder::{calls_so_far, is_host_allocation, Call};
use coral_runtime_plugin::plugin::backend::{DeviceMemory, DeviceStream, DevRange, FaultKind, Waits};
use vstd::prelude::{Ghost, Tracked};
use support::device_table::all;
use support::given_alone;

mod support;

/// A handle on the fake device `dev` in a session of its own, device row `dev_id`, host row 9, with
/// a buffer of 256 bytes and `N` slots of 256.
fn on_device<const N: usize>(dev: HipGpu, dev_id: u64) -> (HipBackend, DevRange, [SimtSlot; N]) {
    let g = given_alone(dev, (dev_id, 9), &[256], &[256; N]).expect("given");
    let ([b], [x]) = (all(g.devs), all(g.buffers));
    (b, x, all(g.slots))
}

/// The same of device index `dev_id`, over a fake GPU of its own; its number is its own (the
/// runtime's serial).
fn handle<const N: usize>(dev_id: u64) -> (HipBackend, DevRange, [SimtSlot; N]) {
    let dev = fake_device_beside(i32::try_from(dev_id).expect("a device"), |_| {})
        .expect("a fake device");
    on_device(dev, dev_id)
}

/// The tests read one list of recorded calls, so they take turns.
static TURN: Mutex<()> = Mutex::new(());

/// The number of vendor copies so far.
fn copies() -> usize {
    calls_so_far()
        .iter()
        .filter(|c| matches!(c, Call::Copy { .. }))
        .count()
}

fn refused(f: &coral_runtime_plugin::plugin::backend::Fault, code: i32, what: &str) {
    assert!(
        matches!(f.kind, FaultKind::NotEnqueued) && told(f) == says(code),
        "{what}: {f:?}"
    );
}

#[test]
fn a_slot_or_ticket_of_another_handle_is_refused_by_name() {
    let _turn = TURN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let none = Waits {
        device: &[],
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    };
    // Another handle of the same device index (another number), and one of another index. A fresh A
    // each time: a ticket dropped without its recycle leaves its slot's range listed, so a reused
    // address would be refused.
    for b_dev in [0, 1] {
        let (mut a, on_a, [slot, a_slot, a_kept, a_other, a_last]) = handle(0);
        let (mut b, on_b, [b_slot]) = handle(b_dev);

        let n = copies();
        let (f, back) = b
            .upload(0, Ghost::assume_new(), slot, &on_b, &none)
            .err()
            .expect("b took a's slot");
        refused(&f, REFUSED_OTHER_DEVICE, "upload");
        let slot = back.expect("upload: the slot comes back");
        let (f, back) = b
            .read_into(0, Ghost::assume_new(), &on_b, slot, &none)
            .err()
            .expect("b read into a's slot");
        refused(&f, REFUSED_OTHER_DEVICE, "read_into");
        let slot = back.expect("read_into: the slot comes back");
        assert_eq!(copies(), n, "nothing reached the vendor");

        // Controls, and A's ticket given to B.
        let t = a
            .upload(0, Ghost::assume_new(), slot, &on_a, &none)
            .unwrap_or_else(|(f, _)| panic!("control: a uploads: {f:?}"));
        // A copy waits for others until somebody asks for its end.
        assert!(a.host_query(&t).is_ok(), "control: a asks its own ticket");
        assert_eq!(copies(), n + 1, "control: a's own slot reaches the vendor");
        refused(
            &b.host_wait(&t).expect_err("b waited on a's ticket"),
            REFUSED_OTHER_DEVICE,
            "host_wait",
        );
        refused(
            &handle::<0>(b_dev)
                .0
                .host_query(&t)
                .expect_err("a fresh b queried a's ticket"),
            REFUSED_OTHER_DEVICE,
            "host_query",
        );

        // A's ticket in B's waits: a device wait reaches `own`, which refuses a ticket of another
        // device or of another runtime with the same index (its slot indexes A's events, not B's).
        let waits_a = Waits {
            device: &[&t],
            host: Tracked::assume_new(),
            sid: Ghost::assume_new(),
        };
        let (f, back) = b
            .upload(0, Ghost::assume_new(), b_slot, &on_b, &waits_a)
            .err()
            .expect("b waited on a's ticket");
        refused(&f, REFUSED_TICKET, "device wait");
        let b_slot = back.expect("a refused wait hands the slot back");
        // Kept: a ticket dropped here would release its slot's memory while A still lists it.
        let _second = a
            .upload(0, Ghost::assume_new(), a_slot, &on_a, &waits_a)
            .ok()
            .expect("control: a waits on its own ticket");
        assert!(
            a.host_wait(&t).is_ok(),
            "control: a waits on its own ticket"
        );

        // B is given two slots of A's to free: both stay allocated, as A still lists their
        // addresses. B's own slot lies in a block that B still cuts from, so that is freed when B
        // closes, below. A then copies from a slot of its own.
        let at = |r: DevRange| r.base_addr();
        let kept = [
            at(<HipBackend as DeviceMemory>::slot_range(&a_other)),
            at(<HipBackend as DeviceMemory>::slot_range(&a_kept)),
        ];
        let of_b = at(<HipBackend as DeviceMemory>::slot_range(&b_slot));
        assert!(kept.iter().all(|&x| is_host_allocation(x)) && is_host_allocation(of_b));
        b.free_slot(a_other);
        b.free_slot(a_kept);
        assert!(
            kept.iter().all(|&x| is_host_allocation(x)),
            "b freed memory that a still lists"
        );
        b.free_slot(b_slot);
        assert!(
            is_host_allocation(of_b),
            "b's block was freed while b still cuts from it"
        );
        // A still copies from a slot of its own and gets it back.
        assert!(
            !kept.contains(&at(<HipBackend as DeviceMemory>::slot_range(&a_last))),
            "two of a's slots at one address"
        );
        let t = a
            .upload(0, Ghost::assume_new(), a_last, &on_a, &none)
            .unwrap_or_else(|(f, _)| panic!("a uploads: {f:?}"));
        assert!(a.host_wait(&t).is_ok());
        let s = a
            .recycle_event(t, Tracked::assume_new())
            .expect("control: a's own ticket gives its slot back");
        a.free_slot(s);
        drop(b);
        assert!(
            !is_host_allocation(of_b),
            "control: b's own slot is freed when b closes"
        );
        assert!(
            kept.iter().all(|&x| is_host_allocation(x)),
            "b's close freed memory that a still lists"
        );
    }
}

/// **A slot that is freed gives its memory back while the handle is open**, behind a wait for
/// everything that was sent: here behind an upload that nobody waited for. Control: a slot as large
/// that is only dropped keeps it until the handle closes.
#[test]
fn a_freed_slot_gives_its_memory_back_before_the_handle_closes() {
    let _turn = TURN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let none = Waits {
        device: &[],
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    };
    let dev = fake_device_with(0, |_| {}).expect("a fake device");
    // As long as a block of the driver layer, so each has one of its own.
    const LONG: u64 = 64 << 20;
    let g = given_alone(dev, (0, 9), &[256], &[256, LONG, LONG]).expect("given");
    let ([mut a], [dst], [small, freed, dropped]) = (all(g.devs), all(g.buffers), all(g.slots));
    let at = |s: &SimtSlot| <HipBackend as DeviceMemory>::slot_range(s).base_addr();
    let (at_freed, at_dropped) = (at(&freed), at(&dropped));
    let ticket = a
        .upload(0, Ghost::assume_new(), small, &dst, &none)
        .unwrap_or_else(|(f, _)| panic!("an upload: {f:?}"));
    assert!(
        is_host_allocation(at_freed) && is_host_allocation(at_dropped),
        "control: both are there"
    );
    a.free_slot(freed);
    drop(dropped);
    assert!(
        !is_host_allocation(at_freed),
        "the memory is back while the handle is open"
    );
    assert!(
        is_host_allocation(at_dropped),
        "a slot that is only dropped keeps its memory"
    );
    // The copy, then the wait for both streams, then the free.
    let calls = calls_so_far();
    let last = |is: &dyn Fn(&Call) -> bool| calls.iter().rposition(is);
    let copy = last(&|c| matches!(c, Call::Copy { .. })).expect("the upload");
    let free = last(&|c| matches!(c, Call::HostFree(at) if *at == at_freed)).expect("the free");
    let waits = calls[copy..free]
        .iter()
        .filter(|c| matches!(c, Call::StreamSync { .. }))
        .count();
    assert_eq!(
        waits, 2,
        "both streams were waited for between the copy and the free"
    );
    assert!(a.host_wait(&ticket).is_ok(), "the handle goes on");
    drop((ticket, a));
    assert!(
        !is_host_allocation(at_dropped),
        "control: the close gives it back"
    );
}

/// A second handle on one GPU is refused while the first is open, and after it closed for as long
/// as a ticket or a slot of it is left, since each holds pinned memory of that GPU's runtime. So a
/// handle can never be given one that an earlier handle on its own GPU left. Control: with both
/// dropped the GPU opens again.
#[test]
fn one_gpu_has_one_open_handle_and_none_while_a_ticket_or_slot_is_left() {
    let _turn = TURN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let none = Waits {
        device: &[],
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    };
    let open = || fake_device_with(0, |_| {});
    let is_held = |what: &str| {
        let e = open()
            .err()
            .unwrap_or_else(|| panic!("opened while {what}"));
        assert!(
            e.contains("GpuNotClaimed { device: 0, why: Held }"),
            "{what}: {e}"
        );
    };
    let (mut a, dst, [s, slot]) = on_device(open().expect("a fake device"), 0);
    is_held("the first handle is open");
    let ticket = a
        .upload(0, Ghost::assume_new(), s, &dst, &none)
        .unwrap_or_else(|(f, _)| panic!("an upload: {f:?}"));
    assert!(
        a.host_wait(&ticket).is_ok(),
        "control: a waits on its own ticket"
    );
    drop(a);
    is_held("a ticket and a slot are left");
    drop(ticket);
    is_held("a slot is left");
    drop(slot);
    assert!(
        open().is_ok(),
        "control: nothing of the first handle is left"
    );
}

/// The event of the last record of an event on a stream.
fn last_event() -> u64 {
    let calls = calls_so_far();
    let e = calls.iter().rev().find_map(|c| {
        if let Call::EventRecord(e, _) = c {
            Some(*e)
        } else {
            None
        }
    });
    e.expect("an event was recorded")
}

/// B is given A's finished ticket to recycle while B's own ticket, of the same slot index, is out:
/// B's event is not given back, so B's next copy records another event. A's staging slot comes back
/// and is still A's.
#[test]
fn recycling_another_handles_ticket_gives_no_event_of_this_one_back() {
    let _turn = TURN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let none = Waits {
        device: &[],
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    };
    let ((mut a, on_a, [of_a]), (mut b, on_b, [first, second, third])) = (handle(0), handle(0));
    let upload = |h: &mut HipBackend, s: SimtSlot, dst: &DevRange| {
        let t = h
            .upload(0, Ghost::assume_new(), s, dst, &none)
            .unwrap_or_else(|(f, _)| panic!("an upload: {f:?}"));
        // Its event is recorded once somebody asks for it.
        assert!(h.host_query(&t).is_ok(), "its own ticket");
        (t, last_event())
    };
    let (of_a, _) = upload(&mut a, of_a, &on_a);
    let (of_b, event) = upload(&mut b, first, &on_b);
    let slot = b
        .recycle_event(of_a, Tracked::assume_new())
        .expect("a's staging slot comes back");
    let (next, other) = upload(&mut b, second, &on_b);
    assert_ne!(
        event, other,
        "b's next copy records the event its first ticket still names"
    );
    let (f, _slot) = b
        .upload(0, Ghost::assume_new(), slot, &on_b, &none)
        .err()
        .expect("b took a's slot");
    refused(&f, REFUSED_OTHER_DEVICE, "the slot is still a's");
    // Control: b's own ticket gives its event back, and the copy after it records that event again.
    let own = b
        .recycle_event(of_b, Tracked::assume_new())
        .expect("b's own slot");
    b.free_slot(own);
    assert_eq!(
        upload(&mut b, third, &on_b).1,
        event,
        "control: b's own event is used again"
    );
    drop(next);
}
