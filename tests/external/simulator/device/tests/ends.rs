//! **How a session on `EagerBackend` ends**: at rest, or given up while the work still runs.
//! `Machine::freed` counts what came back of a device: its memory as one, and each slot. A slot
//! that is dropped comes back when its device closes, and never once the device was given up.
//! `Machine::ran` shows that nobody waited.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_collections::ragged::Ragged;
use coral_runtime_plugin::plugin::backend::{
    DeviceCollective, DeviceGraph, DeviceStream, Fault, FaultAt, FaultKind, PackIn, Waits,
};
use external_simulator::backend::{Slot, Ticket, Whole, HUNG};
use external_simulator::kernels::AFFINE;
use external_simulator::machine::Machine;
use external_simulator::session::{frame, launch, row_of, session, Arg, Session};
use external_simulator_client::tokens::nothing_seen;
use external_simulator_client::settle;
use vstd::prelude::Ghost;

fn at_once<'t>() -> Waits<'t, Whole> {
    Waits {
        device: &[],
        host: nothing_seen(),
        sid: Ghost::assume_new(),
    }
}

/// A session of `devices` devices, each with two buffers and two slots of four words. Device `d`
/// has the slots `2 * d` and `2 * d + 1`.
fn opened(machine: &Machine, devices: usize) -> Session {
    let twice: Vec<(usize, u64)> = (0..devices).flat_map(|d| [(d, 4), (d, 4)]).collect();
    session(machine, devices, &twice, &twice)
}

/// Hands device `d` a launch and a readback of what it writes, which takes the first free slot:
/// their tickets, and the readback's holds that slot.
fn busy(s: &mut Session, d: usize) -> [Ticket; 2] {
    let f = frame(&s.buffers);
    let (from, to) = (2 * d as u64, 2 * d as u64 + 1);
    let args = [
        Arg::At(from, 0),
        Arg::At(to, 0),
        Arg::Word(4),
        Arg::Word(1),
        Arg::Word(9),
    ];
    let slot = s.slots.remove(0);
    let b = &mut s.devices[d];
    let op = b
        .pack(&PackIn {
            launches: &[launch(row_of(d), &AFFINE, &args)],
            frame: &f,
        })
        .expect("a good launch");
    let run = b
        .launch(0, Ghost::assume_new(), &op, &at_once(), true)
        .expect("a launch")
        .expect("a ticket");
    let to = s.buffers[to as usize];
    let read = b
        .read_into(0, Ghost::assume_new(), &to, slot, &at_once())
        .map_err(|e| e.0)
        .expect("a readback");
    [run, read]
}

fn hung() -> Fault {
    Fault::driver(FaultKind::Device, HUNG)
}

/// **Marked and given up while the work still runs**, on a device that never failed. Nobody waits:
/// no step ran. Nothing comes back: not the memory, not the slot that a readback still uses, not
/// the slot that nothing uses, though all are dropped afterwards.
#[test]
fn a_device_that_never_failed_is_given_up_without_a_wait_and_without_a_free() {
    let machine = Machine::of(1, 0);
    let mut s = opened(&machine, 1);
    let tickets = busy(&mut s, 0);
    let idle: Slot = s.slots.remove(0);
    let mut b = s.devices.remove(0);
    // What `abort_comm` does here is `mark_unusable` of the device.
    assert!(b.abort_comm().is_ok());
    assert!(machine.ran().is_empty(), "the mark waits for nothing");
    b.abandon();
    assert_eq!(
        (machine.handed_over(), machine.ran().len(), machine.freed(0)),
        (2, 0, 0)
    );
    drop(tickets);
    drop(idle);
    drop(s);
    assert_eq!(
        (machine.ran().len(), machine.freed(0)),
        (0, 0),
        "what is dropped later never comes back"
    );
}

/// **The clean twin**: the same device with the same work closes. All of it ran first, and then all
/// came back: the memory, the slot dropped before the close and the slot dropped after it.
#[test]
fn a_device_that_closes_at_rest_gives_everything_back() {
    let machine = Machine::of(1, 0);
    let mut s = opened(&machine, 1);
    let [run, read] = busy(&mut s, 0);
    drop(run);
    drop(s.slots.remove(0));
    assert_eq!(
        machine.freed(0),
        0,
        "a slot waits for the close of its device"
    );
    s.close().expect("at rest");
    assert_eq!(
        (machine.ran().len(), machine.freed(0)),
        (2, 2),
        "the memory and the first slot"
    );
    drop(read);
    assert_eq!(
        machine.freed(0),
        3,
        "the slot of the readback, whose work ended"
    );
}

/// **A peer's fault**: device 0 stands still, and device 1 never failed. The session's close gives
/// both up. Nobody waited for device 1 either.
#[test]
fn a_peer_that_stands_still_has_both_devices_given_up() {
    let machine = Machine::of(2, 0);
    let mut s = opened(&machine, 2);
    // The slots of device 0 are in front; device 1 reads back into its own.
    let first = busy(&mut s, 0);
    let spare = s.slots.remove(0);
    let second = busy(&mut s, 1);
    machine.hang(0);
    assert_eq!(
        s.close().err(),
        Some(FaultAt {
            device: 0,
            fault: hung()
        }),
        "the wait for device 0 fails"
    );
    drop((first, spare, second));
    assert_eq!(
        (machine.freed(0), machine.freed(1)),
        (0, 0),
        "nothing of either comes back"
    );
    assert!(
        machine.ran().is_empty(),
        "no step of device 1 ran: it was given up and not waited for"
    );
}

/// **A drain that fails** ends the handle by itself. The session's close then gives it up, and
/// marks it once more on the way.
#[test]
fn a_device_whose_drain_fails_is_given_up() {
    let machine = Machine::of(1, 0);
    let mut s = opened(&machine, 1);
    let tickets = busy(&mut s, 0);
    machine.hang(0);
    assert_eq!(s.devices[0].drain().err(), Some(hung()));
    assert_eq!(
        s.close().err(),
        Some(FaultAt {
            device: 0,
            fault: hung()
        })
    );
    drop(tickets);
    assert_eq!((machine.ran().len(), machine.freed(0)), (0, 0));
}

/// **`EagerBackend`'s own refusal**: the device never failed. What was handed over before a refused
/// capture still runs to its end, its evidence is good, and the session closes at rest.
#[test]
fn work_handed_over_before_a_refused_capture_ends_and_the_session_closes() {
    let machine = Machine::of(1, 0);
    let mut s = opened(&machine, 1);
    let [run, read] = busy(&mut s, 0);
    let b = &mut s.devices[0];
    assert!(b.capture(&[], Ragged::new().as_ref()).is_err());
    assert!(machine.ran().is_empty(), "the refusal waits for nothing");
    assert!(settle(b, run).is_ok());
    let slot = settle(b, read)
        .map_err(|e| e.0)
        .expect("the readback ended")
        .expect("its slot");
    assert_eq!(s.read(0, slot), [9; 4]);
    s.close().expect("at rest");
    assert!(machine.freed(0) > 0);
}
