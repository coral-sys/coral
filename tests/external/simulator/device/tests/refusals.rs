//! **What the device refuses, each by its own words**: the whole fault is compared (how it failed,
//! whose rule, the driver's code, the reason, the launch it is about). Beside a refused launch,
//! copy or wait stands the same call without the fault, which is taken: so the refusal is of the
//! fault alone. A failed wait and a refused capture end their handle; a refused launch or copy
//! leaves it as it was.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_collections::ragged::Ragged;
use coral_plan_ir::data::{ArgData, LaunchData};
use coral_runtime_plugin::plugin::arena::{ArenaRefused, StartupArena};
use coral_runtime_plugin::plugin::backend::{
    DevRange, Device, DeviceCollective, DeviceGraph, DeviceMemory, DeviceStream, Fault, FaultKind,
    FaultOrigin, PackIn, Waits,
};
use coral_runtime_plugin::plugin::joined::GroupRefusal;
use coral_runtime_plugin::plugin::open::DevicesRefused;
use coral_runtime_plugin::plugin::open_check::DeviceRefusal;
use external_simulator::backend::{
    Packed, Ticket, Whole, DEAD, NOT_FREE, NO_GROUP, NO_QUEUE, OTHER_HANDLE, OTHER_LENGTH,
    OTHER_ROW, OTHER_SESSION, OUT_OF_MEMORY, TARGET,
};
use external_simulator::kernels::{AFFINE, COPY};
use external_simulator::machine::{
    Machine, NOTHING, NO_GRID, OTHER_DEVICE, PAST_BUFFER, UNKNOWN_KERNEL, WRONG_COUNT, WRONG_KIND,
};
use external_simulator::session::{frame, launch, open_as, row_of, session, Arg, Session, HOST};
use external_simulator_client::tokens::nothing_seen;
use external_simulator_client::settle;
use coral_runtime_plugin::plugin::eager::NO_GRAPHS;
use vstd::prelude::Ghost;

const CONTRACT: FaultOrigin = FaultOrigin::Contract;
const BACKEND: FaultOrigin = FaultOrigin::Backend;

/// A fault, whole. No driver spoke, so its code is 0.
fn fault(kind: FaultKind, origin: FaultOrigin, reason: &'static str, index: Option<u32>) -> Fault {
    Fault {
        kind,
        origin,
        driver_code: 0,
        reason,
        index,
    }
}

/// A call that was refused with nothing handed over.
fn refused(origin: FaultOrigin, reason: &'static str) -> Fault {
    fault(FaultKind::NotEnqueued, origin, reason, None)
}

fn after<'t>(device: &'t [&'t Ticket]) -> Waits<'t, Whole> {
    Waits {
        device,
        host: nothing_seen(),
        sid: Ghost::assume_new(),
    }
}

/// A session on a machine of its own, with two buffers and a slot of four words on each of its
/// `devices` devices.
fn opened(devices: usize) -> Session {
    let twice: Vec<(usize, u64)> = (0..devices).flat_map(|d| [(d, 4), (d, 4)]).collect();
    let once: Vec<(usize, u64)> = (0..devices).map(|d| (d, 4)).collect();
    session(&Machine::of(devices, 7), devices, &twice, &once)
}

/// `to = from * 2 + 1` over `words` words from byte `offset` of buffer 0 into buffer 1.
fn doubled(offset: i64, words: i64) -> LaunchData {
    let args = [
        Arg::At(0, offset),
        Arg::At(1, 0),
        Arg::Word(words),
        Arg::Word(2),
        Arg::Word(1),
    ];
    launch(row_of(0), &AFFINE, &args)
}

/// Packs a good launch and then `l`, on the first device.
fn pack(s: &mut Session, l: LaunchData) -> Result<Packed, Fault> {
    let f = frame(&s.buffers);
    s.devices[0].pack(&PackIn {
        launches: &[doubled(0, 4), l],
        frame: &f,
    })
}

fn put(b: &mut Whole, op: &Packed, waits: &Waits<'_, Whole>) -> Result<Ticket, Fault> {
    b.launch(0, Ghost::assume_new(), op, waits, true)
        .map(|t| t.expect("a ticket was asked for"))
}

/// The clean call after a refusal: the handle still takes work, and the work ends.
fn still_works(s: &mut Session) {
    let op = pack(s, doubled(0, 4)).expect("a good launch");
    let b = &mut s.devices[0];
    let t = put(b, &op, &after(&[])).expect("the handle is as it was");
    assert!(settle(b, t).is_ok());
}

/// **An invalid binding: a pointer that runs past its buffer.** The same launch one word shorter
/// ends at the buffer's end.
#[test]
fn a_pointer_past_its_buffer_is_refused() {
    let mut s = opened(1);
    let machine = s.machine.clone();
    let past = Some(fault(FaultKind::NotEnqueued, BACKEND, PAST_BUFFER, Some(1)));
    assert_eq!(
        pack(&mut s, doubled(4, 4)).err(),
        past,
        "the last word is past the end"
    );
    assert_eq!(
        pack(&mut s, doubled(4, 3)).err(),
        None,
        "control: one word shorter"
    );
    assert_eq!(
        pack(&mut s, doubled(-4, 1)).err(),
        past,
        "the first word is before the start"
    );
    assert_eq!(machine.handed_over(), 0);
    still_works(&mut s);
    s.close().expect("at rest");
}

/// **An invalid order: a launch that waits on a ticket of another session.** Both sessions have a
/// device in row 1, and each counts its steps from 0, so only the machine tells them apart. The
/// same launch that waits on a ticket of its own session is taken.
#[test]
fn a_wait_on_a_ticket_of_another_session_is_refused() {
    let (mut s, mut other) = (opened(1), opened(1));
    let theirs = pack(&mut other, doubled(0, 4)).expect("a good launch");
    let theirs = put(&mut other.devices[0], &theirs, &after(&[])).expect("their own work");
    let op = pack(&mut s, doubled(0, 4)).expect("a good launch");
    let b = &mut s.devices[0];
    let own = put(b, &op, &after(&[])).expect("no wait");
    assert_eq!(
        put(b, &op, &after(&[&own, &theirs])).err(),
        Some(refused(CONTRACT, OTHER_SESSION))
    );
    assert_eq!(
        s.machine.handed_over(),
        1,
        "the refused launch was not handed over"
    );
    let next = put(b, &op, &after(&[&own])).expect("control: a ticket of its own session");
    assert!(settle(b, next).is_ok() && settle(b, own).is_ok());
    assert_eq!(s.machine.ran(), [0, 1]);
    assert!(settle(&mut other.devices[0], theirs).is_ok());
    s.close().expect("at rest");
    other.close().expect("at rest");
}

/// The host waits on a ticket of another handle. The contract of a failed wait ends the handle: it
/// takes no work after it, and still closes.
#[test]
fn a_host_wait_on_a_ticket_of_another_handle_ends_the_handle() {
    let (mut s, mut other) = (opened(1), opened(1));
    let op = pack(&mut other, doubled(0, 4)).expect("a good launch");
    let theirs = put(&mut other.devices[0], &op, &after(&[])).expect("their own work");
    let op = pack(&mut s, doubled(0, 4)).expect("a good launch");
    let b = &mut s.devices[0];
    let own = put(b, &op, &after(&[])).expect("work before the fault");
    assert!(b.host_wait(&own).is_ok(), "control: its own ticket");
    let foreign = fault(FaultKind::Device, CONTRACT, OTHER_HANDLE, None);
    assert_eq!(b.host_wait(&theirs).err(), Some(foreign));
    assert_eq!(
        put(b, &op, &after(&[])).err(),
        Some(refused(CONTRACT, DEAD))
    );
    assert!(
        other.devices[0].host_wait(&theirs).is_ok(),
        "control: the handle that gave the ticket"
    );
    s.close().expect("a handle that ended still comes to rest");
    other.close().expect("at rest");
}

/// Every other launch that does not fit its kernel, each one change away from the good one.
#[test]
fn a_launch_that_does_not_fit_its_kernel_is_refused() {
    let mut s = opened(2);
    let elsewhere = Arg::At(2, 0);
    let other_device = launch(
        row_of(0),
        &AFFINE,
        &[
            elsewhere,
            Arg::At(1, 0),
            Arg::Word(4),
            Arg::Word(2),
            Arg::Word(1),
        ],
    );
    let changed = |change: fn(&mut LaunchData)| {
        let mut l = doubled(0, 4);
        change(&mut l);
        l
    };
    let cases = [
        (BACKEND, UNKNOWN_KERNEL, changed(|l| l.digest[31] = 1)),
        (
            BACKEND,
            UNKNOWN_KERNEL,
            changed(|l| l.digest = COPY.to_vec()),
        ),
        (BACKEND, WRONG_COUNT, changed(|l| drop(l.args.pop()))),
        (
            BACKEND,
            WRONG_COUNT,
            changed(|l| l.args.push(ArgData::Null)),
        ),
        (BACKEND, WRONG_KIND, changed(|l| l.args.swap(1, 2))),
        (BACKEND, NOTHING, doubled(0, 0)),
        (BACKEND, NO_GRID, changed(|l| l.grid = vec![one()])),
        (BACKEND, OTHER_DEVICE, other_device),
        (CONTRACT, NO_GROUP, changed(|l| l.comm = Some(0))),
    ];
    for (origin, reason, l) in cases {
        assert_eq!(
            pack(&mut s, l).err(),
            Some(fault(FaultKind::NotEnqueued, origin, reason, Some(1)))
        );
    }
    // A buffer that the frame does not give is refused by Coral's own `resolve`, which the device
    // asks.
    let no_base = "a pointer of a launch names a buffer that the record gives no address for";
    let nowhere = launch(
        row_of(0),
        &AFFINE,
        &[
            Arg::At(9, 0),
            Arg::At(1, 0),
            Arg::Word(4),
            Arg::Word(2),
            Arg::Word(1),
        ],
    );
    assert_eq!(
        pack(&mut s, nowhere).err(),
        Some(fault(FaultKind::NotEnqueued, CONTRACT, no_base, Some(1)))
    );
    still_works(&mut s);
    s.close().expect("at rest");
}

/// A grid of one, as a plan writes it.
fn one() -> coral_plan_ir::data::AffineData {
    let linear = coral_plan_ir::data::LinearData {
        constant: 1,
        terms: vec![],
        stride_terms: vec![],
    };
    coral_plan_ir::data::AffineData {
        linear,
        words: vec![],
    }
}

/// A launch, and a queue, that are not this handle's.
#[test]
fn work_of_another_handle_and_a_queue_that_is_not_there_are_refused() {
    let mut s = opened(2);
    let op = pack(&mut s, doubled(0, 4)).expect("a good launch");
    assert_eq!(
        put(&mut s.devices[1], &op, &after(&[])).err(),
        Some(refused(CONTRACT, OTHER_HANDLE))
    );
    let b = &mut s.devices[0];
    let far = b.launch(4, Ghost::assume_new(), &op, &after(&[]), true);
    assert_eq!(far.err(), Some(refused(BACKEND, NO_QUEUE)));
    let last = b
        .launch(3, Ghost::assume_new(), &op, &after(&[]), true)
        .expect("control: the last queue");
    assert!(settle(b, last.expect("a ticket")).is_ok());
    s.close().expect("at rest");
}

/// Each wrong copy gives its slot back with the fault, and the good copy of the same slot is taken.
#[test]
fn a_wrong_copy_is_refused_and_gives_its_slot_back() {
    let mut s = opened(2);
    let (theirs, own) = (
        s.slots.pop().expect("device 1's"),
        s.slots.pop().expect("device 0's"),
    );
    let to = s.buffers[0];
    let own = s.fill(0, own, &[5, 6, 7, 8]);
    let at = |row, base, len| DevRange::new(row, base, len);
    let b = &mut s.devices[0];
    let mut slot = own;
    let cases = [
        (CONTRACT, OTHER_ROW, at(row_of(1), to.base_addr(), 16)),
        (CONTRACT, OTHER_LENGTH, at(row_of(0), to.base_addr(), 12)),
        (BACKEND, PAST_BUFFER, at(row_of(0), to.base_addr() + 4, 16)),
    ];
    for (origin, reason, range) in cases {
        let (f, back) = b
            .upload(0, Ghost::assume_new(), slot, &range, &after(&[]))
            .err()
            .expect(reason);
        assert_eq!(f, refused(origin, reason));
        slot = back.expect("nothing was handed over, so the slot comes back");
    }
    let (f, theirs) = b
        .upload(0, Ghost::assume_new(), theirs, &to, &after(&[]))
        .err()
        .expect("another handle's slot");
    assert_eq!(f, refused(CONTRACT, OTHER_HANDLE));
    let up = b
        .upload(0, Ghost::assume_new(), slot, &to, &after(&[]))
        .map_err(|e| e.0)
        .expect("control: its own slot");
    let slot = settle(b, up)
        .map_err(|e| e.0)
        .expect("the upload ended")
        .expect("its slot");
    let down = b
        .read_into(0, Ghost::assume_new(), &to, slot, &after(&[]))
        .map_err(|e| e.0)
        .expect("the bytes back");
    let slot = settle(b, down)
        .map_err(|e| e.0)
        .expect("the readback ended")
        .expect("its slot");
    assert_eq!(
        s.read(0, slot),
        [5, 6, 7, 8],
        "the refused copies stored nothing over it"
    );
    s.devices[1].free_slot(theirs.expect("it came back too"));
    s.close().expect("at rest");
}

/// **A device without graphs and communicators opens** as `EagerBackend`, and its author wrote
/// neither trait. A capture is refused, and as the contract of a refused capture says, the handle
/// takes no work after it. An abort ends it too.
#[test]
fn a_device_that_leaves_graphs_and_communicators_out_opens() {
    let end: [fn(&mut Whole); 2] = [
        |b| {
            let no_graphs = fault(FaultKind::Device, BACKEND, NO_GRAPHS, None);
            assert_eq!(
                b.capture(&[], Ragged::new().as_ref()).err(),
                Some(no_graphs)
            );
        },
        |b| assert!(b.abort_comm().is_ok()),
    ];
    for end in end {
        let mut s = opened(1);
        assert!(s.devices[0].joined_at().get(0).is_none());
        still_works(&mut s);
        let op = pack(&mut s, doubled(0, 4)).expect("a good launch");
        end(&mut s.devices[0]);
        assert_eq!(
            put(&mut s.devices[0], &op, &after(&[])).err(),
            Some(refused(CONTRACT, DEAD))
        );
        s.close().expect("at rest");
    }
}

/// Coral's own start refuses a wrong table, and the device refuses to open twice.
#[test]
fn a_start_that_does_not_fit_is_refused() {
    let open = |target: &str, devices, open: &[usize]| {
        open_as(&Machine::of(2, 0), target, devices, open).err()
    };
    assert_eq!(
        open(TARGET, 2, &[0, 1]),
        None,
        "control: every device of the table"
    );
    let other_target = DevicesRefused::Device {
        why: DeviceRefusal::OtherTarget,
        at: row_of(0),
    };
    assert_eq!(open("another:device", 1, &[0]), Some(other_target));
    let not_opened = DevicesRefused::Group {
        why: GroupRefusal::NotOpened {
            device_id: row_of(1),
        },
    };
    assert_eq!(open(TARGET, 2, &[0]), Some(not_opened));
    let machine = Machine::of(1, 0);
    let first = open_as(&machine, TARGET, 1, &[0]);
    assert_eq!(first.as_ref().err(), None, "control: the first session");
    let taken = DevicesRefused::Vendor {
        at: 0,
        code: NOT_FREE,
    };
    assert_eq!(
        open_as(&machine, TARGET, 1, &[0]).err(),
        Some(taken),
        "the machine is one session's"
    );
}

/// Buffers begin at multiples of 256 and lie apart; one that is too large is refused by the
/// device's own words, and Coral's arena closes the device.
#[test]
fn memory_is_aligned_and_apart_and_has_an_end() {
    let s = session(
        &Machine::of(1, 0),
        1,
        &[(0, 1), (0, 100), (0, 64)],
        &[(0, 1), (0, 64)],
    );
    let slots = s.slots.iter().map(Whole::slot_range).collect::<Vec<_>>();
    for ranges in [&s.buffers, &slots] {
        assert!(ranges.iter().all(|r| r.base_addr() % 256 == 0));
        assert!(ranges
            .windows(2)
            .all(|w| w[0].base_addr() + w[0].length() < w[1].base_addr()));
    }
    assert!(
        slots.iter().all(|r| r.device_id() == HOST)
            && s.buffers.iter().all(|r| r.device_id() == row_of(0))
    );
    assert_eq!(s.devices[0].device_id(), row_of(0));
    s.close().expect("at rest");
    let p = open_as(&Machine::of(1, 0), TARGET, 1, &[0])
        .expect("opened")
        .into_parts();
    let arena = StartupArena::new(
        p.session,
        (p.devs, p.comms),
        p.hosts,
        u64::MAX,
        Ghost::assume_new(),
    )
    .expect("an arena");
    let Err((ArenaRefused::Failed { fault: f }, closed)) = arena.buffer(0, 1 << 40, 0) else {
        panic!("it has the room")
    };
    assert_eq!(f, fault(FaultKind::Device, BACKEND, OUT_OF_MEMORY, None));
    assert!(closed.is_ok());
}
