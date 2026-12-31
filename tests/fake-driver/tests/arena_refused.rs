//! **An arena that refuses closes the GPUs it holds** (compiled only with
//! `--cfg coral_fake_driver`), on two fake GPUs joined to one communicator. What a refusal did is
//! read from the fake driver's own list of calls.
//!
//! - A refusal while both GPUs work (past the limit, ranges that meet, no number left for a name, a
//!   side held back): both ranks are asked to abort before the driver waits for either GPU, then
//!   both are waited for, then all memory is freed; each communicator ends once.
//! - A GPU without room, for a buffer or a slot: the same end. The refusal has the vendor's code.
//! - When the abort fails too, the refusal still has the first cause, the close has its own fault,
//!   and nothing is freed.
//! - A slot given before is its holder's: its memory comes back when the holder drops it, after the
//!   close.
//!
//! The driver's wait for a stream stands here until both ranks were asked ([`sync`]), but for the
//! one behind new memory, so a close that waited first would never end.
//!
//! Controls: an arena that is dropped ends no communicator, and the same reading of the list says
//! so; and a list whose aborts come after the waits is refused. Each run has a thread of its own,
//! and so fake GPUs of its own, and a limit.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::cell::Cell;
use std::collections::BTreeSet;
use std::ffi::{c_int, c_uint};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, MutexGuard};
use std::time::Duration;

use coral_backend_hip::HipBackend;
use coral_backend_gpu::backend::{SimtSlot, REFUSED_ABORT_UNFINISHED};
use coral_fake_driver::{fake_collectives, fake_device_with, says, told, Says};
use coral_driver_ffi::{CoreSyms, Handle};
use coral_ffi_fakes::rccl::{set_failing_aborts, ABORT_FAILED};
use coral_ffi_fakes::recorder::{calls_so_far, recording_syms, take_calls, Call};
use coral_ffi_fakes::test_support::current_device;
use coral_runtime_plugin::plugin::arena::{ArenaRefused, StartupArena, ArenaRefusedAndClosed};
use coral_runtime_plugin::plugin::backend::{DeviceMemory};
use support::opened_pair;
use two_ranks::{ends, within, BF16, HOST, LEN};
use vstd::prelude::Ghost;

mod support;
#[path = "support/two_ranks.rs"]
mod two_ranks;

/// A slot longer than the blocks of 64 MiB that the driver is asked for: it has its own, so the
/// driver is asked for it alone.
const LONG: u64 = (64 << 20) + 1;
/// The vendor's code for no memory (`hipErrorOutOfMemory`).
const NO_ROOM: c_int = 2;
/// No GPU.
const NONE: c_int = -1;
/// The GPU without room for a buffer, and the one without room for a slot.
static BUFFER_FULL: AtomicI32 = AtomicI32::new(NONE);
static SLOT_FULL: AtomicI32 = AtomicI32::new(NONE);
/// Where every slot lies, as the GPUs are told; 0: where the driver put it.
static SLOTS_AT: AtomicU64 = AtomicU64::new(0);

unsafe extern "C" fn malloc(p: *mut Handle, len: usize) -> c_int {
    if current_device() == BUFFER_FULL.load(Ordering::SeqCst) {
        return NO_ROOM;
    }
    NEW.set(true);
    // SAFETY: the runtime's own out-pointer, handed on.
    unsafe { (recording_syms().malloc)(p, len) }
}

unsafe extern "C" fn host_alloc(p: *mut Handle, len: usize, flags: c_uint) -> c_int {
    if current_device() == SLOT_FULL.load(Ordering::SeqCst) {
        return NO_ROOM;
    }
    // SAFETY: as above.
    unsafe { (recording_syms().host_alloc)(p, len, flags) }
}

unsafe extern "C" fn device_pointer(d: *mut Handle, h: Handle, _: c_uint) -> c_int {
    let at = SLOTS_AT.load(Ordering::SeqCst);
    // SAFETY: the runtime passes one writable pointer. No test here reads or writes a slot.
    unsafe { *d = if at == 0 { h } else { at as Handle } };
    0
}

/// Whether the driver's wait for a stream stands until both ranks were asked to abort.
static HELD: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// This thread was given memory of a GPU, and waits next for the zeros in it
    /// (`DriverRuntime::malloc`): no close waits there.
    static NEW: Cell<bool> = const { Cell::new(false) };
}

unsafe extern "C" fn sync(stream: Handle) -> c_int {
    let new = NEW.replace(false);
    while !new && HELD.load(Ordering::SeqCst) && ends(&calls_so_far()).len() < 2 {
        std::thread::sleep(Duration::from_millis(1));
    }
    // SAFETY: the runtime's own stream, handed on.
    unsafe { (recording_syms().stream_synchronize)(stream) }
}

fn edit(s: &mut CoreSyms) {
    (s.malloc, s.host_alloc, s.host_get_device_pointer) = (malloc, host_alloc, device_pointer);
    s.stream_synchronize = sync;
}

/// [`two_ranks::alone`], with every GPU's room back.
fn alone() -> MutexGuard<'static, ()> {
    let one = two_ranks::alone();
    BUFFER_FULL.store(NONE, Ordering::SeqCst);
    SLOT_FULL.store(NONE, Ordering::SeqCst);
    SLOTS_AT.store(0, Ordering::SeqCst);
    HELD.store(false, Ordering::SeqCst);
    one
}

type Arena = StartupArena<HipBackend>;

/// The arena of two joined GPUs that may pin `limit` bytes, without the home row's side where
/// `held_back`.
fn arena(limit: u64, held_back: bool) -> Result<Arena, ArenaRefusedAndClosed> {
    let c = Arc::new(fake_collectives().expect("the fake RCCL"));
    let id = c.unique_id().expect("an id");
    let gpus = [0, 1].map(|d| fake_device_with(d, edit).expect("a fake device"));
    let mut p = opened_pair(gpus, (&c, &id), &[(0, BF16)], HOST).expect("opened");
    take_calls();
    HELD.store(true, Ordering::SeqCst);
    if held_back {
        p.hosts.truncate(p.hosts.len() - 1);
    }
    StartupArena::new(
        p.session,
        (p.devs, p.comms),
        p.hosts,
        limit,
        Ghost::assume_new(),
    )
}

/// A buffer on each GPU and a slot of each, all given: the arena and the slots.
fn filled(limit: u64) -> (Arena, Vec<SimtSlot>) {
    let mut a = arena(limit, false).expect("an arena");
    let mut slots = vec![];
    for d in [0, 1] {
        a = a.buffer(d, LEN, 0).expect("a buffer").0;
        let (next, s) = a.slot(d, HOST, LEN, false).expect("a slot");
        a = next;
        slots.push(s);
    }
    (a, slots)
}

/// What a refusal gave and did.
struct Refused {
    why: ArenaRefused,
    /// The close's own fault, by its code.
    close: Result<(), Says>,
    calls: Vec<Call>,
    /// The slots freed once their holder dropped them, after the refusal.
    freed_late: usize,
    /// Whether each GPU opens again.
    opens: [bool; 2],
}

/// What the refusal `x` left, where the caller holds `slots`.
fn after(x: ArenaRefusedAndClosed, slots: Vec<SimtSlot>) -> Refused {
    let calls = take_calls();
    HELD.store(false, Ordering::SeqCst);
    drop(slots);
    let freed_late = take_calls()
        .iter()
        .filter(|c| matches!(c, Call::HostFree(_)))
        .count();
    let opens = [0, 1].map(|d| fake_device_with(d, |_| {}).is_ok());
    let _of_the_opens = take_calls();
    Refused {
        why: x.0,
        close: x.1.map(|_closed| ()).map_err(|x| told(&x.fault)),
        calls,
        freed_late,
        opens,
    }
}

/// **Whether `calls` are the end of both GPUs**: both ranks were asked to abort, once each, before
/// the driver waited for a stream of either GPU; both were waited for before any memory was freed;
/// and then all device memory was.
fn closed(calls: &[Call]) -> Result<(), String> {
    let (mut waited, mut asked) = (BTreeSet::new(), vec![]);
    let (mut made, mut freed) = (BTreeSet::new(), BTreeSet::new());
    for c in calls {
        match c {
            Call::Malloc(at, _) => {
                made.insert(*at);
            }
            Call::StreamSync { device, .. } if asked.len() < 2 => {
                return Err(format!("the driver waited for GPU {device} when only {asked:?} had been asked to abort"));
            }
            Call::StreamSync { device, .. } => {
                waited.insert(*device);
            }
            Call::CommEnd(c) => asked.push(c.device),
            Call::Free(_) | Call::HostFree(_) if waited.len() < 2 => {
                return Err(format!(
                    "memory was freed when only the GPUs {waited:?} had been waited for"
                ));
            }
            Call::Free(at) => {
                freed.insert(*at);
            }
            _ => {}
        }
    }
    asked.sort_unstable();
    if asked != [0, 1] {
        return Err(format!(
            "the communicators of the GPUs {asked:?} ended, not each once"
        ));
    }
    if freed != made {
        return Err(format!("{freed:x?} of {made:x?} was freed"));
    }
    Ok(())
}

/// The refusal `run` makes, with the slots its caller holds.
fn refused(
    what: &str,
    run: impl FnOnce() -> (ArenaRefusedAndClosed, Vec<SimtSlot>) + Send + 'static,
) -> Refused {
    within(what, || {
        let (x, slots) = run();
        after(x, slots)
    })
}

/// The refusal in `r`.
fn expect_refusal<T>(r: Result<T, ArenaRefusedAndClosed>) -> ArenaRefusedAndClosed {
    r.err().expect("refused")
}

/// Both GPUs ended, and the holder's slots came back after that.
fn is_closed(what: &str, r: &Refused, slots: usize) {
    assert_eq!(
        (r.close, closed(&r.calls)),
        (Ok(()), Ok(())),
        "{what}: {:?}",
        r.why
    );
    assert_eq!((r.freed_late, r.opens), (slots, [true, true]), "{what}");
}

#[test]
fn a_refusal_while_both_gpus_work_closes_both() {
    let _alone = alone();
    let what = "past the limit";
    let r = refused(what, || {
        let (a, slots) = filled(2 * LEN);
        (expect_refusal(a.slot(1, HOST, 1, false)), slots)
    });
    assert!(
        matches!(r.why, ArenaRefused::PastLimit { asked: 1, left: 0 }),
        "{:?}",
        r.why
    );
    is_closed(what, &r, 2);

    let what = "no room for all of it";
    let r = refused(what, || {
        let (a, slots) = filled(2 * LEN);
        (expect_refusal(a.room_for(&[1])), slots)
    });
    assert!(
        matches!(r.why, ArenaRefused::TooLarge { .. }),
        "{:?}",
        r.why
    );
    is_closed(what, &r, 2);

    let what = "a side held back";
    let r = refused(what, || (expect_refusal(arena(LEN, true)), vec![]));
    assert!(
        matches!(r.why, ArenaRefused::HeldBack { device_id: HOST }),
        "{:?}",
        r.why
    );
    is_closed(what, &r, 0);
}

/// The second GPU gives the first one's addresses again. The slot it gave is the arena's own still,
/// and is freed with the rest.
#[test]
fn ranges_that_meet_close_both_gpus() {
    let _alone = alone();
    let what = "ranges that meet";
    SLOTS_AT.store(1 << 40, Ordering::SeqCst);
    let r = refused(what, || {
        let a = arena(2 * LEN, false)
            .expect("an arena")
            .buffer(0, LEN, 0)
            .expect("a buffer")
            .0;
        let (a, first) = a.slot(0, HOST, LEN, false).expect("a slot");
        (expect_refusal(a.slot(1, HOST, LEN, false)), vec![first])
    });
    assert!(
        matches!(r.why, ArenaRefused::RangesMeet { base, len: LEN } if base == 1 << 40),
        "{:?}",
        r.why
    );
    let freed = r
        .calls
        .iter()
        .filter(|c| matches!(c, Call::HostFree(_)))
        .count();
    assert_eq!(freed, 1, "the refused slot is freed with the arena");
    is_closed(what, &r, 1);
}

/// **The backend says of its slots how the driver layer cuts them**: each begins at the first
/// multiple of `slot_grain` after the one before.
#[test]
fn each_slot_begins_at_the_grain_that_the_backend_says() {
    let _alone = alone();
    let grain = HipBackend::slot_grain();
    let what = "slots of a grain, a byte less and a byte more";
    let r = refused(what, move || {
        let lens = [1, grain, grain - 1, grain + 1, 1];
        let (mut a, mut slots) = (arena(LONG, false).expect("an arena"), vec![]);
        for len in lens {
            let (next, s) = a.slot(0, HOST, len, false).expect("a slot");
            a = next;
            slots.push(s);
        }
        let at: Vec<u64> = slots
            .iter()
            .map(|s| HipBackend::slot_range(s).base_addr())
            .collect();
        for ((one, next), len) in at.iter().zip(&at[1..]).zip(lens) {
            assert_eq!(
                next - one,
                len.next_multiple_of(grain),
                "behind a slot of {len} bytes"
            );
        }
        (expect_refusal(a.room_for(&[LONG])), slots)
    });
    assert!(
        matches!(r.why, ArenaRefused::TooLarge { .. }),
        "{:?}",
        r.why
    );
    is_closed(what, &r, 1);
}

/// The one slot ends at the last address, so the freeze has no number for a name.
#[test]
fn a_freeze_without_a_number_left_closes_both_gpus() {
    let _alone = alone();
    let what = "no number left";
    SLOTS_AT.store(u64::MAX - LONG, Ordering::SeqCst);
    let r = refused(what, || {
        let a = arena(LONG, false)
            .expect("an arena")
            .buffer(1, LEN, 0)
            .expect("a buffer")
            .0;
        let (a, slot) = a.slot(0, HOST, LONG, false).expect("a slot");
        assert_eq!(HipBackend::slot_range(&slot).base_addr(), u64::MAX - LONG);
        (expect_refusal(a.freeze(false)), vec![slot])
    });
    assert!(
        matches!(r.why, ArenaRefused::NoAddressLeft { .. }),
        "{:?}",
        r.why
    );
    is_closed(what, &r, 1);
}

/// GPU `gpu` has no room for one more buffer, or one more slot that needs a block of its own.
fn without_room(gpu: usize, full: &'static AtomicI32) -> Refused {
    refused(&format!("no room on GPU {gpu}"), move || {
        let (a, slots) = filled(2 * LEN + LONG);
        full.store(c_int::try_from(gpu).expect("a GPU"), Ordering::SeqCst);
        let x = if std::ptr::eq(full, &BUFFER_FULL) {
            expect_refusal(a.buffer(gpu, LEN, 0))
        } else {
            expect_refusal(a.slot(gpu, HOST, LONG, false))
        };
        full.store(NONE, Ordering::SeqCst);
        (x, slots)
    })
}

#[test]
fn a_gpu_without_room_closes_both() {
    let _alone = alone();
    for gpu in [0, 1] {
        for full in [&BUFFER_FULL, &SLOT_FULL] {
            let r = without_room(gpu, full);
            assert!(
                matches!(&r.why, ArenaRefused::Failed { fault } if told(fault) == says(NO_ROOM)),
                "GPU {gpu}: {:?}",
                r.why
            );
            assert_eq!((r.close, closed(&r.calls)), (Ok(()), Ok(())), "GPU {gpu}");
            assert_eq!((r.freed_late, r.opens), (2, [true, true]), "GPU {gpu}");
        }
    }
}

/// The refusal still has the first cause; the close has the abort's fault: the vendor's code when
/// the wait saw it, else the backend's, from the end of the communicator (the abort has a thread of
/// its own). Both GPUs are given up: nothing is freed, a slot neither.
#[test]
fn an_abort_that_fails_too_leaves_the_first_cause_and_frees_nothing() {
    let _alone = alone();
    for ranks in [&[0][..], &[1], &[0, 1]] {
        set_failing_aborts(ranks);
        let r = without_room(1, &BUFFER_FULL);
        assert!(
            matches!(&r.why, ArenaRefused::Failed { fault } if told(fault) == says(NO_ROOM)),
            "{ranks:?}: {:?}",
            r.why
        );
        assert!(
            r.close == Err(says(ABORT_FAILED)) || r.close == Err(says(REFUSED_ABORT_UNFINISHED)),
            "{ranks:?}: {:?}",
            r.close
        );
        let frees = r
            .calls
            .iter()
            .filter(|c| matches!(c, Call::Free(_) | Call::HostFree(_)))
            .count();
        assert_eq!(
            (frees, r.freed_late, r.opens),
            (0, 0, [false, false]),
            "{ranks:?}"
        );
    }
    set_failing_aborts(&[]);
}

/// **A caller that stops for its own reason closes the arena**, and the control of what reads the
/// list: one that drops it instead.
#[test]
fn an_arena_closed_by_its_caller_ends_both_gpus_and_a_dropped_one_ends_none() {
    let _alone = alone();
    let calls = within("a close", || {
        let (a, slots) = filled(2 * LEN);
        assert!(a.close().is_ok());
        let calls = take_calls();
        drop(slots);
        calls
    });
    assert_eq!(closed(&calls), Ok(()));
    let mut late = calls;
    late.sort_by_key(|c| matches!(c, Call::CommEnd(_)));
    let said = closed(&late).expect_err("the aborts come last");
    assert!(
        said.contains("when only [] had been asked to abort"),
        "{said}"
    );
    let calls = within("a drop", || {
        let (a, _slots) = filled(2 * LEN);
        HELD.store(false, Ordering::SeqCst);
        drop(a);
        take_calls()
    });
    let said = closed(&calls).expect_err("a dropped arena is no close");
    assert!(
        said.contains("when only [] had been asked to abort"),
        "{said}"
    );
}
